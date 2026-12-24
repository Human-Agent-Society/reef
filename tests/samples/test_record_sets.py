"""Record sets and record set units: the type definitions, the one-set-per-record rule, ready units, the release of
records, and staleness."""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
from tests.support import records
from tests.support.record_stages import EachRecordSamples
from tests.support.trajectories import policy_trajectory

from reef.core.plugins import NoSettings, PluginConfigError
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import Sample, SampleResult, SampleStatus, TaskSample, TrajectorySample
from reef.samples.base import Samples, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.reports import (
    GroupDecision,
    ReportContext,
    ReportGrouping,
    ReportSamples,
    ReportStage,
    SkippedReport,
)
from reef.samples.sets import RecordSet, RecordSetUnit, SingleRecordSet, SingleSetUnit
from reef.samples.staleness import ServedArtifacts, lags_behind, sampling_artifacts
from reef.samples.traces import InferenceSamples
from reef.samples.trajectories import TrajectorySet

inference = partial(records.inference, scenario="s")
report = partial(records.report, scenario="s")


@dataclass(frozen=True, kw_only=True)
class RecordsSet(RecordSet):
    held: tuple[AgentRecord, ...]

    def records(self) -> tuple[AgentRecord, ...]:
        return self.held


@dataclass(frozen=True, kw_only=True)
class ManySetUnit(RecordSetUnit):
    held: tuple[RecordSet, ...]

    def record_sets(self) -> tuple[RecordSet, ...]:
        return self.held


class EachInference(EachRecordSamples):
    """Each inference record as one set with one task sample."""

    @classmethod
    def from_config(cls, config, *, context, environ):
        NoSettings.parse(config, plugin_class=cls)
        return cls()

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        return SampleResult.ready((TaskSample(Path(str(record_set.set_id))),))


def each_inference() -> SampleStage:
    """The stage of ``EachInference``."""
    return EachInference().make_stage(PipelineContext("s"))


def ready_set_ids(stage) -> list[object]:
    return [set_id for ready in stage.take_ready_units() for set_id in ready.unit.set_ids()]


def single(record_id: str) -> SingleRecordSet:
    return SingleRecordSet(set_id=record_id, record=inference(record_id))


def test_a_record_set_holds_one_or_more_records_and_every_record_they_reference() -> None:
    assert RecordsSet(set_id="r", held=(inference("i"), report("r", "i"))).record_ids() == ("i", "r")
    with pytest.raises(ValueError, match="one or more records"):
        RecordsSet(set_id="empty", held=())
    with pytest.raises(ValueError, match=r"does not hold the referenced records \['i'\]"):
        RecordsSet(set_id="r", held=(report("r", "i"),))


def test_a_record_set_unit_holds_one_or_more_record_sets_and_consumes_all_their_records() -> None:
    unit = ManySetUnit(unit_id="u", held=(single("a"), single("b")))
    assert unit.set_ids() == ("a", "b")
    assert unit.consumed_ids() == frozenset({"a", "b"})
    record_set = single("c")
    assert SingleSetUnit.of(record_set) == SingleSetUnit(unit_id="c", record_set=record_set)
    with pytest.raises(ValueError, match="one or more record sets"):
        ManySetUnit(unit_id="empty", held=())


def test_a_stage_puts_a_record_in_one_record_set_only() -> None:
    stage = each_inference()
    stage.form(RecordsSet(set_id="first", held=(inference("i"), report("r1", "i"))))
    # A retry of a set takes its records again.
    stage.form(RecordsSet(set_id="first", held=(inference("i"), report("r1", "i"))))
    with pytest.raises(ValueError, match=r"records \['i'\] are in another record set"):
        stage.form(RecordsSet(set_id="second", held=(inference("i"), report("r2", "i"))))
    stage.release_records(frozenset({"i", "r1"}))
    stage.form(RecordsSet(set_id="second", held=(inference("i"), report("r2", "i"))))


def test_a_ready_result_holds_one_or_more_samples_and_a_skipped_result_none() -> None:
    sample = TaskSample(Path("task"))
    assert SampleResult.ready((sample,)).samples == (sample,)
    for status, samples in ((SampleStatus.READY, ()), (SampleStatus.SKIPPED, (sample,))):
        with pytest.raises(ValueError, match="READY result holds one or more samples"):
            SampleResult(status, samples)


def test_a_stage_hands_out_each_ready_unit_once_in_the_order_it_first_became_ready() -> None:
    stage = each_inference()
    for name in ("a", "b", "a"):
        stage.form(single(name))
    units = stage.take_ready_units()
    assert [ready.unit.unit_id for ready in units] == ["a", "b"]
    assert units[0].samples == (("a", (TaskSample(Path("a")),)),)
    assert stage.take_ready_units() == ()


def trajectory(name: str, artifact_id: str | None = None):
    return policy_trajectory(name, (1, 2), (1,), (-0.1,), 1.0, artifact_id=artifact_id)


def test_lag_counts_the_artifacts_the_scenario_served() -> None:
    samples = {
        "current": (trajectory("current", "a5"),),
        "one-behind": (trajectory("one", "a4"),),
        "two-behind": (trajectory("two", "a3"),),
        "never-served": (trajectory("never", "a6"),),
        "unknown": (trajectory("unknown"),),
        "mixed": (trajectory("five", "a5"), trajectory("three", "a3")),
        "rolled-out": (TaskSample(Path("task")),),
    }
    # The scenario never served a2: lag counts the artifacts that it served, not the artifacts that it made.
    served = ServedArtifacts(("a1", "a3", "a4", "a5"))
    behind = {"two-behind", "never-served", "unknown", "mixed"}
    assert {name for name, group in samples.items() if lags_behind(sampling_artifacts(group), served, 1)} == behind
    # A bound of 0 keeps only data of the served artifact, and data that the algorithm rolls out.
    assert {name for name, group in samples.items() if lags_behind(sampling_artifacts(group), served, 0)} == behind | {
        "one-behind"
    }
    # A scenario that loads no weights serves no artifact, so nothing lags.
    assert not any(lags_behind(sampling_artifacts(group), ServedArtifacts(), 0) for group in samples.values())


def test_served_artifacts_have_no_equal_neighbors_and_a_non_negative_commit_number() -> None:
    with pytest.raises(ValueError, match="no two neighbors equal"):
        ServedArtifacts(("a1", "a1"))
    for commit_number in (-1, True, 1.0):
        with pytest.raises(ValueError, match="commit_number must be a non-negative int"):
            ServedArtifacts(("a1",), commit_number=commit_number)  # type: ignore[arg-type]


def test_the_bound_zero_trains_only_the_data_of_the_served_artifact() -> None:
    def stale(group: tuple[Sample, ...], served: ServedArtifacts) -> bool:
        return lags_behind(sampling_artifacts(group), served, max_artifact_lag=0)

    old, new, unnamed = trajectory("old", "a1"), trajectory("new", "a2"), trajectory("unnamed")
    assert not stale((old, unnamed), ServedArtifacts())
    served = ServedArtifacts(("a1", "a2"))
    assert stale((old,), served) and not stale((new,), served)
    assert stale((new, old), served), "one stale sample makes the group stale"
    assert stale((unnamed,), served), "a sample without a producing artifact is stale"
    assert not stale((TaskSample(Path("task")),), served), "a task rolls out with the weights it trains"
    assert not stale((old.with_metadata(policy_sampled=False),), served), "no model sampled a fixed target"
    # An artifact served beside the active selection answers requests now, so its data is not behind.
    assert not stale((old,), ServedArtifacts(("a1", "a2"), frozenset({"a1"})))
    # An artifact that serves again is the newest, and its data is fresh.
    again = ServedArtifacts(("a1", "a2", "a1"))
    assert not stale((old,), again) and stale((new,), again)


def test_a_stage_takes_no_staleness_key() -> None:
    with pytest.raises(PluginConfigError, match="takes no config, got max_staleness"):
        EachInference.from_config({"max_staleness": 0}, context=PipelineContext("s"), environ={})


@pytest.mark.unit
@pytest.mark.parametrize(
    "response",
    [
        {"finish_reason": "abort", "training": {"tokens": [1, 2]}},
        {"meta_info": {"finish_reason": {"type": "abort"}}},
        {"choices": [{"finish_reason": "abort"}]},
        {"choices": [{"finish_reason": "tool_calls", "meta_info": {"finish_reason": "abort"}}]},
        {"stop_reason": "end_turn", "training": {"finish_reason": "abort", "tokens": [1, 2]}},
        {
            "stop_reason": "end_turn",
            "stream_delivery": {"complete": False, "error": "upstream engine aborted the generation"},
        },
        {"choices": [{"finish_reason": "stop"}], "stream_delivery": {"complete": False}},
        {"stream": True, "complete": False, "body": "partial"},
    ],
    ids=["native", "sglang", "openai", "tool-call", "anthropic", "legacy-stripped-anthropic", "capture", "raw"],
)
def test_incomplete_inference_ends_before_sample_creation(response: dict[str, object]) -> None:
    stage = each_inference()
    aborted = AgentRecord.create(
        scenario="s", request_type=RequestType.INFERENCE, payload={"response": response}, agent_record_id="aborted"
    )
    stage.push(aborted)
    stage.push(inference("valid-without-tensors"))
    assert ready_set_ids(stage) == ["valid-without-tensors"]
    assert stage.releasable_record_ids() == {"aborted"}
    assert aborted.payload["response"] == response
    stage.release_records(frozenset({"aborted"}))
    assert not stage.releasable_record_ids()


@pytest.mark.unit
@pytest.mark.parametrize("report_stage", [False, True], ids=["inference", "report"])
def test_a_rejected_set_formed_twice_frees_its_records_on_release_for_a_retry(report_stage: bool) -> None:
    aborted = AgentRecord.create(
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={"response": {"choices": [{"finish_reason": "abort"}]}},
        agent_record_id="aborted",
    )
    if report_stage:
        stage = ReportSamples(PipelineContext("s")).make_stage(PipelineContext("s"))
        stage.push(aborted)
        rejected, retry = report("set", "aborted"), report("set", "clean")
    else:
        stage = each_inference()
        rejected, retry = aborted, inference("aborted")
    set_id = rejected.agent_record_id
    record_ids = {"aborted", set_id}
    stage.push(rejected)
    stage.push(rejected)
    assert stage.take_ready_units() == ()
    # The rejected set keeps its records until release, so another set cannot take them first.
    assert stage.set_of_record == dict.fromkeys(record_ids, set_id)
    assert stage.releasable_record_ids() == record_ids
    assert set_id not in stage.set_samples
    stage.release_records(stage.releasable_record_ids())
    assert stage.set_of_record == {}
    assert not stage.releasable_record_ids()
    if report_stage:
        stage.push(inference("clean"))
    stage.push(retry)
    assert ready_set_ids(stage) == [set_id]


class PairsOrNothing(ReportGrouping):
    """Groups the reports that name a group: ready at two reports, and discarded by a negative score."""

    def is_training_report(self, report: AgentRecord) -> bool:
        return report.payload["score"] != 0

    def placement(self, context: ReportContext) -> tuple[str | None, None]:
        return context.report.payload.get("group"), None

    def decide(self, key: object, members: tuple[ReportContext, ...]) -> GroupDecision:
        if any(member.require_score() < 0 for member in members):
            return GroupDecision.DISCARD
        return GroupDecision.READY if len(members) >= 2 else GroupDecision.INCOMPLETE


class GroupedTasks(ReportSamples):
    """One task sample for each report, and none for a report that asks to be skipped."""

    def make_grouping(self) -> ReportGrouping:
        return PairsOrNothing()

    def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
        if context.report.payload.get("skip"):
            return SkippedReport("asked")
        return TaskSample(Path(context.report.agent_record_id))


class MarkedRuns(InferenceSamples):
    """One trace sample of each run, which ends at a call that says so, or none when that call asks to be skipped. A
    noisy call belongs to no run."""

    def admits(self, record: AgentRecord) -> bool:
        return not record.payload["noise"]

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float | None:
        return 0.0 if last_call.payload["ends"] else None

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        return None if record_set.calls[-1].payload["skip"] else super().trajectory_sample(record_set)


def releasable_by_full_scan(stage: SampleStage) -> set[str]:
    """The releasable records of ``stage``, from the state of every record that it holds."""
    if not isinstance(stage, ReportStage):
        return set(stage.terminal)
    ended = {report_id for report_id, state in stage.reports.items() if not state.live}
    live_calls = {call for state in stage.reports.values() if state.live for call in state.calls}
    return ended | ((stage.owned_sources | stage.stored_sources) - live_calls)


def random_call(choice: random.Random, record_id: str, earlier: list[AgentRecord]) -> AgentRecord:
    """A call that starts a conversation, or that continues or retries one of ``earlier``."""
    messages = [{"role": "user", "content": record_id}]
    if earlier and choice.random() < 0.6:
        parent = choice.choice(earlier)
        reply = parent.payload["response"]["choices"][0]["message"]
        messages = [*parent.payload["messages"], *([] if choice.random() < 0.3 else [reply, *messages])]
    finish_reason = "abort" if choice.random() < 0.1 else "stop"
    message = {"role": "assistant", "content": f"answer {record_id}"}
    return inference(
        record_id,
        messages=messages,
        response={"choices": [{"message": message, "finish_reason": finish_reason}]},
        ends=choice.random() < 0.5,
        noise=choice.random() < 0.1,
        skip=choice.random() < 0.2,
    )


@pytest.mark.unit
@pytest.mark.parametrize("samples_class", [GroupedTasks, MarkedRuns])
@pytest.mark.parametrize("seed", range(20))
def test_a_stage_names_the_records_that_became_releasable(samples_class: type[Samples], seed: int) -> None:
    """After every event, the records that the stage names and did not name before are those that a scan of all its
    records finds: a claim that ends, a report that ends, and a group that is stored or discarded all count."""
    choice = random.Random(seed)
    stage = samples_class(PipelineContext("s")).make_stage(PipelineContext("s"))
    calls: list[AgentRecord] = []
    held: list[str] = []
    named: set[str] = set()
    for index in range(80):
        if not held or choice.random() < 0.6:
            calls.append(random_call(choice, f"i{index}", calls))
            held.append(f"i{index}")
            stage.push(calls[-1])
        else:
            references = choice.sample(held, min(len(held), choice.randint(1, 2)))
            group = choice.choice([None, "a", "b"])
            score = choice.choice([0, 1.0, 1.0, 1.0, -1.0])
            stage.push(report(f"r{index}", *references, score=score, group=group, skip=choice.random() < 0.2))
        for ready in stage.take_ready_units():
            stage.consume(ready.unit)
        releasable = releasable_by_full_scan(stage)
        assert stage.releasable_record_ids() == releasable
        assert stage.take_releasable_record_ids() - named == releasable - named
        named |= releasable
        if choice.random() < 0.1:
            # A commit names some of them. A later call can still continue a released one, but no report names it.
            released = frozenset(choice.sample(sorted(named), len(named) // 2))
            stage.release_records(released)
            named -= released
            held = [call for call in held if call not in released]
    assert named


@pytest.mark.unit
def test_a_claimed_record_is_named_when_its_last_claim_ends() -> None:
    stage = GroupedTasks(PipelineContext("s")).make_stage(PipelineContext("s"))
    for record_id in ("i1", "i2", "i3"):
        stage.push(inference(record_id))
    stage.push(report("waits", "i1", group="a"))
    assert stage.take_releasable_record_ids() == frozenset()
    # The second report ends, because ``waits`` holds one of its calls, and owns both calls.
    stage.push(report("late", "i1", "i2"))
    assert stage.take_releasable_record_ids() == {"late", "i2"}
    assert stage.take_releasable_record_ids() == frozenset(), "nothing changed since"
    stage.push(report("discards", "i3", group="a", score=-1.0))
    assert stage.take_releasable_record_ids() == {"waits", "i1", "discards", "i3"}
