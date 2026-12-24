"""The two trainers of a composite recipe on one stream of records: which records and samples each one takes, and which
it skips, after a commit of the other one, a restart or a new served artifact. These tests end with the recipe
classes."""

from __future__ import annotations

import time
from collections.abc import Hashable, Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Self

import pytest
from tests.support.component_recipes import (
    MAX_ARTIFACT_LAG,
    JudgedAtOnce,
    WeightsRecipe,
    append_step_records,
    component_stages,
    harness_recipe,
    recipe_dispatcher,
    recipe_scenario,
    step_records,
    two_trainer_recipe,
)
from tests.support.component_trainers import (
    HARNESS,
    WEIGHTS,
    Dispatchers,
    WeightsJobComponent,
    checked_commit,
    finish_job,
    stop_workers,
)
from tests.support.polling import became_true
from tests.support.recipe_stages import job_sized_stages
from tests.support.record_stages import JudgedTurns
from tests.support.records import report
from tests.support.samples_service import make_samples, without_samples_worker
from tests.support.serving import wait_for_serving
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples
from tests.support.trajectories import policy_trajectory

from reef.control.dispatcher import Dispatcher
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.scenario import Scenario
from reef.core.work.samples import SAMPLES_QUEUE
from reef.execution.jobs import SupportsReceipt
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.report_context import ReportContext
from reef.samples.reports import GroupDecision, ReportGrouping, ReportSamples
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import consumed_sample_id, record_samples_set, stage_item_id
from reef.train.jobs.traces import TraceJobData

agent_report = partial(report, scenario="agent", score=0.5)


class RecipeDispatchers(Dispatchers):
    """``Dispatchers`` whose scenarios run the two trainer recipe, or the ``recipe`` given to ``open``."""

    def make(self, **options: Any) -> tuple[Dispatcher, dict[str, Any]]:
        return recipe_dispatcher(self.tmp_path, **options)


@pytest.fixture
def dispatchers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RecipeDispatchers]:
    # A trainer's worker polls a job that runs, or that waits for its check, at this interval.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.05)
    opened = RecipeDispatchers(tmp_path)
    yield opened
    opened.close()


def settle_samples(dispatcher: Dispatcher, name: str = "agent") -> None:
    """Wait until the samples worker ended every record selection of scenario ``name``, such as the one that a load
    asks for. A selection wakes the trainers' workers, so stop them again: the test, not a worker, decides when a
    trainer prepares."""
    assert became_true(
        lambda: all(item.final for item in dispatcher.coordination.work_queue.items(SAMPLES_QUEUE, scenario=name))
    )
    stop_workers(dispatcher, name)


def loaded(dispatcher: Dispatcher, *steps: int) -> Scenario:
    """Load the scenario and wait for its serving and sample selections before the test prepares training."""
    scenario = recipe_scenario(dispatcher)
    if scenario.runtime is not None and scenario.runtime.serves_requests:
        wait_for_serving(dispatcher, "agent")
    settle_samples(dispatcher)
    append_step_records(scenario, *steps)
    make_samples(scenario)
    return scenario


def reload_agent(dispatcher: Dispatcher) -> Scenario:
    """Reload scenario ``agent``, once the samples worker ended the selection that the load asked for."""
    rebuilt = dispatcher.lifecycle.registry.reload("agent")
    settle_samples(dispatcher)
    return rebuilt


def append_commit(
    scenario: Scenario,
    component: str,
    *,
    checkpoint_metrics: Mapping[str, Any] | None = None,
    make: bool = True,
) -> list[tuple[str, ...]] | None:
    """Make the samples of the new records, as the samples worker does, then commit ``component``'s next job: its
    submission, and for a component whose job ends in ``submit`` (``ComponentJobs``) its checkpoint and its end too;
    the sources of its batch, or None when nothing was ready. ``checkpoint_metrics`` join the checkpoint's commit;
    ``make`` False trains the samples that are stored already."""
    if make:
        make_samples(scenario)
    result = checked_commit(scenario, component)
    if result is None:
        return None
    batch = scenario.trainer_for(component).pending_job_data
    assert batch is not None
    sources = [tuple(item.source_agent_record_ids) for item in batch.samples]
    scenario.training_commits.commit(result, component=component)
    finish_job(scenario, component, checkpoint_metrics)
    return sources


def settle_weights_job(scenario: Scenario) -> None:
    """Commit the running weights job's checkpoint decisions and its end, as the weights worker does once the training
    worker reported them in the jobs queue. Then wait until the selected artifact serves: the next automatic job
    waits for it."""
    while scenario.trainer_for(WEIGHTS).job_running:
        deadline = time.monotonic() + 10
        while (result := scenario.next_commit(WEIGHTS)) is None:
            assert time.monotonic() < deadline, "the training worker did not report the running job"
            time.sleep(0.02)
        scenario.training_commits.commit(result, component=WEIGHTS)
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())


def job_event(record: CommitRecord) -> str | None:
    """The training job event a commit records: submitted, checkpoint, finished or failed; None for no job."""
    metrics = record.metrics or {}
    return metrics["training_job"]["event"] if "training_job" in metrics else None


def submission(scenario: Scenario, component: str) -> CommitRecord:
    """The newest commit of ``scenario`` that submitted a job of ``component``: the one that consumed its rows."""
    return next(
        record
        for record in reversed(scenario.store.history())
        if record.component == component and job_event(record) == "submitted"
    )


@pytest.mark.unit
@pytest.mark.parametrize("select_before_commit", [False, True])
def test_a_second_report_on_a_trained_inference_is_settled_after_a_restart(
    dispatchers: RecipeDispatchers, select_before_commit: bool
) -> None:
    """The restarted harness settles a second report on a trained source; weights keep independent consumption."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    scenario.records.append(agent_report("r1b", "i1"))
    if select_before_commit:
        make_samples(scenario)
    # The job trains r1a alone; r1b references the same source and makes no new sample.
    assert append_commit(scenario, HARNESS, make=False) is not None
    assert scenario.records.count("agent") == 3
    assert scenario.next_commit(HARNESS) is None
    rebuilt = reload_agent(dispatcher)
    make_samples(rebuilt)
    assert rebuilt.next_commit(HARNESS) is None
    # Selection before the commit can persist the skipped report as consumed.
    harness = rebuilt.trainer_for(HARNESS)
    assert "r1b" in harness.skipped_record_ids | harness.consumed_record_ids
    assert "r1b" not in rebuilt.trainer_for(WEIGHTS).consumed_record_ids


@pytest.mark.unit
def test_a_report_settled_between_two_commits_stays_settled_after_a_restart(dispatchers: RecipeDispatchers) -> None:
    """r1b arrived after commit A trained i1 and before commit B: the replay settles it at A's watermark, as it was."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None
    scenario.records.append(agent_report("r1b", "i1"))
    assert scenario.next_commit(HARNESS) is None
    append_step_records(scenario, 2)
    assert append_commit(scenario, HARNESS) is not None
    rebuilt = reload_agent(dispatcher)
    assert rebuilt.next_commit(HARNESS) is None
    # Settled, not live: commit B names it as consumed, so the rebuilt harness skips it.
    assert "r1b" in rebuilt.trainer_for(HARNESS).consumed_record_ids


@pytest.mark.unit
def test_a_report_on_an_inference_the_weights_job_trained_is_skipped_not_raised(
    tmp_path: Path, dispatchers: RecipeDispatchers
) -> None:
    """The weights job's submission holds i1 while the harness commits and r1b arrives; the submission's commit
    consumes i1 with r1b unread by the weights trainer. Every later read skips r1b, on the live path and after a
    restart."""
    dispatcher, _ = dispatchers.open(training=WeightsJobComponent(tmp_path / "checkpoints"), hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    submitted = checked_commit(scenario, WEIGHTS)
    assert submitted is not None
    assert append_commit(scenario, HARNESS) is not None
    scenario.records.append(agent_report("r1b", "i1"))
    assert scenario.next_commit(HARNESS) is None
    scenario.training_commits.commit(submitted, component=WEIGHTS)
    settle_weights_job(scenario)
    wait_for_serving(dispatcher, "agent")
    make_samples(scenario)
    assert scenario.records.read("agent", "i1") is not None
    assert scenario.next_commit(WEIGHTS) is None
    weights = scenario.trainer_for(WEIGHTS)
    # The samples worker can skip the report before the job's final commit consumes the skipped ID.
    assert "r1b" in weights.skipped_record_ids | weights.consumed_record_ids
    append_step_records(scenario, 2)
    assert append_commit(scenario, HARNESS) is not None
    rebuilt = reload_agent(dispatcher)
    assert rebuilt.next_commit(HARNESS) is None
    assert append_commit(rebuilt, WEIGHTS) == [("i2", "r2")]


class SlotGrouping(ReportGrouping):
    """Reports batch by the group and the retry slot named in their metadata; a group is ready at two slots."""

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        metadata = context.report.payload["metadata"]
        return metadata["group"], metadata["slot"]

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        return GroupDecision.READY if len(members) >= 2 else GroupDecision.INCOMPLETE


class SlottedSamples(ThresholdSamples):
    """The threshold stage with ``SlotGrouping``."""

    def make_grouping(self) -> SlotGrouping:
        return SlotGrouping()


def slotted_recipe() -> CompositeRecipe:
    """The two trainer recipe whose harness batches reports by group and retry slot."""
    return two_trainer_recipe(harness=harness_recipe(component_stages(samples=SlottedSamples)))


def slotted_report(record_id: str, reference: str, group: str, slot: int) -> AgentRecord:
    return AgentRecord.create(
        scenario="agent",
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": [reference], "metadata": {"group": group, "slot": slot}},
        agent_record_id=record_id,
        references=(reference,),
    )


@pytest.mark.unit
def test_a_retry_settled_for_a_taken_slot_stays_settled_after_a_restart(
    tmp_path: Path, dispatchers: RecipeDispatchers
) -> None:
    """r1dup retried slot 0 while r1 held it, so the harness settled it; the harness commit names r1dup as consumed
    with the rows it trained. The replay skips r1 and r1dup alike, so the rebuilt harness keeps r1dup out of G."""
    dispatcher, _ = dispatchers.open(recipe=slotted_recipe(), hold_local_cycles=True)
    scenario = loaded(dispatcher)
    for step in (1, 2, 3):
        scenario.records.append(step_records(step, scenario.serving_artifact_id())[0])
    scenario.records.append(slotted_report("r1", "i1", "G", 0))
    scenario.records.append(slotted_report("r1dup", "i3", "G", 0))
    scenario.records.append(slotted_report("r2", "i2", "G", 1))
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert append_commit(scenario, HARNESS) == [("i1", "r1"), ("i2", "r2")]
    assert scenario.records.read("agent", "r1dup") is not None
    rebuilt = reload_agent(dispatcher)
    rebuilt.records.append(step_records(4, rebuilt.serving_artifact_id())[0])
    rebuilt.records.append(slotted_report("r4", "i4", "G", 2))
    # Live, slot 0 was never r1dup's: G holds r4 alone and waits.
    assert rebuilt.next_commit(HARNESS) is None
    assert "r1dup" in submission(rebuilt, HARNESS).consumed_ids


class RetiringRetriesSamples(JudgedTurns):
    """A turn is judged once its successor arrives, and a retry of a turn already seen ends untrained, as OpenClaw-RL
    retires a client's duplicate turn; one-token stub samples, each judged as its sample is made."""

    def __init__(self) -> None:
        super().__init__(JudgedAtOnce())
        self.seen: set[str] = set()
        self.retries: set[str] = set()

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        return cls()

    def completes(self, record: AgentRecord) -> str | None:
        if record.payload["turn"] in self.seen:
            self.retries.add(record.agent_record_id)
        self.seen.add(record.payload["turn"])
        return record.payload.get("completes")

    def tracks(self, record: AgentRecord) -> bool:
        return record.agent_record_id not in self.retries

    def make_sample(self, record: AgentRecord, judgment: SupportsReceipt) -> Any:
        return policy_trajectory(
            source_agent_record_id=record.agent_record_id,
            tokens=(1, 2),
            loss_mask=(1,),
            rollout_log_probs=(-0.1,),
            reward=1.0,
            artifact_id=record.payload["artifact_id"],
        )


class RetiringRetriesJobData(ThresholdJobData):
    """Batches the judged turns of ``_RetiringRetriesJudging``."""

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


def computed_weights_recipe() -> CompositeRecipe:
    """The two trainer recipe whose weights trainer computes its own feedback: it trains the judged turns of
    ``_RetiringRetriesJudging``."""
    stages = component_stages(
        RetiringRetriesSamples, RetiringRetriesJobData, samples_config={"max_artifact_lag": MAX_ARTIFACT_LAG}
    )
    return two_trainer_recipe(weights=WeightsRecipe(pipeline_stages=stages))


def turn_record(scenario: Scenario, record_id: str, turn: str, completes: str | None = None) -> AgentRecord:
    """The record of one turn, answered by the artifact that ``scenario`` serves now."""
    payload: dict[str, Any] = {
        "turn": turn,
        "tokens": [1, 2],
        "loss_mask": [0, 1],
        "rollout_log_probs": [-0.2],
        "artifact_id": scenario.serving_artifact_id(),
    }
    if completes:
        payload["completes"] = completes
    return AgentRecord.create(
        scenario="agent", request_type=RequestType.INFERENCE, payload=payload, agent_record_id=record_id
    )


@pytest.mark.unit
@pytest.mark.parametrize("reload", [False, True])
def test_a_retry_a_computed_processor_retired_never_trains_after_a_reload(
    tmp_path: Path, reload: bool, dispatchers: RecipeDispatchers
) -> None:
    """A retries turn t1 after A trained; the weights processor retires the retry, and its next commit names the
    retry as consumed. A reload keeps it out, so a later turn that completes the retry finds nothing to judge, as on
    the live path."""
    dispatcher, _ = dispatchers.open(recipe=computed_weights_recipe(), hold_local_cycles=True)
    scenario = loaded(dispatcher)
    scenario.records.append(turn_record(scenario, "A", "t1"))
    scenario.records.append(turn_record(scenario, "B", "t2", completes="A"))
    assert append_commit(scenario, WEIGHTS) == [("A",)]
    scenario.records.append(turn_record(scenario, "A-retry", "t1"))
    scenario.records.append(turn_record(scenario, "C", "t3", completes="B"))
    assert append_commit(scenario, WEIGHTS) == [("B",)]
    assert "A-retry" in submission(scenario, WEIGHTS).consumed_ids
    if reload:
        scenario = reload_agent(dispatcher)
    scenario.records.append(turn_record(scenario, "E", "t4", completes="A-retry"))
    assert append_commit(scenario, WEIGHTS) is None


@pytest.mark.unit
def test_a_run_report_on_an_inference_both_trainers_trained_is_skipped_by_both(
    tmp_path: Path, dispatchers: RecipeDispatchers
) -> None:
    """run references i1 and i2 and is stored before the weights job's submission commits i1, which the harness
    trained already. Each trainer then skips run, since one of its sources trained, instead of raising on it."""
    dispatcher, _ = dispatchers.open(training=WeightsJobComponent(tmp_path / "checkpoints"), hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    scenario.records.append(step_records(2, scenario.serving_artifact_id())[0])
    submitted = checked_commit(scenario, WEIGHTS)
    assert submitted is not None
    assert append_commit(scenario, HARNESS) is not None
    scenario.records.append(agent_report("run", "i1", "i2"))
    scenario.training_commits.commit(submitted, component=WEIGHTS)
    settle_weights_job(scenario)
    wait_for_serving(dispatcher, "agent")
    make_samples(scenario)
    assert scenario.next_commit(HARNESS) is None
    assert scenario.next_commit(WEIGHTS) is None
    for component in (WEIGHTS, HARNESS):
        trainer = scenario.trainer_for(component)
        assert "run" in trainer.skipped_record_ids | trainer.consumed_record_ids, component


@pytest.mark.unit
def test_the_samples_service_of_another_process_follows_the_commits_of_control(dispatchers: RecipeDispatchers) -> None:
    """Control commits from the sample store, and its stage reads no record. The stage of the other process ends the
    records, control's commit names them, and that stage then reads the job's end and releases them."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    control = loaded(dispatcher)
    samples_process = dispatcher.lifecycle.registry.factory.load_or_create("agent")
    try:
        ended: list[str] = []
        pipeline = samples_process.trainer_for(WEIGHTS).pipeline
        original = pipeline.job_ended
        pipeline.job_ended = lambda outcome, *job: (ended.append(outcome.event), original(outcome, *job))[1]
        stage = pipeline.classic_recipe.stage
        control_stage = control.trainer_for(WEIGHTS).pipeline.classic_recipe.stage
        append_step_records(control, 1)
        samples_process.produce_samples(WEIGHTS)
        assert {"i1", "r1"} <= stage.releasable_record_ids()
        assert control_stage.releasable_record_ids() == frozenset()

        assert append_commit(control, WEIGHTS, make=False) == [("i1", "r1")]
        assert {"i1", "r1"} <= submission(control, WEIGHTS).consumed_ids
        assert control_stage.releasable_record_ids() == frozenset()
        assert ended == [], "the stage reads a job's end in the samples worker's step"

        samples_process.produce_samples(WEIGHTS)
        assert ended == ["finished"]
        assert not {"i1", "r1"} & stage.releasable_record_ids()
        samples_process.produce_samples(WEIGHTS)
        assert ended == ["finished"], "a job's end is read once"
    finally:
        samples_process.close()


@pytest.mark.unit
def test_rows_one_trainer_consumed_before_a_restart_still_train_the_other(dispatchers: RecipeDispatchers) -> None:
    """A restart between two trainers' commits of the same rows: the second still trains them, the first never again."""
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = loaded(dispatcher, 1)
    assert append_commit(scenario, HARNESS) is not None

    reloaded = reload_agent(dispatcher)
    assert reloaded.next_commit(HARNESS) is None
    assert append_commit(reloaded, WEIGHTS) is not None
    # The weights trainer's stage ended the rows and saved its sample of them before the restart: the store keeps
    # both, so the commit names them.
    assert submission(reloaded, WEIGHTS).consumed_ids == {
        "i1",
        "r1",
        consumed_sample_id(stage_item_id("agent", f"{WEIGHTS}:r1:0")),
    }
    assert reloaded.records.count("agent") == 2


@pytest.mark.unit
def test_a_weights_step_marks_the_older_weights_samples_stale_and_the_harness_still_trains_them(
    dispatchers: RecipeDispatchers,
) -> None:
    """Weights and harness train from one stream of records. The weights stage is on-policy; the harness stage reads
    traces, which never go stale. Once a weights step activates new weights, the samples worker marks the weights'
    sample of a row that the old weights answered stale, and the harness still trains that row."""
    weights = WeightsRecipe(pipeline_stages=component_stages(samples_config={}))
    harness = harness_recipe(job_sized_stages(PipelineSpec(ReportSamples, TraceJobData)))
    recipe = two_trainer_recipe(weights=weights, harness=harness)
    dispatcher, _ = dispatchers.open(recipe=recipe, hold_local_cycles=True)
    scenario = loaded(dispatcher, 1, 2)
    root = scenario.serving_artifact_id()
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert scenario.serving_artifact_id() != root
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())

    make_samples(scenario)
    stale = {stored.sample_id: stored.stale for stored in scenario.trainer_for(WEIGHTS).pipeline.store.store.page()}
    assert stale[stage_item_id("agent", f"{WEIGHTS}:r2:0")], "the old weights answered row 2"
    assert not stale[stage_item_id("agent", f"{HARNESS}:r2:0")], "a trace never goes stale"
    assert append_commit(scenario, WEIGHTS) is None
    assert append_commit(scenario, HARNESS) is not None
    assert append_commit(scenario, HARNESS) is not None
    assert scenario.trainer_for(HARNESS).state["finished_jobs"] == 2


def on_policy_weights(
    dispatchers: RecipeDispatchers, *, max_artifact_lag: int = 0, **options: Any
) -> tuple[Dispatcher, Scenario]:
    """A dispatcher whose weights trainer accepts ``max_artifact_lag`` (0: on-policy) and that runs no samples
    worker: the test makes the samples. Its scenario serves, and holds no row yet."""
    config = {"max_artifact_lag": max_artifact_lag}
    weights = WeightsRecipe(pipeline_stages=component_stages(samples_config=config))
    dispatcher, _ = dispatchers.open(recipe=two_trainer_recipe(weights=weights), hold_local_cycles=True, **options)
    without_samples_worker(dispatcher)
    scenario = recipe_scenario(dispatcher)
    wait_for_serving(dispatcher, "agent")
    return dispatcher, scenario


@pytest.mark.unit
def test_a_rollback_to_an_artifact_judged_before_waits_for_a_new_judgment(dispatchers: RecipeDispatchers) -> None:
    """A serves; a weights step activates B; row 2, answered by B, is judged fresh. An activation of A makes the
    history A, B, A: row 2 is one artifact behind. No automatic job takes it before the samples worker judges the
    new history, and that judgment marks it stale."""
    dispatcher, scenario = on_policy_weights(dispatchers)
    root = scenario.serving_artifact_id()
    append_step_records(scenario, 1)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    append_step_records(scenario, 2)
    make_samples(scenario)
    pipeline = scenario.trainer_for(WEIGHTS).pipeline
    row_two = stage_item_id("agent", f"{WEIGHTS}:r2:0")
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [False]

    dispatcher.serving.activate("agent", root, WEIGHTS)
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())
    assert not pipeline.judged(scenario.served_artifacts())
    assert checked_commit(scenario, WEIGHTS) is None, "no job before the new judgment"
    make_samples(scenario)
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [True]
    assert checked_commit(scenario, WEIGHTS) is None, "row 2 is stale and nothing else waits"


@pytest.mark.unit
def test_a_stricter_staleness_rule_judges_the_stored_samples_again(dispatchers: RecipeDispatchers) -> None:
    """Rows 1 and 2 are answered by A; a weights step on row 1 activates B. With a lag of 1, row 2 still trains.
    A scenario config with a lag of 0 is a new rule at the same served commit: the samples worker judges again
    and marks row 2 stale, and no automatic job takes it before that."""
    dispatcher, scenario = on_policy_weights(dispatchers, max_artifact_lag=1)
    append_step_records(scenario, 1, 2)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())
    make_samples(scenario)
    row_two = stage_item_id("agent", f"{WEIGHTS}:r2:0")
    assert [stored.stale for stored in scenario.trainer_for(WEIGHTS).pipeline.store.read([row_two])] == [False]

    dispatcher.settings.set_samples_config("agent", {WEIGHTS: {"max_artifact_lag": 0}})
    stricter = dispatcher.lifecycle.registry.require("agent")
    pipeline = stricter.trainer_for(WEIGHTS).pipeline
    assert not pipeline.judged(stricter.served_artifacts())
    assert checked_commit(stricter, WEIGHTS) is None, "no job before the judgment under the new rule"
    make_samples(stricter)
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [True]
    assert checked_commit(stricter, WEIGHTS) is None


@pytest.mark.unit
def test_a_new_pipeline_judges_the_stored_samples_once_under_the_same_config(
    dispatchers: RecipeDispatchers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staleness code that changed under the same class, config and bound, as after an upgrade, judges the stored
    samples again: a reload builds a new pipeline, which judges once whatever the stored judgments say."""
    dispatcher, scenario = on_policy_weights(dispatchers, max_artifact_lag=1)
    append_step_records(scenario, 1, 2)
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    assert became_true(lambda: scenario.served_artifact_id() == scenario.serving_artifact_id())
    make_samples(scenario)
    row_two = stage_item_id("agent", f"{WEIGHTS}:r2:0")
    assert [stored.stale for stored in scenario.trainer_for(WEIGHTS).pipeline.store.read([row_two])] == [False]

    monkeypatch.setattr("reef.control.recipe.classic.lags_behind", lambda artifact_ids, served, max_artifact_lag: True)
    upgraded = dispatcher.lifecycle.registry.reload("agent")
    pipeline = upgraded.trainer_for(WEIGHTS).pipeline
    make_samples(upgraded)
    assert [stored.stale for stored in pipeline.store.read([row_two])] == [True]
    assert checked_commit(upgraded, WEIGHTS) is None


def submitted_jobs(training: WeightsJobComponent, count: int) -> list[TrainingJob]:
    """The jobs that ``training`` took, once the training worker gave it ``count`` of them from the jobs queue."""
    assert became_true(lambda: len(training.submitted) == count)
    return training.submitted


def job_events(scenario: Scenario) -> list[str | None]:
    return [job_event(record) for record in scenario.store.history() if record.component == WEIGHTS]


@pytest.mark.unit
def test_a_manual_weights_trainer_submits_the_samples_of_the_requested_set(
    tmp_path: Path, dispatchers: RecipeDispatchers
) -> None:
    """The manual weights stage trains the selected record set and consumes the request and its records."""
    training = WeightsJobComponent(tmp_path / "checkpoints")
    dispatcher, _ = dispatchers.open(
        training=training, hold_local_cycles=True, recipe=two_trainer_recipe(training_mode="manual")
    )
    scenario = loaded(dispatcher)
    append_step_records(scenario, 1)
    make_samples(scenario)
    # The samples worker stores the step's sample, but without a training request nothing trains.
    assert scenario.next_commit(WEIGHTS) is None
    trainer = scenario.trainer_for(WEIGHTS)
    held = tuple(stored.sample_id for stored in trainer.pipeline.store.page())
    # In a scenario of several components, a sample's name names its component first.
    assert held == (stage_item_id("agent", f"{WEIGHTS}:r1:0"),)
    samples = dispatcher.storage.sample_store("agent", scenario.store)
    # Both components write to the record set. Add the weights trajectory to its own set.
    records = record_samples_set(samples.data, samples.owner, "agent")
    samples.data.update(samples.owner, list(held), {"trajectory_sets": [records, "weights"]})
    dispatcher.records.accept_request(
        "agent",
        {"text": "learn the tool", "session": "session-1", "artifact_id": "artifact-1", "sets": [{"name": "weights"}]},
        request_id="t1",
    )
    assert append_commit(scenario, WEIGHTS) == [("i1", "r1")]
    [job] = submitted_jobs(training, 1)
    assert job.data.data_id == "agent:request:t1"
    assert job.request_id == "t1"
    assert {"t1", "i1", "r1"} <= scenario.store.history()[-1].consumed_ids
    settle_weights_job(scenario)
    assert job_events(scenario) == ["submitted", "checkpoint", "finished"]
