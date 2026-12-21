"""Trajectory record sets (RFC #1054): reports score trajectory ends, and trajectories end after an idle time."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.support.conversations import conversation, turn
from tests.support.records import report

from reef.core.plugins import PluginConfigError
from reef.protocol.records import AgentRecord
from reef.samples.base import SampleStage
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples, ReportSet
from reef.samples.traces import InferenceSamples
from reef.samples.trajectories import TrajectorySamples


def report_stage() -> SampleStage:
    context = PipelineContext(scenario="math")
    return ReportSamples(context).make_stage(context)


def test_a_report_on_the_last_call_trains_the_whole_trajectory() -> None:
    stage = report_stage()
    for turns in (1, 2, 3):
        stage.push(conversation(f"call-{turns}", turns))
    stage.push(conversation("other", 1, tools=("bash",)))
    stage.push(report("r1", "call-3", "other", score=0.5))
    (ready,) = stage.take_ready_units()
    unit = ready.unit
    assert isinstance(unit, ReportSet)
    (entry,) = unit.entries
    assert entry.context.references == ("call-1", "call-2", "call-3", "other")
    assert entry.context.score == 0.5
    ((_, (sample,)),) = ready.samples
    assert sample.source_agent_record_ids == ("call-1", "call-2", "call-3", "other", "r1")
    stage.consume(unit)
    assert {"call-1", "call-2", "call-3", "other", "r1"} <= stage.releasable_record_ids()


def test_a_report_that_lists_calls_of_one_trajectory_ends_without_training(caplog) -> None:
    stage = report_stage()
    for turns in (1, 2):
        stage.push(conversation(f"call-{turns}", turns))
    stage.push(report("r1", "call-1", "call-2"))
    assert stage.take_ready_units() == ()
    assert "inside the trajectory" in caplog.text
    assert "r1" in stage.releasable_record_ids()


def test_a_report_whose_trajectory_holds_another_candidates_call_ends() -> None:
    stage = report_stage()
    for turns in (1, 2, 3):
        stage.push(conversation(f"call-{turns}", turns))
    stage.push(report("r1", "call-2"))
    stage.push(report("r2", "call-3"))
    (ready,) = stage.take_ready_units()
    unit = ready.unit
    assert unit.set_ids() == ("r1",)
    assert "r2" in stage.releasable_record_ids()


def trajectory_stage(idle: float = 10.0) -> SampleStage:
    context = PipelineContext(scenario="math")
    return TrajectorySamples(context, trajectory_idle_seconds=idle).make_stage(context)


def test_a_trajectory_forms_its_set_after_its_last_call_was_idle(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr("reef.samples.trajectories.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("reef.samples.trajectories.time.time", lambda: clock[0])
    stage = trajectory_stage()
    stage.push(conversation("call-1", 1, created_at=100.0))
    stage.push(report("r1", "call-1"))
    clock[0] = 105.0
    stage.push(conversation("call-2", 2, created_at=105.0))
    stage.advance(112.0)
    # call-1 is idle but continued; call-2 is the end, and it is not idle yet. The stage is due when it is.
    assert stage.take_ready_units() == ()
    assert stage.next_due() == 115.0
    stage.advance(115.0)
    (ready,) = stage.take_ready_units()
    unit = ready.unit
    assert unit.set_ids() == ("call-2",)
    assert unit.consumed_ids() == {"call-1", "call-2"}
    assert "r1" in stage.releasable_record_ids()
    assert stage.operational_metrics() == {"waiting_calls": 0}
    assert stage.next_due() is None


def test_a_trajectory_read_after_its_idle_time_forms_its_set_at_once(monkeypatch) -> None:
    # A restarted samples process reads old records again: the idle time counts from each call, not from the read.
    monkeypatch.setattr("reef.samples.trajectories.time.monotonic", lambda: 50.0)
    monkeypatch.setattr("reef.samples.trajectories.time.time", lambda: 1000.0)
    stage = trajectory_stage()
    stage.push(conversation("call-1", 1, created_at=900.0))
    stage.push(conversation("call-2", 2, created_at=995.0))
    assert stage.next_due() == 55.0
    stage.advance(50.0)
    assert stage.take_ready_units() == ()
    stage.advance(55.0)
    (ready,) = stage.take_ready_units()
    unit = ready.unit
    assert unit.set_ids() == ("call-2",)


def test_a_retried_call_ends_with_the_trajectory_that_replaced_it(monkeypatch) -> None:
    monkeypatch.setattr("reef.samples.trajectories.time.monotonic", lambda: 0.0)
    stage = trajectory_stage()
    first = conversation("first", 1)
    stage.push(first)
    stage.push(replace(first, agent_record_id="retry", payload={**first.payload, "response": {"output": [turn(9)]}}))
    later = conversation("later", 1)
    later.payload["messages"] += [turn(9), turn(2)]
    stage.push(later)
    stage.advance(60.0)
    (ready,) = stage.take_ready_units()
    unit = ready.unit
    assert unit.consumed_ids() == {"retry", "later"}
    assert "first" in stage.releasable_record_ids()


def test_a_branch_that_shares_calls_with_an_earlier_set_ends_without_a_set(monkeypatch, caplog) -> None:
    clock = [0.0]
    monkeypatch.setattr("reef.samples.trajectories.time.monotonic", lambda: clock[0])
    stage = trajectory_stage()
    stage.push(conversation("call-1", 1))
    stage.push(conversation("call-2", 2))
    clock[0] = 5.0
    branch = conversation("branch", 2)
    branch.payload["messages"][-1] = {"role": "assistant", "content": "another answer"}
    stage.push(branch)
    stage.advance(12.0)
    (ready,) = stage.take_ready_units()
    unit = ready.unit
    assert unit.consumed_ids() == {"call-1", "call-2"}
    stage.advance(20.0)
    assert stage.take_ready_units() == ()
    assert "branch" in stage.releasable_record_ids()
    assert "does not train" in caplog.text


def test_the_idle_time_must_be_positive() -> None:
    with pytest.raises(PluginConfigError, match="trajectory_idle_seconds"):
        TrajectorySamples.from_config(
            {"trajectory_idle_seconds": 0}, context=PipelineContext(scenario="math"), environ={}
        )
    stage = TrajectorySamples.from_config(
        {"trajectory_idle_seconds": 30}, context=PipelineContext(scenario="math"), environ={}
    )
    assert stage.trajectory_idle_seconds == 30


def test_a_conversation_that_goes_on_after_its_run_ended_trains_the_next_run(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("reef.samples.trajectories.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("reef.samples.trajectories.time.time", lambda: clock[0])
    stage = trajectory_stage()
    stage.push(conversation("call-1", 1, created_at=0.0))
    stage.push(conversation("call-2", 2, created_at=0.0))
    stage.advance(10.0)
    (first,) = stage.take_ready_units()
    assert first.unit.consumed_ids() == {"call-1", "call-2"}
    stage.consume(first.unit)
    # The user comes back to the same conversation: the run after the cut trains by itself.
    clock[0] = 20.0
    stage.push(conversation("call-3", 3, created_at=20.0))
    stage.push(conversation("call-4", 4, created_at=20.0))
    stage.advance(30.0)
    (second,) = stage.take_ready_units()
    assert second.unit.set_ids() == ("call-4",)
    assert second.unit.consumed_ids() == {"call-3", "call-4"}


class EndsAtEveryCall(TrajectorySamples):
    """A run ends at each call at once, whatever follows it."""

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float:
        return 0.0


def test_a_run_whose_end_condition_waits_no_time_ends_as_its_call_arrives() -> None:
    context = PipelineContext(scenario="math")
    stage = EndsAtEveryCall(context).make_stage(context)
    stage.push(conversation("call-1", 1))
    stage.push(conversation("call-2", 2))
    readies = stage.take_ready_units()
    assert [ready.unit.set_ids() for ready in readies] == [("call-1",), ("call-2",)]
    assert [ready.unit.consumed_ids() for ready in readies] == [{"call-1"}, {"call-2"}]
    assert stage.next_due() is None


def test_inference_samples_make_one_sample_of_a_call_and_one_of_its_retry() -> None:
    context = PipelineContext(scenario="math")
    stage = InferenceSamples.from_config({}, context=context, environ={}).make_stage(context)
    first = conversation("first", 1)
    stage.push(first)
    stage.push(replace(first, agent_record_id="retry", payload={**first.payload, "response": {"output": [turn(9)]}}))
    stage.push(report("r1", "retry"))
    readies = stage.take_ready_units()
    assert [ready.unit.set_ids() for ready in readies] == [("first",), ("retry",)]
    assert [
        sample.source_agent_record_ids for ready in readies for _, samples in ready.samples for sample in samples
    ] == [
        ("first",),
        ("retry",),
    ]
    assert "r1" in stage.releasable_record_ids()
