"""The default samples class (RFC #1054): each trajectory becomes one ATIF trajectory sample."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.support.conversations import conversation

from reef.protocol.records import AgentRecord, RequestType
from reef.samples.context import PipelineContext
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from reef.samples.reports import ReportSamples
from reef.samples.trajectories import TrajectorySamples


def test_a_trajectory_becomes_one_atif_sample_of_its_calls(monkeypatch) -> None:
    # Each call ends with a user turn, and its reply is the assistant turn that the next call resends.
    monkeypatch.setattr("reef.samples.trajectories.time.monotonic", lambda: 0.0)
    context = PipelineContext(scenario="math")
    stage = TrajectorySamples.from_config({}, context=context, environ={}).make_stage(context)
    for turns in (1, 3):
        stage.push(conversation(f"call-{turns}", turns))
    stage.advance(1000.0)
    (ready,) = stage.take_ready_units()
    ((set_id, (sample,)),) = ready.samples
    assert set_id == "call-3"
    assert sample.source_agent_record_ids == ("call-1", "call-3")
    steps = sample.trajectory["steps"]
    assert [step["source"] for step in steps] == ["system", "user", "agent", "user", "agent"]
    assert not any(step.get("is_copied_context") for step in steps)
    assert sample.trajectory["agent"]["tool_definitions"][0]["function"]["name"] == "read_file"
    assert sample.metadata["reward"] is None


def test_a_scored_trajectory_carries_the_report_and_its_score() -> None:
    context = PipelineContext(scenario="math")
    stage = ReportSamples(context).make_stage(context)
    for turns in (1, 2):
        stage.push(conversation(f"call-{turns}", turns))
    stage.push(
        AgentRecord.create(
            agent_record_id="r1",
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"score": 0.75, "feedback": "good", "references": ["call-2"]},
        )
    )
    (ready,) = stage.take_ready_units()
    ((_, (sample,)),) = ready.samples
    assert sample.source_agent_record_ids == ("call-1", "call-2", "r1")
    assert sample.metadata["reward"] == 0.75 and sample.metadata["feedback"] == "good"


@pytest.mark.parametrize("multi_turn", [False, True])
def test_a_policy_report_trains_its_last_call_or_its_whole_trajectory(multi_turn: bool) -> None:
    first = conversation("call-1", 1)
    recorded = conversation("call-3", 3)
    last = replace(recorded, payload={**recorded.payload, "artifact_id": "a1"})
    scored = AgentRecord.create(
        agent_record_id="r1", scenario="math", request_type=RequestType.REPORT, payload={"references": ["call-3"]}
    )
    assembly = SampleAssembly(SampleAssemblySettings(accept_multi_turn_policy_samples=multi_turn))
    sample = assembly.build(ReportContext(scored, 1.0, (first, last)), 1.0)
    agent_steps = [step for step in sample.trajectory["steps"] if step["source"] == "agent"]
    # The last call alone resends the first reply as context; the whole trajectory trains both replies.
    assert [step.get("is_copied_context", False) for step in agent_steps] == [not multi_turn, False]
    assert sample.source_agent_record_ids == (("call-1", "call-3") if multi_turn else ("call-3",))
    assert sample.metadata["reward"] == 1.0 and sample.metadata["report_agent_record_id"] == "r1"
    assert sample.artifact_id == "a1"
    assert "tokens" not in sample.training


def test_a_policy_report_of_several_trajectories_requires_multi_turn_samples() -> None:
    first, second = conversation("call-a", 1), conversation("call-b", 1)
    scored = AgentRecord.create(
        agent_record_id="r1",
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"references": ["call-a", "call-b"]},
    )
    assembly = SampleAssembly(SampleAssemblySettings())
    with pytest.raises(ValueError, match="several trajectories"):
        assembly.build(ReportContext(scored, 1.0, (first, second)), 1.0)
