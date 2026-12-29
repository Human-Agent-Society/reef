"""The policy sample of a report and its recorded calls (``SampleAssembly``)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.support.conversations import conversation

from reef.protocol.records import AgentRecord, RequestType
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext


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
