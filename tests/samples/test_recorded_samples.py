"""The policy sample of a report and its recorded calls (``SampleAssembly``)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from reef.core.trajectory.rendering import rendered_job_data
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobData
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from tests.support.chat_templates import ROLES, CharTemplate
from tests.support.conversations import conversation, turn


@pytest.mark.integration
@pytest.mark.parametrize("multi_turn", [False, True])
def test_a_report_trains_each_selected_reply_exactly_once(multi_turn: bool) -> None:
    assembly = SampleAssembly(SampleAssemblySettings(accept_multi_turn_policy_samples=multi_turn))
    for replies in range(1, 7):
        turns = range(1, 2 * replies, 2)
        calls = tuple(conversation(f"call-{index}", index) for index in turns)
        last = replace(calls[-1], payload={**calls[-1].payload, "artifact_id": "a1"})
        scored = AgentRecord.create(
            agent_record_id="r1",
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"references": [last.agent_record_id]},
        )
        sample = assembly.build(ReportContext(scored, 1.0, (*calls[:-1], last)), 1.0)
        selected = turns if multi_turn else turns[-1:]
        assert sample.source_agent_record_ids == tuple(f"call-{index}" for index in selected)
        assert sample.metadata["references"] == [call.agent_record_id for call in calls]
        assert sample.metadata["reward"] == 1.0 and sample.metadata["report_agent_record_id"] == "r1"
        assert sample.artifact_id == "a1"
        assert "tokens" not in sample.training

        # Replayed replies must stay masked when only the last call trains.
        rendered, omitted = rendered_job_data(JobData("job", (sample,)), CharTemplate())
        assert omitted == ()
        (row,) = rendered.samples
        assert row.training["tokens"].count(ROLES["assistant"]) == replies
        mask = row.training["loss_mask"]
        tokens = row.training["tokens"][-len(mask) :]
        trained = [token for token, active in zip(tokens, mask, strict=True) if active]
        assert trained == [100 + ord(char) for index in selected for char in turn(index)["content"]]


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
