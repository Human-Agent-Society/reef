"""Recipe stages and job counting shared by the tests of the record stage."""

from __future__ import annotations

from tests.support.runtime_stubs import RecordingComponent

from reef.control.trainers.job_loop import JobLoop
from reef.protocol.records import AgentRecord, RequestType


def counting_jobs() -> JobLoop:
    """The job loop of scenario ``s`` over a component that trains nothing, so each reserved batch is one job that
    ends at once: its submission commits the batch."""
    return JobLoop(RecordingComponent(), scenario="s")


def inference(record_id: str, *, version: str | None = None) -> AgentRecord:
    """A served call; ``version`` is the artifact that served it, which the inference service records as
    ``payload.artifact_id``."""
    training: dict[str, object] = {"tokens": [1, 2, 3], "loss_mask": [0, 1, 1], "rollout_log_probs": [-0.1, -0.2]}
    payload: dict[str, object] = {"response": {"training": training}}
    if version is not None:
        payload["artifact_id"] = version
    return AgentRecord.create(
        scenario="s",
        request_type=RequestType.INFERENCE,
        agent_record_id=record_id,
        payload=payload,
    )


def report(record_id: str, *references: str, score: float = 1.0, **metadata: object) -> AgentRecord:
    payload: dict[str, object] = {"score": score, "references": list(references)}
    if metadata:
        payload["metadata"] = metadata
    return AgentRecord.create(
        scenario="s",
        request_type=RequestType.REPORT,
        agent_record_id=record_id,
        references=references,
        payload=payload,
    )
