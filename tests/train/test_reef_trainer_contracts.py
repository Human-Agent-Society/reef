from __future__ import annotations

import pytest
from tests.support.component_trainers import advance_job
from tests.support.request_training import queue_trainer_request, request_trainer, trained_sessions
from tests.support.runtime_stubs import StubTrainingComponent
from tests.support.samples import open_sample_store

from reef.control.trainers.job_loop import JobLoopState
from reef.core.evaluation.selection import UpdateCandidate
from reef.core.training_jobs import SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.samples import consumed_sample_id
from reef.train.harness_backend.job_values import PreparedHarnessJob


class ExampleComponent(StubTrainingComponent):
    """Complete a submitted job without producing any checkpoints."""

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        return ()


@pytest.fixture
def requested_trainer():
    """A trainer whose queued request names one trajectory, and its component."""
    session, samples = open_sample_store(None, "math")
    component = ExampleComponent(name="example")
    trainer = request_trainer("math", component, samples)
    try:
        queue_trainer_request(trainer, "t1")
        yield trainer, component
    finally:
        trainer.close()
        component.close()
        session.close()


@pytest.mark.property
def test_prepared_step_enforces_its_single_outcome() -> None:
    candidate = UpdateCandidate("candidate-1")
    assert PreparedHarnessJob("candidate", {}, candidate=candidate).candidate == candidate
    assert PreparedHarnessJob("skip", {}).candidate is None

    with pytest.raises(ValueError, match="only a candidate job, carries a candidate"):
        PreparedHarnessJob("candidate", {})
    with pytest.raises(ValueError, match="only a candidate job, carries a candidate"):
        PreparedHarnessJob("skip", {}, candidate=candidate)
    with pytest.raises(ValueError, match="outcome"):
        PreparedHarnessJob("unknown", {})  # type: ignore[arg-type]


@pytest.mark.integration
def test_request_redelivery_during_submission_and_terminal_retry_trains_once(requested_trainer) -> None:
    trainer, component = requested_trainer
    body = {"text": "train", "session": "", "artifact_id": "", "samples": ["t1"]}
    request = TrainingRequest.from_json(body, request_id="r1")
    result = advance_job(trainer.jobs)
    assert result is not None and result.metrics["training_job"]["event"] == "submitted"
    [job] = component.submitted
    assert trainer.pending_request is not None and trained_sessions(job) == ["t1"]
    assert not trainer.consumed_record_ids

    prepared = trainer.jobs.prepare_commit(result, {"provider_request_id": "request-1"})
    assert prepared.consumed_ids == {"r1", consumed_sample_id("t1")}
    trainer.queue_requests([request], {})
    assert trainer.state == JobLoopState("example:base").to_dict()
    assert advance_job(trainer.jobs) is result
    assert trainer.jobs.prepare_commit(result, {"provider_request_id": "request-2"}) is prepared
    assert prepared.metrics is not None and prepared.metrics["provider_request_id"] == "request-1"
    assert not trainer.consumed_record_ids and component.submitted == [job]

    trainer.jobs.settle_commit(prepared)
    assert trainer.job_running and trainer.algorithm_state_dict() == result.state
    assert trainer.consumed_record_ids == prepared.consumed_ids
    assert trainer.consumed_among(["r1", "r2"]) == {"r1"}

    ended = advance_job(trainer.jobs)
    assert ended is not None and ended.artifact is None
    assert ended.metrics["training_job"]["event"] == "finished"
    final = trainer.jobs.prepare_commit(ended)
    assert advance_job(trainer.jobs) is ended
    trainer.jobs.settle_commit(final)
    assert JobLoopState.from_dict(trainer.state).finished_jobs == 1
    assert advance_job(trainer.jobs) is None
    assert component.submitted == [job]
