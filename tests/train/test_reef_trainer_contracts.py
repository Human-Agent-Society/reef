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
from reef.train.component import TrainingComponent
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


@pytest.mark.unit
def test_training_component_cannot_be_instantiated_without_contract_methods() -> None:
    with pytest.raises(TypeError):
        TrainingComponent()  # type: ignore[abstract]


@pytest.mark.unit
def test_prepared_step_enforces_its_single_outcome() -> None:
    candidate = UpdateCandidate("candidate-1")

    with pytest.raises(ValueError, match="only a candidate job, carries a candidate"):
        PreparedHarnessJob("candidate", {})
    with pytest.raises(ValueError, match="only a candidate job, carries a candidate"):
        PreparedHarnessJob("skip", {}, candidate=candidate)
    with pytest.raises(ValueError, match="outcome"):
        PreparedHarnessJob("unknown", {})  # type: ignore[arg-type]


@pytest.mark.unit
def test_trainer_waits_for_commit_before_acknowledging_batch(requested_trainer) -> None:
    trainer, component = requested_trainer
    result = advance_job(trainer.jobs)
    assert result is not None
    assert result.metrics["training_job"]["event"] == "submitted"
    assert len(component.submitted) == 1
    assert trainer.pending_job_data is not None and trained_sessions(component.submitted[0]) == ["t1"]
    assert not trainer.consumed_record_ids
    prepared = trainer.jobs.prepare_commit(result)
    assert prepared.consumed_ids == {"r1", consumed_sample_id("t1")}
    assert not trainer.consumed_record_ids
    trainer.jobs.settle_commit(prepared)
    assert trainer.job_running and trainer.algorithm_state_dict() == result.state
    assert trainer.consumed_record_ids == prepared.consumed_ids


@pytest.mark.unit
def test_a_job_without_a_checkpoint_ends_without_an_artifact(requested_trainer) -> None:
    trainer, _ = requested_trainer
    submitted = advance_job(trainer.jobs)
    assert submitted is not None
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(submitted))

    ended = advance_job(trainer.jobs)

    assert ended is not None and ended.artifact is None
    assert ended.metrics["training_job"]["event"] == "finished"
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))
    assert JobLoopState.from_dict(trainer.state).finished_jobs == 1


@pytest.mark.unit
def test_retry_before_settlement_reuses_the_prepared_result_without_resubmitting(requested_trainer) -> None:
    trainer, component = requested_trainer
    result = advance_job(trainer.jobs)
    assert result is not None
    prepared = trainer.jobs.prepare_commit(result, {"provider_request_id": "request-1"})
    assert prepared.metrics is not None and prepared.metrics["provider_request_id"] == "request-1"
    assert trainer.state == JobLoopState("example:base").to_dict()
    assert advance_job(trainer.jobs) is result
    assert trainer.jobs.prepare_commit(result, {"provider_request_id": "request-2"}) is prepared
    assert len(component.submitted) == 1


@pytest.mark.unit
def test_a_consumed_request_that_is_given_again_trains_nothing(requested_trainer) -> None:
    """The queue can list a request until the commit that consumed it is durable. The trainer leaves it out until then,
    and names it as consumed afterwards, so that the scenario leaves it out (``Scenario.refresh_requests``)."""
    trainer, component = requested_trainer
    body = {"text": "train", "session": "", "artifact_id": "", "samples": ["t1"]}
    request = TrainingRequest.from_json(body, request_id="r1")
    first = advance_job(trainer.jobs)
    assert first is not None
    prepared = trainer.jobs.prepare_commit(first)
    trainer.queue_requests([request], {})
    trainer.jobs.settle_commit(prepared)
    assert trainer.consumed_among(["r1", "r2"]) == {"r1"}
    [job] = component.submitted
    ended = advance_job(trainer.jobs)
    assert ended is not None
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))
    assert advance_job(trainer.jobs) is None
    assert component.submitted == [job]
