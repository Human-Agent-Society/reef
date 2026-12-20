"""Training requests in the training request queue (RFC #1054): filed once, given to trainers, settled by commits."""

from __future__ import annotations

import pytest
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT, RecordingComponent
from tests.support.samples_service import make_samples
from tests.support.trainers import give_requests

from reef.control.trainers.job_loop import JobLoop
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import Trainer
from reef.control.training_requests import (
    REQUEST_CANCELLED_ERROR,
    TRAINING_REQUEST_KIND_CONTRACT,
    TRAINING_REQUESTS_CONTRACT,
    TRAINING_REQUESTS_QUEUE,
    RequestConsumed,
    TrainingRequestQueue,
    request_failure,
    request_of,
    training_request_kind,
)
from reef.core import training_request as requests
from reef.core.messages import MessageError
from reef.core.requirements import parse_requires
from reef.core.training_request import TrainingRequest
from reef.core.work import training_requests as work_requests
from reef.core.work.training_requests import request_json
from reef.protocol.training import requirements
from reef.samples.context import PipelineContext
from reef.storage.coordination.work_queue import NewWork
from reef.storage.scenario.records import RecordConflictError
from reef.storage.sql.coordination.store import memory_coordination
from reef.train.jobs import Jobs
from reef.train.types import JobData


def request(request_id: str, text: str | None = None) -> TrainingRequest:
    """The request ``request_id`` of the text ``text``, or of its ID when ``text`` is None."""
    body = {"text": request_id if text is None else text, "session": "s-1", "artifact_id": "r-1"}
    return TrainingRequest.from_json(body, request_id=request_id)


def test_a_request_is_filed_once_and_another_payload_under_its_id_conflicts() -> None:
    training_requests = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    first = training_requests.file(request("one"))
    assert training_requests.file(request("one")) == first
    with pytest.raises(RecordConflictError, match="different content"):
        training_requests.file(request("one", "other"))
    assert [request.id for request in training_requests.queued()] == ["one"]
    assert training_requests.get("one") == first


def test_a_candidate_request_requires_an_explicit_start_and_a_retry_cannot_change_isolation() -> None:
    queue = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    body = request("trial").to_json()
    with pytest.raises(MessageError, match="train_from"):
        TrainingRequest.from_json({**body, "isolated": True})
    with pytest.raises(MessageError, match="boolean"):
        TrainingRequest.from_json({**body, "isolated": 1, "train_from": "a1"})
    live = TrainingRequest.from_json({**body, "train_from": "a1"}, request_id="trial")
    candidate = TrainingRequest.from_json({**live.to_json(), "isolated": True}, request_id="trial")
    assert request_of(queue.file(candidate)) == candidate
    with pytest.raises(RecordConflictError, match="different content"):
        queue.file(live)


def test_settling_finishes_the_consumed_requests_oldest_first_and_leaves_other_scenarios() -> None:
    queue = TrainingRequestQueue(memory_coordination().work_queue)
    training_requests, other = queue.of("s"), queue.of("t")
    for name in ("one", "two", "three"):
        training_requests.file(request(name))
    other.file(request("elsewhere"))
    # "three" is consumed but "two" is not: settling stops at the oldest that no commit consumed.
    training_requests.settle({"one", "three"})
    assert [request.id for request in training_requests.queued()] == ["two", "three"]
    assert training_requests.get("one").final and not training_requests.get("three").final
    training_requests.settle({"two", "three"})
    assert training_requests.queued() == ()
    assert [request.id for request in other.queued()] == ["elsewhere"]


def test_a_trainer_gets_the_queued_requests_and_a_commit_settles_the_one_it_consumed() -> None:
    class RequestJobData(Jobs):
        supported_training_modes = frozenset({"manual"})
        reads_requests = True

        def make_job_data(self, samples, data_id):
            return JobData(data_id, samples)

    records = memory_records("s")
    component = RecordingComponent()
    trainer = Trainer.build(
        "s",
        records,
        pipeline_factory=lambda context: TrainingPipeline(context, jobs=RequestJobData(context, None, 1)),
        job_loop=JobLoop(component, scenario="s"),
        training_mode="manual",
        root=STUB_ROOT,
    )
    training_requests = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    try:
        training_requests.file(request("one"))
        training_requests.file(request("two"))
        give_requests(training_requests, trainer)
        assert len(trainer.pipeline.training_requests) == 2
        make_samples(trainer)
        # The commit that submits a job consumes its request; the job's end is the next commit.
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(trainer.jobs.advance_job()))
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(trainer.jobs.advance_job()))
        # The next hand-over finishes the consumed request's item and keeps the other queued.
        give_requests(training_requests, trainer)
        assert training_requests.get("one").final and [request.id for request in training_requests.queued()] == ["two"]
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(trainer.jobs.advance_job()))
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(trainer.jobs.advance_job()))
        give_requests(training_requests, trainer)
        assert [batch.request_id for batch in component.batches] == ["one", "two"] and training_requests.queued() == ()
        assert trainer.pipeline.training_requests == {}
    finally:
        trainer.close()
        records.close()


def test_a_new_pipeline_reads_a_stored_request_failure_and_a_consumed_request_leaves_with_it() -> None:
    requests = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    requests.file(request("poison"))
    requests.file(request("fine"))
    requests.mark_failed("poison", "RuntimeError: poison method")
    assert requests.failures() == {"poison": "RuntimeError: poison method"}

    restarted = TrainingPipeline(PipelineContext("s"))
    restarted.queue_requests(requests.queued(), requests.failures())
    assert restarted.request_failure("poison") == "RuntimeError: poison method"
    assert restarted.request_failure("fine") is None

    requests.settle(["poison"])
    assert requests.failures() == {}
    restarted.queue_requests(requests.queued(), requests.failures())
    assert restarted.request_failure("poison") is None


def test_retrying_a_request_written_before_artifact_identity_keeps_its_item():
    queue = memory_coordination().work_queue
    legacy = {"text": "one", "session": "s-1", "artifact_id": "r-1", "requires": []}
    original = queue.append(
        NewWork(TRAINING_REQUESTS_QUEUE, "one", "s", training_request_kind("s"), legacy, serial_key="s")
    )
    training_requests = TrainingRequestQueue(queue).of("s")
    assert training_requests.file(request("one")) == original
    assert training_requests.queued()[0].artifact_id == "r-1"
    with pytest.raises(RecordConflictError, match="different content"):
        training_requests.file(request("one", "changed"))


def test_a_filed_request_stores_the_payload_and_the_result_that_the_code_stored_before() -> None:
    body = {
        "text": "prefer tests",
        "session": "s-1",
        "artifact_id": "r-1",
        "requires": [{"name": "TOKEN", "kind": "env"}],
        "client": {"platform": "darwin"},
        "parameters": {"learning_rate": 1e-5},
        "samples": ["a", "b"],
        "train_from": "r-0",
        "agent_record_id": "dropped",
    }
    # What ``normalize_training_request_payload`` returned, and ``file`` stored, before the message.
    by_hand = {key: value for key, value in body.items() if key != "agent_record_id"}
    training_requests = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    item = training_requests.file(TrainingRequest.from_json(body, request_id="one"))
    assert (item.id, item.kind, item.serial_key, item.payload) == ("one", "training_request:s", "s", by_hand)
    assert request_of(item) == TrainingRequest.from_json(by_hand, request_id="one")
    assert TRAINING_REQUESTS_CONTRACT.work_kind(item.kind) is TRAINING_REQUEST_KIND_CONTRACT
    training_requests.settle({"one"})
    settled = training_requests.get("one")
    assert settled.result == {"consumed": True}
    assert TRAINING_REQUEST_KIND_CONTRACT.result_of(settled) == RequestConsumed()
    with pytest.raises(MessageError, match="consumed must be true"):
        RequestConsumed.from_json({"consumed": False})


def test_a_stored_request_that_is_not_valid_raises_a_message_error() -> None:
    queue = memory_coordination().work_queue
    queue.append(NewWork(TRAINING_REQUESTS_QUEUE, "bad", "s", training_request_kind("s"), {"text": "train"}))
    with pytest.raises(MessageError, match="session must be a string"):
        TrainingRequestQueue(queue).of("s").queued()


def test_the_failure_of_a_request_is_its_metadata_and_a_cancel_keeps_the_first_failure() -> None:
    training_requests = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    training_requests.file(request("one"))
    assert request_failure(training_requests.get("one")) is None
    training_requests.mark_failed("one", "RuntimeError: poison method")
    training_requests.cancel("one")
    assert request_failure(training_requests.get("one")) == "RuntimeError: poison method"
    training_requests.file(request("two"))
    training_requests.cancel("two")
    assert training_requests.failures() == {"one": "RuntimeError: poison method", "two": REQUEST_CANCELLED_ERROR}


@pytest.mark.unit
def test_training_request_imports_share_the_protocol_definitions() -> None:
    assert TrainingRequest is requests.TrainingRequest
    assert RequestConsumed is work_requests.RequestConsumed
    assert TRAINING_REQUEST_KIND_CONTRACT is work_requests.TRAINING_REQUEST_KIND_CONTRACT
    assert TRAINING_REQUESTS_CONTRACT is work_requests.TRAINING_REQUESTS_CONTRACT
    assert parse_requires is requirements.parse_requires
    assert request_of is work_requests.request_of
    assert request_json is work_requests.request_json
    assert training_request_kind is work_requests.training_request_kind
