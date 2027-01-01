"""Training requests in the training request queue (RFC #1054): filed once, given to trainers, settled by commits."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.support.component_trainers import advance_job
from tests.support.coordination import memory_coordination
from tests.support.request_training import add_trajectories, give_requests, request_trainer
from tests.support.runtime_stubs import RecordingComponent
from tests.support.samples import open_sample_store

from reef.control.trainers.trainer_requests import TrainerRequests
from reef.control.training_requests import ScenarioTrainingRequests, TrainingRequestQueue
from reef.core.training_request import TrainingRequest
from reef.core.work.queue import OPEN_STATES, NewWork
from reef.core.work.training_requests import (
    REQUEST_CANCELLED_ERROR,
    TRAINING_REQUEST_KIND_CONTRACT,
    TRAINING_REQUESTS_CONTRACT,
    TRAINING_REQUESTS_QUEUE,
    RequestConsumed,
    request_failure,
    request_of,
    training_request_kind,
)
from reef.protocol.base import MessageError
from reef.storage.scenario.records import RecordConflictError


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


def test_a_waiting_request_keeps_only_the_later_ones_of_its_component() -> None:
    queue = memory_coordination().work_queue
    training_requests = TrainingRequestQueue(queue).of("s")
    components = {"w1": "weights", "h1": "harness", "none1": None, "h2": "harness", "w2": "weights", "h3": "harness"}
    for name, component in components.items():
        training_requests.file(replace(request(name), component=component))
    assert {training_requests.get(name).serial_key for name in components} == {"s", "s/weights", "s/harness"}
    training_requests.settle({"h1", "h2", "w2"})
    # The requests that wait stay queued in their order, and no worker holds them.
    assert [item.id for item in training_requests.queued()] == ["w1", "none1", "w2", "h3"]
    waiting = [training_requests.get(name) for name in ("w1", "none1", "w2", "h3")]
    # A worker that stops while it holds a request costs it an attempt, so a settle takes none that waits.
    assert {(item.state, item.attempt_count, item.changed_sequence == item.created_sequence) for item in waiting} == {
        ("queued", 0, True)
    }
    # Nothing can finish, so a settle changes no item: it would wake control again.
    changed = queue.read_changes(TRAINING_REQUESTS_QUEUE, 0)
    training_requests.settle({"w2"})
    assert queue.read_changes(TRAINING_REQUESTS_QUEUE, 0) == changed
    # A new control on the same queue goes on.
    TrainingRequestQueue(queue).of("s").settle({"w1", "w2", "none1", "h3"})
    assert training_requests.queued() == ()


def test_a_trainer_gets_the_queued_requests_and_a_commit_settles_the_one_it_consumed() -> None:
    session, samples = open_sample_store(None, "s")
    component = RecordingComponent()
    trainer = request_trainer("s", component, samples)
    training_requests = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    try:
        for name in ("one", "two"):
            add_trajectories(samples, "s", name)
            body = {"text": name, "session": "s-1", "artifact_id": "r-1", "samples": [name]}
            training_requests.file(TrainingRequest.from_json(body, request_id=name))
        give_requests(training_requests, trainer)
        assert len(trainer.job_data.requests.queued) == 2
        # The commit that submits a job consumes its request; the job's end is the next commit.
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        # The next hand-over finishes the consumed request's item and keeps the other queued.
        give_requests(training_requests, trainer)
        assert training_requests.get("one").final and [request.id for request in training_requests.queued()] == ["two"]
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
        give_requests(training_requests, trainer)
        assert [batch.request_id for batch in component.batches] == ["one", "two"] and training_requests.queued() == ()
        assert trainer.job_data.requests.queued == {}
    finally:
        trainer.close()
        session.close()


def test_a_new_trainer_reads_a_stored_request_failure_and_a_consumed_request_leaves_with_it() -> None:
    requests = TrainingRequestQueue(memory_coordination().work_queue).of("s")
    requests.file(request("poison"))
    requests.file(request("fine"))
    requests.mark_failed("poison", "RuntimeError: poison method")
    assert requests.failures() == {"poison": "RuntimeError: poison method"}

    restarted = TrainerRequests()
    restarted.refresh(requests.queued(), requests.failures())
    assert restarted.failure("poison") == "RuntimeError: poison method"
    assert restarted.failure("fine") is None

    requests.settle(["poison"])
    assert requests.failures() == {}
    restarted.refresh(requests.queued(), requests.failures())
    restarted.mark_failed("poison", "late failure")
    assert restarted.failure("poison") is None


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


def test_two_settles_of_one_request_leave_the_next_request_alone(monkeypatch) -> None:
    queue = memory_coordination().work_queue
    training_requests = TrainingRequestQueue(queue).of("s")
    for name in ("one", "two"):
        training_requests.file(request(name))
    listed = training_requests.queued_items()
    TrainingRequestQueue(queue).of("s").settle({"one"})
    # The second settle read the queue before the first one finished the request.
    monkeypatch.setattr(ScenarioTrainingRequests, "queued_items", lambda requests: listed)
    training_requests.settle({"one"})
    waiting = training_requests.get("two")
    assert (waiting.state, waiting.attempt_count) == ("queued", 0)


def test_queued_items_requests_only_open_states_and_skips_unparseable_final_rows(monkeypatch) -> None:
    queue = memory_coordination().work_queue
    training_requests = TrainingRequestQueue(queue).of("s")
    training_requests.file(request("done"))
    training_requests.settle({"done"})
    training_requests.file(request("open"))
    queue.append(NewWork(TRAINING_REQUESTS_QUEUE, "bad-final", "s", training_request_kind("s"), {"text": "broken"}))
    queue.cancel(TRAINING_REQUESTS_QUEUE, "bad-final", "cancelled")

    requested_states: list[frozenset[str] | None] = []
    original_items = queue.items

    def recorded_items(*args, **kwargs):
        requested_states.append(kwargs.get("states"))
        return original_items(*args, **kwargs)

    monkeypatch.setattr(queue, "items", recorded_items)
    assert [item.id for item in training_requests.queued_items()] == ["open"]
    assert [item.id for item in training_requests.queued()] == ["open"]
    assert requested_states == [OPEN_STATES, OPEN_STATES]
