"""Interrupt evaluation reruns at the boundaries between scenario and coordination transactions."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations
from reef.control.evaluations.progress import CANCELLED_ERROR, rollout_work, template_work
from reef.control.evaluations.reruns.reruns import PENDING_RERUNS
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    RETRY_WAIT_METADATA,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    TaskTemplateResult,
    preparation_id,
)
from reef.core.work.inference import SERVE_ARTIFACT_KIND, SERVING_QUEUE
from reef.core.work.queue import NewWork
from reef.storage.scenario.evaluations import EvaluationStart, EvaluationStateConflictError
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.state_documents import SQLStateStore
from tests.support.polling import wait_until
from tests.support.trajectory_uploads import dispatcher_for


@pytest.fixture
def durable_dispatcher(tmp_path, monkeypatch):
    return restart_factory(tmp_path, monkeypatch)


def restart_factory(tmp_path, monkeypatch):
    """Reopen both SQLite databases without retaining any control or queue object."""

    def coordination():
        return open_coordination("sqlite", agent_record_dir=str(tmp_path), record_database_url=None)

    monkeypatch.setattr("tests.support.trajectory_uploads.memory_coordination", coordination)
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    return lambda: dispatcher_for(tmp_path, factory=factory)


def ended_evaluation(dispatcher, *, resume=False, template=False):
    """Two selected rollouts and a sibling that has a successful score."""
    dispatcher.lifecycle.create_scenario("s")
    control = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    request = ArtifactEvaluationRequest(
        None, None, harness={"name": "nop"}, task_names=("a", "b", "c"), sandbox="e2b" if template else "docker"
    )
    with dispatcher.lifecycle.access.locked("s") as current:
        current.store.evaluations.create(evaluation_id="e", owner="s", request=request, created_at=time.time())
    for index, name in enumerate(request.task_names):
        rollout = EvaluationRollout(
            "s",
            "e",
            None,
            None,
            index,
            name,
            0,
            None,
            request.harness,
            request.sandbox,
            {},
            requires_prepared_templates=template,
        )
        if template:
            queue.append(template_work(rollout))
            build = queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND])
            if index == 1:
                queue.fail(EVALUATIONS_QUEUE, build.id, "builder", "build failed", retryable=False)
            else:
                queue.finish(EVALUATIONS_QUEUE, build.id, "builder", TaskTemplateResult().to_json())
        queue.append(rollout_work(rollout))
        item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
        if index == 0:
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": 1.0})
        elif not resume:
            queue.fail(EVALUATIONS_QUEUE, item.id, "w", "failed", retryable=False)
    if resume:
        control.cancel("s", "e")
    else:
        control.results.settle("s", "e")
    return control


def rows(queue):
    return queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)


@pytest.mark.parametrize("operation", ["retry", "resume"])
@pytest.mark.parametrize("cut", [0, 1, 2])
def test_restart_finishes_only_selected_attempts_without_another_request(
    durable_dispatcher, monkeypatch, operation, cut
):
    with durable_dispatcher() as dispatcher:
        control = ended_evaluation(dispatcher, resume=operation == "resume")
        queue = control.queue
        retry = queue.retry
        completed = 0

        def interrupted(*args, **kwargs):
            nonlocal completed
            if cut == 0:
                raise OSError("before first write")
            result = retry(*args, **kwargs)
            completed += 1
            if completed == cut:
                raise OSError("lost reply")
            return result

        monkeypatch.setattr(queue, "retry", interrupted)
        with pytest.raises(OSError):
            control.run_again("s", "e", operation, {"max_concurrent_rollouts": 2, "operation_id": "test/run"})
        if cut:
            # A worker finishes the first retry before control can learn whether it was published.
            first = queue.take(EVALUATIONS_QUEUE, "worker", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first.id, "worker", "failed again", retryable=False)
        with dispatcher.lifecycle.access.locked("s") as current:
            pending = current.store.states.open(PENDING_RERUNS).state_document("e")
            assert pending and "payload" not in pending and "harness" not in pending

    with durable_dispatcher() as dispatcher:
        control = assemble_evaluations(dispatcher)
        queue = control.queue
        assert len(rows(queue)) == 3
        assert "s" in dispatcher.lifecycle.registry.directory.names()
        control.open()
        try:
            wait_until(lambda: sum(not row.final for row in rows(queue)) == (1 if cut else 2))
            for _ in range(1 if cut else 2):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                assert item.attempt_count == 2
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": 0.5})
            control.results.settle("s", "e")
        finally:
            control.close()
        with dispatcher.lifecycle.access.locked("s") as current:
            stored = current.store.evaluations.read("e")
            assert stored.state == "finished"
            assert stored.request.max_concurrent_rollouts == 2
            assert current.store.states.open(PENDING_RERUNS).state_document("e") is None
        assert [item.attempt_count for item in rows(queue)] == [1, 2, 2]
        assert (
            control.run_again("s", "e", operation, {"operation_id": "test/run", "max_concurrent_rollouts": 2})
            == stored
        )
        with pytest.raises(EvaluationStateConflictError, match="operation_id"):
            control.run_again("s", "e", operation, {"operation_id": "test/run", "max_concurrent_rollouts": 1})
        assert all(item.final for item in rows(queue))


def test_later_cancel_supersedes_interrupted_retry_even_if_cancel_also_loses_its_reply(
    durable_dispatcher, monkeypatch
):
    with durable_dispatcher() as dispatcher:
        control = ended_evaluation(dispatcher)
        queue = control.queue
        retry = queue.retry
        cancelling = Event()
        published = Event()

        def interrupted(*args, **kwargs):
            retry(*args, **kwargs)
            published.set()
            assert cancelling.wait(10)
            raise OSError("lost reply")

        def cancel():
            assert published.wait(10)
            cancelling.set()
            control.cancel("s", "e")

        def fail_cancel(*args, **kwargs):
            raise OSError("interrupted cancel")

        monkeypatch.setattr(queue, "retry", interrupted)
        monkeypatch.setattr(queue, "cancel_items", fail_cancel)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(cancel)
            with pytest.raises(OSError, match="lost reply"):
                control.run_again("s", "e", "retry", {"operation_id": "once"})
            with pytest.raises(OSError, match="interrupted cancel"):
                future.result(timeout=10)

    with durable_dispatcher() as dispatcher:
        control = assemble_evaluations(dispatcher)
        control.results.settle("s", "e")
        cancelled = control.run_again("s", "e", "retry", {"operation_id": "once"})
        assert cancelled.error == CANCELLED_ERROR
        assert [(item.state, item.attempt_count) for item in rows(control.queue)] == [
            ("finished", 1),
            ("failed", 1),
            ("failed", 1),
        ]
        assert rows(control.queue)[1].cancelled
        assert not rows(control.queue)[2].cancelled


@pytest.mark.parametrize("dependency", ["template", "preparation"])
def test_a_lost_dependency_retry_reply_does_not_rebuild_a_finished_attempt(
    durable_dispatcher, monkeypatch, dependency
):
    with durable_dispatcher() as dispatcher:
        control = ended_evaluation(dispatcher, template=dependency == "template")
        queue = control.queue
        if dependency == "preparation":
            name, kind = SERVING_QUEUE, SERVE_ARTIFACT_KIND
            work = NewWork(name, preparation_id("e"), "s", kind, {"evaluation_id": "e"})
            queue.append(work)
            original = queue.take(name, "w", [kind])
            queue.fail(name, original.id, "w", "preparation failed", retryable=False)
        else:
            name, kind = EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND
        retry = queue.retry

        def lose_reply(*args, **kwargs):
            item = retry(*args, **kwargs)
            assert item.kind == kind
            raise OSError("lost dependency reply")

        monkeypatch.setattr(queue, "retry", lose_reply)
        with pytest.raises(OSError, match="lost dependency reply"):
            control.run_again("s", "e", "retry", {"max_concurrent_rollouts": 1})
        dependency_item = queue.take(name, "w", [kind])
        assert dependency_item.attempt_count == 2
        completed = queue.finish(name, dependency_item.id, "w", TaskTemplateResult().to_json())

    with durable_dispatcher() as dispatcher:
        control = assemble_evaluations(dispatcher)
        queue = control.queue
        control.results.settle("s", "e")
        assert queue.read(name, dependency_item.id) == completed
        assert sum(not row.final for row in rows(queue)) == 1
        assert sum(row.metadata.get(RETRY_WAIT_METADATA, False) for row in rows(queue)) == 1
        for _ in range(2):
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": 0.5})
            control.results.settle("s", "e")
        assert [item.attempt_count for item in rows(queue)] == [1, 2, 2]


def test_startup_finds_a_plan_even_before_reopen_and_without_a_queue_change(durable_dispatcher, monkeypatch, caplog):
    with durable_dispatcher() as dispatcher:
        control = ended_evaluation(dispatcher)
        before = rows(control.queue)

        def interrupt(*args):
            raise OSError("before reopen")

        with dispatcher.lifecycle.access.locked("s") as current:
            monkeypatch.setattr(current.store.evaluations, "reopen", interrupt)
        with pytest.raises(OSError, match="before reopen"):
            control.run_again("s", "e", "retry", expected_attempts={before[1].id: 1})
        assert rows(control.queue) == before
    with durable_dispatcher() as dispatcher:
        control = assemble_evaluations(dispatcher)
        control.results.fail_stopped()
        assert ("s", "e") in control.results.schedule.due
        assert "recovering 1 pending evaluation reruns" in caplog.text
        control.results.settle("s", "e")
        assert [row.state for row in rows(control.queue)] == ["finished", "queued", "failed"]


@settings(max_examples=4, deadline=None)
@given(
    read=st.sampled_from([SQLStateStore.state_document_keys, SQLStateStore.state_documents]),
    outages=st.integers(1, 2),
)
def test_startup_retries_a_failed_rerun_scan_with_no_queue_rows(read, outages):
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        reopen = restart_factory(Path(folder), monkeypatch)
        with reopen() as dispatcher:
            dispatcher.lifecycle.create_scenario("s")
            control = assemble_evaluations(dispatcher)
            request = ArtifactEvaluationRequest(
                None, None, harness={"name": "nop"}, task_names=("a",), sandbox="docker"
            )
            rollout = EvaluationRollout("s", "e", None, None, 0, "a", 0, None, request.harness, request.sandbox, {})
            start = EvaluationStart("start", "0" * 64, json.dumps(asdict(rollout_work(rollout))))

            def interrupt(*args):
                raise OSError("before reopen")

            with dispatcher.lifecycle.access.locked("s") as current:
                evaluations = current.store.evaluations
                evaluations.create(evaluation_id="e", owner="s", request=request, created_at=time.time(), start=start)
                monkeypatch.setattr(evaluations, "reopen", interrupt)
            control.cancel("s", "e")
            with pytest.raises(OSError, match="before reopen"):
                control.run_again("s", "e", "resume", {"operation_id": "resume"})
            assert not rows(control.queue)

        with reopen() as dispatcher:
            control = assemble_evaluations(dispatcher)
            attempts = []

            def interrupted(journal, **kwargs):
                if journal.key["store_name"] == PENDING_RERUNS:
                    attempts.append(1)
                    if len(attempts) <= outages:
                        raise OSError("temporary read failure")
                return read(journal, **kwargs)

            monkeypatch.setattr(SQLStateStore, read.__name__, interrupted)
            monkeypatch.setattr("reef.control.evaluations.settlement.polling.DUE_SETTLE_RETRY_SECONDS", 0.02)
            control.open()
            try:
                wait_until(lambda: len(rows(control.queue)) == 1)
            finally:
                control.close()
            assert len(attempts) == outages + 1
            with dispatcher.lifecycle.access.locked("s") as current:
                assert current.store.states.open(PENDING_RERUNS).state_document("e") is None
                assert current.store.evaluations.pending_start("e") is None
                assert current.store.evaluations.read("e").state == "running"
