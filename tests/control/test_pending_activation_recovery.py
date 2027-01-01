"""Tests for durable pending artifact activation and restart reconciliation."""

from __future__ import annotations

import threading
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations
from reef.control.evaluation_progress import rollout_work
from reef.control.evaluations.activations import ACTIVATION_ATTEMPTS
from reef.core.errors import CommitPendingError, ServiceUnavailableError
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    RETRY_WAIT_METADATA,
    EvaluationRollout,
    rollout_item_id,
)
from reef.core.work.queue import NewWork
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase
from tests.support.polling import wait_until
from tests.support.runtime_stubs import StubInferenceRuntime, served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


def _request(artifact_id: str, component: str = "weights") -> ArtifactEvaluationRequest:
    return ArtifactEvaluationRequest(artifact_id, component, harness={"name": "terminus-2"})


def _result(score: float = 0.8) -> PolicyEvaluation:
    return PolicyEvaluation(
        PolicyHarness("terminus-2"), PolicyModel("m"), RolloutScores.by_task(["task-1"], [RolloutScore(score)])
    )


def test_sqlite_pending_activation_roundtrip_and_stale_guard() -> None:
    with closing(SQLiteScenarioDatabase()) as db:
        store = db.evaluation_store()
        store.create(evaluation_id="e1", owner="u", request=_request("a1"), created_at=1.0)
        store.create(evaluation_id="e2", owner="u", request=_request("a2"), created_at=2.0)
        store.finish("e1", result=_result(0.5), finished_at=20.0, activation_pending=True)
        store.finish("e2", result=_result(0.9), finished_at=10.0, activation_pending=True)
        # Oldest finished_at comes first.
        assert [row.evaluation_id for row in store.pending_activations()] == ["e2", "e1"]

        # Mismatched finished_at does not clear e1.
        assert store.clear_activation_pending("e1", 19.0) is False
        assert [row.evaluation_id for row in store.pending_activations()] == ["e2", "e1"]

        # Reopening clears the marker.
        store.reopen("e2")
        assert [row.evaluation_id for row in store.pending_activations()] == ["e1"]

        # Simulate an older Reef inserting a stale row after reopen + finish at a new time.
        store.finish("e2", result=_result(0.95), finished_at=30.0)
        with db._transaction(write=True) as connection:
            seq = store.table.table.c.sequence
            ev_id = store.table.table.c.evaluation_id
            from sqlalchemy import select

            e2_seq = connection.execute(select(seq).where(ev_id == "e2")).scalar_one()
            connection.execute(store.pending_activations_table.insert().values(sequence=e2_seq, finished_at=10.0))
        assert [row.evaluation_id for row in store.pending_activations()] == ["e1"]

        assert store.clear_activation_pending("e1", 20.0) is True
        assert store.pending_activations() == ()


def test_fail_stopped_reconciles_persisted_pending_activation(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=_request("a1"), created_at=1.0)
        activates = results.end(current, "e1", _request("a1"), result=_result(0.8))
        assert activates is True
        assert [row.evaluation_id for row in current.store.evaluations.pending_activations()] == ["e1"]

    activated: list[tuple[str, str, str]] = []

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        activated.append((scenario, artifact_id, component))

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    restarted = assemble_evaluations(dispatcher).results
    restarted.fail_stopped()

    assert activated == [("s", "a1", "weights")]
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def partly_scored_evaluation(dispatcher):
    """One success passes the threshold while the other rollout is eligible for retry."""
    dispatcher.lifecycle.create_scenario("s")
    control = assemble_evaluations(dispatcher)
    queue = control.queue
    request = ArtifactEvaluationRequest("candidate", "weights", harness={"name": "terminus-2"}, task_names=("a", "b"))
    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.75))
        store = current.store.evaluations
        store.create(evaluation_id="e", owner="s", request=request, created_at=1.0)
    for index, name in enumerate(request.task_names):
        rollout = EvaluationRollout(
            "s",
            "e",
            "candidate",
            "weights",
            index,
            name,
            0,
            PolicyModel("m"),
            request.harness,
            "docker",
            {"weights": "candidate"},
        )
        queue.append(rollout_work(rollout))
        item = queue.take(EVALUATIONS_QUEUE, "worker", [EVALUATION_ROLLOUT_KIND])
        if index == 0:
            queue.finish(EVALUATIONS_QUEUE, item.id, "worker", {"score": 1.0})
        else:
            queue.fail(EVALUATIONS_QUEUE, item.id, "worker", "lost", retryable=False)
    return control, store


@pytest.mark.integration
@settings(max_examples=6, deadline=None)
@given(commit=st.sampled_from((None, 2)), retry=st.sampled_from(("interrupted", "reopened", "refinished")))
def test_a_retry_after_settlement_invalidates_the_first_activation(commit, retry):
    with (
        TemporaryDirectory() as folder,
        dispatcher_for(Path(folder), live=served_weights_live(StubInferenceRuntime())) as dispatcher,
        patch.object(dispatcher.serving, "activate") as activate,
    ):
        control, store = partly_scored_evaluation(dispatcher)
        results = control.results
        locked = results.access.locked
        with locked("s") as current:
            catalog = current.artifact_catalog
        first = None
        settling = threading.current_thread()

        @contextmanager
        def retry_on_release(scenario, **options):
            nonlocal first
            with locked(scenario, **options) as current:
                yield current
            if first is not None or threading.current_thread() is not settling:
                return
            # Run the operator's request just after the settlement releases its lock.
            (first,) = store.pending_activations()
            activate.assert_not_called()
            if retry == "interrupted":
                with patch.object(store, "reopen", side_effect=OSError("interrupted")), pytest.raises(OSError):
                    control.run_again("s", "e", "retry")
            else:
                control.run_again("s", "e", "retry")
                if retry == "refinished":
                    # The replacement has its own marker, to be activated by its own settlement or replay.
                    again = control.queue.take(EVALUATIONS_QUEUE, "worker", [EVALUATION_ROLLOUT_KIND])
                    control.queue.finish(EVALUATIONS_QUEUE, again.id, "worker", {"score": 1.0})
                    with locked("s") as current:
                        assert results.end(current, "e", first.request, _result())

        with (
            patch.object(catalog, "artifact_commit_number", return_value=commit),
            patch.object(results.access, "locked", retry_on_release),
        ):
            results.settle("s", "e")
        assert first is not None
        activate.assert_not_called()
        assert not results.activations.due_activations
        if retry == "refinished":
            assert store.pending_activations()[0].finished_at != first.finished_at
            results.activations.reconcile_pending_activations()
        else:
            if retry == "interrupted":
                assert store.pending_activations() == (first,)
                assert "s" in results.activations.reconcile_at
            results.settle("s", "e")
            assert not store.pending_activations()
            again = control.queue.take(EVALUATIONS_QUEUE, "worker", [EVALUATION_ROLLOUT_KIND])
            assert again.attempt_count == 2
            control.queue.finish(EVALUATIONS_QUEUE, again.id, "worker", {"score": 1.0})
            results.settle("s", "e")
        activate.assert_called_once_with("s", "candidate", "weights")
        assert not store.pending_activations()


@pytest.mark.integration
@settings(max_examples=4, deadline=None)
@given(startup=st.booleans(), passes=st.booleans())
def test_a_journaled_retry_blocks_previous_scores_until_recovery(startup, passes):
    with (
        TemporaryDirectory() as folder,
        dispatcher_for(Path(folder), live=served_weights_live(StubInferenceRuntime())) as dispatcher,
        patch.object(dispatcher.serving, "activate") as activate,
    ):
        control, store = partly_scored_evaluation(dispatcher)
        queue = control.queue
        # One success is enough to pass while the other rollout is unscored.
        activate.side_effect = CommitPendingError("busy")
        control.results.settle("s", "e")
        key, retry = control.results.activations.due_activations.popitem()
        before = store.pending_activations()
        assert len(before) == 1
        activate.reset_mock(side_effect=True)
        restored = assemble_evaluations(dispatcher).results
        with patch.object(store, "reopen", side_effect=OSError("interrupted")):
            with pytest.raises(OSError):
                control.run_again("s", "e", "retry")
            if startup:
                restored.fail_stopped()
            else:
                control.results.activations.activate_due(key, retry)
            activate.assert_not_called()
            assert store.pending_activations() == before
            # The first settlement retry also fails. Reconciliation must still wait.
            with pytest.raises(OSError):
                restored.settle("s", "e")
            restored.activations.reconcile_pending_activations()
            activate.assert_not_called()
            assert store.pending_activations() == before
        restored.settle("s", "e")
        assert not store.pending_activations()
        second = queue.take(EVALUATIONS_QUEUE, "worker", [EVALUATION_ROLLOUT_KIND])
        assert second.attempt_count == 2
        queue.finish(EVALUATIONS_QUEUE, second.id, "worker", {"score": float(passes)})
        restored.settle("s", "e")
        restored.activations.reconcile_pending_activations()
        assert activate.call_count == int(passes)
        assert not store.pending_activations()


def test_exhausted_activation_attempts_stay_pending_until_reconciled(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    req = _request("a1")

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.end(current, "e1", req, result=_result(0.8)) is True

    blocked = True
    calls: list[str] = []

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        calls.append(artifact_id)
        if blocked:
            raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", req)
    while results.activations.due_activations:
        key, waiting = next(iter(results.activations.due_activations.items()))
        results.activations.due_activations.pop(key)
        results.activations.activate(key[0], waiting[0], tries=waiting[1], order=waiting[3])

    assert len(calls) == ACTIVATION_ATTEMPTS
    assert results.activations.pending_activation_evaluations == {}
    with dispatcher.lifecycle.access.locked("s") as current:
        assert [row.evaluation_id for row in current.store.evaluations.pending_activations()] == ["e1"]

    blocked = False
    results.activations.reconcile_pending_activations()
    assert len(calls) == ACTIVATION_ATTEMPTS + 1
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_permanent_failure_clears_pending_activation(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    req = _request("a1")

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.end(current, "e1", req, result=_result(0.8)) is True

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        raise ReefError("artifact is invalid")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", req)
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_superseding_activation_clears_older_pending_activation(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    older = _request("a1")
    later = _request("a2")

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=older, created_at=1.0)
        current.store.evaluations.create(evaluation_id="e2", owner="u", request=later, created_at=2.0)
        assert results.end(current, "e1", older, result=_result(0.7)) is True
        assert results.end(current, "e2", later, result=_result(0.9)) is True

    calls: list[str] = []

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        calls.append(artifact_id)
        if artifact_id == "a1":
            raise CommitPendingError("waiting")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", older)
    results.activations.activate("s", later)
    assert calls == ["a1", "a2"]
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_end_persists_pending_activation_atomically_with_finish(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    req_pass = _request("a-pass")
    req_skip = _request("a-skip")

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e-pass", owner="u", request=req_pass, created_at=1.0)
        current.store.evaluations.create(evaluation_id="e-skip", owner="u", request=req_skip, created_at=2.0)

        assert results.end(current, "e-pass", req_pass, result=_result(0.8)) is True
        assert results.end(current, "e-skip", req_skip, result=_result(0.2)) is False
        pending = current.store.evaluations.pending_activations()
        assert [entry.evaluation_id for entry in pending] == ["e-pass"]


def test_activation_rule_error_still_finishes_and_later_activation_clears_older_marker(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    req_err = _request("a-err")
    older = _request("a-old")
    newer = _request("a-new")

    class _BoomRule:
        def handle(self, event: object) -> object:
            raise RuntimeError("rule exploded")

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(_BoomRule())  # type: ignore[arg-type]
        current.store.evaluations.create(evaluation_id="e-err", owner="u", request=req_err, created_at=1.0)
        assert results.end(current, "e-err", req_err, result=_result(0.9)) is False
        finished = current.store.evaluations.read("e-err")
        assert finished is not None and finished.state == "finished"
        assert current.store.evaluations.pending_activations() == ()

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e-old", owner="u", request=older, created_at=2.0)
        current.store.evaluations.create(evaluation_id="e-new", owner="u", request=newer, created_at=3.0)
        assert results.end(current, "e-old", older, result=_result(0.7)) is True
        assert results.end(current, "e-new", newer, result=_result(0.9)) is True

    # Simulate retry exhaustion dropping e-old from memory while keeping its durable marker.
    results.activations.pending_activation_evaluations.pop(("s", older.component, older.artifact_id), None)
    monkeypatch.setattr(dispatcher.serving, "activate", lambda s, a, c: None)
    results.activations.activate("s", newer)
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_reopened_evaluation_drops_queued_activation_retry(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    req = _request("a1")

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.end(current, "e1", req, result=_result(0.8)) is True

    calls: list[str] = []

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        calls.append(artifact_id)
        raise CommitPendingError("waiting")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", req)
    activation_key = ("s", req.component, req.artifact_id)
    assert activation_key in results.activations.due_activations
    retry = results.activations.due_activations.pop(activation_key)

    # Reopen the evaluation and finish it again with a non-activating score.
    with dispatcher.lifecycle.access.locked("s") as current:
        current.store.evaluations.reopen("e1")
        assert results.end(current, "e1", req, result=_result(0.2)) is False
        assert current.store.evaluations.pending_activations() == ()

    monkeypatch.setattr(dispatcher.serving, "activate", lambda s, a, c: calls.append(f"activated:{a}"))
    results.activations.activate_due(activation_key, retry)
    assert calls == ["a1"]
    assert activation_key not in results.activations.pending_activation_evaluations


def test_transient_marker_read_failure_requeues_activation_retry(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    req = _request("a1")

    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.end(current, "e1", req, result=_result(0.8)) is True

    calls: list[str] = []

    def defer(scenario: str, artifact_id: str, component: str) -> None:
        raise CommitPendingError("waiting")

    monkeypatch.setattr(dispatcher.serving, "activate", defer)
    results.activations.activate("s", req)
    activation_key = ("s", req.component, req.artifact_id)
    retry = results.activations.due_activations.pop(activation_key)

    with dispatcher.lifecycle.access.locked("s") as current:
        real_pending = current.store.evaluations.pending_activations
        monkeypatch.setattr(
            current.store.evaluations,
            "pending_activations",
            lambda: (_ for _ in ()).throw(RuntimeError("store offline")),
        )
        results.activations.activate_due(activation_key, retry)
        assert activation_key in results.activations.due_activations
        assert activation_key in results.activations.pending_activation_evaluations

        # Once marker reads recover, the requeued retry completes activation and clears both maps.
        requeued = results.activations.due_activations.pop(activation_key)
        monkeypatch.setattr(current.store.evaluations, "pending_activations", real_pending)
        monkeypatch.setattr(dispatcher.serving, "activate", lambda s, a, c: calls.append(a))
        results.activations.activate_due(activation_key, requeued)

    assert calls == ["a1"]
    assert activation_key not in results.activations.due_activations
    assert activation_key not in results.activations.pending_activation_evaluations


def test_fail_stopped_waits_for_an_admission_that_holds_the_scenario(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    scan = threading.Thread(target=results.fail_stopped)
    with dispatcher.lifecycle.access.locked("s") as current:
        scan.start()
        # Without the lock, the scan finds the scenario idle within this time.
        scan.join(0.5)
        assert scan.is_alive()
        # The admission stores its evaluation, and no work item follows.
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=_request("a1"), created_at=1.0)
    scan.join(10.0)
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.store.evaluations.read("e1").state == "failed"


def test_fail_stopped_skips_idle_scenarios_without_loading_and_clear_wait_marks_returns_updated_items(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("idle")
    unloaded = dispatcher.lifecycle.registry.unload("idle")
    assert unloaded is not None
    unloaded.close()
    loaded_calls: list[str] = []
    real_require = dispatcher.lifecycle.registry.require

    caller = threading.get_ident()

    def tracked_require(name: str):
        # The data worker of the dispatcher loads the scenario for its own item, on its own thread, at any time.
        if threading.get_ident() == caller:
            loaded_calls.append(name)
        return real_require(name)

    monkeypatch.setattr(dispatcher.lifecycle.registry, "require", tracked_require)
    results = assemble_evaluations(dispatcher).results
    results.fail_stopped()
    # A scan that failed loads nothing either, and only the log tells.
    assert loaded_calls == [] and "could not fail the stopped evaluations" not in caplog.text

    dispatcher.lifecycle.create_scenario("active")
    item_id = rollout_item_id("e-wait", 0, 0)
    results.reads.queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "active", EVALUATION_ROLLOUT_KIND, {}))
    results.reads.queue.write_metadata(EVALUATIONS_QUEUE, item_id, RETRY_WAIT_METADATA, True)
    results.reads.queue.cancel_items(EVALUATIONS_QUEUE, [item_id], "cancelled")
    updated = results.clear_wait_marks("active", "e-wait", "cancelled")
    assert len(updated) == 1
    assert updated[0].metadata[RETRY_WAIT_METADATA] is False


def test_startup_reconciliation_retries_a_failed_scenario_list(dispatcher_stack, tmp_path, monkeypatch):
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    results = assemble_evaluations(dispatcher).results
    dispatcher.lifecycle.create_scenario("s")
    with dispatcher.lifecycle.access.locked("s") as current:
        store = current.store.evaluations
        store.create(evaluation_id="lost", owner="u", request=_request("a"), created_at=1.0, state="queued")
    listed = threading.Event()
    names = results.access.registry.directory.names
    attempts = []

    def interrupted():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("temporary outage")
        listed.set()
        return names()

    monkeypatch.setattr(results.access.registry.directory, "names", interrupted)
    monkeypatch.setattr("reef.control.evaluations.results.DUE_SETTLE_RETRY_SECONDS", 0.02)
    results.open()
    try:
        assert listed.wait(timeout=4)
        wait_until(lambda: store.read("lost").state == "failed", timeout_seconds=4)
        assert store.read("lost").stop_reason == "service_stopped"
        assert results.thread.is_alive()
    finally:
        results.close()


@pytest.mark.integration
@settings(max_examples=8, deadline=None)
@given(extra_waits=st.integers(0, 3), reopen=st.booleans())
def test_exhausted_activation_rechecks_the_durable_marker_once_per_deadline(extra_waits, reopen):
    with (
        TemporaryDirectory() as folder,
        dispatcher_for(Path(folder), live=served_weights_live(StubInferenceRuntime())) as dispatcher,
    ):
        dispatcher.lifecycle.create_scenario("s")
        results = assemble_evaluations(dispatcher).results
        activations = results.activations
        request = _request("candidate")
        with dispatcher.lifecycle.access.locked("s") as current:
            current.set_activation_rule(EvaluatedActivation(0.5))
            evaluations = current.store.evaluations
            evaluations.create(evaluation_id="e", owner="u", request=request, created_at=1.0)
            assert results.end(current, "e", request, _result())

        calls = []

        def busy(_scenario, artifact_id, _component):
            calls.append(artifact_id)
            if len(calls) <= ACTIVATION_ATTEMPTS + extra_waits:
                raise CommitPendingError("commit still pending")

        with patch.object(dispatcher.serving, "activate", side_effect=busy):
            activations.activate("s", request)
            for _ in range(ACTIVATION_ATTEMPTS - 1):
                key, retry = activations.due_activations.popitem()
                activations.activate_due(key, retry)
            assert len(calls) == ACTIVATION_ATTEMPTS
            for attempt in range(extra_waits + 1):
                assert not activations.due_activations
                assert set(activations.reconcile_at) == {"s"}
                activations.reconcile_due(results.stopped)
                assert len(calls) == ACTIVATION_ATTEMPTS + attempt
                if reopen and attempt == extra_waits:
                    with dispatcher.lifecycle.access.locked("s") as current:
                        current.store.evaluations.reopen("e")
                activations.reconcile_at["s"] = 0.0
                activations.reconcile_due(results.stopped)
            assert calls == ["candidate"] * (ACTIVATION_ATTEMPTS + extra_waits + int(not reopen))
            assert not activations.reconcile_at and not activations.due_activations
            with dispatcher.lifecycle.access.locked("s") as current:
                assert not current.store.evaluations.pending_activations()


def test_a_failed_marker_scan_and_temporary_activation_error_retry_on_the_live_reader(
    dispatcher_stack, tmp_path, monkeypatch
):
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    request = _request("candidate")
    with dispatcher.lifecycle.access.locked("s") as current:
        evaluations = current.store.evaluations
        evaluations.create(evaluation_id="e", owner="u", request=request, created_at=1.0)
        evaluations.finish("e", result=_result(), finished_at=2.0, activation_pending=True)
        pending = evaluations.pending_activations

    attempts = []
    activated = threading.Event()

    def activate(_scenario, artifact_id, _component):
        attempts.append(artifact_id)
        if len(attempts) == 1:
            raise ServiceUnavailableError("serving unavailable")
        activated.set()

    def marker_read():
        monkeypatch.setattr(evaluations, "pending_activations", pending)
        raise OSError("one scenario is offline")

    monkeypatch.setattr(evaluations, "pending_activations", marker_read)
    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    monkeypatch.setattr("reef.control.evaluations.activations.ACTIVATION_RECONCILE_SECONDS", 0.01)
    monkeypatch.setattr("reef.control.evaluations.results.RESULT_POLL_SECONDS", 0.005)
    results.open()
    try:
        assert activated.wait(5)
        with dispatcher.lifecycle.access.locked("s") as current:
            assert not current.store.evaluations.pending_activations()
        assert attempts == ["candidate", "candidate"]
    finally:
        results.close()


def test_a_lost_evaluation_finish_reply_reconciles_unless_control_stopped(dispatcher_stack, tmp_path, monkeypatch):
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    request = _request("candidate")
    calls = []
    monkeypatch.setattr(dispatcher.serving, "activate", lambda s, a, c: calls.append(a))
    monkeypatch.setattr("reef.control.evaluations.activations.ACTIVATION_RECONCILE_SECONDS", 0.0)
    with dispatcher.lifecycle.access.locked("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        evaluations = current.store.evaluations
        finish = evaluations.finish

        def lost(*args, **kwargs):
            finish(*args, **kwargs)
            raise ConnectionError("reply lost")

        monkeypatch.setattr(evaluations, "finish", lost)
        for stopped in (False, True):
            evaluation_id = str(stopped)
            evaluations.create(evaluation_id=evaluation_id, owner="u", request=request, created_at=1.0)
            with pytest.raises(ConnectionError):
                results.end(current, evaluation_id, request, _result())
            if stopped:
                results.close()
            results.activations.reconcile_due(results.stopped)
            assert bool(evaluations.pending_activations()) == stopped
            assert calls == ["candidate"]


def test_scheduled_check_keeps_a_shared_hot_retry_when_one_evaluation_reopens(dispatcher_stack, tmp_path, monkeypatch):
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
    request = _request("candidate")
    with dispatcher.lifecycle.access.locked("s") as current:
        evaluations = current.store.evaluations
        for index in (1, 2):
            name = str(index)
            evaluations.create(evaluation_id=name, owner="u", request=request, created_at=0.0)
            evaluations.finish(name, result=_result(), finished_at=float(index), activation_pending=True)
    calls = []

    def activate(_scenario, artifact_id, _component):
        calls.append(artifact_id)
        if len(calls) == 1:
            raise CommitPendingError("busy")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    activations = results.activations
    activations.remember_pending_activation("s", request, "1", 1.0)
    activations.activate("s", request)
    activations.reconcile_at["s"] = 0.0
    activations.reconcile_due(results.stopped)
    assert calls == ["candidate"]
    evaluations.reopen("1")
    key, retry = activations.due_activations.popitem()
    activations.activate_due(key, retry)
    assert calls == ["candidate", "candidate"]
    assert not evaluations.pending_activations()


def test_retryable_superseded_marker_cleanup_rearms_reconciliation(dispatcher_stack, tmp_path, monkeypatch):
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    activations = assemble_evaluations(dispatcher).results.activations
    with dispatcher.lifecycle.access.locked("s") as current:

        def unavailable():
            raise ServiceUnavailableError("read interrupted")

        monkeypatch.setattr(current.store.evaluations, "pending_activations", unavailable)
        activations.clear_older_pending_activations("s", "weights", 1.0)
    assert set(activations.reconcile_at) == {"s"}
