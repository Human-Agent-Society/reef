"""Tests for durable pending artifact activation and restart reconciliation."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from tests.support.runtime_stubs import StubInferenceRuntime, served_weights_live
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.operations.evaluation_activations import ACTIVATION_ATTEMPTS
from reef.control.operations.evaluation_results import EvaluationResults
from reef.control.recipe import Recipe
from reef.core.errors import CommitPendingError
from reef.core.evaluation import ArtifactEvaluationRequest, PolicyEvaluation, PolicyHarness, PolicyModel
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase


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
        store.finish("e1", result=_result(0.5), finished_at=20.0)
        store.finish("e2", result=_result(0.9), finished_at=10.0)

        # Wrong finished_at is refused.
        assert store.mark_activation_pending("e1", 99.0) is False
        assert store.mark_activation_pending("e1", 20.0) is True
        assert store.mark_activation_pending("e2", 10.0) is True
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


def test_fail_stopped_reconciles_persisted_pending_activation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=_request("a1"), created_at=1.0)
        activates = results.finisher.end(current, "e1", _request("a1"), result=_result(0.8), error=None)
        assert activates is True
        assert [row.evaluation_id for row in current.store.evaluations.pending_activations()] == ["e1"]

    activated: list[tuple[str, str, str]] = []

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        activated.append((scenario, artifact_id, component))

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    restarted = EvaluationResults(dispatcher)
    restarted.finisher.fail_stopped()

    assert activated == [("s", "a1", "weights")]
    with dispatcher.locked_scenario("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_exhausted_activation_attempts_stay_pending_until_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    req = _request("a1")

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.finisher.end(current, "e1", req, result=_result(0.8), error=None) is True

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
    with dispatcher.locked_scenario("s") as current:
        assert [row.evaluation_id for row in current.store.evaluations.pending_activations()] == ["e1"]

    blocked = False
    results.activations.reconcile_pending_activations()
    assert len(calls) == ACTIVATION_ATTEMPTS + 1
    with dispatcher.locked_scenario("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_permanent_failure_clears_pending_activation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    req = _request("a1")

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.finisher.end(current, "e1", req, result=_result(0.8), error=None) is True

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        raise ReefError("artifact is invalid")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", req)
    with dispatcher.locked_scenario("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_superseding_activation_clears_older_pending_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    older = _request("a1")
    later = _request("a2")

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=older, created_at=1.0)
        current.store.evaluations.create(evaluation_id="e2", owner="u", request=later, created_at=2.0)
        assert results.finisher.end(current, "e1", older, result=_result(0.7), error=None) is True
        assert results.finisher.end(current, "e2", later, result=_result(0.9), error=None) is True

    calls: list[str] = []

    def activate(scenario: str, artifact_id: str, component: str) -> None:
        calls.append(artifact_id)
        if artifact_id == "a1":
            raise CommitPendingError("waiting")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", older)
    results.activations.activate("s", later)
    assert calls == ["a1", "a2"]
    with dispatcher.locked_scenario("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_end_persists_pending_activation_atomically_with_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    req_pass = _request("a-pass")
    req_skip = _request("a-skip")

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e-pass", owner="u", request=req_pass, created_at=1.0)
        current.store.evaluations.create(evaluation_id="e-skip", owner="u", request=req_skip, created_at=2.0)

        def fail_separate_mark(evaluation_id: str, finished_at: float) -> bool:
            raise AssertionError("mark_activation_pending must not be called separately from finish()")

        monkeypatch.setattr(current.store.evaluations, "mark_activation_pending", fail_separate_mark)
        assert results.finisher.end(current, "e-pass", req_pass, result=_result(0.8), error=None) is True
        assert results.finisher.end(current, "e-skip", req_skip, result=_result(0.2), error=None) is False
        pending = current.store.evaluations.pending_activations()
        assert [entry.evaluation_id for entry in pending] == ["e-pass"]


def test_activation_rule_error_still_finishes_and_later_activation_clears_older_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    req_err = _request("a-err")
    older = _request("a-old")
    newer = _request("a-new")

    class _BoomRule:
        def handle(self, event: object) -> object:
            raise RuntimeError("rule exploded")

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(_BoomRule())  # type: ignore[arg-type]
        current.store.evaluations.create(evaluation_id="e-err", owner="u", request=req_err, created_at=1.0)
        assert results.finisher.end(current, "e-err", req_err, result=_result(0.9), error=None) is False
        finished = current.store.evaluations.read("e-err")
        assert finished is not None and finished.state == "finished"
        assert current.store.evaluations.pending_activations() == ()

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e-old", owner="u", request=older, created_at=2.0)
        current.store.evaluations.create(evaluation_id="e-new", owner="u", request=newer, created_at=3.0)
        assert results.finisher.end(current, "e-old", older, result=_result(0.7), error=None) is True
        assert results.finisher.end(current, "e-new", newer, result=_result(0.9), error=None) is True

    # Simulate retry exhaustion dropping e-old from memory while keeping its durable marker.
    results.activations.pending_activation_evaluations.pop(("s", older.component, older.artifact_id), None)
    monkeypatch.setattr(dispatcher.serving, "activate", lambda s, a, c: None)
    results.activations.activate("s", newer)
    with dispatcher.locked_scenario("s") as current:
        assert current.store.evaluations.pending_activations() == ()


def test_reopened_evaluation_drops_queued_activation_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    req = _request("a1")

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.finisher.end(current, "e1", req, result=_result(0.8), error=None) is True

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
    with dispatcher.locked_scenario("s") as current:
        current.store.evaluations.reopen("e1")
        assert results.finisher.end(current, "e1", req, result=_result(0.2), error=None) is False
        assert current.store.evaluations.pending_activations() == ()

    monkeypatch.setattr(dispatcher.serving, "activate", lambda s, a, c: calls.append(f"activated:{a}"))
    results.activations.activate_due(activation_key, retry)
    assert calls == ["a1"]
    assert activation_key not in results.activations.pending_activation_evaluations


def test_transient_marker_read_failure_requeues_activation_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    req = _request("a1")

    with dispatcher.locked_scenario("s") as current:
        current.set_activation_rule(EvaluatedActivation(0.5))
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=req, created_at=1.0)
        assert results.finisher.end(current, "e1", req, result=_result(0.8), error=None) is True

    calls: list[str] = []

    def defer(scenario: str, artifact_id: str, component: str) -> None:
        raise CommitPendingError("waiting")

    monkeypatch.setattr(dispatcher.serving, "activate", defer)
    results.activations.activate("s", req)
    activation_key = ("s", req.component, req.artifact_id)
    retry = results.activations.due_activations.pop(activation_key)

    with dispatcher.locked_scenario("s") as current:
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
