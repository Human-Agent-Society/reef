"""Evaluation activations are ordered by artifact commit number rather than completion order."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest

from reef.control.evaluation_reads import EvaluationReads
from reef.control.evaluations.activations import EvaluationActivations
from reef.control.evaluations.results import EvaluationResults
from reef.core.activation import Activate
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import CommitPendingError
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.snapshot import SnapshotRef
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.scenario.commits import CommitRecord


@dataclass
class FakePending:
    """One stored pending-activation marker for an evaluation.

    Values: ``evaluation_id`` is a non-empty evaluation identifier, ``finished_at`` is the finish timestamp
    in Unix seconds or ``None`` when absent, and ``request`` is the evaluation request awaiting activation.

    Purpose: ``FakeEvaluations.pending_activations`` returns these records to ``EvaluationResults`` reconciliation
    and cleanup paths.
    """

    evaluation_id: str
    finished_at: float | None
    request: ArtifactEvaluationRequest

    def __post_init__(self) -> None:
        if not self.evaluation_id:
            raise ValueError("evaluation_id must be non-empty")


class FakeEvaluations:
    """In-memory evaluation store double for activation-order tests.

    Values: ``pending`` maps each evaluation ID to its ``FakePending`` marker; ``finished_flags`` records
    ``(evaluation_id, activation_pending)`` pairs written by ``finish``; ``cleared`` records every
    ``clear_activation_pending`` call.

    Purpose: exercises ``EvaluationResults.end``, ``activate``, and ``reconcile_pending_activations`` without
    a SQL database.
    """

    def __init__(self) -> None:
        self.pending: dict[str, FakePending] = {}
        self.finished_flags: list[tuple[str, bool]] = []
        self.cleared: list[tuple[str, float | None]] = []

    def read(self, evaluation_id: str) -> None:
        return None

    def begin(self, evaluation_id: str) -> None:
        pass

    def finish(
        self,
        evaluation_id: str,
        *,
        result: PolicyEvaluation,
        finished_at: float,
        activation_pending: bool,
    ) -> SimpleNamespace:
        """Record the finish flag and return a minimal finished-evaluation snapshot."""
        self.finished_flags.append((evaluation_id, activation_pending))
        return SimpleNamespace(evaluation_id=evaluation_id, finished_at=finished_at, state="finished", result=result)

    def pending_activations(self) -> list[FakePending]:
        """Return a snapshot list of all currently pending activation markers."""
        return list(self.pending.values())

    def clear_activation_pending(self, evaluation_id: str, finished_at: float | None) -> None:
        """Record the clear attempt and remove ``evaluation_id`` only when ``finished_at`` is ``None`` or matches."""
        self.cleared.append((evaluation_id, finished_at))
        existing = self.pending.get(evaluation_id)
        if existing is not None and (finished_at is None or existing.finished_at == finished_at):
            self.pending.pop(evaluation_id, None)

    def keep_ended_progress(
        self, evaluation_id: str, finished_at: float, progress: object, *, only_if_missing: bool = False
    ) -> None:
        pass


class FakeScenario:
    """In-memory scenario double exposing commit-number lookups and an always-activate rule.

    Values: ``name`` is a non-empty scenario name, ``commit_by_artifact`` maps ``(artifact_id, component)`` to a
    positive creation commit number, ``active_by_component`` maps each component name (or ``None``) to its active
    artifact's positive creation commit number, and ``store.evaluations`` references ``evaluations``.

    Purpose: supplies commit-number metadata to ``EvaluationResults`` under ``ActivationScenario.locked``.
    """

    def __init__(
        self,
        name: str,
        commit_by_artifact: dict[tuple[str, str | None], int],
        active_by_component: dict[str | None, int],
        evaluations: FakeEvaluations,
    ) -> None:
        if not name:
            raise ValueError("name must be non-empty")
        if any(commit < 1 for commit in commit_by_artifact.values()):
            raise ValueError("artifact commit numbers must be positive")
        if any(commit < 1 for commit in active_by_component.values()):
            raise ValueError("active commit numbers must be positive")
        self.name = name
        self.commit_by_artifact = commit_by_artifact
        self.active_by_component = active_by_component
        self.store = SimpleNamespace(evaluations=evaluations)
        self.activation = SimpleNamespace(handle=lambda event: Activate(event.artifact_id))
        self.artifact_catalog = SimpleNamespace(
            isolated_artifact=self.isolated_artifact,
            training_request_id=self.training_request_id,
            source_uri=self.source_uri,
            artifact_commit_number=self.artifact_commit_number,
            active_commit_number=self.active_commit_number,
        )

    def isolated_artifact(self, artifact_id: str) -> bool:
        return False

    def training_request_id(self, artifact_id: str) -> str | None:
        return None

    def source_uri(self, artifact_id: str) -> str | None:
        return None

    def artifact_commit_number(self, artifact_id: str, component: str | None = None) -> int | None:
        return self.commit_by_artifact.get((artifact_id, component))

    def active_commit_number(self, component: str | None = None) -> int | None:
        return self.active_by_component.get(component)


class ActivationScenario:
    """Record activation attempts and simulate ``CommitPendingError``.

    The tests give EvaluationActivations and EvaluationResults one FakeScenario (scenario).
    The access namespace exposes locked and registry.directory.names. For the scenario's name, access.locked
    yields that same instance. The registry lists only {"scenario": scenario.name}.
    The serving namespace shares access.registry and binds activate to record_activation on this double.

    The activated list records every (scenario name, artifact ID, optional component) in call order.
    The pending_on set holds artifact IDs whose next activation removes the ID and raises
    CommitPendingError. Other attempts update the component's active commit when its number is known.
    """

    def __init__(self, scenario: FakeScenario) -> None:
        self.scenario = scenario
        self.access = SimpleNamespace(
            locked=self.locked,
            registry=SimpleNamespace(directory=SimpleNamespace(names=lambda: (self.scenario.name,))),
        )
        self.activated: list[tuple[str, str, str | None]] = []
        self.pending_on: set[str] = set()
        self.serving = SimpleNamespace(registry=self.access.registry, activate=self.record_activation)

    @contextlib.contextmanager
    def evaluation_store(self, name: str) -> Iterator[FakeEvaluations]:
        with self.locked(name) as current:
            yield current.store.evaluations

    def scenario_owner(self, name: str) -> str:
        assert name == self.scenario.name
        return name

    def results(self) -> EvaluationResults:
        """Settle evaluations with the same scenario and serving operations used for activation."""
        queue = SimpleNamespace(items=lambda *args, **kwargs: (), read_items=lambda *args, **kwargs: ())
        return EvaluationResults(self.access, EvaluationReads(self, queue, None), self.serving, 3600)

    def record_activation(self, scenario: str, artifact_id: str, component: str | None) -> None:
        """Append the call to ``activated``; raise ``CommitPendingError`` once if ``artifact_id`` is in ``pending_on``."""
        self.activated.append((scenario, artifact_id, component))
        if artifact_id in self.pending_on:
            self.pending_on.remove(artifact_id)
            raise CommitPendingError("a training result waits for its commit")
        commit = self.scenario.artifact_commit_number(artifact_id, component)
        if commit is not None:
            self.scenario.active_by_component[component] = commit

    @contextlib.contextmanager
    def locked(self, name: str) -> Iterator[FakeScenario]:
        assert name == self.scenario.name
        yield self.scenario


def passing_result() -> PolicyEvaluation:
    return PolicyEvaluation(
        harness=PolicyHarness("terminus-2"),
        model=PolicyModel("served"),
        scores=RolloutScores.by_task(["task-1"], [RolloutScore(1.0)]),
    )


def make_request(artifact_id: str, component: str = "weights") -> ArtifactEvaluationRequest:
    if component == "harness":
        return ArtifactEvaluationRequest(artifact_id, component, model="served")
    return ArtifactEvaluationRequest(artifact_id, component, harness={"name": "terminus-2"})


@pytest.mark.integration
def test_older_commit_finishing_later_does_not_replace_newer_commit() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    results = target.results()

    # Commit 2 finishes and activates first.
    req2 = make_request("a2")
    assert results.end(scenario, "ev2", req2, result=passing_result()) is True  # type: ignore[arg-type]
    results.activations.remember_activation_commit("s", req2, 2)
    results.activations.activate("s", req2)
    scenario.active_by_component["weights"] = 2

    # Commit 1 finishes later: both end() and activate() reject it.
    req1 = make_request("a1")
    assert results.end(scenario, "ev1", req1, result=passing_result()) is False  # type: ignore[arg-type]
    results.activations.remember_activation_commit("s", req1, 1)
    results.activations.activate("s", req1)

    assert target.activated == [("s", "a2", "weights")]
    assert ("ev1", False) in evaluations.finished_flags


@pytest.mark.integration
def test_older_commit_activation_does_not_supersede_newer_waiting_commit() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    target.pending_on.add("a2")
    activations = EvaluationActivations(target.access, target.serving, Lock())

    req1 = make_request("a1")
    req2 = make_request("a2")
    # Commit 2 finishes earlier (finished_at=100) and waits on CommitPendingError.
    evaluations.pending["ev2"] = FakePending("ev2", 100.0, req2)
    activations.remember_pending_activation("s", req2, "ev2", 100.0)
    activations.remember_activation_commit("s", req2, 2)
    activations.activate("s", req2)
    assert ("s", "weights", "a2") in activations.due_activations

    # Commit 1 finishes later (finished_at=200) and activates immediately.
    evaluations.pending["ev1"] = FakePending("ev1", 200.0, req1)
    activations.remember_pending_activation("s", req1, "ev1", 200.0)
    activations.remember_activation_commit("s", req1, 1)
    activations.activate("s", req1)

    # Commit 2 must remain queued and its durable marker must stay pending.
    assert ("s", "weights", "a2") in activations.due_activations
    assert "ev2" in evaluations.pending
    assert "ev1" not in evaluations.pending

    # Retrying commit 2 activates it cleanly.
    retry = activations.due_activations.pop(("s", "weights", "a2"))
    activations.remember_activation_commit("s", retry[0], retry[4])
    activations.activate("s", retry[0], tries=retry[1], order=retry[3])
    assert target.activated == [("s", "a2", "weights"), ("s", "a1", "weights"), ("s", "a2", "weights")]
    assert "ev2" not in evaluations.pending


@pytest.mark.integration
def test_newer_commit_activation_supersedes_older_waiting_commit() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    target.pending_on.add("a1")
    activations = EvaluationActivations(target.access, target.serving, Lock())

    req1 = make_request("a1")
    req2 = make_request("a2")
    evaluations.pending["ev1"] = FakePending("ev1", 200.0, req1)
    activations.remember_pending_activation("s", req1, "ev1", 200.0)
    activations.remember_activation_commit("s", req1, 1)
    activations.activate("s", req1)
    assert ("s", "weights", "a1") in activations.due_activations

    # Even with an earlier finished_at, commit 2 supersedes commit 1.
    evaluations.pending["ev2"] = FakePending("ev2", 100.0, req2)
    activations.remember_pending_activation("s", req2, "ev2", 100.0)
    activations.remember_activation_commit("s", req2, 2)
    activations.activate("s", req2)

    assert activations.due_activations == {}
    assert evaluations.pending == {}


@pytest.mark.integration
def test_commit_order_is_independent_per_component() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("w2", "weights"): 2, ("h3", "harness"): 3},
        {"weights": 2, "harness": 1},
        evaluations,
    )
    target = ActivationScenario(scenario)
    results = target.results()

    req_w = make_request("w2", "weights")
    results.activations.remember_activation_commit("s", req_w, 2)
    results.activations.activate("s", req_w)
    req_h = make_request("h3", "harness")
    assert results.end(scenario, "ev-h", req_h, result=passing_result()) is True  # type: ignore[arg-type]
    results.activations.remember_activation_commit("s", req_h, 3)
    results.activations.activate("s", req_h)

    assert target.activated == [("s", "w2", "weights"), ("s", "h3", "harness")]


@pytest.mark.integration
def test_reconcile_pending_activations_activates_newest_commit_first() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    activations = EvaluationActivations(target.access, target.serving, Lock())

    # Commit 1 has a newer finished_at than commit 2.
    evaluations.pending["ev1"] = FakePending("ev1", 500.0, make_request("a1"))
    evaluations.pending["ev2"] = FakePending("ev2", 100.0, make_request("a2"))

    activations.reconcile_pending_activations()

    assert target.activated == [("s", "a2", "weights")]
    assert evaluations.pending == {}


@pytest.mark.integration
def test_scenario_artifact_and_active_commit_numbers(tmp_path: Path) -> None:
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

    storage = SQLiteScenarioStorage(tmp_path / "records")
    try:
        session = storage.open("s")
        step = {"algorithm_state": {}, "high_water_sequence": 0, "high_water_offset": 0, "scenario": "s"}
        c1 = CommitRecord(
            commit_number=1,
            snapshot=SnapshotRef("w1", "h1"),
            checkpoint=True,
            selection=ArtifactSelection({"weights": "w1", "harness": "h1"}),
            **step,
        )
        c2 = CommitRecord(
            commit_number=2,
            snapshot=SnapshotRef("w2", "h1"),
            checkpoint=True,
            selection=ArtifactSelection({"weights": "w2", "harness": "h1"}),
            **step,
        )
        act = CommitRecord(
            commit_number=3,
            snapshot=SnapshotRef("w2", "h1"),
            checkpoint=False,
            operation="activate",
            component="weights",
            components={"weights": "w2", "harness": "h1"},
            high_water_sequence=0,
            high_water_offset=0,
            scenario="s",
            algorithm_state=None,
        )
        session.append_commit(expected_commit_number=0, commit=c1)
        session.append_commit(expected_commit_number=1, commit=c2)
        session.append_commit(expected_commit_number=2, commit=act)

        from reef.control.scenario.scenario_artifacts import ScenarioArtifactCatalog

        catalog = ScenarioArtifactCatalog(
            store=session,  # type: ignore[arg-type]
            components=SimpleNamespace(),  # type: ignore[arg-type]
            artifacts=SimpleNamespace(commits=SimpleNamespace(commit_number=4)),  # type: ignore[arg-type]
            snapshot_queries=SimpleNamespace(
                creation_components=lambda commit_number: {"weights": "w0", "harness": "h0"},
                creation_artifact=SimpleNamespace(revision="w0"),
            ),  # type: ignore[arg-type]
        )
        assert catalog.artifact_commit_number("w0", "weights") == 0
        assert catalog.artifact_commit_number("w1", "weights") == 1
        assert catalog.artifact_commit_number("w2", "weights") == 2
        assert catalog.artifact_commit_number("h1", "harness") == 1
        assert catalog.active_commit_number("weights") == 2
        assert catalog.active_commit_number("harness") == 1

        restore_root = CommitRecord(
            commit_number=4,
            snapshot=SnapshotRef("w0", "h0"),
            checkpoint=False,
            operation="restore",
            selection=ArtifactSelection({"weights": "w0", "harness": "h0"}),
            components={"weights": "w0", "harness": "h0"},
            high_water_sequence=0,
            high_water_offset=0,
            scenario="s",
            algorithm_state=None,
        )
        session.append_commit(expected_commit_number=3, commit=restore_root)
        # After restore(0), active_commit_number must return 0 (not the restore commit 4).
        assert catalog.artifact_commit_number("w0", "weights") == 0
        assert catalog.active_commit_number("weights") == 0
        session.close()
    finally:
        storage.close()


@pytest.mark.integration
def test_rollback_allows_intermediate_commit_activation() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2, ("a3", "weights"): 3},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    results = target.results()

    # Commit 3 activates first.
    req3 = make_request("a3")
    assert results.end(scenario, "ev3", req3, result=passing_result()) is True  # type: ignore[arg-type]
    results.activations.activate("s", req3)
    # Operator rolls active selection back to commit 1.
    scenario.active_by_component["weights"] = 1

    # Commit 2 passes after rollback and must activate against active commit 1 (not historical max 3).
    req2 = make_request("a2")
    evaluations.pending["ev2"] = FakePending("ev2", 200.0, req2)
    assert results.end(scenario, "ev2", req2, result=passing_result()) is True  # type: ignore[arg-type]
    results.activations.activate("s", req2)

    assert target.activated == [("s", "a3", "weights"), ("s", "a2", "weights")]
    assert "ev2" not in evaluations.pending


@pytest.mark.integration
def test_known_commit_activation_suppresses_older_unknown_commit_retry() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    target.pending_on.add("a0")
    activations = EvaluationActivations(target.access, target.serving, Lock())

    req0 = make_request("a0")
    req2 = make_request("a2")
    evaluations.pending["ev0"] = FakePending("ev0", 100.0, req0)
    activations.remember_pending_activation("s", req0, "ev0", 100.0)
    activations.activate("s", req0)
    assert ("s", "weights", "a0") in activations.due_activations
    retry0 = activations.due_activations.pop(("s", "weights", "a0"))

    # Known-commit B (order 2) activates in the same batch before A's retry runs.
    evaluations.pending["ev2"] = FakePending("ev2", 200.0, req2)
    activations.remember_pending_activation("s", req2, "ev2", 200.0)
    activations.remember_activation_commit("s", req2, 2)
    activations.activate("s", req2)
    scenario.active_by_component["weights"] = 2

    # Retrying older unknown-commit A (order 1) must be suppressed by activated_orders.
    activations.activate_due(("s", "weights", "a0"), retry0)

    assert target.activated == [("s", "a0", "weights"), ("s", "a2", "weights")]
    assert evaluations.pending == {}


@pytest.mark.integration
def test_reconcile_preserves_finish_time_order_for_mixed_known_and_unknown_commits() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    target.pending_on.add("a2")
    activations = EvaluationActivations(target.access, target.serving, Lock())

    # Unknown-commit root A finished earlier (100); known-commit candidate B finished later (200).
    evaluations.pending["ev0"] = FakePending("ev0", 100.0, make_request("a0"))
    evaluations.pending["ev2"] = FakePending("ev2", 200.0, make_request("a2"))

    activations.reconcile_pending_activations()

    assert target.activated == [("s", "a0", "weights"), ("s", "a2", "weights")]
    assert ("s", "weights", "a2") in activations.due_activations
    assert "ev2" in evaluations.pending
    assert "ev0" not in evaluations.pending


@pytest.mark.integration
def test_activate_due_requeues_newer_commit_on_marker_read_failure() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    target.pending_on.add("a2")
    activations = EvaluationActivations(target.access, target.serving, Lock())

    # Commit 2 finishes first (order 1) and waits on CommitPendingError.
    req2 = make_request("a2")
    evaluations.pending["ev2"] = FakePending("ev2", 100.0, req2)
    activations.remember_pending_activation("s", req2, "ev2", 100.0)
    activations.remember_activation_commit("s", req2, 2)
    activations.activate("s", req2)
    retry2 = activations.due_activations.pop(("s", "weights", "a2"))

    # Commit 1 finishes later (order 2) and activates, advancing activated_orders past order 1.
    req1 = make_request("a1")
    activations.remember_activation_commit("s", req1, 1)
    activations.activate("s", req1)
    scenario.active_by_component["weights"] = 1

    # Simulate a temporary marker-read failure when validating commit 2's retry.
    def fail_read() -> list[FakePending]:
        raise RuntimeError("transient read error")

    evaluations.pending_activations = fail_read  # type: ignore[method-assign]
    activations.activate_due(("s", "weights", "a2"), retry2)

    assert ("s", "weights", "a2") in activations.due_activations


@pytest.mark.integration
def test_detached_retry_after_later_promotion_and_restore_is_dropped() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    target.pending_on.add("a2")
    activations = EvaluationActivations(target.access, target.serving, Lock())

    req2 = make_request("a2")
    evaluations.pending["ev2"] = FakePending("ev2", 100.0, req2)
    activations.remember_pending_activation("s", req2, "ev2", 100.0)
    activations.remember_activation_commit("s", req2, 2)
    activations.activate("s", req2)
    detached_retry = activations.due_activations.pop(("s", "weights", "a2"))

    # Later evaluation promotes a2 (advancing activated_orders and clearing tracked markers).
    evaluations.pending["ev2-later"] = FakePending("ev2-later", 200.0, req2)
    activations.remember_pending_activation("s", req2, "ev2-later", 200.0)
    activations.remember_activation_commit("s", req2, 2)
    activations.activate("s", req2)
    # Operator restores commit 1 before detached_retry runs.
    scenario.active_by_component["weights"] = 1
    before = list(target.activated)

    activations.activate_due(("s", "weights", "a2"), detached_retry)

    assert target.activated == before


@pytest.mark.integration
def test_activate_checks_active_commit_under_scenario_lock() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a2", "weights"): 2},
        {"weights": 1},
        evaluations,
    )
    lock_depth = 0
    observed_depth_on_activate: list[int] = []

    class TrackingScenario(ActivationScenario):
        """Use the same scenario and record the lock depth before each activation.

        The enclosing test counts active locked contexts in lock_depth and collects the depths
        in observed_depth_on_activate. Leaving a context restores its previous depth even on failure.
        """

        @contextlib.contextmanager
        def locked(self, name: str) -> Iterator[FakeScenario]:
            nonlocal lock_depth
            with super().locked(name) as current:
                lock_depth += 1
                try:
                    yield current
                finally:
                    lock_depth -= 1

        def record_activation(self, scenario: str, artifact_id: str, component: str | None) -> None:
            observed_depth_on_activate.append(lock_depth)
            super().record_activation(scenario, artifact_id, component)

    target = TrackingScenario(scenario)
    activations = EvaluationActivations(target.access, target.serving, Lock())

    req2 = make_request("a2")
    activations.remember_activation_commit("s", req2, 2)
    activations.activate("s", req2)

    assert observed_depth_on_activate == [1]
    assert lock_depth == 0


@pytest.mark.integration
def test_delayed_supersession_cleanup_skips_after_restore() -> None:
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): 1, ("a2", "weights"): 2, ("a3", "weights"): 3},
        {"weights": 1},
        evaluations,
    )
    target = ActivationScenario(scenario)
    activations = EvaluationActivations(target.access, target.serving, Lock())

    # Active commit is 1 after rollback, so delayed cleanup for commit 3 must keep commit 2's marker.
    evaluations.pending["ev2"] = FakePending("ev2", 200.0, make_request("a2"))
    activations.clear_older_pending_activations("s", "weights", 300.0, commit_number=3)

    assert "ev2" in evaluations.pending
