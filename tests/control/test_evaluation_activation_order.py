"""Evaluation activations are ordered by artifact commit number rather than completion order."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.evaluations.activation.activations import EvaluationActivations
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.control.evaluations.settlement.results import EvaluationResults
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
        self.reruns: dict[str, str] = {}
        reruns = SimpleNamespace(state_document_keys=self.reruns.keys, state_document=self.reruns.get)
        self.store = SimpleNamespace(evaluations=evaluations, states=SimpleNamespace(open=lambda name: reruns))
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


@pytest.mark.property
def test_activation_follows_the_newest_eligible_commit_of_each_component() -> None:
    from itertools import permutations

    commits = {("w1", "weights"): 1, ("w2", "weights"): 2, ("h3", "harness"): 3, ("h4", "harness"): 4}
    for order in permutations(commits):
        evaluations = FakeEvaluations()
        scenario = FakeScenario("s", commits, {}, evaluations)
        target = ActivationScenario(scenario)
        results = target.results()
        expected = {}
        activated = []
        for artifact, component in order:
            request = make_request(artifact, component)
            number = commits[artifact, component]
            newer = number > expected.get(component, 0)
            evaluation = f"ev-{artifact}"
            assert results.end(scenario, evaluation, request, result=passing_result()) is newer
            assert evaluations.finished_flags[-1] == (evaluation, newer)
            results.activations.remember_activation_commit("s", request, number)
            results.activations.activate("s", request)
            if newer:
                expected[component] = number
                activated.append(("s", artifact, component))
            assert target.activated == activated, order
            assert scenario.active_by_component == expected


@pytest.mark.property
def test_only_newer_pending_activations_survive_an_intervening_commit() -> None:
    from itertools import permutations

    for waiting, current in permutations((1, 2, 3), 2):
        for first, second in ((100.0, 200.0), (200.0, 100.0)):
            evaluations = FakeEvaluations()
            commits = {(f"a{i}", "weights"): i for i in (waiting, current)}
            scenario = FakeScenario("s", commits, {}, evaluations)
            target = ActivationScenario(scenario)
            target.pending_on.add(f"a{waiting}")
            activations = EvaluationActivations(target.access, target.serving, Lock())
            key = ("s", "weights", f"a{waiting}")
            for number, finished in ((waiting, first), (current, second)):
                request = make_request(f"a{number}")
                event = f"ev{number}"
                evaluations.pending[event] = FakePending(event, finished, request)
                activations.remember_pending_activation("s", request, event, finished)
                activations.remember_activation_commit("s", request, number)
                activations.activate("s", request)
                if number == waiting:
                    assert key in activations.due_activations

            attempts = [waiting, current]
            if waiting > current:
                assert set(evaluations.pending) == {f"ev{waiting}"}
                retry = activations.due_activations.pop(key)
                activations.remember_activation_commit("s", retry[0], retry[4])
                activations.activate("s", retry[0], tries=retry[1], order=retry[3])
                attempts.append(waiting)
            assert scenario.active_by_component == {"weights": max(waiting, current)}
            assert target.activated == [("s", f"a{i}", "weights") for i in attempts]
            assert not evaluations.pending and not activations.due_activations


@pytest.mark.property
def test_reconcile_chooses_newest_commit_independently_of_store_and_finish_order() -> None:
    from itertools import permutations

    commits = {(f"a{i}", "weights"): i for i in range(1, 4)}
    for insertion in permutations(range(1, 4)):
        for finish in permutations((100.0, 200.0, 500.0)):
            evaluations = FakeEvaluations()
            target = ActivationScenario(FakeScenario("s", commits, {}, evaluations))
            activations = EvaluationActivations(target.access, target.serving, Lock())
            for i in insertion:
                key = f"ev{i}"
                evaluations.pending[key] = FakePending(key, finish[i - 1], make_request(f"a{i}"))
            activations.reconcile_pending_activations()
            activations.reconcile_pending_activations()
            assert target.activated == [("s", "a3", "weights")]
            assert evaluations.pending == {}
            assert not activations.due_activations


@pytest.mark.property
@example(direct=True, finishes=[1, 2])
@example(direct=False, finishes=[1, 2])
@given(direct=st.booleans(), finishes=st.lists(st.integers(1, 100), min_size=2, max_size=6, unique=True))
def test_a_valid_activation_does_not_retire_a_pending_rerun_of_the_same_artifact(
    direct: bool, finishes: list[int]
) -> None:
    evaluations = FakeEvaluations()
    current = FakeScenario("s", {("a", "weights"): 1}, {}, evaluations)
    target = ActivationScenario(current)
    activations = target.results().activations
    request = make_request("a")
    for index, finish in enumerate(finishes):
        name = f"evaluation-{index}"
        evaluations.pending[name] = FakePending(name, float(finish), request)
        if direct:
            activations.remember_pending_activation("s", request, name, float(finish))

    blocked = dict(evaluations.pending)
    ready = blocked.popitem()[1]
    current.reruns.update(dict.fromkeys(blocked, "pending"))
    if direct:
        for marker in blocked.values():
            activations.activate_finished("s", request, (marker.evaluation_id, marker.finished_at))
            assert not target.activated
        activations.activate_finished("s", request, (ready.evaluation_id, ready.finished_at))
    else:
        activations.reconcile_pending_activations()
    assert target.activated == [("s", "a", "weights")]
    assert evaluations.pending == blocked
    assert set(activations.reconcile_at) == {"s"}

    # A fresh reader must still defer the interrupted finishes after their sibling served.
    recovered = target.results().activations
    recovered.reconcile_pending_activations()
    assert target.activated == [("s", "a", "weights")]
    assert evaluations.pending == blocked
    assert set(recovered.reconcile_at) == {"s"}
    assert evaluations.cleared == [(ready.evaluation_id, ready.finished_at)]


@pytest.mark.property
@example(known_commit=True, old_finish="deferred", read_fails=False)
@given(
    known_commit=st.booleans(),
    old_finish=st.sampled_from(("deferred", "reopened", "replaced")),
    read_fails=st.booleans(),
)
def test_a_popped_retry_never_activates_a_discarded_finish(
    known_commit: bool, old_finish: str, read_fails: bool
) -> None:
    evaluations = FakeEvaluations()
    current = FakeScenario("s", {("a", "weights"): 2} if known_commit else {}, {}, evaluations)
    target = ActivationScenario(current)
    activations = target.results().activations
    request = make_request("a")
    evaluations.pending["old"] = FakePending("old", 1.0, request)
    activations.remember_pending_activation("s", request, "old", 1.0)
    activations.remember_activation_commit("s", request, 2 if known_commit else None)
    target.pending_on.add("a")
    activations.activate_finished("s", request, ("old", 1.0))
    with activations.due_settles_lock:
        key, retry = activations.pop_due(float("inf")).popitem()

    # A sibling settles while the retry waits in the reader's local batch. Its validation
    # drops all in-memory markers, but neither accepted retry permits the old scores to serve.
    evaluations.pending["sibling"] = FakePending("sibling", 2.0, request)
    activations.remember_pending_activation("s", request, "sibling", 2.0)
    current.reruns["sibling"] = "pending"
    if old_finish == "deferred":
        current.reruns["old"] = "pending"
    else:
        evaluations.pending.pop("old")
    activations.activate_finished("s", request, ("sibling", 2.0))
    assert key not in activations.pending_activation_evaluations
    if old_finish == "replaced":
        evaluations.pending["old"] = FakePending("old", 3.0, request)
        activations.remember_pending_activation("s", request, "old", 3.0)
    before = dict(evaluations.pending)
    if read_fails:
        with patch.object(evaluations, "pending_activations", side_effect=OSError("temporary failure")):
            activations.activate_due(key, retry)
        with activations.due_settles_lock:
            key, retry = activations.pop_due(float("inf")).popitem()
    activations.activate_due(key, retry)
    assert target.activated == [("s", "a", "weights")]
    assert evaluations.pending == before
    assert not activations.due_activations
    assert "s" in activations.reconcile_at

    if old_finish == "replaced":
        activations.activate_finished("s", request, ("old", 3.0))
        assert target.activated == [("s", "a", "weights")] * 2
        assert set(evaluations.pending) == {"sibling"}


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 2), st.integers(0, 1)), min_size=1, max_size=6))
@example([(0, 0)])
@example([(1, 0), (2, 1), (0, 1), (0, 0)])
def test_replayed_composite_selections_resolve_to_the_first_commit_of_each_component(restores):
    with TemporaryDirectory() as root:
        check_catalog(Path(root), restores)


def check_catalog(tmp_path: Path, restores: list[tuple[int, int]]) -> None:
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

    storage = SQLiteScenarioStorage(tmp_path / "records")
    try:
        session = storage.open("s")
        step = {"algorithm_state": {}, "high_water_sequence": 0, "high_water_offset": 0, "scenario": "s"}
        for number in (1, 2):
            commit = CommitRecord(
                commit_number=number,
                snapshot=SnapshotRef(f"w{number}", "h1"),
                checkpoint=True,
                selection=ArtifactSelection({"weights": f"w{number}", "harness": "h1"}),
                **step,
            )
            session.append_commit(expected_commit_number=number - 1, commit=commit)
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
        session.append_commit(expected_commit_number=2, commit=act)

        from reef.control.scenario.scenario_artifacts import ScenarioArtifactCatalog

        queries = Mock()
        queries.creation_components.return_value = {"weights": "w0", "harness": "h0"}
        artifacts = Mock()
        artifacts.commits.commit_number = 3
        catalog = ScenarioArtifactCatalog(
            store=session, components=Mock(), artifacts=artifacts, snapshot_queries=queries
        )
        assert catalog.artifact_commit_number("w0", "weights") == 0
        assert catalog.artifact_commit_number("w1", "weights") == 1
        assert catalog.artifact_commit_number("w2", "weights") == 2
        assert catalog.artifact_commit_number("h1", "harness") == 1
        assert catalog.active_commit_number("weights") == 2
        assert catalog.active_commit_number("harness") == 1

        for number, (weight, harness) in enumerate(restores, start=4):
            ids = {"weights": f"w{weight}", "harness": f"h{harness}"}
            restored = CommitRecord(
                commit_number=number,
                snapshot=SnapshotRef(ids["weights"], ids["harness"]),
                checkpoint=False,
                operation="restore",
                selection=ArtifactSelection(ids),
                components=ids,
                high_water_sequence=0,
                high_water_offset=0,
                scenario="s",
                algorithm_state=None,
            )
            session.append_commit(expected_commit_number=number - 1, commit=restored)
            artifacts.commits.commit_number = number
            for component, expected in (("weights", weight), ("harness", harness)):
                assert catalog.artifact_commit_number(ids[component], component) == expected
                assert catalog.active_commit_number(component) == expected
        session.close()
    finally:
        storage.close()


@pytest.mark.property
@given(st.lists(st.integers(1, 100), min_size=3, max_size=3, unique=True))
@example([1, 2, 3])
def test_rollback_unlocks_intermediate_promotions_but_suppresses_stale_activations_under_lock(commits):
    low, middle, high = sorted(commits)
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a1", "weights"): low, ("a2", "weights"): middle, ("a3", "weights"): high},
        {},
        evaluations,
    )
    lock_depth = 0
    observed_depth_on_activate: list[int] = []

    class TrackingScenario(ActivationScenario):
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
    results = target.results()

    req3 = make_request("a3")
    assert results.end(scenario, "ev3", req3, result=passing_result()) is True
    results.activations.activate("s", req3)
    assert scenario.active_by_component["weights"] == high
    scenario.active_by_component["weights"] = low

    req2 = make_request("a2")
    evaluations.pending["ev2"] = FakePending("ev2", 200.0, req2)
    assert results.end(scenario, "ev2", req2, result=passing_result()) is True
    results.activations.activate("s", req2)

    assert target.activated == [("s", "a3", "weights"), ("s", "a2", "weights")]
    assert "ev2" not in evaluations.pending
    stale = make_request("a1")
    results.activations.remember_activation_commit("s", stale, low)
    results.activations.activate("s", stale)
    assert observed_depth_on_activate == [1, 1] and lock_depth == 0
    assert scenario.active_by_component["weights"] == middle


@pytest.mark.property
@given(st.integers(1, 100), st.booleans())
@example(2, True)
@example(2, False)
def test_known_and_unknown_activation_retries_respect_finish_order_even_when_pending_is_reversed(commit, reverse):
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a2", "weights"): commit},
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
    activations.remember_activation_commit("s", req2, commit)
    activations.activate("s", req2)
    scenario.active_by_component["weights"] = commit

    # Retrying older unknown-commit A (order 1) must be suppressed by activated_orders.
    activations.activate_due(("s", "weights", "a0"), retry0)

    assert target.activated == [("s", "a0", "weights"), ("s", "a2", "weights")]
    assert evaluations.pending == {}
    assert not activations.due_activations
    # A separate reader must reconstruct the same order from storage.
    evaluations = FakeEvaluations()
    scenario = FakeScenario(
        "s",
        {("a2", "weights"): commit},
        {},
        evaluations,
    )
    target = ActivationScenario(scenario)
    target.pending_on.add("a2")
    activations = EvaluationActivations(target.access, target.serving, Lock())

    # Unknown-commit root A finished earlier (100); known-commit candidate B finished later (200).
    evaluations.pending["ev0"] = FakePending("ev0", 100.0, make_request("a0"))
    evaluations.pending["ev2"] = FakePending("ev2", 200.0, make_request("a2"))
    if reverse:
        evaluations.pending = dict(reversed(tuple(evaluations.pending.items())))

    activations.reconcile_pending_activations()

    assert target.activated == [("s", "a0", "weights"), ("s", "a2", "weights")]
    assert ("s", "weights", "a2") in activations.due_activations
    assert "ev2" in evaluations.pending
    assert "ev0" not in evaluations.pending
    key = ("s", "weights", "a2")
    activations.activate_due(key, activations.due_activations.pop(key))
    assert not evaluations.pending and not activations.due_activations
    assert scenario.active_by_component["weights"] == commit


@pytest.mark.property
@given(st.integers(1, 5), st.booleans())
@example(1, True)
@example(1, False)
def test_retries_survive_marker_read_outages_until_promotion_or_supersession(failures, superseded):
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

    key = ("s", "weights", "a2")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluations, "pending_activations", fail_read)
        for _ in range(failures):
            activations.activate_due(key, retry2)
            assert scenario.active_by_component["weights"] == 1
            retry2 = activations.due_activations.pop(key)
    if superseded:
        # Later evaluation promotes a2 (advancing activated_orders and clearing tracked markers).
        evaluations.pending["ev2-later"] = FakePending("ev2-later", 200.0, req2)
        activations.remember_pending_activation("s", req2, "ev2-later", 200.0)
        activations.remember_activation_commit("s", req2, 2)
        activations.activate("s", req2)
        # Operator restores commit 1 before retry2 runs.
        scenario.active_by_component["weights"] = 1
        before = list(target.activated)

        activations.activate_due(("s", "weights", "a2"), retry2)

        assert target.activated == before
        assert scenario.active_by_component["weights"] == 1
    else:
        activations.activate_due(key, retry2)
        assert scenario.active_by_component["weights"] == 2
    assert not evaluations.pending and not activations.due_activations


@pytest.mark.property
def test_delayed_cleanup_removes_superseded_markers_only_for_the_current_head() -> None:
    commits = {(f"a{i}", "weights"): i for i in range(1, 4)}
    for active in range(1, 4):
        for promoted in range(1, 4):
            evaluations = FakeEvaluations()
            target = ActivationScenario(FakeScenario("s", commits, {"weights": active}, evaluations))
            activations = EvaluationActivations(target.access, target.serving, Lock())
            evaluations.pending["h"] = FakePending("h", 1.0, make_request("h", "harness"))
            survivors = {"h"}
            for i in range(1, 4):
                for finished in (200, 300, 400):
                    key = f"ev-{i}-{finished}"
                    evaluations.pending[key] = FakePending(key, float(finished), make_request(f"a{i}"))
                    if active != promoted or (i, finished) > (promoted, 300):
                        survivors.add(key)
            activations.clear_older_pending_activations("s", "weights", 300.0, commit_number=promoted)
            assert set(evaluations.pending) == survivors
