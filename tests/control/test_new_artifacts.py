"""Each commit that publishes a checkpoint reports its new artifacts, which control evaluates automatically."""

import contextlib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.automatic_evaluations import NewArtifact, NewArtifacts
from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation import ArtifactEvaluationSettings
from reef.core.snapshot import SnapshotRef
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.observer import ObservedScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@pytest.mark.unit
def test_a_commit_that_publishes_a_checkpoint_reports_a_new_artifact(tmp_path: Path) -> None:
    new_artifacts = NewArtifacts()
    storage = ObservedScenarioStorage(SQLiteScenarioStorage(tmp_path / "records"), new_artifacts)
    try:
        session = storage.open("s")
        step = {"algorithm_state": {}, "high_water_sequence": 0, "high_water_offset": 0, "scenario": "s"}
        published = CommitRecord(
            commit_number=1,
            snapshot=SnapshotRef("a1", None),
            checkpoint=True,
            selection=ArtifactSelection({"model": "a1"}),
            **step,
        )
        kept = CommitRecord(commit_number=2, snapshot=SnapshotRef("a1", None), checkpoint=False, **step)
        session.append_commit(expected_commit_number=0, commit=published)
        session.append_commit(expected_commit_number=1, commit=kept)
        assert new_artifacts.queue.get_nowait() == NewArtifact("s", "a1", None, "a1")
        assert new_artifacts.queue.empty(), "a step that publishes nothing reports no artifact"
        # An activation, even one that publishes a composed snapshot, and a new training start make no artifact.
        operation = {"high_water_sequence": 0, "high_water_offset": 0, "scenario": "s", "algorithm_state": None}
        activation = CommitRecord(
            commit_number=3,
            snapshot=SnapshotRef("a2", "a1"),
            checkpoint=False,
            operation="activate",
            component="harness",
            components={"harness": "c1", "weights": "c0"},
            **operation,
        )
        start = CommitRecord(
            commit_number=4, snapshot=SnapshotRef("a1", None), checkpoint=False, operation="train_from", **operation
        )
        session.append_commit(expected_commit_number=2, commit=activation)
        session.append_commit(expected_commit_number=3, commit=start)
        assert new_artifacts.queue.empty(), "an activation or a new training start reports no artifact"
        candidate = replace(
            published,
            commit_number=5,
            snapshot=SnapshotRef("a3", "a1"),
            selection=ArtifactSelection({"model": "a3"}),
            isolated=True,
            train_from="a1",
        )
        session.append_commit(expected_commit_number=4, commit=candidate)
        assert session.history()[-1].isolated and not candidate.sets_training_start
        assert new_artifacts.queue.empty(), "a recipe evaluates its candidate explicitly"
        session.close()
    finally:
        storage.close()
    assert new_artifacts.queue.get_nowait() is None, "the observer closes with the storage"


@pytest.mark.parametrize(
    ("component", "selected", "expected"),
    [
        (None, {"weights": "artifact:weights"}, [NewArtifact("s", "artifact:weights", None, "storage:snapshot")]),
        (
            "harness",
            {"weights": "artifact:carried", "harness": "artifact:new"},
            [NewArtifact("s", "artifact:new", "harness", "storage:snapshot")],
        ),
        (
            None,
            {"weights": "artifact:weights", "harness": "artifact:harness"},
            [
                NewArtifact("s", "artifact:weights", "weights", "storage:snapshot"),
                NewArtifact("s", "artifact:harness", "harness", "storage:snapshot"),
            ],
        ),
    ],
)
def test_automatic_evaluation_uses_published_artifact_ids(component, selected, expected) -> None:
    observer = NewArtifacts()
    commit = CommitRecord(
        scenario="s",
        commit_number=1,
        snapshot=SnapshotRef("storage:snapshot", None),
        checkpoint=True,
        algorithm_state={},
        high_water_sequence=0,
        high_water_offset=0,
        component=component,
        selection=ArtifactSelection(selected),
    )
    observer.record_committed(commit)
    assert [observer.queue.get_nowait() for _ in expected] == expected
    assert observer.queue.empty()


def test_automatic_evaluation_skips_a_component_that_an_earlier_commit_made(monkeypatch) -> None:
    catalog = (
        {"artifact_id": "artifact:new", "snapshot": SnapshotRef("storage:2", "storage:1")},
        {"artifact_id": "artifact:carried", "snapshot": SnapshotRef("storage:1", None)},
    )

    class Catalog:
        @property
        def artifact_catalog(self) -> SimpleNamespace:
            return SimpleNamespace(artifact_rows=lambda: catalog)

    class Dispatcher:
        queue = None
        settings = SimpleNamespace(
            stored_settings=lambda scenario: SimpleNamespace(artifact_evaluation={"settings": "stored"})
        )

        @contextlib.contextmanager
        def locked_scenario(self, scenario: str) -> Iterator[Catalog]:
            yield Catalog()

    evaluations = ArtifactEvaluations(Dispatcher())  # type: ignore[arg-type]
    accepted: list[str] = []
    monkeypatch.setattr(
        ArtifactEvaluationSettings, "from_json", staticmethod(lambda stored: SimpleNamespace(component=None))
    )
    monkeypatch.setattr(
        evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: accepted.append(artifact_id)
    )
    evaluations.automatic.evaluate_new(NewArtifact("s", "artifact:carried", None, "storage:2"))
    evaluations.automatic.evaluate_new(NewArtifact("s", "artifact:new", None, "storage:2"))
    assert accepted == ["artifact:new"]


def test_supersede_older_settings_round_trip_and_validation() -> None:
    default_settings = ArtifactEvaluationSettings(harness={"name": "terminus-2"})
    assert default_settings.supersede_older is False
    assert "supersede_older" not in default_settings.to_json()
    assert ArtifactEvaluationSettings.from_json(default_settings.to_json()).supersede_older is False

    enabled = ArtifactEvaluationSettings(harness={"name": "terminus-2"}, supersede_older=True)
    encoded = enabled.to_json()
    assert encoded["supersede_older"] is True
    assert ArtifactEvaluationSettings.from_json(encoded) == enabled

    with pytest.raises(ValueError, match="supersede_older is a boolean"):
        ArtifactEvaluationSettings(harness={"name": "terminus-2"}, supersede_older="yes")  # type: ignore[arg-type]


@pytest.mark.parametrize("supersede_older", [False, True])
def test_evaluate_new_supersedes_only_older_automatic_same_component(monkeypatch, supersede_older: bool) -> None:
    from reef.core.evaluation import ArtifactEvaluationRequest
    from reef.storage.scenario.evaluations import EvaluationRecipeCall, StoredEvaluation

    def make_eval(
        eval_id: str,
        *,
        component: str = "model",
        state: str = "queued",
        created_at: float = 10.0,
        recipe_call: EvaluationRecipeCall | None = None,
    ) -> StoredEvaluation:
        request = ArtifactEvaluationRequest(
            artifact_id=f"art:{eval_id}",
            component=component,
            harness={"name": "terminus-2"},
            model=None,
            task_names=(),
            rollouts_per_task=1,
            sandbox="docker",
        )
        return StoredEvaluation(
            evaluation_id=eval_id,
            owner="evaluations-queue",
            request=request,
            state=state,  # type: ignore[arg-type]
            created_at=created_at,
            recipe_call=recipe_call,
        )

    older_queued = make_eval("old-q", component="model", state="queued", created_at=1.0)
    older_running_auto = make_eval("old-run-auto", component="model", state="running", created_at=2.0)
    older_running_manual = make_eval("old-run-manual", component="model", state="running", created_at=3.0)
    older_recipe = make_eval(
        "old-recipe",
        component="model",
        state="queued",
        created_at=4.0,
        recipe_call=EvaluationRecipeCall("trainer", "call-1"),
    )
    older_other_component = make_eval("old-other", component="harness", state="queued", created_at=5.0)
    newest = make_eval("new", component="model", state="queued", created_at=10.0)
    stored_list = (newest, older_other_component, older_recipe, older_running_manual, older_running_auto, older_queued)

    class EvalStore:
        def read(self, evaluation_id: str) -> StoredEvaluation | None:
            return next((item for item in stored_list if item.evaluation_id == evaluation_id), None)

        def newest(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
            return stored_list[:limit]

        def active(self) -> tuple[StoredEvaluation, ...]:
            return tuple(item for item in stored_list if item.state in ("queued", "running"))

        def read_for_list(self, evaluation_ids) -> tuple[StoredEvaluation, ...]:
            wanted = set(evaluation_ids)
            return tuple(item for item in stored_list if item.evaluation_id in wanted)

    class Current:
        store = SimpleNamespace(evaluations=EvalStore())
        artifact_catalog = SimpleNamespace(
            artifact_rows=lambda: ({"artifact_id": "art:new", "snapshot": SnapshotRef("storage:2", None)},)
        )

    class Dispatcher:
        queue = None
        settings = SimpleNamespace(
            stored_settings=lambda scenario: SimpleNamespace(
                artifact_evaluation=ArtifactEvaluationSettings(
                    component="model", harness={"name": "terminus-2"}, supersede_older=supersede_older
                ).to_json()
            )
        )

        @contextlib.contextmanager
        def locked_scenario(self, scenario: str) -> Iterator[Current]:
            yield Current()

    evaluations = ArtifactEvaluations(Dispatcher())  # type: ignore[arg-type]
    # Simulate an automatic evaluation started earlier by this same instance that is now running.
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"old-run-auto"}
    cancelled: list[str] = []
    monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: newest)
    monkeypatch.setattr(evaluations, "cancel", lambda scenario, eval_id: cancelled.append(eval_id))

    result = evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert result is newest
    if supersede_older:
        assert cancelled == ["old-run-auto", "old-q"]
    else:
        assert cancelled == []


def test_evaluate_new_does_not_cancel_older_when_accept_fails(monkeypatch) -> None:
    class Current:
        artifact_catalog = SimpleNamespace(
            artifact_rows=lambda: ({"artifact_id": "art:new", "snapshot": SnapshotRef("storage:2", None)},)
        )

    class Dispatcher:
        queue = None
        settings = SimpleNamespace(
            stored_settings=lambda scenario: SimpleNamespace(
                artifact_evaluation=ArtifactEvaluationSettings(
                    component="model", harness={"name": "terminus-2"}, supersede_older=True
                ).to_json()
            )
        )

        @contextlib.contextmanager
        def locked_scenario(self, scenario: str) -> Iterator[Current]:
            yield Current()

    evaluations = ArtifactEvaluations(Dispatcher())  # type: ignore[arg-type]
    cancelled: list[str] = []
    monkeypatch.setattr(evaluations, "cancel", lambda scenario, eval_id: cancelled.append(eval_id))

    def fail_accept(*args, **kwargs):
        raise ValueError("invalid request")

    monkeypatch.setattr(evaluations.admission, "accept", fail_accept)
    with pytest.raises(ValueError, match="invalid request"):
        evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert cancelled == []


def test_evaluate_new_continues_cancelling_when_one_cancel_fails(monkeypatch) -> None:
    from reef.core.evaluation import ArtifactEvaluationRequest
    from reef.storage.scenario.evaluations import StoredEvaluation

    def make_eval(eval_id: str, created_at: float) -> StoredEvaluation:
        return StoredEvaluation(
            evaluation_id=eval_id,
            owner="evaluations-queue",
            request=ArtifactEvaluationRequest(
                artifact_id=f"art:{eval_id}",
                component="model",
                harness={"name": "terminus-2"},
                model=None,
                task_names=(),
                rollouts_per_task=1,
                sandbox="docker",
            ),
            state="queued",
            created_at=created_at,
        )

    old_1, old_2, newest = make_eval("old-1", 1.0), make_eval("old-2", 2.0), make_eval("new", 3.0)

    class EvalStore:
        def read(self, evaluation_id: str) -> StoredEvaluation | None:
            return {"new": newest, "old-2": old_2, "old-1": old_1}.get(evaluation_id)

        def newest(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
            return (newest, old_2, old_1)[:limit]

        def active(self) -> tuple[StoredEvaluation, ...]:
            return (newest, old_2, old_1)

        def read_for_list(self, evaluation_ids) -> tuple[StoredEvaluation, ...]:
            wanted = set(evaluation_ids)
            return tuple(item for item in (newest, old_2, old_1) if item.evaluation_id in wanted)

    class Current:
        store = SimpleNamespace(evaluations=EvalStore())
        artifact_catalog = SimpleNamespace(
            artifact_rows=lambda: ({"artifact_id": "art:new", "snapshot": SnapshotRef("storage:2", None)},)
        )

    class Dispatcher:
        queue = None
        settings = SimpleNamespace(
            stored_settings=lambda scenario: SimpleNamespace(
                artifact_evaluation=ArtifactEvaluationSettings(
                    component="model", harness={"name": "terminus-2"}, supersede_older=True
                ).to_json()
            )
        )

        @contextlib.contextmanager
        def locked_scenario(self, scenario: str) -> Iterator[Current]:
            yield Current()

    evaluations = ArtifactEvaluations(Dispatcher())  # type: ignore[arg-type]
    monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: newest)
    attempted: list[str] = []

    def flaky_cancel(scenario: str, eval_id: str) -> None:
        attempted.append(eval_id)
        if eval_id == "old-2":
            raise RuntimeError("transient cancel failure")

    monkeypatch.setattr(evaluations, "cancel", flaky_cancel)
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert attempted == ["old-2", "old-1"]
    assert evaluations.automatic.automatic_evaluations[("s", "model")] == {"new", "old-2"}
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup


def test_supersede_prunes_disabled_discovers_beyond_200_and_retries_partial_cancel_cleanup(monkeypatch) -> None:
    from reef.core.evaluation import ArtifactEvaluationRequest, PolicyEvaluation, PolicyHarness, PolicyModel
    from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
    from reef.storage.scenario.evaluations import StoredEvaluation

    sample_result = PolicyEvaluation(
        PolicyHarness("terminus-2"), PolicyModel("m"), RolloutScores.by_task(["task-1"], [RolloutScore(0.5)])
    )

    def make_eval(
        eval_id: str,
        created_at: float,
        *,
        state: str = "queued",
        stop_reason: str | None = None,
    ) -> StoredEvaluation:
        ended = state in ("finished", "failed")
        return StoredEvaluation(
            evaluation_id=eval_id,
            owner="evaluations-queue",
            request=ArtifactEvaluationRequest(
                artifact_id=f"art:{eval_id}",
                component="model",
                harness={"name": "terminus-2"},
                model=None,
                task_names=(),
                rollouts_per_task=1,
                sandbox="docker",
            ),
            state=state,  # type: ignore[arg-type]
            created_at=created_at,
            finished_at=created_at + 1.0 if ended else None,
            result=sample_result if state == "finished" else None,
            error="cancelled" if state == "failed" else None,
            stop_reason=stop_reason,
        )

    # 1. With supersede_older=False, terminal IDs are pruned while active IDs remain tracked.
    ended = make_eval("ended-auto", 1.0, state="finished")
    active_old = make_eval("active-auto", 2.0, state="running")
    newest = make_eval("new", 300.0, state="queued")
    by_id: dict[str, StoredEvaluation] = {
        ended.evaluation_id: ended,
        active_old.evaluation_id: active_old,
        newest.evaluation_id: newest,
    }
    for i in range(205):
        manual = make_eval(f"manual-{i}", 10.0 + i, state="running")
        by_id[manual.evaluation_id] = manual

    class EvalStore:
        def read(self, evaluation_id: str) -> StoredEvaluation | None:
            return by_id.get(evaluation_id)

        def active(self) -> tuple[StoredEvaluation, ...]:
            return tuple(item for item in by_id.values() if item.state in ("queued", "running"))

        def read_for_list(self, evaluation_ids) -> tuple[StoredEvaluation, ...]:
            return tuple(by_id[eid] for eid in evaluation_ids if eid in by_id)

    class Current:
        store = SimpleNamespace(evaluations=EvalStore())

        artifact_catalog = SimpleNamespace(
            artifact_rows=lambda: (
                {"artifact_id": "art:new", "snapshot": SnapshotRef("storage:2", None)},
                {"artifact_id": "art:next", "snapshot": SnapshotRef("storage:3", None)},
            )
        )

    supersede = False

    class Queue:
        def __init__(self) -> None:
            self.cancelled_items: list[tuple[str, list[str]]] = []

        def cancel(self, queue: str, item_id: str, error: str) -> None:
            return None

        def cancel_items(self, queue: str, item_ids: list[str], error: str) -> None:
            self.cancelled_items.append((queue, list(item_ids)))

    queue = Queue()

    class Dispatcher:
        def __init__(self) -> None:
            self.queue = queue
            self.settings = SimpleNamespace(
                stored_settings=lambda scenario: SimpleNamespace(
                    artifact_evaluation=ArtifactEvaluationSettings(
                        component="model", harness={"name": "terminus-2"}, supersede_older=supersede
                    ).to_json()
                )
            )

        @contextlib.contextmanager
        def locked_scenario(self, scenario: str) -> Iterator[Current]:
            yield Current()

    evaluations = ArtifactEvaluations(Dispatcher())  # type: ignore[arg-type]
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"ended-auto", "active-auto"}
    monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: newest)
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert evaluations.automatic.automatic_evaluations[("s", "model")] == {"active-auto", "new"}

    # 2. With >200 newer manual runs, supersede_older=True still cancels active-auto.
    # Simulate cancel failing after marking active-auto as failed/cancelled.
    supersede = True
    next_eval = make_eval("next", 301.0, state="queued")
    by_id[next_eval.evaluation_id] = next_eval

    def partial_cancel(scenario: str, eval_id: str) -> None:
        if eval_id == "active-auto":
            by_id[eval_id] = make_eval(eval_id, 2.0, state="failed", stop_reason="cancelled")
            raise RuntimeError("cancel_items failed mid-way")

    monkeypatch.setattr(evaluations, "cancel", partial_cancel)
    monkeypatch.setattr(evaluations.results, "rollouts", lambda eid, s, payload=False: (SimpleNamespace(id="r1"),))
    monkeypatch.setattr(evaluations.results, "templates", lambda eid, s, payload=False: {})
    monkeypatch.setattr(evaluations.results, "clear_wait_marks", lambda s, eid, err: None)
    monkeypatch.setattr(evaluations.results, "keep_progress", lambda s, store, ended_eval: None)
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert evaluations.automatic.pending_cancel_cleanup[("s", "model")] == {"active-auto"}

    # 3. Next automatic evaluation retries remaining cleanup for failed/cancelled active-auto.
    monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: next_eval)
    monkeypatch.setattr(evaluations, "cancel", lambda scenario, eval_id: None)
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup
    assert queue.cancelled_items == [("evaluations", ["r1"])]

    # 4. Through evaluate_new, a resumed pending-cleanup run is never cancelled by the outer scan.
    by_id["new"] = make_eval("new", 300.0, state="finished")
    by_id["active-auto"] = make_eval("active-auto", 2.0, state="running")
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"active-auto"}
    evaluations.automatic.pending_cancel_cleanup[("s", "model")] = {"active-auto"}
    cancelled_calls: list[str] = []
    monkeypatch.setattr(evaluations, "cancel", lambda scenario, eval_id: cancelled_calls.append(eval_id))
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert cancelled_calls == []
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup

    # 5. With supersede_older=False, evaluate_new still retries pending cancel cleanup.
    supersede = False
    queue.cancelled_items.clear()
    by_id["active-auto"] = make_eval("active-auto", 2.0, state="failed", stop_reason="cancelled")
    evaluations.automatic.pending_cancel_cleanup[("s", "model")] = {"active-auto"}
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup
    assert queue.cancelled_items == [("evaluations", ["r1"])]

    # 6. With supersede_older=False, retiring a resumed pending-cleanup entry also drops it from automatic_evaluations.
    by_id["active-auto"] = make_eval("active-auto", 2.0, state="running")
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"active-auto"}
    evaluations.automatic.pending_cancel_cleanup[("s", "model")] = {"active-auto"}
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup
    assert "active-auto" not in evaluations.automatic.automatic_evaluations.get(("s", "model"), set())

    # 7. An unresolved cancel whose follow-up read failed stays retryable once storage recovers.
    supersede = True
    by_id["active-auto"] = make_eval("active-auto", 2.0, state="running")
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"active-auto"}
    evaluations.automatic.unresolved_cancels[("s", "model")] = {"active-auto"}
    retried_cancels: list[str] = []
    monkeypatch.setattr(evaluations, "cancel", lambda scenario, eval_id: retried_cancels.append(eval_id))
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert retried_cancels == ["active-auto"]
    assert ("s", "model") not in evaluations.automatic.unresolved_cancels

    # 8. Explicit ownership release (resume/retry) drops the ID from all tracking sets and stops cancellation.
    by_id["active-auto"] = make_eval("active-auto", 2.0, state="running")
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"active-auto"}
    evaluations.automatic.pending_cancel_cleanup[("s", "model")] = {"active-auto"}
    evaluations.automatic.unresolved_cancels[("s", "model")] = {"active-auto"}
    evaluations.automatic.release_automatic_ownership("s", "model", "active-auto")
    assert "active-auto" not in evaluations.automatic.automatic_evaluations.get(("s", "model"), set())
    assert "active-auto" not in evaluations.automatic.pending_cancel_cleanup.get(("s", "model"), set())
    assert "active-auto" not in evaluations.automatic.unresolved_cancels.get(("s", "model"), set())
    retried_cancels.clear()
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert retried_cancels == []

    # 9. Prune/supersede failures after accept() still return the accepted evaluation.
    supersede = False
    monkeypatch.setattr(
        evaluations.automatic, "prune_automatic_evaluations", lambda s, c: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3")) is next_eval
    supersede = True
    monkeypatch.setattr(
        evaluations.automatic, "supersede_older_automatic", lambda s, a: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3")) is next_eval


@pytest.mark.unit
def test_supersede_does_not_restore_released_automatic_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.core.evaluation import ArtifactEvaluationRequest
    from reef.storage.scenario.evaluations import StoredEvaluation

    def make_eval(eval_id: str, created_at: float, *, state: str) -> StoredEvaluation:
        return StoredEvaluation(
            evaluation_id=eval_id,
            owner="evaluations-queue",
            request=ArtifactEvaluationRequest(
                artifact_id=f"art:{eval_id}",
                component="model",
                harness={"name": "terminus-2"},
                model=None,
                task_names=(),
                rollouts_per_task=1,
                sandbox="docker",
            ),
            state=state,  # type: ignore[arg-type]
            created_at=created_at,
            finished_at=None,
            result=None,
            error=None,
            stop_reason=None,
        )

    released_active = make_eval("released-active", 1.0, state="running")
    released_failing = make_eval("released-failing", 2.0, state="queued")
    untracked_failing = make_eval("untracked-failing", 3.0, state="queued")
    newest = make_eval("new", 10.0, state="queued")
    by_id = {
        released_active.evaluation_id: released_active,
        released_failing.evaluation_id: released_failing,
        untracked_failing.evaluation_id: untracked_failing,
        newest.evaluation_id: newest,
    }

    class EvalStore:
        def read(self, evaluation_id: str) -> StoredEvaluation | None:
            return by_id.get(evaluation_id)

        def active(self) -> tuple[StoredEvaluation, ...]:
            return tuple(by_id.values())

    class Current:
        store = SimpleNamespace(evaluations=EvalStore())

    class Dispatcher:
        queue = SimpleNamespace()

        @contextlib.contextmanager
        def locked_scenario(self, scenario: str) -> Iterator[Current]:
            yield Current()

    evaluations = ArtifactEvaluations(Dispatcher())  # type: ignore[arg-type]
    key = ("s", "model")
    evaluations.automatic.automatic_evaluations[key] = {"released-active", "released-failing", "new"}

    def release_during_cleanup(scenario: str, component: str) -> tuple[set[str], set[str]]:
        evaluations.automatic.release_automatic_ownership(scenario, component, "released-active")
        return set(), set()

    def cancel_with_release_and_failure(scenario: str, eval_id: str) -> None:
        if eval_id == "released-failing":
            evaluations.automatic.release_automatic_ownership(scenario, "model", eval_id)
            raise RuntimeError("cancel failed after release")
        if eval_id == "untracked-failing":
            raise RuntimeError("cancel failed for untracked queued run")
        raise AssertionError(f"unexpected cancel for {eval_id}")

    monkeypatch.setattr(evaluations.automatic, "retry_pending_cancel_cleanup", release_during_cleanup)
    monkeypatch.setattr(evaluations, "cancel", cancel_with_release_and_failure)

    evaluations.automatic.supersede_older_automatic("s", newest)

    assert evaluations.automatic.automatic_evaluations[key] == {"new", "untracked-failing"}
