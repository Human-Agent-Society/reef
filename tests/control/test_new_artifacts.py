"""Each commit that publishes a checkpoint reports its new artifacts, which control evaluates automatically."""

import contextlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations
from reef.control.evaluations.automatic import AutomaticEvaluations, NewArtifact, NewArtifacts
from reef.control.evaluations.reruns import AutomaticOwnership
from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest, ArtifactEvaluationSettings
from reef.core.snapshot import SnapshotRef
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.scenario.automatic import PENDING_EVALUATIONS
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import EvaluationRecipeCall, EvaluationStore, StoredEvaluation
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

FINISHED_RESULT = PolicyEvaluation(
    PolicyHarness("terminus-2"), PolicyModel("m"), RolloutScores.by_task(["task-1"], [RolloutScore(0.5)])
)
NEW_ARTIFACT_ROW = {"artifact_id": "art:new", "snapshot": SnapshotRef("storage:2", None)}


def stored_evaluation(
    evaluation_id: str,
    created_at: float,
    *,
    component: str = "model",
    state: str = "queued",
    recipe_call: EvaluationRecipeCall | None = None,
    stop_reason: str | None = None,
) -> StoredEvaluation:
    """The evaluation ``evaluation_id`` of artifact ``art:<evaluation_id>``, made at ``created_at``.

    A finished or failed evaluation ends one second later. A finished one has ``FINISHED_RESULT``, and a failed one
    has the error ``cancelled``.
    """
    ended = state in ("finished", "failed")
    return StoredEvaluation(
        evaluation_id=evaluation_id,
        owner="evaluations-queue",
        request=ArtifactEvaluationRequest(
            artifact_id=f"art:{evaluation_id}",
            component=component,
            harness={"name": "terminus-2"},
            model=None,
            task_names=(),
            rollouts_per_task=1,
            sandbox="docker",
        ),
        state=state,  # type: ignore[arg-type]
        created_at=created_at,
        finished_at=created_at + 1.0 if ended else None,
        result=FINISHED_RESULT if state == "finished" else None,
        error="cancelled" if state == "failed" else None,
        stop_reason=stop_reason,
        recipe_call=recipe_call,
    )


def automatic_settings(supersede_older: bool) -> dict[str, object]:
    """The stored settings of automatic evaluations of component ``model`` with the harness ``terminus-2``."""
    return ArtifactEvaluationSettings(
        component="model", harness={"name": "terminus-2"}, supersede_older=supersede_older
    ).to_json()


class StubEvaluationStore:
    """The evaluation store of one scenario. ``by_id`` maps each evaluation ID to its stored evaluation; a test
    changes it to change what the store reads."""

    def __init__(self, by_id: dict[str, StoredEvaluation]) -> None:
        self.by_id = by_id

    def read(self, evaluation_id: str) -> StoredEvaluation | None:
        return self.by_id.get(evaluation_id)

    def newest(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        return tuple(sorted(self.by_id.values(), key=lambda item: item.created_at, reverse=True))[:limit]

    def active(self) -> tuple[StoredEvaluation, ...]:
        return tuple(item for item in self.by_id.values() if item.state in ("queued", "running"))

    def read_for_list(self, evaluation_ids) -> tuple[StoredEvaluation, ...]:
        return tuple(self.by_id[evaluation_id] for evaluation_id in evaluation_ids if evaluation_id in self.by_id)


def evaluation_store(*evaluations: StoredEvaluation) -> StubEvaluationStore:
    return StubEvaluationStore({item.evaluation_id: item for item in evaluations})


class LockedScenario:
    """The evaluation store and artifact catalog of the scenario under test."""

    def __init__(
        self, evaluations: EvaluationStore | StubEvaluationStore | None = None, artifact_rows: tuple[dict, ...] = ()
    ) -> None:
        states = SimpleNamespace(open=lambda name: SimpleNamespace(state_document=lambda key: None))
        self.store = SimpleNamespace(evaluations=evaluations, states=states)
        self.artifact_catalog = SimpleNamespace(artifact_rows=lambda: artifact_rows)


@pytest.fixture
def evaluation_scenario(idle_dispatcher, monkeypatch):
    """Bind the scenario and its stored settings to a dispatcher without starting its workers."""

    def bind(scenario: LockedScenario, evaluation_settings: object = None, queue: object = None):
        settings = SimpleNamespace(artifact_evaluation=evaluation_settings)
        monkeypatch.setattr(idle_dispatcher.lifecycle.registry, "require", lambda name: scenario)
        monkeypatch.setattr(idle_dispatcher.storage, "read_settings", lambda name: settings)
        if queue is not None:
            monkeypatch.setattr(idle_dispatcher.evaluation_reads, "queue", queue)
        return assemble_evaluations(idle_dispatcher), settings

    return bind


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.lists(st.sampled_from(["publish", "keep", "activate", "train_from", "candidate"]), min_size=1, max_size=10))
@example(["publish", "keep", "activate", "train_from", "candidate"])
@example(["publish", "candidate", "publish", "activate", "publish"])
def test_observer_reports_only_new_shared_checkpoints_in_sql_commit_order(actions):
    observer = NewArtifacts()
    with (
        TemporaryDirectory() as root,
        contextlib.closing(SQLiteScenarioStorage(Path(root), observers=(observer,))) as storage,
        contextlib.closing(storage.open("s")) as session,
    ):
        head = SnapshotRef("a0", None)
        expected = []
        for number, action in enumerate(actions, 1):
            common = {"commit_number": number, "high_water_sequence": 0, "high_water_offset": 0, "scenario": "s"}
            revision = f"a{number}"
            if action == "activate":
                commit = CommitRecord(
                    snapshot=SnapshotRef(revision, head.revision),
                    algorithm_state=None,
                    checkpoint=False,
                    operation=action,
                    component="harness",
                    components={"harness": "c1", "weights": "c0"},
                    **common,
                )
            elif action == "train_from":
                commit = CommitRecord(
                    snapshot=head, algorithm_state=None, checkpoint=False, operation=action, **common
                )
            elif action == "keep":
                commit = CommitRecord(snapshot=head, algorithm_state={}, checkpoint=False, **common)
            else:
                candidate = action == "candidate"
                snapshot = SnapshotRef(revision, head.revision if number > 1 else None)
                commit = CommitRecord(
                    snapshot=snapshot,
                    algorithm_state={},
                    checkpoint=True,
                    selection=ArtifactSelection({"model": revision}),
                    isolated=candidate,
                    train_from=head.revision if candidate else None,
                    **common,
                )
                if not candidate:
                    head = snapshot
                    expected.append(NewArtifact("s", revision, None, revision, number))
            session.append_commit(expected_commit_number=number - 1, commit=commit)
            if action == "candidate":
                assert session.history()[-1].isolated and not commit.sets_training_start
        assert [observer.queue.get_nowait() for _ in expected] == expected and observer.queue.empty()
    assert observer.queue.get_nowait() is None and observer.queue.empty()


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
    assert [observer.queue.get_nowait() for _ in expected] == [replace(item, commit_number=1) for item in expected]
    assert observer.queue.empty()


def test_automatic_evaluation_skips_a_component_that_an_earlier_commit_made(evaluation_scenario, monkeypatch) -> None:
    catalog = (
        {"artifact_id": "artifact:new", "snapshot": SnapshotRef("storage:2", "storage:1")},
        {"artifact_id": "artifact:carried", "snapshot": SnapshotRef("storage:1", None)},
    )

    settings = ArtifactEvaluationSettings(harness={"name": "terminus-2"})
    evaluations, _ = evaluation_scenario(LockedScenario(artifact_rows=catalog), settings.to_json())
    accepted: list[str] = []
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
def test_evaluate_new_supersedes_only_older_automatic_same_component(
    evaluation_scenario, tmp_path, monkeypatch, supersede_older: bool
) -> None:
    with (
        contextlib.closing(SQLiteScenarioStorage(tmp_path / "records")) as storage,
        contextlib.closing(SQLiteCoordinationDatabase(None)) as database,
    ):
        store = storage.open("s").evaluations
        for item in (
            stored_evaluation("old-q", 1.0),
            stored_evaluation("old-run-auto", 2.0, state="running"),
            stored_evaluation("old-run-manual", 3.0, state="running"),
            stored_evaluation("old-recipe", 4.0, recipe_call=EvaluationRecipeCall("trainer", "call-1")),
            stored_evaluation("old-other", 5.0, component="harness"),
            stored_evaluation("new", 10.0),
        ):
            store.create(
                evaluation_id=item.evaluation_id,
                owner=item.owner,
                request=item.request,
                created_at=item.created_at,
                state=item.state,
                recipe_call=item.recipe_call,
            )
        evaluations, _ = evaluation_scenario(
            LockedScenario(store, (NEW_ARTIFACT_ROW,)), automatic_settings(supersede_older), SQLWorkQueue(database)
        )
        evaluations.automatic.automatic_evaluations[("s", "model")] = {"old-run-auto"}
        newest = store.read("new")
        assert newest is not None
        monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: newest)

        assert evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2")) == newest
        cancelled = {item.evaluation_id for item in store.newest() if item.stop_reason == "cancelled"}
        assert cancelled == ({"old-run-auto", "old-q"} if supersede_older else set())
        assert len(store.active()) == 6 - len(cancelled)


def test_evaluate_new_does_not_cancel_older_when_accept_fails(evaluation_scenario, monkeypatch) -> None:
    evaluations, _ = evaluation_scenario(LockedScenario(artifact_rows=(NEW_ARTIFACT_ROW,)), automatic_settings(True))
    cancelled: list[str] = []
    monkeypatch.setattr(
        evaluations.results.cleanup, "cancel_active", lambda scenario, store, eval_id: cancelled.append(eval_id)
    )

    def fail_accept(*args, **kwargs):
        raise ValueError("invalid request")

    monkeypatch.setattr(evaluations.admission, "accept", fail_accept)
    with pytest.raises(ValueError, match="invalid request"):
        evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert cancelled == []


def test_evaluate_new_continues_cancelling_when_one_cancel_fails(evaluation_scenario, monkeypatch) -> None:
    old_1, old_2, newest = (
        stored_evaluation("old-1", 1.0),
        stored_evaluation("old-2", 2.0),
        stored_evaluation("new", 3.0),
    )

    store = evaluation_store(newest, old_2, old_1)
    evaluations, _ = evaluation_scenario(LockedScenario(store, (NEW_ARTIFACT_ROW,)), automatic_settings(True))
    monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: newest)
    attempted: list[str] = []

    def flaky_cancel(scenario: str, store: StubEvaluationStore, eval_id: str) -> None:
        attempted.append(eval_id)
        if eval_id == "old-2":
            raise RuntimeError("transient cancel failure")

    monkeypatch.setattr(evaluations.results.cleanup, "cancel_active", flaky_cancel)
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert attempted == ["old-2", "old-1"]
    assert evaluations.automatic.automatic_evaluations[("s", "model")] == {"new", "old-2"}
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup


def test_supersede_prunes_disabled_discovers_beyond_200_and_retries_partial_cancel_cleanup(
    evaluation_scenario, monkeypatch
) -> None:
    # 1. With supersede_older=False, terminal IDs are pruned while active IDs remain tracked.
    ended = stored_evaluation("ended-auto", 1.0, state="finished")
    active_old = stored_evaluation("active-auto", 2.0, state="running")
    newest = stored_evaluation("new", 300.0, state="queued")
    by_id: dict[str, StoredEvaluation] = {
        ended.evaluation_id: ended,
        active_old.evaluation_id: active_old,
        newest.evaluation_id: newest,
    }
    for i in range(205):
        manual = stored_evaluation(f"manual-{i}", 10.0 + i, state="running")
        by_id[manual.evaluation_id] = manual

    class Queue:
        def __init__(self) -> None:
            self.cancelled_items: list[tuple[str, list[str]]] = []

        def cancel(self, queue: str, item_id: str, error: str) -> None:
            return None

        def cancel_items(self, queue: str, item_ids: list[str], error: str) -> None:
            self.cancelled_items.append((queue, list(item_ids)))

    queue = Queue()

    artifact_rows = (NEW_ARTIFACT_ROW, {"artifact_id": "art:next", "snapshot": SnapshotRef("storage:3", None)})
    evaluations, settings = evaluation_scenario(
        LockedScenario(StubEvaluationStore(by_id), artifact_rows), automatic_settings(False), queue
    )
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"ended-auto", "active-auto"}
    monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: newest)
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert evaluations.automatic.automatic_evaluations[("s", "model")] == {"active-auto", "new"}

    # 2. With >200 newer manual runs, supersede_older=True still cancels active-auto.
    # Simulate cancel failing after marking active-auto as failed/cancelled.
    settings.artifact_evaluation = automatic_settings(True)
    next_eval = stored_evaluation("next", 301.0, state="queued")
    by_id[next_eval.evaluation_id] = next_eval

    def partial_cancel(scenario: str, store: StubEvaluationStore, eval_id: str) -> None:
        if eval_id == "active-auto":
            by_id[eval_id] = stored_evaluation(eval_id, 2.0, state="failed", stop_reason="cancelled")
            raise RuntimeError("cancel_items failed mid-way")

    monkeypatch.setattr(evaluations.results.cleanup, "cancel_active", partial_cancel)
    monkeypatch.setattr(evaluations.reads, "rollouts", lambda eid, s, payload=False: (SimpleNamespace(id="r1"),))
    monkeypatch.setattr(evaluations.reads, "templates", lambda eid, s, payload=False: {})
    monkeypatch.setattr(evaluations.results.cleanup, "clear_wait_marks", lambda s, eid, err: ())
    monkeypatch.setattr(
        evaluations.results.cleanup,
        "keep_progress",
        lambda s, store, ended_eval, *, items=None, only_if_missing=False: None,
    )
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:new", "model", "storage:2"))
    assert evaluations.automatic.pending_cancel_cleanup[("s", "model")] == {"active-auto"}

    # 3. Next automatic evaluation retries remaining cleanup for failed/cancelled active-auto.
    monkeypatch.setattr(evaluations.admission, "accept", lambda scenario, artifact_id, settings, state: next_eval)
    monkeypatch.setattr(evaluations.results.cleanup, "cancel_active", lambda scenario, store, eval_id: None)
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup
    assert queue.cancelled_items == [("evaluations", ["r1"])]

    # 4. Through evaluate_new, a resumed pending-cleanup run is never cancelled by the outer scan.
    by_id["new"] = stored_evaluation("new", 300.0, state="finished")
    by_id["active-auto"] = stored_evaluation("active-auto", 2.0, state="running")
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"active-auto"}
    evaluations.automatic.pending_cancel_cleanup[("s", "model")] = {"active-auto"}
    cancelled_calls: list[str] = []
    monkeypatch.setattr(
        evaluations.results.cleanup, "cancel_active", lambda scenario, store, eval_id: cancelled_calls.append(eval_id)
    )
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert cancelled_calls == []
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup

    # 5. With supersede_older=False, evaluate_new still retries pending cancel cleanup.
    settings.artifact_evaluation = automatic_settings(False)
    queue.cancelled_items.clear()
    by_id["active-auto"] = stored_evaluation("active-auto", 2.0, state="failed", stop_reason="cancelled")
    evaluations.automatic.pending_cancel_cleanup[("s", "model")] = {"active-auto"}
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup
    assert queue.cancelled_items == [("evaluations", ["r1"])]

    # 6. With supersede_older=False, retiring a resumed pending-cleanup entry also drops it from automatic_evaluations.
    by_id["active-auto"] = stored_evaluation("active-auto", 2.0, state="running")
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"active-auto"}
    evaluations.automatic.pending_cancel_cleanup[("s", "model")] = {"active-auto"}
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert ("s", "model") not in evaluations.automatic.pending_cancel_cleanup
    assert "active-auto" not in evaluations.automatic.automatic_evaluations.get(("s", "model"), set())

    # 7. An unresolved cancel whose follow-up read failed stays retryable once storage recovers.
    settings.artifact_evaluation = automatic_settings(True)
    by_id["active-auto"] = stored_evaluation("active-auto", 2.0, state="running")
    evaluations.automatic.automatic_evaluations[("s", "model")] = {"active-auto"}
    evaluations.automatic.unresolved_cancels[("s", "model")] = {"active-auto"}
    retried_cancels: list[str] = []
    monkeypatch.setattr(
        evaluations.results.cleanup, "cancel_active", lambda scenario, store, eval_id: retried_cancels.append(eval_id)
    )
    evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3"))
    assert retried_cancels == ["active-auto"]
    assert ("s", "model") not in evaluations.automatic.unresolved_cancels

    # 8. Explicit ownership release (resume/retry) drops the ID from all tracking sets and stops cancellation.
    by_id["active-auto"] = stored_evaluation("active-auto", 2.0, state="running")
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
    settings.artifact_evaluation = automatic_settings(False)
    monkeypatch.setattr(
        evaluations.automatic, "prune_automatic_evaluations", lambda s, c: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3")) is next_eval
    settings.artifact_evaluation = automatic_settings(True)
    monkeypatch.setattr(
        evaluations.automatic, "supersede_older_automatic", lambda s, a: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert evaluations.automatic.evaluate_new(NewArtifact("s", "art:next", "model", "storage:3")) is next_eval


@pytest.mark.property
def test_superseding_cannot_restore_released_ownership_or_drop_a_concurrent_addition(evaluation_scenario, monkeypatch):
    @settings(deadline=None, max_examples=10)
    @given(st.permutations(["released-active", "released-failing", "untracked-failing", "new"]), st.booleans())
    @example(["released-active", "released-failing", "untracked-failing", "new"], False)
    def check(order, add):
        store = evaluation_store(
            *(
                stored_evaluation(
                    name, 10.0 if name == "new" else 1.0, state="running" if name == "released-active" else "queued"
                )
                for name in order
            )
        )
        evaluations, _ = evaluation_scenario(LockedScenario(store))
        key = ("s", "model")
        auto = evaluations.automatic
        auto.automatic_evaluations[key] = {"released-active", "released-failing", "new"}
        cancelled = []

        def cleanup(scenario, component):
            auto.release_automatic_ownership(scenario, component, "released-active")
            if add:
                auto.automatic_evaluations[key].add("concurrent")
            return set(), set()

        def cancel(scenario, store, eval_id):
            cancelled.append(eval_id)
            if eval_id == "released-failing":
                auto.release_automatic_ownership(scenario, "model", eval_id)
            raise RuntimeError("cancel failed")

        monkeypatch.setattr(auto, "retry_pending_cancel_cleanup", cleanup)
        monkeypatch.setattr(evaluations.results.cleanup, "cancel_active", cancel)
        auto.supersede_older_automatic("s", store.read("new"))
        assert sorted(cancelled) == ["released-failing", "untracked-failing"]
        assert auto.automatic_evaluations[key] == ({"new", "untracked-failing"} | ({"concurrent"} if add else set()))
        assert not auto.pending_cancel_cleanup.get(key) and not auto.unresolved_cancels.get(key)

    check()


@pytest.mark.integration
@settings(deadline=None, max_examples=6)
@given(repeats=st.integers(1, 6), copies=st.integers(1, 3))
def test_publication_and_the_pending_evaluation_commit_and_roll_back_together(repeats, copies):
    with TemporaryDirectory() as directory, contextlib.closing(SQLiteScenarioStorage(Path(directory))) as storage:
        configured = {"harness": {"name": "terminus-2"}, "rollouts_per_task": repeats}
        storage.write_settings("s", ScenarioSettings(artifact_evaluation=configured))
        commit = CommitRecord(
            scenario="s",
            commit_number=1,
            snapshot=SnapshotRef("rev", None),
            selection=ArtifactSelection({"weights": "a1"}),
            checkpoint=True,
            algorithm_state={},
            high_water_sequence=0,
            high_water_offset=0,
        )
        with contextlib.closing(storage.open("s")) as session:
            with pytest.raises(OSError, match="before commit"), session.commit_history.locked():
                session.commit_history.append(commit)
                raise OSError("before commit")
            assert not session.history()
            assert not session.states.open(PENDING_EVALUATIONS).state_document_keys()
            for _ in range(copies):
                session.append_commit(expected_commit_number=0, commit=commit)
        storage.write_settings("s", ScenarioSettings())
        with storage.state_reads("s") as states:
            journal = states.open(PENDING_EVALUATIONS)
            [document] = journal.state_documents().values()
        assert json.loads(document)["settings"] == configured
        assert NewArtifact(**json.loads(document)["new"]) == NewArtifact("s", "a1", None, "rev", 1)


@pytest.mark.integration
@settings(deadline=None, max_examples=6)
@given(commit_number=st.integers(1, 100), retries=st.integers(0, 3), local=st.booleans())
def test_lazy_checkpoint_recovery_wakes_the_automatic_reader_once(commit_number, retries, local):
    observer = NewArtifacts()
    with (
        TemporaryDirectory() as directory,
        contextlib.closing(SQLiteScenarioStorage(Path(directory), observers=(observer,))) as storage,
    ):
        storage.write_settings("s", ScenarioSettings(artifact_evaluation=automatic_settings(True)))
        commit = CommitRecord(
            scenario="s",
            commit_number=commit_number,
            snapshot=SnapshotRef("rev", None),
            selection=ArtifactSelection({"model": "a1"}),
            checkpoint=True,
            algorithm_state={},
            high_water_sequence=0,
            high_water_offset=0,
        )
        with contextlib.closing(storage.open("s")) as session:
            if local:
                commit = replace(commit, selection=None)
            for _ in range(retries + 1):
                assert session.recover(checkpoint=commit) == commit
            if local:
                assert observer.queue.empty()
                assert not session.states.open(PENDING_EVALUATIONS).state_document_keys()
                return
            new = observer.queue.get_nowait()
            assert new == NewArtifact("s", "a1", None, "rev", commit_number)
            assert observer.queue.empty()
            assert session.states.open(PENDING_EVALUATIONS).state_document_keys() == (new.key,)


def test_automatic_recovery_retries_only_unread_scenarios_and_keeps_live_commits_in_order(
    idle_dispatcher, tmp_path, monkeypatch
):
    from reef.control.evaluations import automatic

    monkeypatch.setattr(automatic, "MODEL_RETRY_SECONDS", 0.0)
    reader = assemble_evaluations(idle_dispatcher).automatic
    registry = reader.access.registry
    monkeypatch.setattr(registry.directory, "has", lambda name: True)
    monkeypatch.setattr(registry.directory, "names", lambda: ("delayed", "ready"))
    observer = NewArtifacts()
    calls = []
    delivered = []
    with contextlib.closing(SQLiteScenarioStorage(tmp_path / "scenarios")) as storage:
        monkeypatch.setattr(registry, "storage", storage)
        read = storage.state_reads

        @contextlib.contextmanager
        def sometimes_fails(name):
            calls.append(name)
            if name == "delayed" and calls.count(name) == 1:
                raise RuntimeError("PostgreSQL record store has been archived")
            with read(name) as states:
                yield states

        monkeypatch.setattr(storage, "state_reads", sometimes_fails)
        monkeypatch.setattr(reader, "deliver", lambda new: delivered.append((new.scenario, new.commit_number)))
        for name, count in (("delayed", 2), ("ready", 1)):
            storage.write_settings(name, ScenarioSettings(artifact_evaluation=automatic_settings(True)))
            with contextlib.closing(storage.open(name)) as session:
                session.states.open(PENDING_EVALUATIONS).write_state_document(key="000", document="invalid")
                for number in range(1, count + 1):
                    commit = CommitRecord(
                        scenario=name,
                        commit_number=number,
                        snapshot=SnapshotRef(f"rev{number}", None),
                        selection=ArtifactSelection({"model": f"a{number}"}),
                        checkpoint=True,
                        algorithm_state={},
                        high_water_sequence=0,
                        high_water_offset=0,
                    )
                    session.append_commit(expected_commit_number=number - 1, commit=commit)
                if name == "delayed":
                    observer.record_committed(commit)
        observer.queue.put(NewArtifact("live", "a3", "model", "rev3", 3))
        observer.queue.put(None)
        reader.recover_and_read(observer)
    assert calls == ["delayed", "ready", "delayed"]
    assert delivered == [("ready", 1), ("delayed", 1), ("delayed", 2), ("live", 3)]


@pytest.mark.parametrize("requested", [(), ("add",)])
def test_a_missing_eval_task_keeps_later_candidates_of_the_component_waiting(idle_dispatcher, monkeypatch, requested):
    evaluations = assemble_evaluations(idle_dispatcher)
    settings = ArtifactEvaluationSettings(harness={"name": "terminus-2"})
    observer = NewArtifacts()
    tasks = {}
    delivered = []

    def deliver(new):
        if new.scenario == "import":
            tasks["add"] = "digest"
            return
        evaluations.admission.tasks.evaluated_tasks("s", requested, settings, tasks)
        delivered.append(new.artifact_id)

    monkeypatch.setattr(evaluations.automatic, "deliver", deliver)
    for name, artifact in (("s", "first"), ("s", "second"), ("import", "task"), ("s", "third")):
        observer.queue.put(NewArtifact(name, artifact, "model", "rev"))
    observer.queue.put(None)
    evaluations.automatic.read_new_artifacts(observer)
    assert delivered == ["first", "second", "third"]


@pytest.mark.integration
@settings(deadline=None, max_examples=12)
@given(outcome=st.sampled_from(["lost_reply", "rollback", "lost_notification"]), later=st.integers(0, 3))
def test_automatic_work_after_an_uncertain_commit_follows_the_journal_in_order(outcome, later):
    observer = NewArtifacts()
    with (
        TemporaryDirectory() as directory,
        contextlib.closing(SQLiteScenarioStorage(Path(directory), observers=(observer,))) as storage,
        contextlib.closing(storage.open("s")) as session,
    ):
        storage.write_settings("s", ScenarioSettings(artifact_evaluation=automatic_settings(True)))
        first = CommitRecord(
            scenario="s",
            commit_number=1,
            snapshot=SnapshotRef("first", None),
            selection=ArtifactSelection({"model": "first"}),
            checkpoint=True,
            algorithm_state={},
            high_water_sequence=0,
            high_water_offset=0,
        )
        if outcome == "lost_notification":
            # Reconciliation in a serving process can discover a commit after the startup scan.
            session.commit_history.append(first)
            assert observer.queue.empty()
            session.recover(checkpoint=None)
        else:
            locked = session.commit_history.locked

            @contextlib.contextmanager
            def uncertain_reply():
                with locked():
                    yield
                    if outcome == "rollback":
                        raise OSError("connection closed before COMMIT")
                raise OSError("connection closed after COMMIT")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(session.commit_history, "locked", uncertain_reply)
                with pytest.raises(OSError, match="COMMIT"):
                    session.append_commit(expected_commit_number=0, commit=first)
        assert not observer.queue.empty()
        expected = [] if outcome == "rollback" else ["first"]
        for index in range(later):
            name = f"later-{index}"
            commit = replace(
                first,
                commit_number=len(expected) + 1,
                snapshot=SnapshotRef(name, None),
                selection=ArtifactSelection({"model": name}),
            )
            session.append_commit(expected_commit_number=len(expected), commit=commit)
            expected.append(name)
        registry = SimpleNamespace(
            storage=storage, directory=SimpleNamespace(has=lambda name: name == "s"), lock_for=contextlib.nullcontext
        )
        access = SimpleNamespace(
            registry=registry, locked=lambda name: contextlib.nullcontext(SimpleNamespace(store=session))
        )
        reader = AutomaticEvaluations(SimpleNamespace(access=access), SimpleNamespace(ownership=AutomaticOwnership()))
        delivered = []
        complete = threading.Event()

        def accept(new, settings, start):
            delivered.append(new.artifact_id)
            if len(delivered) == len(expected):
                complete.set()

        with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(max_workers=1) as executor:
            patch.setattr(reader, "evaluate_with_settings", accept)
            # No startup scan. A lost reply must wake the reader even when no later publication arrives.
            reading = executor.submit(reader.read_new_artifacts, observer)
            try:
                if expected:
                    assert complete.wait(timeout=5)
            finally:
                observer.queue.put(None)
            reading.result(timeout=5)
        assert delivered == expected
        assert not session.states.open(PENDING_EVALUATIONS).state_document_keys()


@pytest.mark.property
@settings(deadline=None)
@given(st.integers(1, 5))
def test_automatic_reader_failure_stops_results_and_keeps_waiting_publications(count):
    from reef.control.assembly import assemble_dispatcher
    from reef.core import threads
    from tests.support.coordination import memory_coordination

    started = []

    class FailAutomaticReader(threading.Thread):
        def start(self) -> None:
            if self.name == "reef-new-artifacts":
                raise RuntimeError("cannot start automatic reader")
            super().start()
            started.append(self)

    observer = NewArtifacts()
    publications = [NewArtifact("s", f"artifact-{i}", None, str(i)) for i in range(count)]
    for publication in publications:
        observer.queue.put(publication)
    with (
        TemporaryDirectory() as directory,
        assemble_dispatcher(
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            local_artifact_dir=Path(directory) / "artifacts",
        ) as dispatcher,
        pytest.MonkeyPatch.context() as patch,
        contextlib.closing(assemble_evaluations(dispatcher, new_artifacts=observer)) as evaluations,
    ):
        with pytest.MonkeyPatch.context() as fault:
            fault.setattr(threads, "Thread", FailAutomaticReader)
            with pytest.raises(RuntimeError, match="cannot start automatic reader"):
                evaluations.open()
        (poller,) = started
        assert not poller.is_alive()
        assert evaluations.reader is None and evaluations.results.reader.thread is None

        delivered = SimpleQueue()
        patch.setattr(evaluations.automatic, "deliver", delivered.put)
        evaluations.open()
        assert [delivered.get(timeout=5) for _ in publications] == publications
    assert delivered.empty()


def test_shutdown_waits_for_the_current_automatic_delivery_and_starts_no_more(idle_dispatcher, monkeypatch):
    observer = NewArtifacts()
    evaluations = assemble_evaluations(idle_dispatcher, new_artifacts=observer)
    entered, release, joining, closed, restarted = (threading.Event() for _ in range(5))
    delivered = []
    timeouts = []

    def deliver(new):
        delivered.append(new.artifact_id)
        if new.artifact_id == "first":
            entered.set()
            release.wait(timeout=10)
        if new.artifact_id == "restarted":
            restarted.set()

    monkeypatch.setattr(evaluations.automatic, "deliver", deliver)
    monkeypatch.setattr(evaluations.results, "open", lambda: None)
    monkeypatch.setattr(evaluations.results, "close", closed.set)
    evaluations.open()
    reader = evaluations.reader
    join = reader.join

    def observed_join(timeout=None):
        timeouts.append(timeout)
        joining.set()
        join(timeout)

    monkeypatch.setattr(reader, "join", observed_join)
    with ThreadPoolExecutor(max_workers=1) as executor:
        observer.queue.put(NewArtifact("s", "first", None, "first"))
        observer.queue.put(NewArtifact("s", "second", None, "second"))
        try:
            assert entered.wait(timeout=5)
            shutdown = executor.submit(evaluations.close)
            assert joining.wait(timeout=5)
            assert evaluations.reader is reader and reader.is_alive()
            assert not closed.is_set()
            assert timeouts == [None]
        finally:
            release.set()
        shutdown.result(timeout=5)
    assert evaluations.reader is None and not reader.is_alive() and closed.is_set()
    assert delivered == ["first"]
    evaluations.open()
    try:
        observer.queue.put(NewArtifact("s", "restarted", None, "restarted"))
        assert restarted.wait(timeout=5)
    finally:
        evaluations.close()
    assert delivered == ["first", "restarted"]


def test_recovery_notice_without_a_journal_cannot_drop_waiting_publications(monkeypatch):
    from reef.control.evaluations.admission import ModelNotReadyError

    registry = SimpleNamespace(storage=SimpleNamespace(journals_automatic_evaluations=False))
    reader = AutomaticEvaluations(
        SimpleNamespace(access=SimpleNamespace(registry=registry)), SimpleNamespace(ownership=AutomaticOwnership())
    )
    observer = NewArtifacts()
    attempts = []

    def deliver(new):
        attempts.append(new.artifact_id)
        if len(attempts) == 1:
            raise ModelNotReadyError("model unavailable")

    monkeypatch.setattr(reader, "deliver", deliver)
    observer.queue.put(NewArtifact("s", "one", None, "rev"))
    observer.reconcile_commits("s")
    observer.queue.put(None)
    reader.read_new_artifacts(observer)
    assert attempts == ["one", "one"]
