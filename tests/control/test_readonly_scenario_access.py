"""Read-only ScenarioAccess.artifacts and evaluations skip loading scenarios."""

from __future__ import annotations

import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.coordination import memory_coordination
from tests.support.trajectory_uploads import upload_live

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.admission import ScenarioLimits
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import ScenarioNotFoundError
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, rollout_item_id
from reef.core.work.queue import NewWork
from reef.data.worker import ArtifactCopy
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def build_dispatcher(tmp_path: Path, *, max_loaded_scenarios: int = 1):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(tmp_path / "data", task_files)
    storage = SQLiteScenarioStorage(tmp_path / "records", task_files=task_files, data=data)
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        local_artifact_dir=tmp_path / "staged",
        live=replace(upload_live(), data_store=data),
        scenario_storage=storage,
        scenario_admission=ScenarioLimits(max_loaded_scenarios=max_loaded_scenarios),
        coordination=memory_coordination(),
    ).start()


def test_artifact_copy_and_sweep_do_not_load_unloaded_scenarios_at_limit(tmp_path: Path, monkeypatch) -> None:
    dispatcher = build_dispatcher(tmp_path, max_loaded_scenarios=1)
    try:
        registry = dispatcher.lifecycle.registry
        access = dispatcher.lifecycle.access
        queue = dispatcher.coordination.work_queue
        store = dispatcher.data.store
        assert store is not None

        dispatcher.lifecycle.create_scenario("unloaded", owner="acme")
        with access.locked("unloaded") as current:
            loaded_rows = current.artifact_catalog.artifact_rows()
            expected_id = loaded_rows[0]["artifact_id"]
        unloaded = registry.unload("unloaded")
        assert unloaded is not None
        unloaded.close()
        # Fill the single load slot with another scenario.
        dispatcher.lifecycle.create_scenario("resident", owner="acme")
        assert registry.get_optional("unloaded") is None
        assert registry.get_optional("resident") is not None

        load_slots: list[str] = []
        original_take = ScenarioRegistry.take_load_slot

        def count_slot(self: ScenarioRegistry, scenario: str) -> None:
            load_slots.append(scenario)
            original_take(self, scenario)

        monkeypatch.setattr(ScenarioRegistry, "take_load_slot", count_slot)

        copied = ArtifactCopy(access, dispatcher.data, None).copy("unloaded")
        assert copied == 1
        assert load_slots == []
        assert registry.get_optional("unloaded") is None
        assert registry.get_optional("resident") is not None
        item = store.read("acme", f"unloaded/{expected_id}")
        assert item is not None
        assert item.metadata["origin"] == {"scenario": "unloaded", "artifact_id": expected_id}

        # Seed a running evaluation and an old finished rollout item for the unloaded scenario.
        request = ArtifactEvaluationRequest("a", "harness", harness={"name": "terminus-2"})
        with closing(dispatcher.storage.open("unloaded")) as session:
            session.evaluations.create(
                evaluation_id="eval-keep",
                owner="o",
                request=request,
                created_at=time.time(),
                state="running",
            )
            session.evaluations.create(
                evaluation_id="eval-drop",
                owner="o",
                request=request,
                created_at=time.time() - 10.0,
                state="running",
            )
            session.evaluations.fail("eval-drop", error="old", finished_at=time.time() - 10.0)
        keep_item = rollout_item_id("eval-keep", 0, 0)
        drop_item = rollout_item_id("eval-drop", 0, 0)
        for item_id in (keep_item, drop_item):
            queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "unloaded", EVALUATION_ROLLOUT_KIND, {}))
            queue.cancel(EVALUATIONS_QUEUE, item_id, "ended")
        time.sleep(0.05)

        sweeper = EndedWorkSweeper(queue, dispatcher.backend_factory, retention_seconds=0.01, scenarios=access)
        kept = sweeper.kept_evaluation_items(queue.current_time() - 0.01)
        assert kept[EVALUATIONS_QUEUE] == [keep_item]
        assert load_slots == []
        assert registry.get_optional("unloaded") is None
        assert registry.get_optional("resident") is not None
    finally:
        dispatcher.close()


def test_readonly_access_raises_for_unknown_scenario(tmp_path: Path) -> None:
    dispatcher = build_dispatcher(tmp_path, max_loaded_scenarios=2)
    try:
        with pytest.raises(ScenarioNotFoundError), dispatcher.lifecycle.access.artifacts("missing"):
            pass
        with pytest.raises(ScenarioNotFoundError), dispatcher.lifecycle.access.evaluations("missing"):
            pass
    finally:
        dispatcher.close()


def test_follower_reuses_current_instance_and_reads_stores_when_behind(tmp_path: Path, monkeypatch) -> None:
    dispatcher = build_dispatcher(tmp_path, max_loaded_scenarios=2)
    try:
        registry = dispatcher.lifecycle.registry
        dispatcher.lifecycle.create_scenario("s", owner="acme")
        follower = ScenarioAccess(registry, runs_control=False)
        current = registry.require("s")
        expected_id = current.artifact_catalog.artifact_rows()[0]["artifact_id"]

        backend_calls = 0
        open_calls = 0
        original_backend = registry.factory.backend_factory
        original_open = registry.storage.open

        class CountingBackendFactory:
            def __call__(self, scenario: str):
                nonlocal backend_calls
                backend_calls += 1
                return original_backend(scenario)

            def __getattr__(self, name: str):
                return getattr(original_backend, name)

        def counted_open(scenario: str):
            nonlocal open_calls
            open_calls += 1
            return original_open(scenario)

        monkeypatch.setattr(registry.factory, "backend_factory", CountingBackendFactory())
        monkeypatch.setattr(registry.storage, "open", counted_open)
        monkeypatch.setattr(
            follower,
            "newer",
            lambda scenario: (_ for _ in ()).throw(AssertionError("artifacts() must not call newer()")),
        )

        # While current is at the newest commit, follower reuses the loaded instance.
        with follower.artifacts("s") as artifacts:
            assert [row["artifact_id"] for row in artifacts.rows()] == [expected_id]
        assert backend_calls == 0
        assert open_calls == 0

        # Append a newer commit record directly to the store so the loaded instance falls behind.
        import_dir = tmp_path / "import-v2"
        import_dir.mkdir()
        (import_dir / "model.txt").write_text("v2", encoding="utf-8")
        backend = original_backend("s")
        head = backend.current()
        new_ref = backend.publish(
            Artifact(head, None, local_path=import_dir, artifact_id="artifact-v2"),
            expected_parent=head,
            advance_head=False,
        )
        new_id = Artifact(new_ref, None, metadata=backend.snapshot_metadata(new_ref)).artifact_id
        with closing(original_open("s")) as session:
            session.append_commit(
                expected_commit_number=0,
                commit=CommitRecord(
                    scenario="s",
                    commit_number=1,
                    snapshot=new_ref,
                    checkpoint=True,
                    algorithm_state=None,
                    high_water_sequence=0,
                    high_water_offset=0,
                    operation="training",
                    activated=True,
                    components={current.commit_artifacts.component_names()[0]: new_id},
                ),
            )

        with follower.artifacts("s") as artifacts:
            found_ids = [row["artifact_id"] for row in artifacts.rows()]
            assert new_id in found_ids
            resolved, artifact = artifacts.resolve_artifact(new_id, artifacts.component_names[0])
            assert resolved.artifact_id == new_id
            assert artifact.ref == new_ref
        assert backend_calls > 0
        assert open_calls > 0
    finally:
        dispatcher.close()


def test_readonly_artifacts_handles_commit_ahead_of_backend_head(tmp_path: Path) -> None:
    dispatcher = build_dispatcher(tmp_path, max_loaded_scenarios=2)
    try:
        registry = dispatcher.lifecycle.registry
        access = dispatcher.lifecycle.access
        dispatcher.lifecycle.create_scenario("s", owner="acme")
        backend = registry.factory.backend_factory("s")
        head = backend.current()

        import_dir = tmp_path / "import-ahead"
        import_dir.mkdir()
        (import_dir / "model.txt").write_text("ahead", encoding="utf-8")
        new_ref = backend.publish(
            Artifact(head, None, local_path=import_dir, artifact_id="artifact-v2"),
            expected_parent=head,
            advance_head=False,
        )
        new_id = Artifact(new_ref, None, metadata=backend.snapshot_metadata(new_ref)).artifact_id
        component_name = registry.require("s").commit_artifacts.component_names()[0]
        with closing(registry.storage.open("s")) as session:
            session.append_commit(
                expected_commit_number=0,
                commit=CommitRecord(
                    scenario="s",
                    commit_number=1,
                    snapshot=new_ref,
                    checkpoint=True,
                    algorithm_state=None,
                    high_water_sequence=0,
                    high_water_offset=0,
                    operation="training",
                    activated=True,
                    components={component_name: new_id},
                ),
            )
        unloaded = registry.unload("s")
        assert unloaded is not None
        unloaded.close()

        with access.artifacts("s") as artifacts:
            rows = artifacts.rows()
            assert new_id in [row["artifact_id"] for row in rows]
            resolved, artifact = artifacts.resolve_artifact(new_id, artifacts.component_names[0])
            assert resolved.artifact_id == new_id
            assert artifact.ref == new_ref
        assert registry.get_optional("s") is None
    finally:
        dispatcher.close()
