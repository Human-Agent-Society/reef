"""Artifact listing, activation and new training start tests (RFC #965)."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.api.inference.served_artifacts import serving_dispatcher
from tests.support.artifact_versions import ImportingComponent, RecordingExperimentTracker, dispatcher, train
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.request_training import file_request
from tests.support.runtime_stubs import live_objects
from tests.support.serving import wait_for_serving

from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.training_starts import resume_training_starts
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.trainer import Trainer
from reef.core.training_jobs import SavedCheckpoint
from reef.inference.contracts import InferenceHandler
from reef.inference.types import InferenceArtifact
from reef.observability.base import TrainFromExperimentEvent, TrainingExperimentContext, TrainingExperimentEvent
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import SnapshotStart


class BlockingBackend(InferenceHandler):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finish = asyncio.Event()
        self.artifact_id: str | None = None

    async def inference(self, artifact: InferenceArtifact, path, payload):
        del path, payload
        self.artifact_id = artifact.artifact_id
        self.started.set()
        await self.finish.wait()
        return {"choices": [{"message": {"content": "ok"}}]}


def stored_paths(tmp_path: Path) -> set[Path]:
    """Every file and directory the repository backend stores: a new snapshot adds some."""
    return set((tmp_path / "repository").rglob("*"))


def restart(tmp_path: Path, backend_factory) -> tuple[Dispatcher, ImportingComponent]:
    """A new process on the same repository and commit storage."""
    component = ImportingComponent(tmp_path / "restarted-export")
    value = assemble_dispatcher(
        backend_factory,
        live=live_objects(component, component.inference),
        local_artifact_dir=tmp_path / "restarted-staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
    ).start()
    return value, component


@pytest.mark.unit
def test_the_settings_report_the_components_defaults_as_job_parameters(tmp_path) -> None:
    value, _, _ = dispatcher(tmp_path, job_defaults={"batch_size": 4})
    with value:
        value.lifecycle.registry.get_or_create("math")
        # What a job of each kind trains with, before the parameters of its request.
        assert value.settings.scenario_settings("math")["job_parameters"] == {
            kind: {"batch_size": 4} for kind in ("trajectory", "task")
        }


@pytest.mark.unit
def test_the_settings_report_empty_job_parameters_of_a_component_without_defaults(tmp_path) -> None:
    value, _, _ = dispatcher(tmp_path)
    with value:
        value.lifecycle.registry.get_or_create("math")
        assert value.settings.scenario_settings("math")["job_parameters"] == {"trajectory": {}, "task": {}}


@pytest.mark.unit
def test_the_status_names_each_components_active_artifact_and_training_start(tmp_path) -> None:
    """Both start at the root snapshot; training moves both, activation moves only the active one, and train-from
    moves only the training start."""
    value, _, _ = dispatcher(tmp_path)
    with value:
        scenario = value.lifecycle.registry.get_or_create("math")
        base = scenario.repository.materialize(scenario.repository.start_artifact).artifact_id
        (component,) = scenario.artifact_status()

        def artifacts() -> dict:
            return value.training_status.build()["scenarios"]["math"]["artifacts"][component]

        assert artifacts() == {"active": base, "training_start": base}
        train(value, 1)
        trained = value.artifacts.list_artifacts("math")[0]["artifact_id"]
        assert artifacts() == {"active": trained, "training_start": trained}
        value.serving.activate("math", base)
        assert artifacts() == {"active": base, "training_start": trained}
        value.artifacts.train_from("math", base)
        assert artifacts() == {"active": base, "training_start": base}


@pytest.mark.unit
def test_activate_serves_an_existing_artifact_and_writes_no_new_one(tmp_path) -> None:
    value, runtime, _ = dispatcher(tmp_path)
    with value:
        train(value, 1)
        train(value, 2)
        train(value, 3)
        scenario = value.lifecycle.registry.get_or_create("math")

        before = value.artifacts.list_artifacts("math")
        # Each job commits its submission, its checkpoint and its end; only the checkpoint is an artifact.
        assert [row["operation"] for row in before] == ["training", "training", "training", "creation"]
        assert [row["active"] for row in before] == [True, False, False, False]
        # Each snapshot made its own artifact: a training step's, and the creation's, the scenario's root snapshot.
        assert all(row["artifact_id"] and row["component"] for row in before)
        assert all(not {"release_id", "content_id", "parent_release_id"} & row.keys() for row in before)
        assert (
            before[-1]["artifact_id"]
            == scenario.repository.materialize(scenario.repository.start_artifact).artifact_id
        )
        target = before[-2]
        target_ref = scenario.artifact_snapshot(target["artifact_id"])[1]
        last_training_commit = value.training_status.build()["scenarios"]["math"]["last_training_commit"]
        checkpoint = scenario.repository.checkpoint_artifact
        stored = stored_paths(tmp_path)
        trainer_state = dict(scenario.trainer.state)
        wait_for_serving(value)
        runtime.restore_order.clear()
        served_before = len(runtime.activated)

        activated = value.serving.activate("math", target["artifact_id"])
        wait_for_serving(value)

        # The snapshot serves as it was made: its own id and bytes, no copy, no new snapshot.
        assert activated.artifact_id == target["artifact_id"]
        assert activated.component == target["component"]
        assert scenario.repository.require_current_artifact() == target_ref
        assert scenario.repository.checkpoint_artifact == checkpoint
        assert scenario.repository.backend.current() == checkpoint
        assert stored_paths(tmp_path) == stored
        assert runtime.activated[served_before:] == ["w1"]
        # Activation leaves every trainer's start alone: the component imports nothing.
        assert runtime.restore_order == ["inference"]
        assert scenario.trainer.state == trainer_state
        record = scenario.store.history()[-1]
        assert record.operation == "activate"
        assert record.snapshot == scenario.repository.require_current_artifact()
        assert record.checkpoint is False and record.algorithm_state is None and record.component is None
        after = value.artifacts.list_artifacts("math")
        assert len(after) == len(before)
        assert [row["artifact_id"] for row in after if row["active"]] == [target["artifact_id"]]
        status = value.training_status.build()["scenarios"]["math"]
        assert status["commit_number"] == 10
        assert status["last_training_commit"] == last_training_commit
        # Activating the active artifact changes nothing.
        assert value.serving.activate("math", target["artifact_id"]) == activated
        assert len(scenario.store.history()) == 10


@pytest.mark.unit
def test_train_from_sets_the_next_job_start_and_leaves_serving_alone(tmp_path) -> None:
    value, runtime, _ = dispatcher(tmp_path)
    with value:
        train(value, 1)
        train(value, 2)
        scenario = value.lifecycle.registry.get_or_create("math")
        served = scenario.repository.require_current_artifact()
        target = value.artifacts.list_artifacts("math")[-2]
        wait_for_serving(value)
        runtime.restore_order.clear()
        served_before = len(runtime.activated)

        start = value.artifacts.train_from("math", target["artifact_id"])

        assert start.artifact_id == target["artifact_id"]
        assert scenario.repository.require_current_artifact() == served
        assert runtime.activated[served_before:] == []
        # Control imports nothing: it names the snapshot, and the training service imports it for the next job.
        assert runtime.restore_order == []
        record = scenario.store.history()[-1]
        assert (record.operation, record.selection.components, record.component) == (
            "train_from",
            {"weights": start.artifact_id},
            None,
        )
        assert [row["artifact_id"] for row in value.artifacts.list_artifacts("math") if row["active"]] == [
            scenario.repository.materialize(served).artifact_id
        ]
        named = SnapshotStart.from_text(JobLoopState.from_dict(scenario.trainer.state).start)
        assert named is not None and named.root is None
        # The next job starts from the snapshot, which the training service imports when it takes the job.
        train(value, 3)
        assert runtime.restore_order[0] == "training"
        assert runtime.submitted[-1].start == str(runtime.imported[-1])
        assert value.artifacts.list_artifacts("math")[0]["parent_artifact_id"] == target["artifact_id"]


@pytest.mark.unit
def test_a_refused_train_from_record_leaves_the_training_start(tmp_path, monkeypatch) -> None:
    value, _, _ = dispatcher(tmp_path)
    with value:
        train(value, 1)
        train(value, 2)
        scenario = value.lifecycle.registry.get_or_create("math")
        target = value.artifacts.list_artifacts("math")[-2]
        wait_for_serving(value)
        state = dict(scenario.trainer.state)
        records = len(scenario.store.history())

        def refuse(record: CommitRecord) -> CommitRecord:
            raise OSError("the store refused the write")

        monkeypatch.setattr(scenario.commits, "append", refuse)
        with pytest.raises(OSError, match="refused the write"):
            value.artifacts.train_from("math", target["artifact_id"])
        monkeypatch.undo()

        # No record names the new start, so the trainer keeps the start and the jobs that it had.
        assert len(scenario.store.history()) == records
        assert scenario.trainer.state == state
        # The same call then takes effect.
        value.artifacts.train_from("math", target["artifact_id"])
        assert scenario.store.history()[-1].operation == "train_from"
        assert scenario.trainer.state != state


@pytest.mark.unit
def test_a_restart_takes_the_start_of_a_train_from_record_that_the_trainer_did_not_take(tmp_path, monkeypatch) -> None:
    value, _, _ = dispatcher(tmp_path)
    with value:
        train(value, 1)
        train(value, 2)
        scenario = value.lifecycle.registry.get_or_create("math")
        target = value.artifacts.list_artifacts("math")[-2]
        wait_for_serving(value)
        state = dict(scenario.trainer.state)
        records = len(scenario.store.history())

        def fail(loop: JobLoop, state: JobLoopState, start: str) -> JobLoopState:
            raise RuntimeError("the component did not cancel the job")

        monkeypatch.setattr(JobLoop, "started_from", fail)
        with pytest.raises(RuntimeError, match="did not cancel"):
            value.artifacts.train_from("math", target["artifact_id"])
        monkeypatch.undo()

        # The record is stored and counted, and the trainer still has the start before.
        record = scenario.store.history()[-1]
        assert (len(scenario.store.history()), record.operation) == (records + 1, "train_from")
        assert scenario.commit_number == record.commit_number
        assert scenario.trainer.state == state
        # A restart reads the record, as the start of the scenario does.
        resume_training_starts(scenario.commit_artifacts)
        named = SnapshotStart.from_text(JobLoopState.from_dict(scenario.trainer.state).start)
        assert named is not None and named.revision == record.snapshot.revision


@pytest.mark.unit
def test_a_train_from_whose_stop_raises_keeps_its_record_and_its_start(tmp_path, monkeypatch) -> None:
    """The order of the record, the start and the stop. The cancel of a job that runs is a test of the job loop."""
    value, _, _ = dispatcher(tmp_path)
    with value:
        train(value, 1)
        train(value, 2)
        scenario = value.lifecycle.registry.get_or_create("math")
        target = value.artifacts.list_artifacts("math")[-2]
        wait_for_serving(value)

        class StoreError(Exception):
            """An error of a store that the component cancels through, which is neither a ReefError nor an OSError."""

        def fail(loop: JobLoop, state: JobLoopState) -> None:
            raise StoreError("the queue did not take the cancel")

        monkeypatch.setattr(JobLoop, "stop_continuing", fail)
        with pytest.raises(StoreError, match="did not take the cancel"):
            value.artifacts.train_from("math", target["artifact_id"])
        monkeypatch.undo()

        # The trainer took the start that the record names, so a job that continued the start before publishes
        # nothing, and the next one begins from the record.
        record = scenario.store.history()[-1]
        assert record.operation == "train_from" and scenario.commit_number == record.commit_number
        named = SnapshotStart.from_text(JobLoopState.from_dict(scenario.trainer.state).start)
        assert named is not None and named.revision == record.snapshot.revision


@pytest.mark.unit
def test_a_poll_that_starts_while_the_train_from_record_is_stored_reads_the_new_start(tmp_path, monkeypatch) -> None:
    """A job result that became pending after the trainer's check would make the call raise with its record stored,
    and the job's end would then commit the start before."""
    value, _, _ = dispatcher(tmp_path)
    with value:
        train(value, 1)
        train(value, 2)
        scenario = value.lifecycle.registry.get_or_create("math")
        target = value.artifacts.list_artifacts("math")[-2]
        wait_for_serving(value)
        job_loop = scenario.trainer.job_loop_required()
        polled_starts: list[str] = []

        def poll(state: JobLoopState) -> None:
            # The scenario's worker polls too: only the poll of this test counts.
            if current_thread() is polling:
                polled_starts.append(state.start)

        monkeypatch.setattr(job_loop, "poll", poll)
        append = scenario.commits.append
        polling = Thread(target=scenario.trainer.jobs.poll_jobs)
        trainer_lock = scenario.trainer._lock
        poll_waits = Event()

        class WatchedLock:
            """The trainer's lock, which tells when the poll of this test asks for it."""

            def __enter__(self) -> None:
                if current_thread() is polling:
                    poll_waits.set()
                trainer_lock.acquire()

            def __exit__(self, *exc_info: object) -> None:
                trainer_lock.release()

            def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
                return trainer_lock.acquire(blocking, timeout)

            def release(self) -> None:
                trainer_lock.release()

        held_during_append: list[bool] = []

        def append_while_a_poll_starts(record: CommitRecord) -> CommitRecord:
            stored = append(record)
            held = not trainer_lock.acquire(blocking=False)
            if not held:
                trainer_lock.release()
            held_during_append.append(held)
            polling.start()
            # The poll asks for the trainer's lock, which this thread holds until the trainer took the start.
            assert poll_waits.wait(10)
            return stored

        monkeypatch.setattr(scenario.trainer, "_lock", WatchedLock())
        monkeypatch.setattr(scenario.commits, "append", append_while_a_poll_starts)
        value.artifacts.train_from("math", target["artifact_id"])
        polling.join(10)
        assert not polling.is_alive()
        assert held_during_append == [True]
        new_start = JobLoopState.from_dict(scenario.trainer.state).start
        assert polled_starts == [new_start]
        assert scenario.store.history()[-1].operation == "train_from"


@pytest.mark.unit
def test_restore_and_operation_history_use_artifact_identities(tmp_path) -> None:
    async def run() -> None:
        value, _, _ = dispatcher(tmp_path)
        with value:
            train(value, 1)
            train(value, 2)
            scenario = value.lifecycle.registry.get_or_create("math")
            artifacts = scenario.artifact_catalog.artifacts()
            target = artifacts[-2]
            component = target["component"]
            start = scenario.artifact_status()[component]["training_start"]
            stored = stored_paths(tmp_path)
            async with TestClient(TestServer(create_app(value))) as client:
                response = await client.get("/reef/scenarios/math/operations?limit=2")
                assert response.status == 200
                history = await response.json()
                assert history["next_after_commit_number"] == 2
                operation = history["operations"][-1]
                assert operation["components"] == {component: target["artifact_id"]}
                assert "artifact_ref" not in operation
                restored = await client.post(
                    "/reef/scenarios/math/restore", json={"commit_number": operation["commit_number"]}
                )
                assert restored.status == 200
                assert await restored.json() == {"scenario": "math", "components": {component: target["artifact_id"]}}
                assert stored_paths(tmp_path) == stored
                assert scenario.artifact_status()[component] == {
                    "active": target["artifact_id"],
                    "training_start": start,
                }
                assert scenario.store.history()[-1].operation == "restore"
                assert len(scenario.artifact_catalog.artifacts()) == len(artifacts)
                for payload in (
                    {"commit_number": True},
                    {"commit_number": -1},
                    {"commit_number": 999},
                    {"artifact_id": "old"},
                ):
                    assert (await client.post("/reef/scenarios/math/restore", json=payload)).status == 400
                assert (await client.post("/reef/scenarios/missing/restore", json={"commit_number": 0})).status == 404
                root = await client.post("/reef/scenarios/math/restore", json={"commit_number": 0})
                assert (await root.json())["components"] == {component: artifacts[-1]["artifact_id"]}

    asyncio.run(run())


@pytest.mark.unit
def test_activation_and_training_start_survive_a_restart(tmp_path) -> None:
    value, _, backend_factory = dispatcher(tmp_path)
    with value:
        created = value.lifecycle.registry.get_or_create("math").artifact_catalog.artifacts()[0]
        train(value, 1)
        train(value, 2)
        first = value.artifacts.list_artifacts("math")[-2]
        activated = value.serving.activate("math", first["artifact_id"])
        value.artifacts.train_from("math", created["artifact_id"])
        catalog = value.artifacts.list_artifacts("math")

    restarted, component = restart(tmp_path, backend_factory)
    with closing(restarted):
        recovered = restarted.lifecycle.registry.get_or_create("math")
        wait_for_serving(restarted)

        # The active artifact is the last activation in the log, not the newest checkpoint.
        assert recovered.serving_artifact_id() == activated.artifact_id
        assert component.activated == ["w1"]
        assert recovered.artifact_catalog.artifacts() == catalog
        assert [row["artifact_id"] for row in catalog if row["active"]] == [first["artifact_id"]]
        # The training start is taken again: the trainer's own commits do not record it yet.
        assert SnapshotStart.from_text(JobLoopState.from_dict(recovered.trainer.state).start) is not None
        train(restarted, 3)
        assert component.submitted[-1].start == str(component.imported[-1])


@pytest.mark.unit
def test_a_lost_activation_record_leaves_the_artifact_the_log_names(tmp_path) -> None:
    value, _, backend_factory = dispatcher(tmp_path)
    train(value, 1)
    train(value, 2)
    scenario = value.lifecycle.registry.get_or_create("math")
    newest = scenario.repository.require_current_artifact()
    value.serving.activate("math", value.artifacts.list_artifacts("math")[-2]["artifact_id"])
    assert isinstance(scenario.store, CommitHistoryScenarioStore)
    last_step = scenario.store.history()[-1].commit_number
    value.close()
    # Lose the activation behind the store's back, as a crash before its append would.
    database = tmp_path / "agent-record" / f"{hashlib.sha256(b'math').hexdigest()}.sqlite3"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("DELETE FROM scenario_commit WHERE commit_number = ?", (last_step,))

    restarted, _ = restart(tmp_path, backend_factory)
    recovered = restarted.lifecycle.registry.get_or_create("math")

    assert recovered.repository.require_current_artifact() == newest
    assert recovered.store.history()[-1].operation == "training"
    restarted.close()


@pytest.mark.unit
def test_train_from_starts_a_new_experiment_run_segment_and_activate_does_not(tmp_path) -> None:
    tracker = RecordingExperimentTracker()
    value, _, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    with value:
        train(value, 1)
        train(value, 2)
        creation, target = value.artifacts.list_artifacts("math")[:-3:-1]
        # The creation is the scenario's root snapshot, whose artifact_id is its revision.
        created, target_version = creation["artifact_id"], target["artifact_id"]

        value.serving.activate("math", target_version)
        value.artifacts.train_from("math", created)
        train(value, 3)
        checkpoint = value.artifacts.list_artifacts("math")[0]["artifact_id"]
        value.lifecycle.registry.experiment_reports.flush()

        # Each job reports three commits; the activation at step 7 reports nothing, the new start at step 8 opens the
        # next segment.
        assert [(event.context.run_segment, event.context.run_step) for event in tracker.events] == [
            *((0, run_step) for run_step in range(6)),
            *((8, run_step) for run_step in range(3)),
        ]
        (start,) = tracker.starts
        assert (start.commit_number, start.run_segment) == (8, 0)
        assert start.start_artifacts.components == {"weights": creation["artifact_id"]}
        # The submission and the checkpoint name the training start as their source, not the active selection. The
        # end of the job names the checkpoint that it just published.
        assert [event.context.source_artifacts.components["weights"] for event in tracker.events[6:]] == [
            created,
            created,
            checkpoint,
        ]


@pytest.mark.unit
def test_request_records_the_artifact_id_captured_before_inference(tmp_path) -> None:
    """A request keeps the served artifact it read first: a commit during the call changes neither the snapshot
    the engine got nor the snapshot its record names."""

    async def run() -> None:
        value, _, _ = serving_dispatcher(tmp_path)
        with value:
            train(value, 1)
            await asyncio.to_thread(wait_for_serving, value)
            selected_version = value.lifecycle.registry.get_or_create("math").serving_artifact_id()
            backend = BlockingBackend()
            async with TestClient(TestServer(create_app(value, inference_handler=backend))) as client:
                request = asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"x-reef-scenario": "math"},
                        json={"model": "reef", "messages": [{"role": "user", "content": "hi"}]},
                    )
                )
                await asyncio.wait_for(backend.started.wait(), timeout=30)

                await asyncio.to_thread(train, value, 2)
                assert value.lifecycle.registry.get_or_create("math").serving_artifact_id() != selected_version

                backend.finish.set()
                response = await request
                assert response.status == 200
                record_id = response.headers["x-reef-agent-record-id"]
            item = value.lifecycle.registry.get_or_create("math").records.read("math", record_id)
            assert backend.artifact_id == selected_version
            assert item.artifact_id is not None
            assert item.artifact_id == selected_version

    asyncio.run(run())


@pytest.mark.unit
def test_served_and_train_from_http_api(tmp_path, monkeypatch) -> None:
    async def run() -> None:
        value, runtime, _ = dispatcher(tmp_path)
        train(value, 1)
        train(value, 2)
        client = TestClient(TestServer(create_app(value)))
        await client.start_server()
        try:
            listed = await client.get("/reef/scenarios/math/artifacts")
            assert listed.status == 200
            artifacts = (await listed.json())["artifacts"]
            assert [row["operation"] for row in artifacts] == ["training", "training", "creation"]
            target = artifacts[-2]
            component = target["component"]

            served = {"served": {target["artifact_id"]: 100}}
            activated = await client.post("/reef/scenarios/math/update", json=served)
            assert activated.status == 200
            assert await activated.json() == {"scenario": "math", **served}
            listed = await (await client.get("/reef/scenarios/math/artifacts")).json()
            assert [row["artifact_id"] for row in listed["artifacts"] if row["active"]] == [target["artifact_id"]]
            body = {"artifact_id": target["artifact_id"], "component": component}
            started = await client.post("/reef/scenarios/math/train-from", json=body)
            assert started.status == 200
            assert await started.json() == {
                "scenario": "math",
                "component": component,
                "artifact_id": target["artifact_id"],
            }

            missing = await client.post("/reef/scenarios/math/train-from", json={"artifact_id": "missing"})
            assert missing.status == 404
            unknown = await client.post("/reef/scenarios/other/train-from", json={"artifact_id": "missing"})
            assert unknown.status == 404
            empty = await client.post("/reef/scenarios/math/train-from", json={"artifact_id": " "})
            assert empty.status == 400
            other = await client.post(
                "/reef/scenarios/math/train-from", json={"artifact_id": target["artifact_id"], "component": "other"}
            )
            assert other.status == 400

            missing = await client.post("/reef/scenarios/math/update", json={"served": {"missing": 100}})
            assert missing.status == 404
            unknown = await client.post("/reef/scenarios/other/update", json=served)
            assert unknown.status == 404
            empty = await client.post("/reef/scenarios/math/update", json={"served": {"": 100}})
            assert empty.status == 400
            other = await client.post("/reef/scenarios/math/update", json={**served, "component": "other"})
            assert other.status == 400

            def refuse(artifact_dir):
                raise ValueError("these weights cannot train")

            monkeypatch.setattr(runtime, "check_import_start", refuse)
            refused = await client.post("/reef/scenarios/math/train-from", json={"artifact_id": target["artifact_id"]})
            assert refused.status == 400
            assert "cannot train" in await refused.text()

            monkeypatch.setattr(Trainer, "has_pending_commit", property(lambda self: True))
            created = artifacts[-1]["artifact_id"]
            waiting = await client.post("/reef/scenarios/math/train-from", json={"artifact_id": created})
            assert waiting.status == 409
            waiting = await client.post("/reef/scenarios/math/update", json={"served": {created: 100}})
            assert waiting.status == 409
        finally:
            await client.close()
            value.close()

    asyncio.run(run())


@pytest.mark.parametrize("component", ["training", "inference"])
def test_a_failed_start_preserves_training_and_reports_inference_failure(tmp_path, monkeypatch, component):
    value, training, _ = dispatcher(tmp_path)
    created = value.lifecycle.registry.get_or_create("math").artifact_catalog.artifacts()[0]["artifact_id"]
    train(value, 1)
    wait_for_serving(value)
    scenario = value.lifecycle.registry.get_or_create("math")
    head = scenario.repository.require_current_artifact()
    trainer_state = dict(scenario.trainer.state)

    def fail_restore(*args, **kwargs):
        raise RuntimeError("restore failed")

    if component == "training":
        monkeypatch.setattr(training, "check_import_start", fail_restore)
        operation = value.artifacts.train_from
    else:
        monkeypatch.setattr(training.inference, "activate_checkpoint", fail_restore)
        operation = value.serving.activate
    try:
        if component == "training":
            with pytest.raises(RuntimeError, match="restore failed"):
                operation("math", created)
            assert scenario.repository.require_current_artifact() == head
            assert len(scenario.store.history()) == 3
        else:
            operation("math", created)
            with pytest.raises(AssertionError, match="restore failed"):
                wait_for_serving(value)
            assert scenario.artifact_status()["weights"]["active"] == created
            assert len(scenario.store.history()) == 4
            assert training.inference.served == "w1"
        assert scenario.trainer.state == trainer_state
    finally:
        value.close()


@pytest.mark.unit
@pytest.mark.parametrize("tracker_fails", [False, True])
def test_commit_preserves_experiment_metadata_and_isolates_tracker_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracker_fails: bool
) -> None:
    tracker = RecordingExperimentTracker()

    def correlation(context: TrainingExperimentContext) -> dict[str, str]:
        if tracker_fails:
            raise ConnectionError("tracker unavailable")
        return {"experiment/run_id": f"run-{context.run_segment}"}

    record_event = tracker.record
    recorded = Event()

    def record(event: TrainingExperimentEvent) -> None:
        record_event(event)
        recorded.set()
        if tracker_fails:
            raise ConnectionError("tracker unavailable")

    monkeypatch.setattr(tracker, "correlation_metrics", correlation)
    monkeypatch.setattr(tracker, "record", record)
    value, runtime, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    try:
        train(value, 1)
        scenario = value.lifecycle.registry.get_or_create("math")
        assert recorded.wait(30), "commit event was not reported"
        value.lifecycle.registry.experiment_reports.flush()
        commits = scenario.store.history()
        (job,) = runtime.submitted
        # The job's submission, its checkpoint and its end each report one event.
        assert [event.metrics for event in tracker.events] == [commit.metrics for commit in commits]
        assert [event.training_job_id for event in tracker.events] == [job.job_id] * 3
        # Only the checkpoint's commit names a snapshot for a tracker that uploads checkpoints.
        assert [None if event.checkpoint is None else event.checkpoint.ref for event in tracker.events] == [
            None,
            commits[1].snapshot,
            None,
        ]
        for event in tracker.events:
            assert event.context.backend == "stub"
        for commit in commits:
            if tracker_fails:
                assert "experiment/run_id" not in commit.metrics
            else:
                assert commit.metrics["experiment/run_id"] == "run-0"
    finally:
        value.close()


# Fixes: f30a5b3d8
@pytest.mark.unit
@settings(max_examples=6, deadline=None)
@given(st.booleans(), st.integers(1, 3))
@example(False, 1)
@example(True, 1)
def test_experiment_events_follow_durable_commits_and_a_new_training_start(lose_ack, wait_at):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        check_event_order(Path(root), monkeypatch, lose_ack, wait_at)


def check_event_order(tmp_path, monkeypatch, lose_ack, wait_at):
    tracker = RecordingExperimentTracker()
    value, runtime, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    scenario = value.lifecycle.registry.get_or_create("math")
    observed = []
    recorded = Event()
    advance_to = scenario.commits.advance_to

    def record(event: TrainingExperimentEvent) -> None:
        history = scenario.store.history()
        assert sum(commit.commit_number == event.context.commit_number for commit in history) == 1
        observed.append((event.context.commit_number, history[-1].commit_number))
        if event.context.commit_number == wait_at:
            recorded.set()

    def record_start(event: TrainFromExperimentEvent) -> None:
        observed.append((event.commit_number, scenario.store.history()[-1].commit_number))
        observed.append(runtime.inference.inference_admission_status["open"])

    def advance_after_report(commit: CommitRecord) -> None:
        if commit.commit_number == wait_at:
            # A stored commit can be reported before the in-memory scenario advances.
            assert recorded.wait(30), "the tracker did not report the stored commit"
        advance_to(commit)

    monkeypatch.setattr(tracker, "record", record)
    monkeypatch.setattr(tracker, "record_train_from", record_start)
    monkeypatch.setattr(scenario.commits, "advance_to", advance_after_report)
    try:
        train(value, 1)
        value.lifecycle.registry.experiment_reports.flush()
        trained = scenario.repository.require_current_artifact()
        assert [event_step for event_step, _ in observed] == [1, 2, 3]
        assert all(stored_step >= event_step for event_step, stored_step in observed)
        assert observed[-1] == (3, 3)
        observed.clear()
        if lose_ack:
            store = scenario.store
            assert isinstance(store, CommitHistoryScenarioStore)
            append = store.append_checked_commit

            def lose_first_ack(expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
                append(expected_commit_number, commit)
                monkeypatch.setattr(store, "append_checked_commit", append)
                raise OSError("lost acknowledgment before observer notification")

            monkeypatch.setattr(store, "append_checked_commit", lose_first_ack)
        # The creation's artifact is the scenario's root snapshot.
        value.artifacts.train_from(
            "math", scenario.repository.materialize(scenario.repository.start_artifact).artifact_id
        )
        value.lifecycle.registry.experiment_reports.flush()
        # A new start leaves serving alone: the trained snapshot still serves.
        assert observed == [(4, 4), True]
        assert scenario.commit_number == 4
        assert scenario.repository.require_current_artifact() == trained
    finally:
        value.close()


@pytest.mark.unit
def test_slow_correlation_tracker_does_not_block_published_artifact_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = RecordingExperimentTracker()
    value, _, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    scenario = value.lifecycle.registry.get_or_create("math")
    initial = scenario.repository.require_current_artifact()
    entered, release, recorded = Event(), Event(), Event()
    record_event = tracker.record

    def correlation(context: TrainingExperimentContext) -> dict[str, str]:
        entered.set()
        release.wait(60)
        return {"experiment/run_id": f"run-{context.run_segment}"}

    def record(event: TrainingExperimentEvent) -> None:
        record_event(event)
        recorded.set()

    monkeypatch.setattr(tracker, "correlation_metrics", correlation)
    monkeypatch.setattr(tracker, "record", record)
    try:
        file_request(value, "math")
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                assert entered.wait(30), "correlation tracker was not called"
                read = executor.submit(scenario.artifact_catalog.artifact_rows)
                assert next(row for row in read.result(timeout=30) if row["active"])["snapshot"] == initial
                assert not recorded.is_set(), "commit must wait for correlation metadata"
            finally:
                release.set()
        assert recorded.wait(30), "commit event was not reported"
        value.lifecycle.registry.experiment_reports.flush()
        event = tracker.events[0]
        commit = scenario.store.history()[0]
        assert commit.metrics["experiment/run_id"] == "run-0"
        assert event.metrics == commit.metrics
        assert event.context.commit_number == commit.commit_number == 1
        assert event.context.source_artifacts.components == {
            "weights": scenario.repository.materialize(initial).artifact_id
        }
    finally:
        release.set()
        value.close()


@pytest.mark.unit
def test_slow_training_tracker_does_not_block_scenario_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = RecordingExperimentTracker()
    value, _, _ = dispatcher(tmp_path, experiment_tracker=tracker)
    scenario = value.lifecycle.registry.get_or_create("math")
    entered, release, recorded = Event(), Event(), Event()
    record_event = tracker.record

    def record(event: TrainingExperimentEvent) -> None:
        entered.set()
        release.wait(60)
        record_event(event)
        recorded.set()

    monkeypatch.setattr(tracker, "record", record)
    try:
        file_request(value, "math")
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                assert entered.wait(30), "training tracker was not called"
                lookup = executor.submit(value.lifecycle.registry.get_or_create, "math")
                assert lookup.result(timeout=30) is scenario
                assert not recorded.is_set(), "tracker must remain blocked during the read"
            finally:
                release.set()
        assert recorded.wait(30)
        # The job's submission, its checkpoint and its end.
        wait_until(lambda: len(tracker.events) == 3)
    finally:
        release.set()
        value.close()


@pytest.mark.unit
@pytest.mark.parametrize("checkpoints", [0, 2])
def test_each_saved_checkpoint_becomes_an_artifact_version(tmp_path, monkeypatch, checkpoints: int) -> None:
    value, runtime, _ = dispatcher(tmp_path)

    def save_checkpoints(job):
        saved = []
        for step in range(checkpoints):
            path = runtime.checkpoint_root / f"{len(runtime.submitted)}-{step}"
            path.mkdir(parents=True)
            (path / "model.txt").write_text(path.name)
            saved.append(SavedCheckpoint(step, str(path), str(path)))
        return tuple(saved)

    monkeypatch.setattr(runtime, "train", save_checkpoints)
    try:
        scenario = value.lifecycle.registry.get_or_create("math")
        train(value, 1)
        train(value, 2)
        assert [record.checkpoint for record in scenario.store.history()] == [False, *[True] * checkpoints, False] * 2
        state = JobLoopState.from_dict(scenario.trainer.state)
        assert state.finished_jobs == runtime.trained == 2
        # Training is linear: the second job starts from the first job's last checkpoint.
        expected_start = str(runtime.checkpoint_root / f"1-{checkpoints - 1}") if checkpoints else runtime.base_start
        assert runtime.submitted[1].start == expected_start
    finally:
        value.close()
