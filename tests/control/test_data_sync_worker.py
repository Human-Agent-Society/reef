"""Control's ``DataSyncWorker`` runs each ``data_sync`` item with the owner of its payload."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.core.work.data import DATA_SYNC_KIND, DATA_SYNC_QUEUE
from reef.core.work.queue import NewWork
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.sync import request_data_sync
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects


class RecordedSyncs(ItemSync):
    """Records each sync that the worker asks for: ``(owner, scenarios)``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def sync_items(self, owner: str, scenarios: Iterable[str]) -> None:
        self.calls.append((owner, list(scenarios)))


def test_the_sync_requests_of_two_owners_of_one_scenario_each_run_with_their_owner() -> None:
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        request_data_sync(queue, "acme", "math")
        request_data_sync(queue, "beta", "math")
        # An item that the code queued before the owner was part of the serial key runs as well.
        queue.append(
            NewWork(DATA_SYNC_QUEUE, "data_sync:math:0", "math", DATA_SYNC_KIND, {"owner": "gamma"}, "data_sync:math")
        )
        target = RecordedSyncs()
        worker = DataSyncWorker(queue, target, worker_id="sync-test")
        while worker.run_once():
            pass
        assert sorted(target.calls) == [("acme", ["math"]), ("beta", ["math"]), ("gamma", ["math"])]
        assert [(item.state, item.result) for item in queue.items(DATA_SYNC_QUEUE)] == [("finished", {})] * 3


def test_dispatcher_settings_sync_items_wakes_without_taking_scenario_lock(tmp_path: Path, monkeypatch) -> None:
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(tmp_path / "data", task_files)
    live = live_objects(
        StubTrainingComponent(tmp_path / "ckpt", shares_scenarios=True),
        StubInferenceRuntime(shared_by_training_scenarios=True),
    )
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=replace(live, data_store=data),
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records", task_files=task_files, data=data),
        coordination=memory_coordination(),
    ).start()
    try:
        dispatcher.lifecycle.create_scenario("slow", owner="acme")
        woken: list[str] = []
        monkeypatch.setattr(dispatcher.settings.work, "wake_training", woken.append)
        monkeypatch.setattr(
            dispatcher.storage,
            "read_settings",
            lambda scenario: (_ for _ in ()).throw(AssertionError("sync_items must not read settings")),
        )

        held = Event()
        release = Event()

        def hold_lock() -> None:
            with dispatcher.lifecycle.registry.lock_for("slow"):
                held.set()
                release.wait(timeout=5.0)

        holder = Thread(target=hold_lock)
        holder.start()
        assert held.wait(timeout=2.0)
        done = Event()

        def run_sync() -> None:
            dispatcher.settings.sync_items("other", ["slow", "slow", "missing"])
            done.set()

        sync_thread = Thread(target=run_sync)
        try:
            sync_thread.start()
            assert done.wait(timeout=2.0), "sync_items waited for the held scenario lock"
        finally:
            release.set()
            holder.join(timeout=5.0)
            sync_thread.join(timeout=5.0)

        assert woken == ["missing", "slow"]
    finally:
        dispatcher.close()


def test_after_commit_before_queue_or_ack_each_control_recovers_its_own_wake(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest
    from sqlalchemy.exc import OperationalError

    from reef.control.data_access import DataAccess
    from reef.control.operations import data as operations
    from reef.control.operations.data_sets import restore_items
    from reef.control.workers.store_changes import ScenarioWork
    from reef.storage.data.items import NewItem
    from tests.support.trajectory_uploads import atif

    with (
        closing(LocalTaskFileStore(tmp_path / "tasks")) as files,
        closing(SQLiteDataStore(tmp_path / "data", files)) as store,
        closing(SQLiteCoordinationDatabase(None)) as first,
        closing(SQLiteCoordinationDatabase(None)) as second,
    ):
        queue = SQLWorkQueue(first)
        remote = SQLWorkQueue(second)
        data = DataAccess(
            store, queue, SimpleNamespace(scenario_owner=lambda name: "acme", check_use=lambda *args: None)
        )
        store.holds.hold("acme", "held", "trajectory_set", "day", "train")
        metadata = {"kind": "trajectory", "trajectory_sets": ["day"], "scenarios": {"direct": "train"}}
        store.create("acme", [NewItem("t", atif("t"), metadata)])
        store.delete("acme", "t")

        def crash(*args):
            raise InterruptedError("before enqueue")

        monkeypatch.setattr(operations, "request_data_sync", crash)
        with pytest.raises(InterruptedError):
            restore_items(data, "acme", {"ids": ["t"]})
        assert not queue.items(DATA_SYNC_QUEUE)
        used = store.uses.page("acme", "held", kinds=["trajectory"])
        assert used[0].held_set == "day"

        def consumer(work_queue, names, wake):
            loaded = {name: SimpleNamespace(name=name, data_owner="acme") for name in names}
            registry = SimpleNamespace(loaded_scenarios=loaded.values, get_optional=loaded.get)
            workers = SimpleNamespace(registry=registry, wake=wake)
            return ScenarioWork(SimpleNamespace(registry=registry), work_queue, workers, store)

        def sweep(control):
            control.next_data_sweep = 0
            control.reconcile_data()

        # No global acknowledgement. Even a control with a different queue sees the committed change.
        seen = []
        unloaded = consumer(queue, [], seen.append)
        sweep(unloaded)
        assert not seen
        control = consumer(queue, ["held", "direct"], lambda current: seen.append(current.name))

        def unavailable(**kwargs):
            raise OperationalError("read revisions", {}, OSError("disconnected"))

        with monkeypatch.context() as patch:
            patch.setattr(store.database, "transaction", unavailable)
            sweep(control)
            assert not seen
        sweep(control)
        sweep(control)
        assert seen == ["direct", "held"]
        independent = consumer(remote, ["held"], lambda current: seen.append(current.name))
        sweep(independent)
        assert seen == ["direct", "held", "held"]

        # A queued wake survives a lost reply. Failure and a concurrent second revision both need another wake.
        request_data_sync(queue, "acme", "held")
        restarts = []

        def interrupted(current):
            restarts.append(current.name)
            if len(restarts) == 1:
                raise RuntimeError("worker temporarily unavailable")
            if len(restarts) == 2:
                store.uses.request_sync("acme", "held")

        restarted = consumer(queue, ["held"], interrupted)
        for _ in range(4):
            sweep(restarted)
        assert restarts == ["held"] * 3
        assert store.uses.page("acme", "held", kinds=["trajectory"]) == used
        assert store.read("acme", "t").metadata == used[0].item.metadata
