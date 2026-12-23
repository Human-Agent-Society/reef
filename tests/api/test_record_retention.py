from __future__ import annotations

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import pytest
from aiohttp import web
from sqlalchemy.exc import OperationalError
from tests.support.coordination import memory_coordination

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings, recipe_owned_config
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.core.work.scenario import DELETES_QUEUE
from reef.deploy.server import startup as assembly
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.record_items import record_item
from reef.storage.scenario.records import RecordRetention
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def trace(record_id: str, scenario: str = "math") -> AgentRecord:
    return AgentRecord.create(
        agent_record_id=record_id, scenario=scenario, request_type=RequestType.INFERENCE, payload={"text": "海"}
    )


def retention_dispatcher(tmp_path, data: DataStore, task_files: TaskFileStore) -> Dispatcher:
    """A dispatcher whose scenario storage keeps its records in ``data``, which the dispatcher prunes."""
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        scenario_storage=SQLiteScenarioStorage(tmp_path, task_files=task_files, data=data),
        live=LiveObjects(data_store=data),
        coordination=memory_coordination(),
    ).start()


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_retention_rejects_invalid_budgets(size):
    with pytest.raises(ValueError, match="retention_max_bytes"):
        RecordRetention(max_bytes=size)


def test_service_config_defaults_to_twenty_gib_and_accepts_overrides():
    defaults = service_config_from_mapping({"reef": {}})
    assert defaults.agent_record_retention_max_bytes == 20 * 1024**3
    section = {"agent_record_retention_max_bytes": 1024}
    settings = service_config_from_mapping({"reef": section})
    assert settings.agent_record_retention_max_bytes == 1024
    assert "agent_record_retention_max_bytes" not in recipe_owned_config(section)
    with pytest.raises(ValueError, match="retention_max_bytes"):
        service_config_from_mapping({"reef": {"agent_record_retention_max_bytes": 0}})


def test_service_runs_retention_retries_failure_and_stops_on_cleanup(dispatcher_stack, tmp_path, monkeypatch, caplog):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(tmp_path / "data", task_files)
    dispatcher = dispatcher_stack.enter_context(retention_dispatcher(tmp_path, data, task_files))
    monkeypatch.setattr(assembly, "build_dispatcher", lambda *args, **kwargs: dispatcher)
    monkeypatch.setattr("reef.control.api.app.RECORD_RETENTION_SECONDS", 0.005)
    original = dispatcher.lifecycle.prune_record_archives
    attempts = []

    def flaky(retention):
        attempts.append(retention)
        if len(attempts) == 1:
            raise OperationalError(
                "DELETE FROM data_item", None, sqlite3.OperationalError("temporary storage failure")
            )
        return original(retention)

    monkeypatch.setattr(dispatcher.lifecycle, "prune_record_archives", flaky)
    data.create("math", [record_item(trace("expired"))])

    async def run():
        app = assembly.build_app(ServiceSettings(agent_record_dir=str(tmp_path), agent_record_retention_max_bytes=1))
        runner = web.AppRunner(app)
        await runner.setup()
        try:

            async def wait_for_purge():
                while data.read("math", "math/expired") is not None:
                    await asyncio.sleep(0.005)

            await asyncio.wait_for(wait_for_purge(), timeout=2)
        finally:
            await runner.cleanup()
        count = len(attempts)
        await asyncio.sleep(0.02)
        assert len(attempts) == count

    asyncio.run(run())
    assert len(attempts) >= 2
    assert attempts[0] == RecordRetention(max_bytes=1)
    assert "record retention failed" in caplog.text


class ObservedLock:
    """The lock ``lock`` that sets ``wanted`` before each acquire."""

    def __init__(self, lock: Lock, wanted: Event) -> None:
        self.lock = lock
        self.wanted = wanted

    def __enter__(self) -> None:
        self.wanted.set()
        self.lock.acquire()

    def __exit__(self, *error: object) -> None:
        self.lock.release()


def test_retention_serializes_with_scenario_file_archival(tmp_path, monkeypatch):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(tmp_path / "data", task_files)
    dispatcher = retention_dispatcher(tmp_path, data, task_files)
    dispatcher.lifecycle.registry.get_or_create("math")
    started, release, archiving = Event(), Event(), Event()
    original = data.record_retention.prune
    deletions = dispatcher.lifecycle.sweeper.deletions

    def held(max_bytes):
        started.set()
        assert release.wait(15)
        return original(max_bytes)

    def remove():
        dispatcher.lifecycle.delete_scenario("math")
        # The sweep archives the scenario's storage, and waits for the retention that runs.
        dispatcher.lifecycle.sweeper.sweep()
        (cleanup,) = dispatcher.coordination.work_queue.items(DELETES_QUEUE, scenario="math")
        return cleanup.result

    monkeypatch.setattr(data.record_retention, "prune", held)
    monkeypatch.setattr(deletions, "record_retention_lock", ObservedLock(deletions.record_retention_lock, archiving))
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            pruning = executor.submit(dispatcher.lifecycle.prune_record_archives, RecordRetention())
            try:
                assert started.wait(10)
                deletion = executor.submit(remove)
                # The callback wakes the test when the sweep ends without a wait for the retention.
                deletion.add_done_callback(lambda _: archiving.set())
                assert archiving.wait(10)
                assert not deletion.done(), "the sweep ended while the retention still ran"
                assert list(tmp_path.glob("*.sqlite3"))
            finally:
                release.set()
            assert pruning.result(timeout=10) == 0
            assert deletion.result(timeout=10)["archived"]
    finally:
        dispatcher.close()
