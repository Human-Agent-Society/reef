"""Real PostgreSQL coverage for the dialect and deployment lifecycle boundaries."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier, Event
from time import monotonic, sleep

import pytest
from sqlalchemy import Connection, create_engine, func, select, text

from reef.config.layout import translate_layout
from reef.config.loading import load_config
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings, recipe_owned_config
from reef.core.errors import ScenarioDeletedError
from reef.core.snapshot import SnapshotRef
from reef.deploy.server.startup import build_dispatcher
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.postgres import PostgresRecordDatabase, PostgresScenarioStorage
from reef.storage.sql.setup import postgres_url


MEMORY_ARTIFACTS = {
    "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
    "config": {"label": "storage"},
}


def record(record_id="first", scenario="math"):
    return AgentRecord.create(
        agent_record_id=record_id,
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"text": "中文 🐟", "nested": {"body": record_id}},
        created_at=1789200000.123456,
    )


def test_concurrent_database_initialization(postgres_config):
    url, schema = postgres_config
    barrier = Barrier(2)

    def initialize():
        barrier.wait(timeout=5)
        with closing(PostgresRecordDatabase(url, schema=schema)) as database:
            barrier.wait(timeout=5)
            return database.storage_id("math")

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.submit(initialize), pool.submit(initialize)
        assert first.result() == second.result()


def test_schema_version_and_database_close(postgres_config):
    url, schema = postgres_config
    database = PostgresRecordDatabase(url, schema=schema)
    with database.transaction() as connection:
        connection.execute(text(f"UPDATE {schema}.schema_version SET version = 999"))
    database.close()
    database.close()
    with pytest.raises(RuntimeError, match="closed"), database.transaction():
        pass
    with pytest.raises(ReefError, match="a later Reef wrote them"):
        PostgresRecordDatabase(url, schema=schema)
    # A schema before version 23 has no step.
    engine = create_engine(postgres_url(url))
    with engine.begin() as connection:
        connection.execute(text(f"UPDATE {schema}.schema_version SET version = 22"))
    engine.dispose()
    with pytest.raises(ReefError, match="upgrades only version 23 and later"):
        PostgresRecordDatabase(url, schema=schema)


def test_postgres_dependency_is_optional_and_error_is_actionable(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(ReefError, match=r"reef-infra\[postgres\]"):
        PostgresRecordDatabase("postgresql:///unused")


def test_factory_commit_recovery_and_archive(postgres_config, tmp_path):
    url, schema = postgres_config
    committed = CommitRecord(
        scenario="math",
        commit_number=1,
        snapshot=SnapshotRef("snapshot:1", "base"),
        checkpoint=True,
        algorithm_state={"step": 1},
        consumed_ids=frozenset({"first"}),
        high_water_sequence=1,
        high_water_offset=1,
        recorded_at=123.0,
    )
    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as factory,
        closing(factory.open("math")) as store,
    ):
        store.records.append(record())
        store.append_commit(expected_commit_number=0, commit=committed)
    with closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as factory:
        with closing(factory.open("math")) as store:
            assert store.history() == (committed,)
            assert store.recover(checkpoint=None) == committed
            assert store.records.count("math") == 1
            assert store.records.append_result(record()).inserted is False
        archived = factory.archive("math")
        assert archived[0].startswith("postgres://")
        # A deleted scenario's ID is never opened again, also by a new factory.
        with pytest.raises(ScenarioDeletedError):
            factory.open("math")
    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as factory,
        pytest.raises(ScenarioDeletedError),
    ):
        factory.open("math")


@pytest.mark.parametrize(
    "values",
    [
        {"record_backend": "unknown"},
        {"record_backend": "reef.storage.scenario.store:ScenarioStorage"},
        {"record_backend": {"module": "reef.storage.sql.scenario.sqlite:SQLiteScenarioDatabase"}},
        {"record_backend": {"module": "reef.storage.sql.scenario.sqlite:SQLiteScenarioStorage", "options": {}}},
        {"record_backend": "postgres"},
        {"record_database_url": "postgresql:///db"},
        {"record_backend": "postgres", "record_database_url": "sqlite:///local"},
        {"record_backend": "postgres", "record_database_url": "postgresql:///db", "record_database_schema": "public"},
        {"record_backend": "postgres", "record_database_url": "postgresql:///db", "record_database_schema": "bad;sql"},
    ],
)
def test_deployment_rejects_invalid_record_backend(values):
    with pytest.raises(ValueError):
        ServiceSettings(**values)


def test_a_deployment_file_cannot_name_a_storage_class(tmp_path):
    # Reef keeps scenarios in its own SQLite or PostgreSQL storage; no other class can take their place.
    path = tmp_path / "deployment.yaml"
    path.write_text(
        "storage:\n  record_backend:\n    module: reef.storage.sql.scenario.postgres:PostgresScenarioStorage\n"
        "  record_database_url: postgresql://user:secret@example.invalid/db\n"
    )
    with pytest.raises(ValueError, match=r"record_backend must be a string"):
        service_config_from_mapping(translate_layout(load_config(path)))


def test_config_interpolation_and_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_RECORD_URL", "postgresql://user:secret@example.invalid/db")
    path = tmp_path / "deployment.yaml"
    path.write_text(
        "reef:\n  record_backend: postgres\n"
        "  record_database_url: ${TEST_RECORD_URL}\n  record_database_schema: deployment_one\n"
    )
    config = load_config(path)
    settings = service_config_from_mapping(config)
    assert settings.record_database_url == "postgresql://user:secret@example.invalid/db"
    assert settings.record_database_schema == "deployment_one"
    assert "secret" not in repr(settings)
    # The server's settings never reach a recipe's own config.
    assert recipe_owned_config(config["reef"]) == {}
    assert ServiceSettings().record_backend == "sqlite"
    with pytest.raises(ValueError) as error:
        postgres_url("secret is not a url")
    assert "secret" not in str(error.value)


def test_a_postgres_url_ends_connections_to_a_server_that_stopped_answering():
    url = postgres_url("postgresql://user:secret@db.example/reef?connect_timeout=3&sslmode=require")
    assert url.drivername == "postgresql+psycopg"
    # A value that the URL sets stays; the others get their defaults.
    assert url.query == {
        "connect_timeout": "3",
        "sslmode": "require",
        "keepalives": "1",
        "keepalives_idle": "30",
        "keepalives_interval": "10",
        "keepalives_count": "3",
        "tcp_user_timeout": "60000",
    }


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_deployment_selects_record_backend(backend, request, tmp_path):
    values: dict = {}
    if backend == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        values = {"record_backend": backend, "record_database_url": url, "record_database_schema": schema}
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_backend=MEMORY_ARTIFACTS,
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        **values,
    )
    for restart in (False, True):
        if restart and backend == "postgres":
            # PostgreSQL keeps all scenario state, so a new host starts from an empty record directory.
            settings = replace(settings, agent_record_dir=str(tmp_path / "new-host-records"))
        dispatcher = build_dispatcher(settings)
        try:
            scenario = dispatcher.lifecycle.registry.get_or_create("math")
            # The records are record items of the data store, which follows the record backend (RFC #1219).
            assert isinstance(scenario.records, ItemRecordStore)
            if restart:
                assert scenario.records.read("math", "first") == record()
                assert dispatcher.storage.read_settings("notes") == ScenarioSettings(owner="acme")
            else:
                scenario.records.append(record())
                dispatcher.storage.write_settings("notes", ScenarioSettings(owner="acme"))
        finally:
            dispatcher.close()


def wait_for_blocked_session(connection: Connection, blocker: int) -> int:
    """Return a session waiting for blocker while the test holds a transaction open."""
    deadline = monotonic() + 5
    while True:
        connection.execute(select(func.pg_stat_clear_snapshot()))
        waiting = connection.scalar(
            text("SELECT pid FROM pg_stat_activity WHERE :pid = ANY(pg_blocking_pids(pid))"), {"pid": blocker}
        )
        if waiting is not None:
            return int(waiting)
        assert monotonic() < deadline, "no database session blocked on the held transaction"
        sleep(0.01)


def test_open_waiting_for_archive_cannot_recreate_a_deleted_scenario(postgres_config, tmp_path):
    url, schema = postgres_config
    with (
        closing(PostgresRecordDatabase(url, schema=schema)) as database,
        closing(PostgresRecordDatabase(url, schema=f"{schema}_data")) as independent,
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as factory,
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as reader,
        ThreadPoolExecutor(3) as pool,
    ):
        storage_id = database.storage_id("math")
        factory.write_settings("math", ScenarioSettings(owner="acme"))
        with database.transaction() as connection:
            # Hold the generation so archive cannot finish before the opener arrives.
            database.check_store(connection, storage_id, write=True)
            blocker = connection.scalar(select(func.pg_backend_pid()))
            archive = pool.submit(database.archive, "math")
            archiver = wait_for_blocked_session(connection, blocker)
            opening = pool.submit(factory.open, "math")
            wait_for_blocked_session(connection, archiver)
            other = pool.submit(independent.storage_id, "math")
            assert other.result(timeout=5) == independent.storage_id("math")
            # A same-name wait in one factory must not block its other scenarios.
            unrelated = pool.submit(factory.open, "science")
            with closing(unrelated.result(timeout=5)):
                assert factory.read_settings("science") == ScenarioSettings()
            # A read sees the committed owner without trying to open the generation behind the archive.
            assert pool.submit(reader.read_settings, "math").result(timeout=5).owner == "acme"
        assert archive.result(timeout=5) == storage_id
        with pytest.raises(ScenarioDeletedError):
            opening.result(timeout=5)
        assert reader.read_settings("math") == ScenarioSettings()
        with pytest.raises(ScenarioDeletedError):
            database.storage_id("math")


def test_first_open_reuses_generation_inserted_without_an_advisory_lock(postgres_config):
    url, schema = postgres_config
    with closing(PostgresRecordDatabase(url, schema=schema)) as database, ThreadPoolExecutor(1) as pool:
        with database.transaction() as connection:
            # A worker from before the upgrade relies only on the unique active key.
            stores = database.settings_table.metadata.tables[f"{schema}.record_store"]
            storage_id = "a" * 32
            connection.execute(
                stores.insert().values(
                    storage_id=storage_id, active_key=hashlib.sha256(b"math").hexdigest(), name="math"
                )
            )
            opening = pool.submit(database.storage_id, "math")
            wait_for_blocked_session(connection, connection.scalar(select(func.pg_backend_pid())))
        assert opening.result(timeout=5) == storage_id


def test_open_can_read_the_active_generation_during_a_record_write(postgres_config):
    url, schema = postgres_config
    with closing(PostgresRecordDatabase(url, schema=schema)) as database, ThreadPoolExecutor(1) as pool:
        storage_id = database.storage_id("math")
        with database.transaction() as connection:
            database.check_store(connection, storage_id, write=True)
            assert pool.submit(database.storage_id, "math").result(timeout=5) == storage_id


def test_close_drains_the_active_name_and_rejects_waiting_and_new_work(postgres_config, tmp_path):
    class TaskFiles(LocalTaskFileStore):
        """A local task store that counts calls to verify factory shutdown.

        Each instance starts with a nonnegative integer close_count of zero. Each close call, including
        a repeated call, increments it once before performing the normal LocalTaskFileStore cleanup.
        """

        def __init__(self) -> None:
            super().__init__()
            self.close_count = 0

        def close(self) -> None:
            self.close_count += 1
            super().close()

    files = TaskFiles()
    url, schema = postgres_config
    started = Event()

    def read_settings():
        # Close cannot take this condition until the blocked reader releases it in wait().
        with factory.condition:
            started.set()
            return factory.read_settings("math")

    with (
        closing(PostgresScenarioStorage(url, tmp_path, schema=schema, task_files=files)) as factory,
        ThreadPoolExecutor(2) as pool,
    ):
        with factory.operation("math"):
            waiting = pool.submit(read_settings)
            assert started.wait(timeout=5)
            shutdown = pool.submit(factory.close)
            with pytest.raises(RuntimeError, match="scenario storage is closed"):
                waiting.result(timeout=5)
            with pytest.raises(RuntimeError, match="scenario storage is closed"):
                factory.open("science")
            assert not shutdown.done()
            assert files.close_count == 0
        shutdown.result(timeout=5)
    assert files.close_count == 1
