"""Real PostgreSQL coverage for the dialect and deployment lifecycle boundaries."""

import hashlib
import itertools
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import replace
from threading import Barrier, Event
from time import monotonic, sleep

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import Connection, create_engine, func, select, text

from reef.config.layout import translate_layout
from reef.config.loading import load_config
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.core.errors import ScenarioDeletedError
from reef.deploy.server.startup import build_dispatcher
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.data.store import PostgresDataStore
from reef.storage.sql.scenario.postgres import (
    PostgresRecordDatabase,
    PostgresScenarioDatabase,
    PostgresScenarioStorage,
)
from reef.storage.sql.setup import advisory_lock_key, advisory_lock_namespace_of, postgres_url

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
        barrier.wait(timeout=60)
        with closing(PostgresRecordDatabase(url, schema=schema)) as database:
            barrier.wait(timeout=60)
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
    with pytest.raises(ValueError, match=r"record-backend must be a string"):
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
    deadline = monotonic() + 60
    while True:
        connection.execute(select(func.pg_stat_clear_snapshot()))
        waiting = connection.scalar(
            text("SELECT pid FROM pg_stat_activity WHERE :pid = ANY(pg_blocking_pids(pid))"), {"pid": blocker}
        )
        if waiting is not None:
            return int(waiting)
        assert monotonic() < deadline, "no database session blocked on the held transaction"
        sleep(0.01)


# Fixes: 988dae42e
def test_open_waiting_for_archive_cannot_recreate_a_deleted_scenario(postgres_config, tmp_path):
    cases = itertools.count()

    @settings(max_examples=3, deadline=None)
    @given(st.text("abcdef", min_size=1, max_size=8), st.text("abcd", min_size=1, max_size=8))
    @example("math", "acme")
    def check(name, owner):
        # Each race needs an unarchived name, including while shrinking.
        scenario = f"{name}-{next(cases)}"
        url, schema = postgres_config
        with (
            closing(PostgresRecordDatabase(url, schema=schema)) as database,
            closing(PostgresRecordDatabase(url, schema=f"{schema}_data")) as independent,
            closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as factory,
            closing(PostgresScenarioStorage(url, tmp_path, schema=schema)) as reader,
            ThreadPoolExecutor(3) as pool,
        ):
            storage_id = database.storage_id(scenario)
            factory.write_settings(scenario, ScenarioSettings(owner=owner))
            with database.transaction() as connection:
                # Hold the generation so archive cannot finish before the opener arrives.
                database.check_store(connection, storage_id, write=True)
                blocker = connection.scalar(select(func.pg_backend_pid()))
                archive = pool.submit(database.archive, scenario)
                archiver = wait_for_blocked_session(connection, blocker)
                opening = pool.submit(factory.open, scenario)
                wait_for_blocked_session(connection, archiver)
                other = pool.submit(independent.storage_id, scenario)
                assert other.result(timeout=60) == independent.storage_id(scenario)
                # A same-name wait in one factory must not block its other scenarios.
                unrelated = pool.submit(factory.open, "science")
                with closing(unrelated.result(timeout=60)):
                    assert factory.read_settings("science") == ScenarioSettings()
                # A read sees the committed owner without trying to open the generation behind the archive.
                assert pool.submit(reader.read_settings, scenario).result(timeout=60).owner == owner
            assert archive.result(timeout=60) == storage_id
            with pytest.raises(ScenarioDeletedError):
                opening.result(timeout=60)
            assert reader.read_settings(scenario) == ScenarioSettings()
            with pytest.raises(ScenarioDeletedError):
                database.storage_id(scenario)
            with pytest.raises(ScenarioDeletedError):
                reader.open(scenario)
            # The original generation survives as an archive and there is no replacement generation.
            stores = database.settings_table.metadata.tables[f"{schema}.record_store"]
            with database.transaction() as connection:
                archived = connection.execute(
                    select(stores.c.storage_id, stores.c.active_key).where(stores.c.name == scenario)
                )
                assert archived.all() == [(storage_id, None)]

    check()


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
        assert opening.result(timeout=60) == storage_id


def test_open_can_read_the_active_generation_during_a_record_write(postgres_config):
    url, schema = postgres_config
    with closing(PostgresRecordDatabase(url, schema=schema)) as database, ThreadPoolExecutor(1) as pool:
        storage_id = database.storage_id("math")
        with database.transaction() as connection:
            database.check_store(connection, storage_id, write=True)
            assert pool.submit(database.storage_id, "math").result(timeout=60) == storage_id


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
            assert started.wait(timeout=60)
            shutdown = pool.submit(factory.close)
            with pytest.raises(RuntimeError, match="scenario storage is closed"):
                waiting.result(timeout=60)
            with pytest.raises(RuntimeError, match="scenario storage is closed"):
                factory.open("science")
            assert not shutdown.done()
            assert files.close_count == 0
        shutdown.result(timeout=60)
    assert files.close_count == 1


def held_advisory_locks(connection: Connection) -> set[int]:
    """The keys of the transaction locks that ``connection`` holds, as signed 64-bit numbers."""
    rows = connection.execute(
        text(
            "SELECT classid::bigint, objid::bigint FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid()"
        )
    )
    keys = {(high << 32) | low for high, low in rows}
    return {key - 2**64 if key >= 2**63 else key for key in keys}


def test_the_default_advisory_lock_keys_stay_those_of_earlier_releases():
    """An old and a new process that share a schema must exclude each other during an upgrade."""
    for names in (("reef-record-schema",), ("reef-record-generation", "math"), ("reef-data-use", "acme", "math")):
        prefix, *parts = names
        digest = hashlib.sha256(":".join((prefix, "reef_records", *parts)).encode()).digest()
        namespace = advisory_lock_namespace_of("reef_records", None)
        assert advisory_lock_key(prefix, *parts, namespace=namespace) == int.from_bytes(digest[:8], "big", signed=True)


@pytest.mark.parametrize("namespace", ["", "  "])
def test_an_empty_advisory_lock_namespace_is_refused(namespace):
    with pytest.raises(ValueError, match="advisory_lock_namespace"):
        advisory_lock_namespace_of("reef_records", namespace)


def test_a_store_takes_its_locks_in_its_namespace(postgres_config, tmp_path):
    url, schema = postgres_config
    with closing(PostgresScenarioStorage(url, tmp_path, schema=schema, advisory_lock_namespace="worker-1")) as storage:
        database, data = storage._database, storage.data
        assert isinstance(data, PostgresDataStore)
        with database.transaction() as connection:
            database.lock_generation(connection, "math")
            assert held_advisory_locks(connection) == {
                advisory_lock_key("reef-record-generation", "math", namespace="worker-1")
            }
            with pytest.raises(ValueError, match="advisory_lock_namespace"):
                PostgresScenarioDatabase(database, name="math", advisory_lock_namespace="worker-2")
        assert data.database.engine is not None
        with data.database.engine.begin() as connection:
            data.database.lock_scenarios(connection, "acme", ["math"])
            assert held_advisory_locks(connection) == {
                advisory_lock_key("reef-data-use", "acme", "math", namespace="worker-1_data")
            }


def test_two_namespaces_do_not_wait_for_each_other(postgres_config):
    url, schema = postgres_config
    with (
        closing(PostgresRecordDatabase(url, schema=schema, advisory_lock_namespace="worker-1")) as first,
        closing(PostgresRecordDatabase(url, schema=schema, advisory_lock_namespace="worker-2")) as second,
        first.transaction() as one,
        second.transaction() as two,
    ):
        first.lock_generation(one, "math")
        two.execute(text("SET LOCAL lock_timeout = '2s'"))
        second.lock_generation(two, "math")


def test_the_coordination_store_scopes_its_namespace(postgres_config, tmp_path):
    url, schema = postgres_config
    coordination = open_coordination(
        "postgres",
        agent_record_dir=str(tmp_path),
        record_database_url=url,
        record_database_schema=schema,
        advisory_lock_namespace="worker-1",
    )
    try:
        assert isinstance(coordination.database, PostgresCoordinationDatabase)
        assert coordination.database.advisory_lock_namespace == "worker-1_coordination"
    finally:
        coordination.database.close()


def test_postgres_pools_reuse_concurrent_readers_without_changing_the_next_transaction(postgres_config):
    url, schema = postgres_config
    with (
        closing(LocalTaskFileStore()) as files,
        closing(PostgresDataStore(url, files, schema=schema)) as data,
        closing(PostgresCoordinationDatabase(url, schema=schema)) as coordination,
        closing(PostgresRecordDatabase(url, schema=schema)) as records,
    ):
        for read in (
            lambda: data.database.transaction(single_read=True),
            coordination.read,
            lambda: records.transaction(single_read=True),
        ):
            samples = []
            for _ in range(2):
                with ExitStack() as stack:
                    connections = [stack.enter_context(read()) for _ in range(7)]
                    assert all(c.connection.driver_connection.autocommit for c in connections)
                    samples.append({c.scalar(select(func.pg_backend_pid())) for c in connections})
            assert len(samples[0]) == 7 and samples[0] == samples[1]
        for snapshot in (
            data.database.transaction(read_only=True),
            coordination.connection(repeatable_read=True),
            records.transaction(read_only=True),
        ):
            with snapshot as connection:
                assert connection.exec_driver_sql("SHOW transaction_isolation").scalar() == "repeatable read"
                assert not connection.connection.driver_connection.autocommit
        for write in (data.database.transaction(), coordination.connection(write=True), records.transaction()):
            with write as connection:
                assert not connection.connection.driver_connection.autocommit
