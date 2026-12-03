"""Real PostgreSQL coverage for the dialect and deployment lifecycle boundaries."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier

import pytest

from reef.api.assembly.server import build_dispatcher
from reef.config.layout import translate_layout
from reef.config.loading import load_config
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings, recipe_owned_config, service_config_arguments
from reef.core.errors import ReefError, ScenarioDeletedError
from reef.core.records_types import AgentRecord, RequestType
from reef.core.snapshot import SnapshotRef
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.sql.scenario.postgres import PostgresRecordDatabase, PostgresScenarioStorage, postgres_url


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
        PostgresRecordDatabase(url, schema=schema).close()

    with ThreadPoolExecutor(2) as pool:
        for result in [pool.submit(initialize) for _ in range(2)]:
            result.result()


def test_schema_version_and_database_close(postgres_config):
    url, schema = postgres_config
    database = PostgresRecordDatabase(url, schema=schema)
    with database.transaction() as connection:
        version = database.settings_table.metadata.tables[f"{schema}.schema_version"]
        connection.execute(version.update().values(version=999))
    database.close()
    database.close()
    with pytest.raises(RuntimeError, match="closed"), database.transaction():
        pass
    with pytest.raises(ReefError, match="unsupported PostgreSQL record schema version"):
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


def test_deployment_file_names_a_storage_plugin_with_its_config(tmp_path):
    path = tmp_path / "deployment.yaml"
    path.write_text(
        "storage:\n  record_backend:\n    module: reef.storage.sql.scenario.postgres:PostgresScenarioStorage\n"
        "    config:\n      database_url: postgresql://user:secret@example.invalid/db\n"
        "  coordination_backend: postgres\n  record_database_url: postgresql://user:secret@example.invalid/db\n"
    )
    settings = service_config_from_mapping(translate_layout(load_config(path)))
    assert settings.record_backend == {
        "module": "reef.storage.sql.scenario.postgres:PostgresScenarioStorage",
        "config": {"database_url": "postgresql://user:secret@example.invalid/db"},
    }
    argument = next(argument for argument in service_config_arguments() if argument.name == "record_backend")
    assert (
        argument.parse("reef.storage.sql.scenario.sqlite:SQLiteScenarioStorage")
        == "reef.storage.sql.scenario.sqlite:SQLiteScenarioStorage"
    )
    assert argument.parse('{"module": "a.b:C"}') == {"module": "a.b:C"}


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


@pytest.mark.parametrize("backend", ["sqlite", "postgres", "sqlite-plugin", "postgres-plugin"])
def test_deployment_selects_record_backend(backend, request, tmp_path):
    values: dict = {}
    if backend == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        values = {"record_backend": backend, "record_database_url": url, "record_database_schema": schema}
    elif backend == "sqlite-plugin":
        values = {
            "record_backend": "reef.storage.sql.scenario.sqlite:SQLiteScenarioStorage",
            "coordination_backend": "sqlite",
        }
    elif backend == "postgres-plugin":
        url, schema = request.getfixturevalue("postgres_config")
        plugin = {
            "module": "reef.storage.sql.scenario.postgres:PostgresScenarioStorage",
            "config": {"database_url": url, "schema": schema},
        }
        # The records are record items, so a new host needs the data store in PostgreSQL too.
        values = {
            "record_backend": plugin,
            "coordination_backend": "postgres",
            "data_store": {
                "module": "reef.storage.sql.data.store:PostgresDataStore",
                "config": {"database_url": url, "schema": f"{schema}_data"},
            },
            "record_database_url": url,
            "record_database_schema": schema,
        }
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_repository=str(tmp_path / "artifacts.git"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        **values,
    )
    for restart in (False, True):
        if restart and backend.startswith("postgres"):
            # PostgreSQL keeps all scenario state, so a new host starts from an empty record directory.
            settings = replace(settings, agent_record_dir=str(tmp_path / "new-host-records"))
        dispatcher = build_dispatcher(settings)
        try:
            scenario = dispatcher.get_or_create_scenario("math")
            # The records are record items of the data store, which follows the record backend (RFC #1219).
            assert isinstance(scenario.records, ItemRecordStore)
            if restart:
                assert scenario.records.read("math", "first") == record()
            else:
                scenario.records.append(record())
        finally:
            dispatcher.close()


def _fake_postgres_engine(monkeypatch, module_path: str):
    """Patch ``create_engine`` in ``module_path`` and record compiled advisory-lock SQL statements."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from sqlalchemy.dialects import postgresql

    executed: list[str] = []

    class FakeResult:
        def __init__(self, scalar_val=None, rows=()):
            self._scalar = scalar_val
            self._rows = list(rows)

        def scalars(self):
            return self

        def mappings(self):
            return self

        def all(self):
            return self._rows

        def __iter__(self):
            return iter(self._rows)

    class FakeConnection:
        dialect = postgresql.dialect()

        def _run_ddl_visitor(self, *args, **kwargs):
            pass

        def execute(self, stmt, *args, **kwargs):
            sql = str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
            executed.append(sql)
            if "schema_version" in sql and sql.lstrip().upper().startswith("SELECT"):
                from reef.storage.sql.scenario.postgres import POSTGRES_SCHEMA_VERSION

                return FakeResult(rows=[POSTGRES_SCHEMA_VERSION])
            if "data_schema_version" in sql and sql.lstrip().upper().startswith("SELECT"):
                return FakeResult(rows=[])
            return FakeResult()

        def scalar(self, stmt, *args, **kwargs):
            self.execute(stmt, *args, **kwargs)
            return True

        def commit(self):
            pass

    @contextmanager
    def begin_ctx():
        yield FakeConnection()

    engine = MagicMock()
    engine.begin.side_effect = begin_ctx
    engine.connect.side_effect = begin_ctx
    monkeypatch.setattr(f"{module_path}.create_engine", lambda *a, **kw: engine)
    return executed


def test_advisory_lock_namespace_defaults_and_validation():
    from reef.storage.sql.setup import advisory_lock_key, resolve_advisory_lock_namespace

    assert resolve_advisory_lock_namespace("my_schema", None) == "my_schema"
    assert resolve_advisory_lock_namespace("my_schema", "worker_1") == "worker_1"
    with pytest.raises(ValueError, match="advisory_lock_namespace"):
        resolve_advisory_lock_namespace("my_schema", "")
    with pytest.raises(ValueError, match="advisory_lock_namespace"):
        resolve_advisory_lock_namespace("my_schema", "   ")

    k_default = advisory_lock_key("reef-data-pack", "owner", namespace="my_schema")
    k_same = advisory_lock_key("reef-data-pack", "owner", namespace=resolve_advisory_lock_namespace("my_schema", None))
    k_other = advisory_lock_key("reef-data-pack", "owner", namespace="worker_2")
    assert k_default == k_same
    assert k_default != k_other


def test_postgres_stores_scope_advisory_locks_by_namespace(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from reef.storage.data.tasks import LocalTaskFileStore
    from reef.storage.sql.coordination.store import PostgresCoordinationDatabase
    from reef.storage.sql.data.call_totals import CallTotals
    from reef.storage.sql.data.store import PostgresDataStore
    from reef.storage.sql.scenario.postgres import PostgresScenarioDatabase
    from reef.storage.sql.setup import advisory_lock_key

    rec_sql = _fake_postgres_engine(monkeypatch, "reef.storage.sql.scenario.postgres")
    db = PostgresRecordDatabase("postgresql://u@localhost/db", schema="shared_schema", advisory_lock_namespace="w1")
    assert str(advisory_lock_key("reef-record-schema", namespace="w1")) in rec_sql[0]
    with pytest.raises(ValueError, match="database URL"):
        PostgresScenarioDatabase(db, advisory_lock_namespace="w2")
    db.close()

    coord_sql = _fake_postgres_engine(monkeypatch, "reef.storage.sql.coordination.store")
    coord = PostgresCoordinationDatabase(
        "postgresql://u@localhost/db", schema="shared_coord", advisory_lock_namespace="w1"
    )
    assert str(advisory_lock_key("reef-coordination-schema", namespace="w1")) in coord_sql[0]
    coord.close()

    data_sql = _fake_postgres_engine(monkeypatch, "reef.storage.sql.data.store")
    monkeypatch.setattr("reef.storage.sql.data.store.upgrade_schema", lambda *a, **kw: None)
    monkeypatch.setattr(CallTotals, "start_call_total_fill", lambda self, conn: None)
    store = PostgresDataStore(
        "postgresql://u@localhost/db",
        LocalTaskFileStore(tmp_path / "tasks"),
        schema="shared_data",
        advisory_lock_namespace="w1",
    )
    assert str(advisory_lock_key("reef-data-schema", namespace="w1")) in data_sql[0]
    with store.pack_lock("owner1") as locked:
        assert locked
    assert any(str(advisory_lock_key("reef-data-pack", "owner1", namespace="w1")) in s for s in data_sql)
    conn = MagicMock()
    store.lock_scenarios(conn, "owner1", ["scen1"])
    assert conn.execute.called
    store.close()
