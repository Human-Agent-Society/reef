import os
from contextlib import ExitStack, closing

import pytest

from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import (
    PostgresCoordinationDatabase,
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.served_models import SQLServedModels
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.durable_storage import DurableStorage
from tests.support.work_queue import Coordination


@pytest.fixture
def postgres_config():
    """Use only an explicitly configured test server and a disposable schema."""
    import uuid

    from sqlalchemy import create_engine
    from sqlalchemy.schema import DropSchema

    from reef.storage.sql.setup import postgres_url

    url = os.environ.get("REEF_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("set REEF_TEST_POSTGRES_URL to run PostgreSQL integration tests")
    schema = f"reef_test_{uuid.uuid4().hex}"
    try:
        yield url, schema
    finally:
        engine = create_engine(postgres_url(url), hide_parameters=True)
        try:
            with engine.begin() as connection:
                # A PostgresScenarioStorage without a data store keeps its records in ``<schema>_data``.
                for name in (schema, f"{schema}_data"):
                    connection.execute(DropSchema(name, cascade=True, if_exists=True))
        finally:
            engine.dispose()


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def storage(request, tmp_path):
    """The scenario storage of each backend: SQLite in memory, SQLite in a directory, and PostgreSQL."""
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        opened = PostgresScenarioStorage(url, tmp_path, schema=schema)
    else:
        opened = SQLiteScenarioStorage(None if request.param == "memory" else tmp_path)
    with closing(opened):
        yield opened


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def open_storage(request, tmp_path):
    """Reopen the same store for each reader. Only the in-memory backend shares a handle."""
    with ExitStack() as stack:
        if request.param == "memory":
            memory = stack.enter_context(closing(SQLiteScenarioStorage(None)))
            yield lambda: memory
        elif request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            yield lambda: stack.enter_context(closing(PostgresScenarioStorage(url, tmp_path, schema=schema)))
        else:
            yield lambda: stack.enter_context(closing(SQLiteScenarioStorage(tmp_path)))


@pytest.fixture(params=["sqlite", "postgres"])
def open_durable_storage(request, tmp_path):
    """Open independent connections to the same storage for one test."""
    directory = tmp_path / "files"
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        return lambda: PostgresScenarioStorage(url, directory, schema=schema)
    return lambda: SQLiteScenarioStorage(directory)


@pytest.fixture
def session(storage):
    """The session of the scenario ``math`` in ``storage``, closed after the test."""
    with closing(storage.open("math")) as opened:
        yield opened


@pytest.fixture(params=["sqlite", "postgres"])
def durable(request, tmp_path):
    """Durable scenario storages over one location (``DurableStorage``)."""
    postgres = request.getfixturevalue("postgres_config") if request.param == "postgres" else None
    return DurableStorage(tmp_path, postgres)


@pytest.fixture(params=["sqlite-memory", "sqlite", "postgres"])
def store(request, tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    if request.param == "sqlite-memory":
        opened = SQLiteDataStore(None, task_files)
    elif request.param == "sqlite":
        opened = SQLiteDataStore(tmp_path / "data", task_files)
    else:
        url, schema = request.getfixturevalue("postgres_config")
        opened = PostgresDataStore(url, task_files, schema=schema)
    with closing(task_files), closing(opened):
        yield opened


@pytest.fixture(params=["sqlite", "postgres"])
def open_durable_store(request, tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        yield lambda migrate=False: PostgresDataStore(url, task_files, schema=schema, migrate=migrate)
    else:
        yield lambda migrate=False: SQLiteDataStore(tmp_path / "data", task_files, migrate=migrate)
    task_files.close()


@pytest.fixture(params=["sqlite-memory", "sqlite", "postgres"])
def open_coordination(request, tmp_path):
    """Open the coordination stores of one backend with the given lease and attempt settings."""
    databases = []

    def opened(*, lease_seconds: float = 10, max_attempts: dict[str, int] | None = None) -> Coordination:
        if request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            database = PostgresCoordinationDatabase(url, schema=schema)
        else:
            database = SQLiteCoordinationDatabase(None if request.param == "sqlite-memory" else tmp_path / "c")
        databases.append(database)
        lease = SQLControlLease(database, lease_seconds=lease_seconds)
        queue = SQLWorkQueue(database, lease_seconds=lease_seconds, max_attempts=max_attempts)
        return Coordination(queue, SQLServedModels(queue, lease), lease)

    yield opened
    for database in databases:
        with closing(database):
            pass


@pytest.fixture
def queue():
    """A work queue in memory, for a test of the workers and their leases that does not depend on the backend."""
    with closing(SQLiteCoordinationDatabase(None)) as database:
        yield SQLWorkQueue(database, lease_seconds=10)
