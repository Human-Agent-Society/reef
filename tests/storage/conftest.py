import os
from contextlib import closing

import pytest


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


@pytest.fixture
def postgres_database(postgres_config):
    from reef.storage.sql.scenario.postgres import PostgresRecordDatabase

    url, schema = postgres_config
    database = PostgresRecordDatabase(url, schema=schema)
    try:
        yield database
    finally:
        database.close()


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def storage(request, tmp_path):
    """The scenario storage of each backend: SQLite in memory, SQLite in a directory, and PostgreSQL."""
    from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

    if request.param == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        opened = PostgresScenarioStorage(url, tmp_path, schema=schema)
    else:
        opened = SQLiteScenarioStorage(None if request.param == "memory" else tmp_path)
    with closing(opened):
        yield opened
