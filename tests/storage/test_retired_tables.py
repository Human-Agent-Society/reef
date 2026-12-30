"""An open drops the tables of an earlier Reef that no code uses."""

from __future__ import annotations

import logging
from contextlib import closing

import pytest
import sqlalchemy

from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario import postgres
from reef.storage.sql.scenario.schema import SCENARIO_RETIRED_TABLES
from reef.storage.sql.setup import postgres_url


def make_retired_tables(durable) -> None:
    """Make each retired table with one row, as an earlier Reef left it."""
    key = "name TEXT"
    if durable.postgres is not None:
        key = f"storage_id VARCHAR(32) REFERENCES {durable.prefix}record_store (storage_id)"
    for name in SCENARIO_RETIRED_TABLES:
        durable.execute(f"CREATE TABLE {{prefix}}{name} ({key}, document TEXT)")
        durable.execute(f"INSERT INTO {{prefix}}{name} (document) VALUES ('old')")


def retired_tables(durable) -> set[str]:
    listing = "SELECT name FROM sqlite_master WHERE type = 'table'"
    if durable.postgres is not None:
        listing = f"SELECT table_name FROM information_schema.tables WHERE table_schema = '{durable.postgres[1]}'"
    return {name for rows in durable.execute(listing) for (name,) in rows} & set(SCENARIO_RETIRED_TABLES)


def test_an_open_drops_the_retired_tables_and_keeps_the_version_and_the_state(durable):
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(owner="acme"))
        with closing(storage.open("math")) as session:
            session.states.open("runs").write_state_document(key="cursor", document="kept")
    assert retired_tables(durable) == set(), "a new database gets none of them"
    versions = durable.versions()
    # An earlier Reef that opens the database in between makes the tables again.
    for _ in range(2):
        make_retired_tables(durable)
        assert retired_tables(durable) == set(SCENARIO_RETIRED_TABLES)
        with closing(durable.open()) as storage:
            assert storage.read_settings("math").owner == "acme"
            with closing(storage.open("math")) as session:
                assert session.states.open("runs").state_document("cursor") == "kept"
        assert retired_tables(durable) == set() and durable.versions() == versions


@pytest.mark.parametrize("durable", ["postgres"], indirect=True)
def test_a_drop_that_gets_no_lock_leaves_the_tables_to_the_next_open(durable, monkeypatch, caplog):
    monkeypatch.setattr(postgres, "RETIRED_TABLES_LOCK_TIMEOUT", "50ms")
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(owner="acme"))
    make_retired_tables(durable)
    engine = sqlalchemy.create_engine(postgres_url(durable.postgres[0]))
    try:
        with engine.begin() as request, caplog.at_level(logging.WARNING, logger=postgres.logger.name):
            request.execute(sqlalchemy.text(f"SELECT 1 FROM {durable.prefix}record_store FOR KEY SHARE"))
            with closing(durable.open()) as storage:
                assert storage.read_settings("math").owner == "acme"
            assert retired_tables(durable) == set(SCENARIO_RETIRED_TABLES)
    finally:
        engine.dispose()
    assert "stay until the next open" in caplog.text
    with closing(durable.open()):
        assert retired_tables(durable) == set()
