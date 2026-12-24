"""Durable scenario storages, and the SQL that leaves their tables as an older Reef did."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import sqlalchemy

from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.schema import SCENARIO_FIRST_VERSION
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.storage.sql.setup import postgres_url


class DurableStorage:
    """Durable scenario storages over one location, and the SQL that leaves their tables as an older Reef did.

    ``prefix`` is the prefix of a table name in that SQL: the schema in PostgreSQL, and nothing in SQLite. ``scope``
    is the scope columns of a settings row, with a trailing comma, or nothing in SQLite."""

    def __init__(self, tmp_path, postgres: tuple[str, str] | None) -> None:
        self.tmp_path = tmp_path
        self.postgres = postgres
        self.prefix = "" if postgres is None else f"{postgres[1]}."
        self.scope = "" if postgres is None else "storage_id, "

    def open(self):
        if self.postgres is None:
            return SQLiteScenarioStorage(self.tmp_path)
        url, schema = self.postgres
        return PostgresScenarioStorage(url, self.tmp_path, schema=schema)

    def execute(self, statement: str) -> list[list[tuple]]:
        """Run ``statement`` in each database, and return the rows of each."""
        statement = statement.replace("{prefix}", self.prefix).replace("{scope}", self.scope)
        if self.postgres is None:
            results = []
            for database in sorted(self.tmp_path.glob("*.sqlite3")):
                with closing(sqlite3.connect(database)) as connection, connection:
                    results.append(connection.execute(statement).fetchall())
            return results
        engine = sqlalchemy.create_engine(postgres_url(self.postgres[0]))
        try:
            with engine.begin() as connection:
                result = connection.execute(sqlalchemy.text(statement))
                return [[tuple(row) for row in result] if result.returns_rows else []]
        finally:
            engine.dispose()

    def set_version(self, version: int) -> None:
        """Leave the tables at ``version``. A SQLite database of a Reef before the steps has no version table."""
        if self.postgres is None and version == SCENARIO_FIRST_VERSION:
            self.execute("DROP TABLE schema_version")
        else:
            self.execute(f"UPDATE {{prefix}}schema_version SET version = {version}")

    def versions(self) -> set[int]:
        return {version for rows in self.execute("SELECT version FROM {prefix}schema_version") for (version,) in rows}
