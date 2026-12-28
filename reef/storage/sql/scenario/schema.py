"""The versions of a scenario database's tables, and the steps that upgrade them (``upgrade_schema``).

Both databases use the same versions. A PostgreSQL record schema records its version in ``schema_version``, and
a Reef before these steps wrote version 23 or 24 there. A SQLite scenario database records its version in a
table of the same name, and a database without that table is at version 23. Each step rewrites the old names
of stored settings and evaluations to the current names (RFC #2667), so the stores read the current names only.
"""

from __future__ import annotations

import json

from sqlalchemy import BigInteger, Column, MetaData, Table, Text, select, update
from sqlalchemy.engine import Connection

from reef.core.evaluation.requests import LEGACY_SANDBOX_KEY
from reef.protocol.base import JsonValue
from reef.storage.sql.schema_upgrades import SchemaStep

#: The table that holds the version of a scenario database's tables.
SCENARIO_VERSION_TABLE = "schema_version"
#: The version of a scenario database before the first step: the version of a SQLite database without
#: ``SCENARIO_VERSION_TABLE``, and the lowest version of a PostgreSQL record schema that a Reef opens.
SCENARIO_FIRST_VERSION = 23

#: The name under which a Reef before RFC #1918 stored the ``samples_config`` setting.
OLDER_SAMPLES_CONFIG_NAME = "record2sample_config"
#: The name of the settings row in which an earlier Reef stored the recipe of a scenario. No scenario runs one any
#: more, so a deployment with a registered scenario that has the row does not start (``StoredRecipeError``).
RECIPE_SETTING = "recipe"


def settings_table(connection: Connection, schema: str | None) -> Table:
    """The ``scenario_setting`` table of the database of ``connection``, as stored. Its primary key is ``name``
    and, in a PostgreSQL record schema, also ``storage_id``."""
    return Table("scenario_setting", MetaData(schema=schema), autoload_with=connection)


def replace_setting(connection: Connection, table: Table, row: dict[str, object], value: JsonValue) -> None:
    """Store ``value`` as the ``value_json`` of the settings ``row`` of ``table``, if the row has not changed.

    A Reef that has not upgraded can still replace the row while a PostgreSQL store opens. Its value then stays."""
    key = [column == row[column.name] for column in table.primary_key.columns]
    connection.execute(
        update(table)
        .where(*key, table.c.value_json == row["value_json"])
        .values(value_json=json.dumps(value, ensure_ascii=False))
    )


class SamplesConfigName(SchemaStep):
    """Version 23 to 24 of the scenario tables: each ``record2sample_config`` setting becomes ``samples_config``.

    A row moves only when its scenario has no ``samples_config`` row: a Reef that wrote both names wrote one value.
    The step then deletes every ``record2sample_config`` row. The scope of a row is each primary key column of the
    settings table except ``name``."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        table = settings_table(connection, schema)
        scope = [column for column in table.primary_key.columns if column.name != "name"]
        older = connection.execute(select(table).where(table.c.name == OLDER_SAMPLES_CONFIG_NAME)).mappings().all()
        for row in older:
            same_scope = [column == row[column.name] for column in scope]
            if connection.execute(select(table.c.name).where(table.c.name == "samples_config", *same_scope)).first():
                continue
            connection.execute(table.insert().values({**row, "name": "samples_config"}))
        connection.execute(table.delete().where(table.c.name == OLDER_SAMPLES_CONFIG_NAME))


class RecipeReferences(SchemaStep):
    """Version 24 to 25 of the scenario tables: it changes nothing. The step rewrote stored recipes, and a
    deployment refuses to start with one before the steps run (``RECIPE_SETTING``)."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        return


class EvaluationSandbox(SchemaStep):
    """Version 25 to 26 of the scenario tables: the top-level key ``environment`` (``LEGACY_SANDBOX_KEY``) of each
    stored evaluation request and of each ``artifact_evaluation`` setting becomes ``sandbox``, at the same value.

    A Reef before the rename stored the sandbox provider of an evaluation under ``environment``. A request or a
    setting that holds both keys stays as it is: no Reef wrote one, and no Reef reads one. The step keeps the form
    of each stored value: the request JSON has sorted keys, and the setting keeps the order of its keys."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        def renamed(value: JsonValue) -> dict[str, JsonValue] | None:
            if not isinstance(value, dict) or LEGACY_SANDBOX_KEY not in value or "sandbox" in value:
                return None
            return {("sandbox" if key == LEGACY_SANDBOX_KEY else key): item for key, item in value.items()}

        # The columns that the step reads and writes; each version since 23 has them.
        evaluations = Table(
            "artifact_evaluation",
            MetaData(schema=schema),
            Column("sequence", BigInteger, primary_key=True),
            Column("request_json", Text),
        )
        # The old key is a top-level key of the JSON text, so the filter finds every row that can hold it.
        old_key = json.dumps(LEGACY_SANDBOX_KEY)
        rows = connection.execute(
            select(evaluations.c.sequence, evaluations.c.request_json).where(
                evaluations.c.request_json.contains(old_key)
            )
        ).all()
        for sequence, request_json in rows:
            request = renamed(json.loads(request_json))
            if request is not None:
                connection.execute(
                    update(evaluations)
                    .where(evaluations.c.sequence == sequence)
                    .values(request_json=json.dumps(request, ensure_ascii=False, sort_keys=True))
                )
        settings = settings_table(connection, schema)
        stored = connection.execute(select(settings).where(settings.c.name == "artifact_evaluation")).mappings().all()
        for row in stored:
            setting = renamed(json.loads(row["value_json"]))
            if setting is not None:
                replace_setting(connection, settings, dict(row), setting)


#: The steps of the scenario tables, in the order of their versions: ``SCENARIO_SCHEMA_STEPS[0]`` upgrades
#: ``SCENARIO_FIRST_VERSION``.
SCENARIO_SCHEMA_STEPS: tuple[SchemaStep, ...] = (SamplesConfigName(), RecipeReferences(), EvaluationSandbox())

#: The indexes of the scenario tables that a database of an earlier Reef can lack. An index changes no stored value,
#: so it needs no new version: each open makes the missing ones (``create_added_indexes``), and an earlier Reef still
#: opens the database. The names of both layouts are here: the SQLite layout and the PostgreSQL layout, whose tables
#: have a ``storage_id`` column.
SCENARIO_ADDED_INDEXES = frozenset(
    {
        "artifact_evaluation_created_seq",
        "artifact_evaluation_state_created_seq",
        "artifact_evaluation_storage_created_seq",
        "artifact_evaluation_storage_state_created_seq",
        "artifact_evaluation_start_pending",
    }
)


#: The tables of an earlier Reef that no code reads or writes: the tasks that a scenario generated, and the documents
#: beside them. A drop needs no new version, because an earlier Reef still opens the database and makes the tables again,
#: empty. A new version would stop each process of the earlier release that starts during a rolling upgrade.
SCENARIO_RETIRED_TABLES = ("task_generation", "candidate_task", "task_document")


def drop_retired_tables(connection: Connection, schema: str | None) -> None:
    """Drop each table of ``SCENARIO_RETIRED_TABLES`` that the database has, with its rows, in the caller's
    transaction."""
    tables = MetaData(schema=schema)
    for name in SCENARIO_RETIRED_TABLES:
        Table(name, tables).drop(connection, checkfirst=True)


def create_added_indexes(connection: Connection, metadata: MetaData) -> None:
    """Make each index of ``metadata`` in ``SCENARIO_ADDED_INDEXES`` that the database does not have.

    ``upgrade_schema`` makes the missing tables only, so a table that an earlier Reef made gets the later indexes
    here. Runs in the caller's transaction, after ``upgrade_schema``.
    """
    for table in metadata.tables.values():
        for index in table.indexes:
            if index.name in SCENARIO_ADDED_INDEXES:
                index.create(connection, checkfirst=True)


__all__ = [
    "RECIPE_SETTING",
    "SCENARIO_ADDED_INDEXES",
    "SCENARIO_FIRST_VERSION",
    "SCENARIO_RETIRED_TABLES",
    "SCENARIO_SCHEMA_STEPS",
    "SCENARIO_VERSION_TABLE",
    "create_added_indexes",
    "drop_retired_tables",
]
