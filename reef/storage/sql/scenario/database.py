"""The database of one scenario's state (``SQLScenarioDatabase``): its settings table, and the transactions that
the scenario's commit, sample, task and evaluation stores share. ``sqlite`` and ``postgres`` implement it."""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager

from sqlalchemy import Table, delete, insert, select, update
from sqlalchemy.engine import Connection

from reef.core.serving_config import ServingConfig
from reef.core.values import JsonValue
from reef.storage.scenario.commit_history import Closeable
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.tables import ScopedTable


#: The name under which a Reef before RFC #1918 stored the ``samples_config`` setting.
OLDER_SAMPLES_CONFIG_NAME = "record2sample_config"


def move_older_samples_config(connection: Connection, table: Table) -> None:
    """Store each ``record2sample_config`` row of the settings ``table`` as ``samples_config``, and delete it.

    A row moves only when its scenario has no ``samples_config`` row: a Reef that wrote both keys wrote one value.
    The key of a row is every primary key column of ``table`` except ``name``. The call changes nothing when no
    older row is left, so a store can run it each time it opens its database.
    """
    scope = [column for column in table.primary_key.columns if column.name != "name"]
    older = connection.execute(select(table).where(table.c.name == OLDER_SAMPLES_CONFIG_NAME)).mappings().all()
    for row in older:
        same_scope = [column == row[column.name] for column in scope]
        if connection.execute(select(table.c.name).where(table.c.name == "samples_config", *same_scope)).first():
            continue
        connection.execute(insert(table).values({**row, "name": "samples_config"}))
    connection.execute(delete(table).where(table.c.name == OLDER_SAMPLES_CONFIG_NAME))


#: The module prefix of a recipe class reference before the recipe package moved into ``reef.control``, and after.
OLDER_RECIPE_MODULE_PREFIX = "reef.recipe."
RECIPE_MODULE_PREFIX = "reef.control.recipe."


def move_older_recipe_references(connection: Connection, table: Table) -> None:
    """Rewrite each ``reef.recipe.`` class reference of the ``recipe`` rows of the settings ``table`` to
    ``reef.control.recipe.``.

    A reference is a string value of a row's JSON, at any depth, that starts with ``reef.recipe.``: the
    ``implementation`` of the mounted recipe and of each component of a composite recipe. The rest of the string and
    every other value stay. The call changes nothing when no such reference is left, so a store can run it each time
    it opens its database. Remove it with the next record schema version.
    """

    def moved(value: JsonValue) -> JsonValue:
        if isinstance(value, str) and value.startswith(OLDER_RECIPE_MODULE_PREFIX):
            return RECIPE_MODULE_PREFIX + value.removeprefix(OLDER_RECIPE_MODULE_PREFIX)
        if isinstance(value, list):
            return [moved(item) for item in value]
        if isinstance(value, dict):
            return {key: moved(item) for key, item in value.items()}
        return value

    older = connection.execute(
        select(table).where(table.c.name == "recipe", table.c.value_json.contains(f'"{OLDER_RECIPE_MODULE_PREFIX}'))
    ).mappings()
    for row in older.all():
        key = [column == row[column.name] for column in table.primary_key.columns]
        value_json = json.dumps(moved(json.loads(row["value_json"])), ensure_ascii=False)
        connection.execute(update(table).where(*key).values(value_json=value_json))


class SQLScenarioDatabase(Closeable):
    """The database of one scenario's state: its settings, and the tables of the stores that share its transactions.

    Values: ``settings`` is the settings table, and ``scope`` maps its namespace columns to their values (empty in a
    database of one scenario, ``storage_id`` in the PostgreSQL record database). A subclass gives ``_transaction``
    and ``_write_if_absent``.

    Purpose: the task, sample, evaluation and commit stores of a session run their SQL in its transactions.
    """

    def __init__(self, settings: Table, scope: Mapping[str, str] | None = None) -> None:
        self._settings = ScopedTable(settings, dict(scope or {}))

    @abstractmethod
    def _transaction(self, *, write: bool) -> AbstractContextManager[Connection]:
        """Supply one connection with the isolation and local serialization needed. A write scope serializes the
        writers of the scenario across connections. An adapter that joins an outer transaction leaves its end to
        that transaction's owner."""

    @abstractmethod
    def _write_if_absent(
        self,
        connection: Connection,
        table: Table,
        values: Mapping[str, object] | Sequence[Mapping[str, object]],
    ) -> bool:
        """Insert one or more rows, ignoring duplicate keys; report any insertion. Adapters must return an accurate
        result without assuming that every driver gives the INSERT rowcount."""

    def read_settings(self) -> ScenarioSettings:
        """The scenario's settings; defaults when none are stored."""
        table = self._settings.table
        with self._transaction(write=False) as connection:
            rows = connection.execute(select(table.c.name, table.c.value_json).where(self._settings.condition()))
            values = {name: json.loads(value_json) for name, value_json in rows}
        return ScenarioSettings(
            training_mode=values.get("training_mode"),
            artifact_evaluation=values.get("artifact_evaluation"),
            activation=values.get("activation"),
            owner=values.get("owner"),
            serving_config=ServingConfig.from_json(values.get("serving_config", {})),
            serves=values.get("serves", True),
            samples_config=values.get("samples_config", {}),
            recipe=values.get("recipe"),
        )

    def write_settings(self, settings: ScenarioSettings) -> None:
        """Replace the stored settings in one transaction; a ``None`` setting, a true ``serves`` and an empty
        ``samples_config`` are not stored."""
        table = self._settings.table
        values = {
            "training_mode": settings.training_mode,
            "artifact_evaluation": (
                None if settings.artifact_evaluation is None else dict(settings.artifact_evaluation)
            ),
            "activation": None if settings.activation is None else dict(settings.activation),
            "owner": settings.owner,
            "serving_config": settings.serving_config.to_json() or None,
            "serves": None if settings.serves else False,
            "samples_config": dict(settings.samples_config) or None,
            "recipe": None if settings.recipe is None else dict(settings.recipe),
        }
        rows = [
            {**self._settings.scope, "name": name, "value_json": json.dumps(value, ensure_ascii=False)}
            for name, value in values.items()
            if value is not None
        ]
        with self._transaction(write=True) as connection:
            connection.execute(table.delete().where(self._settings.condition()))
            if rows:
                connection.execute(table.insert(), rows)
