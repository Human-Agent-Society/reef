"""The database of one scenario's state (``SQLScenarioDatabase``): its settings table, and the transactions that
the scenario's commit, sample, task and evaluation stores share. ``sqlite`` and ``postgres`` implement it."""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager

from sqlalchemy import Row, Table, delete, select, update
from sqlalchemy.engine import Connection

from reef.core.serving_config import ServingConfig
from reef.core.trainer_stores import TrainerStores
from reef.storage.scenario.commit_history import Closeable
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.tables import ScopedTable

#: The name of the settings row that holds a scenario's ``TrainerStores``. ``ScenarioSettings`` does not hold it: a
#: change or a rollback of the settings must not change it.
TRAINER_STORES_SETTING = "trainer_stores"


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

    def evaluation_settings_in(self, connection: Connection) -> str | None:
        """Read the configured automatic evaluation in the transaction publishing its artifact."""
        table = self._settings.table
        return connection.scalar(
            select(table.c.value_json).where(self._settings.condition(), table.c.name == "artifact_evaluation")
        )

    def read_settings(self) -> ScenarioSettings:
        """The scenario's settings; defaults when none are stored."""
        with self._transaction(write=False) as connection:
            return self.read_settings_in(connection, self._settings)

    @staticmethod
    def read_settings_in(connection: Connection, settings: ScopedTable) -> ScenarioSettings:
        """Read a store's settings from the same snapshot that selected its generation. A row of another name, such as
        one that an earlier Reef stored, is not read, and the next ``write_settings`` removes it."""
        table = settings.table
        rows = connection.execute(select(table.c.name, table.c.value_json).where(settings.condition()))
        return SQLScenarioDatabase.settings_of(rows)

    @staticmethod
    def settings_of(rows: Iterable[Row[str, str]]) -> ScenarioSettings:
        """The settings in ``rows``, the name and the JSON value of each stored one."""
        values = {name: json.loads(value_json) for name, value_json in rows}
        return ScenarioSettings(
            owner_change_step=values.get("owner_change_step"),
            artifact_evaluation=values.get("artifact_evaluation"),
            activation=values.get("activation"),
            owner=values.get("owner"),
            serving_config=ServingConfig.from_json(values.get("serving_config", {})),
            serves=values.get("serves", True),
        )

    def read_trainer_stores(self) -> TrainerStores | None:
        """The scenario's ``TrainerStores``, or None when none are stored."""
        with self._transaction(write=False) as connection:
            return self.read_trainer_stores_in(connection, self._settings)

    @staticmethod
    def read_trainer_stores_in(connection: Connection, settings: ScopedTable) -> TrainerStores | None:
        table = settings.table
        value_json = connection.execute(
            select(table.c.value_json).where(settings.condition(), table.c.name == TRAINER_STORES_SETTING)
        ).scalar_one_or_none()
        return None if value_json is None else TrainerStores.from_json(json.loads(value_json))

    def keep_trainer_stores(self, stores: TrainerStores) -> TrainerStores:
        """Store ``stores`` unless the scenario has some; return the stored value."""
        row = {**self._settings.scope, "name": TRAINER_STORES_SETTING, "value_json": json.dumps(stores.to_json())}
        with self._transaction(write=True) as connection:
            self._write_if_absent(connection, self._settings.table, row)
            return self.read_trainer_stores_in(connection, self._settings) or stores

    @staticmethod
    def advance_owner_change_in(
        connection: Connection, settings: ScopedTable, expected: ScenarioSettings
    ) -> ScenarioSettings | None:
        """Advance only the marker. The caller holds the settings writer lock until commit."""
        table = settings.table
        current = SQLScenarioDatabase.read_settings_in(connection, settings)
        changed = current.after_owner_step(expected)
        if changed is None:
            return None
        marker = settings.condition() & (table.c.name == "owner_change_step")
        if changed.owner_change_step is None:
            connection.execute(delete(table).where(marker))
        else:
            connection.execute(update(table).where(marker).values(value_json=json.dumps(changed.owner_change_step)))
        return changed

    def write_settings(self, settings: ScenarioSettings) -> None:
        """Replace the stored settings in one transaction; a ``None`` setting and a true ``serves`` are not stored.
        The scenario's ``TrainerStores`` stay."""
        table = self._settings.table
        values = {
            "owner_change_step": settings.owner_change_step,
            "artifact_evaluation": (
                None if settings.artifact_evaluation is None else dict(settings.artifact_evaluation)
            ),
            "activation": None if settings.activation is None else dict(settings.activation),
            "owner": settings.owner,
            "serving_config": settings.serving_config.to_json() or None,
            "serves": None if settings.serves else False,
        }
        rows = [
            {**self._settings.scope, "name": name, "value_json": json.dumps(value, ensure_ascii=False)}
            for name, value in values.items()
            if value is not None
        ]
        with self._transaction(write=True) as connection:
            connection.execute(
                table.delete().where(self._settings.condition(), table.c.name != TRAINER_STORES_SETTING)
            )
            if rows:
                connection.execute(table.insert(), rows)
