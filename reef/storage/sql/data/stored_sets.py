"""The stored sets of items of the SQL data store, in ``data_set`` (RFC #2047)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection

from reef.core.work.data import check_owner
from reef.protocol.base import canonical_json
from reef.storage.data.sets import StoredSet, StoredSets, check_set_attributes, check_set_key, existing_set
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.sets import HOLDS_LOCK


class SQLStoredSets(StoredSets):
    """The stored sets of the owners of a SQL data store.

    Values: ``database`` is the data store's database. Its table ``data_set`` has one row for each ``StoredSet``. A
    create holds ``HOLDS_LOCK`` of the owner (``SQLDataDatabase.lock_scenarios``), so two writers of one source make
    one set.

    Purpose: ``SQLDataStore`` gives it as ``DataStore.stored_sets``.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def rows(
        self,
        connection: Connection,
        owner: str,
        kind: str,
        *,
        names: Sequence[str] | None,
        source_key: str | None,
        after_name: str | None = None,
        limit: int | None = None,
    ) -> tuple[StoredSet, ...]:
        """The stored sets of ``kind`` of ``owner`` in name order by code point, as ``read`` filters them: with
        ``after_name``, only those whose name follows it, and with ``limit``, only the first ``limit``."""
        table = self.database.stored_sets_table
        # Code point order, as the set listing sorts: SQLite compares bytes, PostgreSQL only under "C".
        name = table.c.name if connection.dialect.name == "sqlite" else table.c.name.collate("C")
        statement = select(table.c.name, table.c.source_key, table.c.attributes_json, table.c.created_at).where(
            table.c.owner == owner, table.c.kind == kind
        )
        if names is not None:
            statement = statement.where(table.c.name.in_(sorted(set(names))))
        if source_key is not None:
            statement = statement.where(table.c.source_key == source_key)
        if after_name is not None:
            statement = statement.where(name > after_name)
        return tuple(
            StoredSet(kind, row.name, row.source_key, json.loads(row.attributes_json), float(row.created_at))
            for row in connection.execute(statement.order_by(name).limit(limit))
        )

    def create(
        self,
        owner: str,
        kind: str,
        *,
        name: str | None = None,
        source_key: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> tuple[StoredSet, bool]:
        check_owner(owner)
        check_set_key(kind, name, source_key)
        checked = check_set_attributes({} if attributes is None else attributes)
        with self.database.transaction() as connection:
            # The creates of an owner run one at a time, so two writers of one source make one set.
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            named = () if name is None else self.rows(connection, owner, kind, names=[name], source_key=None)
            keyed = () if source_key is None else self.rows(connection, owner, kind, names=None, source_key=source_key)
            found = existing_set(named[0] if named else None, keyed[0] if keyed else None)
            if found is not None:
                return found, False
            made = StoredSet(kind, name or str(uuid.uuid4()), source_key, checked, time.time())
            connection.execute(
                insert(self.database.stored_sets_table).values(
                    owner=owner,
                    kind=kind,
                    name=made.name,
                    source_key=source_key,
                    attributes_json=canonical_json(checked),
                    created_at=made.created_at,
                )
            )
            return made, True

    def read(
        self, owner: str, kind: str, *, names: Sequence[str] | None = None, source_key: str | None = None
    ) -> tuple[StoredSet, ...]:
        check_owner(owner)
        check_set_key(kind, None, source_key)
        with self.database.transaction(read_only=True) as connection:
            return self.rows(connection, owner, kind, names=names, source_key=source_key)

    def update(self, owner: str, kind: str, name: str, attributes: Mapping[str, Any]) -> StoredSet | None:
        check_owner(owner)
        check_set_key(kind, name, None)
        checked = check_set_attributes(attributes)
        table = self.database.stored_sets_table
        with self.database.transaction() as connection:
            connection.execute(
                update(table)
                .where(table.c.owner == owner, table.c.kind == kind, table.c.name == name)
                .values(attributes_json=canonical_json(checked))
            )
            found = self.rows(connection, owner, kind, names=[name], source_key=None)
        return found[0] if found else None
