"""The stored sets of items of the SQL data store, in ``data_set`` (RFC #2047)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Connection

from reef.core.values import check_no_nul
from reef.core.work.data import check_owner
from reef.protocol.base import canonical_json
from reef.storage.data.sets import (
    HOLD_ITEM_KINDS,
    PROTECTED_SOURCE_KEY_PREFIXES,
    SetInUseError,
    SetRevisionConflictError,
    StoredSet,
    StoredSets,
    check_expected_version,
    check_set_attributes,
    check_set_key,
    existing_set,
    held_sets,
)
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.sets import HOLDS_LOCK, ItemSets


def checked_set(
    owner: str, kind: str, name: str | None, source_key: str | None, attributes: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Check the arguments of ``StoredSets.create``, and return the attributes of the new set; else ``ValueError``."""
    check_owner(owner)
    check_set_key(kind, name, source_key)
    check_no_nul((name, source_key), "a set's name or source_key")
    return check_set_attributes({} if attributes is None else attributes)


class SQLStoredSets(StoredSets):
    """The stored sets of the owners of a SQL data store.

    Values: ``database`` is the data store's database. Its table ``data_set`` has one row for each ``StoredSet``
    with its positive integer ``revision`` and incarnation ``instance_id``. ``item_sets`` is the store's ``ItemSets``:
    ``delete`` checks item membership, restorable deleted items, holds, and collections with it. Creates, updates, and
    deletes hold ``HOLDS_LOCK`` of the owner (``SQLDataDatabase.lock_scenarios``), so two writers of one source make one
    set, validator checks serialize, and delete guards see a consistent state.

    Purpose: ``SQLDataStore`` gives it as ``DataStore.stored_sets``.
    """

    def __init__(self, database: SQLDataDatabase, item_sets: ItemSets) -> None:
        self.database = database
        self.item_sets = item_sets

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
        statement = select(
            table.c.name,
            table.c.source_key,
            table.c.attributes_json,
            table.c.created_at,
            table.c.revision,
            table.c.instance_id,
        ).where(table.c.owner == owner, table.c.kind == kind)
        if names is not None:
            statement = statement.where(table.c.name.in_(sorted(set(names))))
        if source_key is not None:
            statement = statement.where(table.c.source_key == source_key)
        if after_name is not None:
            statement = statement.where(name > after_name)
        return tuple(
            StoredSet(
                kind,
                row.name,
                row.source_key,
                json.loads(row.attributes_json),
                float(row.created_at),
                int(row.revision),
                str(row.instance_id),
            )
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
        checked = checked_set(owner, kind, name, source_key, attributes)
        with self.database.transaction() as connection:
            return self.create_within(connection, owner, kind, name, source_key, checked)

    def create_within(
        self,
        connection: Connection,
        owner: str,
        kind: str,
        name: str | None,
        source_key: str | None,
        attributes: Mapping[str, Any],
    ) -> tuple[StoredSet, bool]:
        """``create`` inside the transaction of ``connection``, with arguments that ``checked_set`` checked."""
        # The creates of an owner run one at a time, so two writers of one source make one set.
        self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
        named = () if name is None else self.rows(connection, owner, kind, names=[name], source_key=None)
        keyed = () if source_key is None else self.rows(connection, owner, kind, names=None, source_key=source_key)
        found = existing_set(named[0] if named else None, keyed[0] if keyed else None)
        if found is not None:
            return found, False
        made = StoredSet(
            kind,
            name or str(uuid.uuid4()),
            source_key,
            dict(attributes),
            time.time(),
            revision=1,
            instance_id=uuid.uuid4().hex,
        )
        connection.execute(
            insert(self.database.stored_sets_table).values(
                owner=owner,
                kind=kind,
                name=made.name,
                source_key=source_key,
                attributes_json=canonical_json(made.attributes),
                created_at=made.created_at,
                revision=made.revision,
                instance_id=made.instance_id,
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

    def locked_set(
        self,
        connection: Connection,
        owner: str,
        kind: str,
        name: str,
        expected_revision: int | None,
        expected_instance_id: str | None,
    ) -> StoredSet | None:
        """Lock this owner's sets and check the expected identity and revision in this transaction."""
        self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
        found = self.rows(connection, owner, kind, names=[name], source_key=None)
        current = found[0] if found else None
        if expected_revision is not None and (
            current is None
            or current.revision != expected_revision
            or (expected_instance_id is not None and current.instance_id != expected_instance_id)
        ):
            if expected_instance_id is not None:
                actual = "absent" if current is None else current.etag
                expected = f'"{expected_instance_id}:{expected_revision}"'
                raise SetRevisionConflictError(f"{kind} {name!r} of {owner!r} is {actual}, not {expected}")
            if current is None:
                raise SetRevisionConflictError(
                    f"{kind} {name!r} of {owner!r} is absent, not at revision {expected_revision}"
                )
            raise SetRevisionConflictError(
                f"{kind} {name!r} of {owner!r} is at revision {current.revision}, not {expected_revision}"
            )
        return current

    def update(
        self,
        owner: str,
        kind: str,
        name: str,
        attributes: Mapping[str, Any],
        *,
        expected_revision: int | None = None,
        expected_instance_id: str | None = None,
    ) -> StoredSet | None:
        check_owner(owner)
        check_set_key(kind, name, None)
        checked = check_set_attributes(attributes)
        check_expected_version(expected_revision, expected_instance_id)
        table = self.database.stored_sets_table
        with self.database.transaction() as connection:
            current = self.locked_set(connection, owner, kind, name, expected_revision, expected_instance_id)
            if current is None:
                return None
            next_revision = current.revision + 1
            connection.execute(
                update(table)
                .where(table.c.owner == owner, table.c.kind == kind, table.c.name == name)
                .values(attributes_json=canonical_json(checked), revision=next_revision)
            )
            return StoredSet(
                kind, current.name, current.source_key, checked, current.created_at, next_revision, current.instance_id
            )

    def delete(
        self,
        owner: str,
        kind: str,
        name: str,
        *,
        expected_revision: int | None = None,
        expected_instance_id: str | None = None,
    ) -> bool:
        check_owner(owner)
        check_set_key(kind, name, None)
        check_expected_version(expected_revision, expected_instance_id)
        table = self.database.stored_sets_table
        with self.database.transaction() as connection:
            current = self.locked_set(connection, owner, kind, name, expected_revision, expected_instance_id)
            if (
                current is not None
                and current.source_key is not None
                and current.source_key.startswith(PROTECTED_SOURCE_KEY_PREFIXES)
            ):
                raise SetInUseError(
                    f"stored {kind} {name!r} is managed by a Reef workflow ({current.source_key}) and cannot be deleted"
                )
            item_count = self.item_sets.set_count(connection, owner, kind, name)
            deleted = self.database.deleted_table
            deleted_item_count = 0
            for (metadata_json,) in connection.execute(
                select(deleted.c.metadata_json).where(
                    deleted.c.owner == owner, deleted.c.kind == HOLD_ITEM_KINDS[kind]
                )
            ):
                found_sets = held_sets(json.loads(metadata_json))
                if found_sets is not None and found_sets[0] == kind and name in found_sets[1]:
                    deleted_item_count += 1
            collections = self.item_sets.collections_of(connection, owner) if kind == "benchmark" else {}
            referencing_collections = sorted(
                collection_name for collection_name, collection in collections.items() if name in collection.benchmarks
            )
            holds = self.item_sets.holds_of_set_in(connection, owner, kind, name, collections=collections)
            if (
                current is None
                and item_count == 0
                and deleted_item_count == 0
                and not holds
                and not referencing_collections
            ):
                return False
            reasons: list[str] = []
            if item_count:
                reasons.append(f"{item_count} item(s)")
            if deleted_item_count:
                reasons.append(f"{deleted_item_count} restorable deleted item(s) (purge them first)")
            direct_holders = sorted({scenario for scenario, _, via, _ in holds if via is None})
            if direct_holders:
                reasons.append(f"held by scenario(s) {', '.join(direct_holders)}")
            indirect_holders = sorted({f"{scenario} (via {via})" for scenario, _, via, _ in holds if via is not None})
            if indirect_holders:
                reasons.append(f"held via collection by scenario(s) {', '.join(indirect_holders)}")
            if referencing_collections:
                reasons.append(f"named by collection(s) {', '.join(referencing_collections)}")
            if reasons:
                raise SetInUseError(f"cannot delete {kind} {name!r} of {owner!r}: " + "; ".join(reasons))
            connection.execute(delete(table).where(table.c.owner == owner, table.c.kind == kind, table.c.name == name))
            return True
