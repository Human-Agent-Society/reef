"""The collections of task items of the SQL data store, in ``data_collection``."""

from __future__ import annotations

from sqlalchemy import delete, insert

from reef.core.work.data import check_owner
from reef.protocol.base import canonical_json
from reef.storage.data.task_collections import (
    CollectionNotFoundError,
    TaskCollection,
    TaskCollectionStore,
    collection_benchmarks,
    containing_collections,
)
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.sets import HOLDS_LOCK, ItemSets


class SQLTaskCollections(TaskCollectionStore):
    """The collections of the owners of a SQL data store.

    Values: ``database`` is the data store's database. Its table ``data_collection`` has one row for each collection:
    the owner, the name and the collection's JSON. ``item_sets`` is the store's ``ItemSets``: it reads the
    collections, and it changes the uses of the scenarios that hold a collection. A write or a delete holds
    ``HOLDS_LOCK`` of the owner.

    Purpose: ``SQLDataStore`` gives it as ``DataStore.task_collections``.
    """

    def __init__(self, database: SQLDataDatabase, item_sets: ItemSets) -> None:
        self.database = database
        self.item_sets = item_sets

    def read_all(self, owner: str) -> tuple[TaskCollection, ...]:
        check_owner(owner)
        with self.database.transaction(read_only=True) as connection:
            return tuple(self.item_sets.collections_of(connection, owner).values())

    def read_expanded(self, owner: str, name: str) -> tuple[TaskCollection, dict[str, tuple[str, ...]]]:
        check_owner(owner)
        with self.database.transaction(read_only=True) as connection:
            stored = self.item_sets.collections_of(connection, owner)
            if name not in stored:
                raise CollectionNotFoundError(f"{owner!r} stores no collection {name!r}")
            benchmarks = collection_benchmarks(stored, name)
            return stored[name], self.item_sets.benchmark_members(connection, owner, benchmarks)

    def write(self, owner: str, collection: TaskCollection) -> None:
        check_owner(owner)
        table = self.database.collections_table
        with self.database.transaction() as connection:
            # No hold and no write of the benchmarks of an item reads the collections until this commits.
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            stored = self.item_sets.collections_of(connection, owner)
            changed = {**stored, collection.name: collection}
            # A new cycle goes through this collection, so the check from it finds every one.
            collection_benchmarks(changed, collection.name)
            names = containing_collections(changed, collection.name)
            holds = self.item_sets.holds_of(connection, owner, {"collection": names})
            scenarios = sorted({scenario for held in holds.values() for scenario, _ in held})
            self.database.lock_scenarios(connection, owner, scenarios)
            before = self.item_sets.effective_holds(connection, owner, scenarios, stored)
            connection.execute(delete(table).where(table.c.owner == owner, table.c.name == collection.name))
            connection.execute(
                insert(table).values(
                    owner=owner, name=collection.name, collection_json=canonical_json(collection.to_json())
                )
            )
            self.item_sets.follow_holds(connection, owner, before, changed)

    def delete(self, owner: str, name: str) -> bool:
        check_owner(owner)
        table = self.database.collections_table
        with self.database.transaction() as connection:
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            stored = self.item_sets.collections_of(connection, owner)
            users = [other.name for other in stored.values() if name in other.collections]
            if users:
                raise ValueError(f"the collections {users} name the collection {name!r}")
            holds = self.item_sets.holds_of(connection, owner, {"collection": [name]})
            scenarios = sorted({scenario for held in holds.values() for scenario, _ in held})
            if scenarios:
                raise ValueError(f"the scenarios {scenarios} hold the collection {name!r}")
            removed = connection.execute(delete(table).where(table.c.owner == owner, table.c.name == name))
            return removed.rowcount > 0
