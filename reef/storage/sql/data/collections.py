"""The collections of task items of the SQL data store, in ``data_collection``."""

from __future__ import annotations

import json

from sqlalchemy import delete, insert, select

from reef.core.values import canonical_json
from reef.storage.data.metadata import check_owner
from reef.storage.data.task_collections import TaskCollection, TaskCollectionStore
from reef.storage.sql.data.database import SQLDataDatabase


class SQLTaskCollections(TaskCollectionStore):
    """The collections of the owners of a SQL data store.

    Values: ``database`` is the data store's database. Its table ``data_collection`` has one row for each collection:
    the owner, the name and the collection's JSON.

    Purpose: ``SQLDataStore`` gives it as ``DataStore.task_collections``.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def read_all(self, owner: str) -> tuple[TaskCollection, ...]:
        check_owner(owner)
        table = self.database.collections_table
        statement = select(table.c.collection_json).where(table.c.owner == owner).order_by(table.c.name)
        with self.database.transaction(read_only=True) as connection:
            return tuple(
                TaskCollection.from_json(json.loads(value)) for value in connection.execute(statement).scalars()
            )

    def write(self, owner: str, collection: TaskCollection) -> None:
        check_owner(owner)
        table = self.database.collections_table
        with self.database.transaction() as connection:
            connection.execute(delete(table).where(table.c.owner == owner, table.c.name == collection.name))
            connection.execute(
                insert(table).values(
                    owner=owner, name=collection.name, collection_json=canonical_json(collection.to_json())
                )
            )

    def delete(self, owner: str, name: str) -> bool:
        check_owner(owner)
        table = self.database.collections_table
        with self.database.transaction() as connection:
            removed = connection.execute(delete(table).where(table.c.owner == owner, table.c.name == name))
            return removed.rowcount > 0
