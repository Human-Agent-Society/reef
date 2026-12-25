"""State documents in the record database of a scenario, for each SQL backend.

The table is in the same database as the commits. Each operation uses one transaction of the scenario database. The
adapters build the table with :func:`state_document_table` and supply their namespace.
"""

from __future__ import annotations

from collections.abc import Mapping

from sqlalchemy import BigInteger, Boolean, Column, ForeignKey, MetaData, String, Table, Text, and_, func, select
from sqlalchemy.engine import Connection
from sqlalchemy.sql.elements import ColumnElement

from reef.storage.scenario.state_documents import StateStorage, StateStore
from reef.storage.sql.scenario.database import SQLScenarioDatabase
from reef.storage.sql.setup import prefix_range


def store_key_columns(foreign_key: str | None) -> list[Column[str]]:
    """The key column ``store_name``. If ``foreign_key`` names a column, ``storage_id`` comes first, which refers to
    that column."""
    columns: list[Column[str]] = [Column("store_name", Text, primary_key=True)]
    if foreign_key is not None:
        columns.insert(0, Column("storage_id", String(32), ForeignKey(foreign_key), primary_key=True))
    return columns


def state_document_table(metadata: MetaData, *, foreign_key: str | None = None) -> Table:
    """Define the table with one row for each key of a store, which holds the key's current text.

    With ``foreign_key``, the table has the key column ``storage_id``, and the adapter gives its value as the ``scope``
    of ``SQLStateStorage``.
    """
    return Table(
        "task_state_document",
        metadata,
        *store_key_columns(foreign_key),
        Column("document_key", Text, primary_key=True),
        Column("document", Text, nullable=False),
    )


def generated_task_tables(metadata: MetaData, *, foreign_key: str | None = None) -> tuple[Table, Table, Table]:
    """Define ``task_generation``, ``candidate_task`` and ``task_document``: the tasks that a scenario of an older Reef
    generated, and the documents beside them. Nothing reads or writes them now."""
    return (
        Table(
            "task_generation",
            metadata,
            *store_key_columns(foreign_key),
            Column("generation", BigInteger, primary_key=True),
            Column("source_record_ids_json", Text, nullable=False),
            Column("candidates_saved", Boolean, nullable=False),
            Column("is_complete", Boolean, nullable=False),
        ),
        Table(
            "candidate_task",
            metadata,
            *store_key_columns(foreign_key),
            Column("generation", BigInteger, primary_key=True),
            Column("candidate_index", BigInteger, primary_key=True),
            Column("task_name", Text, nullable=False),
            Column("files_digest", String(64), nullable=False),
            Column("split", Text),
            Column("error", Text, nullable=False),
        ),
        Table(
            "task_document",
            metadata,
            *store_key_columns(foreign_key),
            Column("document_key", Text, primary_key=True),
            Column("document", Text, nullable=False),
        ),
    )


class SQLStateStorage(StateStorage):
    """Opens the stores of state documents of one scenario in its scenario database.

    Values: ``table`` is the table of ``state_document_table``, and ``scope`` the values of its namespace columns.
    """

    def __init__(self, database: SQLScenarioDatabase, table: Table, scope: Mapping[str, str] | None = None) -> None:
        self.database = database
        self.table = table
        self.scope = {} if scope is None else dict(scope)

    def open(self, name: str) -> SQLStateStore:
        return SQLStateStore(self, name)


class SQLStateStore(StateStore):
    """One named store of state documents. Each operation is one transaction of the record database."""

    def __init__(self, storage: SQLStateStorage, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("the name of a state document store must be a non-empty string")
        self.database = storage.database
        self.table = storage.table
        self.key = {**storage.scope, "store_name": name}

    def write_state_document(self, *, key: str, document: str) -> None:
        if not key:
            raise ValueError("a state document needs a non-empty key")
        state_documents = self.table
        with self.database._transaction(write=True) as connection:
            connection.execute(state_documents.delete().where(self.matching(document_key=key)))
            connection.execute(state_documents.insert().values(**self.key, document_key=key, document=document))

    def delete_state_document(self, *, key: str) -> None:
        state_documents = self.table
        with self.database._transaction(write=True) as connection:
            connection.execute(state_documents.delete().where(self.matching(document_key=key)))

    def state_document(self, key: str) -> str | None:
        state_documents = self.table
        with self.database._transaction(write=False) as connection:
            document: str | None = connection.execute(
                select(state_documents.c.document).where(self.matching(document_key=key))
            ).scalar()
        return document

    def state_document_keys(self, *, prefix: str = "") -> tuple[str, ...]:
        with self.database._transaction(write=False) as connection:
            key, condition = self.state_key_range(connection, prefix)
            return tuple(
                connection.execute(select(self.table.c.document_key).where(condition).order_by(key)).scalars()
            )

    def state_documents(self, *, prefix: str = "", nested: bool = True) -> Mapping[str, str]:
        state_documents = self.table
        with self.database._transaction(write=False) as connection:
            key, condition = self.state_key_range(connection, prefix)
            if not nested:
                condition = and_(condition, func.substr(key, len(prefix) + 1).not_like("%/%"))
            rows = connection.execute(
                select(state_documents.c.document_key, state_documents.c.document).where(condition).order_by(key)
            )
            return {row.document_key: row.document for row in rows}

    def latest_state_documents(self, *, prefix: str, count: int) -> Mapping[str, str]:
        state_documents = self.table
        with self.database._transaction(write=False) as connection:
            key, condition = self.state_key_range(connection, prefix)
            rows = connection.execute(
                select(state_documents.c.document_key, state_documents.c.document)
                .where(condition)
                .order_by(key.desc())
                .limit(count)
            ).all()
        return {row.document_key: row.document for row in reversed(rows)}

    def state_key_range(self, connection: Connection, prefix: str) -> tuple[ColumnElement[str], ColumnElement[bool]]:
        """The key of a state document in code point order, the order of Python's strings, and the condition that a row
        is of this store and its key starts with ``prefix``.

        The database selects the rows. Python's ``sqlite3`` releases the GIL for each row that it reads, so threads
        that each read thousands of keys to use one spend their time waiting for the GIL."""
        state_documents = self.table
        key: ColumnElement[str] = state_documents.c.document_key
        if connection.dialect.name != "sqlite":
            # SQLite compares bytes; PostgreSQL does only under "C".
            key = key.collate("C")
        return key, and_(self.matching(), prefix_range(key, prefix))

    def matching(self, **columns: object) -> ColumnElement[bool]:
        """Select the rows of this store that have the given column values."""
        return and_(*(self.table.c[column] == value for column, value in {**self.key, **columns}.items()))


__all__ = ["SQLStateStorage", "SQLStateStore", "generated_task_tables", "state_document_table"]
