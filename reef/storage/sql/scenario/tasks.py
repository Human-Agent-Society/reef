"""Task stores in the record database of a scenario, for each SQL backend.

The task tables are in the same database as the commits. Each database
operation uses one transaction of the scenario database. The task directories are
in a ``TaskFileStore``. The adapters build the tables with :func:`task_tables`
and supply their namespace. This module implements the task store behavior once.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from sqlalchemy import BigInteger, Boolean, Column, ForeignKey, MetaData, String, Table, Text, and_, func, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.sql.elements import ColumnElement

from reef.protocol.samples import TaskFiles
from reef.storage.data.tasks import (
    SPLIT_NAMES,
    GenerationState,
    SplitName,
    StoredTask,
    TaskCandidate,
    TaskConflictError,
    TaskFileStore,
    TaskStorage,
    TaskStore,
    TaskStoreError,
    check_task_store_name,
)
from reef.storage.sql.scenario.database import SQLScenarioDatabase
from reef.storage.sql.setup import prefix_range


@dataclass(frozen=True)
class TaskTables:
    """The task tables of one database, and the namespace values that ``scope`` gives them.

    ``generations`` holds one row for each generation. ``candidates`` holds one row for each saved
    candidate, with the digest of its task files and its outcome: a published candidate has its split.
    ``documents`` holds one row for each document key with its text. ``state_documents`` holds one row for
    each state document key with its current text.
    """

    generations: Table
    candidates: Table
    documents: Table
    state_documents: Table
    scope: Mapping[str, str] = field(default_factory=dict)


def task_tables(metadata: MetaData, *, foreign_key: str | None = None) -> TaskTables:
    """Define the task tables in ``metadata``.

    Each table has the key column ``store_name``. If ``foreign_key`` names a
    column, each table also has the key column ``storage_id``, which refers to
    that column. The adapter then gives ``storage_id`` in ``TaskTables.scope``.
    """

    def key_columns() -> list[Column[str]]:
        columns: list[Column[str]] = [Column("store_name", Text, primary_key=True)]
        if foreign_key is not None:
            columns.insert(0, Column("storage_id", String(32), ForeignKey(foreign_key), primary_key=True))
        return columns

    return TaskTables(
        generations=Table(
            "task_generation",
            metadata,
            *key_columns(),
            Column("generation", BigInteger, primary_key=True),
            Column("source_record_ids_json", Text, nullable=False),
            Column("candidates_saved", Boolean, nullable=False),
            Column("is_complete", Boolean, nullable=False),
        ),
        candidates=Table(
            "candidate_task",
            metadata,
            *key_columns(),
            Column("generation", BigInteger, primary_key=True),
            Column("candidate_index", BigInteger, primary_key=True),
            Column("task_name", Text, nullable=False),
            Column("files_digest", String(64), nullable=False),
            Column("split", Text),
            Column("error", Text, nullable=False),
        ),
        documents=Table(
            "task_document",
            metadata,
            *key_columns(),
            Column("document_key", Text, primary_key=True),
            Column("document", Text, nullable=False),
        ),
        state_documents=Table(
            "task_state_document",
            metadata,
            *key_columns(),
            Column("document_key", Text, primary_key=True),
            Column("document", Text, nullable=False),
        ),
    )


class SQLTaskStorage(TaskStorage):
    """Opens the task stores of one scenario in its scenario database."""

    def __init__(self, database: SQLScenarioDatabase, tables: TaskTables, files: TaskFileStore, scenario: str) -> None:
        self.database = database
        self.tables = tables
        self.files = files
        self.scenario = scenario

    def open(self, name: str) -> SQLTaskStore:
        check_task_store_name(name)
        return SQLTaskStore(self, name)


class SQLTaskStore(TaskStore):
    """One named task store. Each database operation is one transaction of the record database."""

    def __init__(self, storage: SQLTaskStorage, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("a task store name must be a non-empty string")
        self.database = storage.database
        self.tables = storage.tables
        self.files = storage.files
        self.scenario = storage.scenario
        self.name = name
        self.key = {**self.tables.scope, "store_name": name}

    def begin_generation(self, *, generation: int, source_record_ids: tuple[str, ...]) -> GenerationState:
        requested = GenerationState(generation=generation, source_record_ids=source_record_ids)
        with self.database._transaction(write=True) as connection:
            self.database._write_if_absent(
                connection,
                self.tables.generations,
                {
                    **self.key,
                    "generation": generation,
                    "source_record_ids_json": json.dumps(list(source_record_ids), ensure_ascii=False),
                    "candidates_saved": False,
                    "is_complete": False,
                },
            )
            state = self.require_generation(connection, generation)
        if state.source_record_ids != requested.source_record_ids:
            raise TaskStoreError(f"generation {generation} of task store {self.name!r} has other source records")
        return state

    def write_candidates(self, *, generation: int, directories: tuple[Path, ...]) -> GenerationState:
        # Save the files before the rows, so that a saved candidate always has its files. The file
        # store can be slow or remote, so the copies run outside a database transaction.
        candidates = tuple(
            TaskCandidate(directory.name, self.files.write(self.scenario, directory)) for directory in directories
        )
        with self.database._transaction(write=True) as connection:
            state = self.require_generation(connection, generation)
            if state.candidates is not None:
                # A saved candidate can have an outcome already, so a retry compares the files only.
                if [(saved.name, saved.files_digest) for saved in state.candidates] != [
                    (candidate.name, candidate.files_digest) for candidate in candidates
                ]:
                    raise TaskStoreError(f"generation {generation} of task store {self.name!r} has other candidates")
                return state
            if candidates:
                connection.execute(
                    self.tables.candidates.insert(),
                    [
                        {
                            **self.key,
                            "generation": generation,
                            "candidate_index": index,
                            "task_name": candidate.name,
                            "files_digest": candidate.files_digest,
                            "split": None,
                            "error": "",
                        }
                        for index, candidate in enumerate(candidates)
                    ],
                )
            connection.execute(
                self.tables.generations.update()
                .where(self.matching(self.tables.generations, generation=generation))
                .values(candidates_saved=True)
            )
        return replace(state, candidates=candidates)

    def publish_task(self, *, generation: int, index: int, split: SplitName) -> StoredTask:
        if split not in SPLIT_NAMES:
            raise ValueError("split must be 'train' or 'eval'")
        with self.database._transaction(write=True) as connection:
            candidate = self.require_candidate(connection, generation, index)
            if candidate["error"]:
                raise TaskStoreError(f"candidate {index} of generation {generation} is rejected")
            name = candidate["task_name"]
            for task in self.published_tasks(connection, task_name=name):
                if task.files_digest != candidate["files_digest"]:
                    raise TaskConflictError(f"task {name!r} is published with other files")
                if task.split != split:
                    raise TaskConflictError(f"task {name!r} is published to {task.split}, not {split}")
            if candidate["split"] is None:
                self.write_outcome(connection, generation, index, split=split)
            (published,) = self.published_tasks(connection, task_name=name)
        return published

    def reject_task(self, *, generation: int, index: int, reason: str) -> None:
        if not isinstance(reason, str) or not reason:
            raise ValueError("a rejection needs a reason")
        with self.database._transaction(write=True) as connection:
            candidate = self.require_candidate(connection, generation, index)
            if candidate["split"] is not None:
                raise TaskStoreError(f"candidate {index} of generation {generation} is published")
            if candidate["error"] == reason:
                return
            if candidate["error"]:
                raise TaskStoreError(f"candidate {index} of generation {generation} is rejected for another reason")
            self.write_outcome(connection, generation, index, error=reason)

    def complete_generation(self, *, generation: int) -> GenerationState:
        with self.database._transaction(write=True) as connection:
            state = self.require_generation(connection, generation)
            if state.candidates is None or state.pending_indices:
                raise TaskStoreError(
                    f"generation {generation} of task store {self.name!r} has candidates without outcome"
                )
            connection.execute(
                self.tables.generations.update()
                .where(self.matching(self.tables.generations, generation=generation))
                .values(is_complete=True)
            )
        return replace(state, is_complete=True)

    def generation(self, generation: int) -> GenerationState | None:
        with self.database._transaction(write=False) as connection:
            return self.read_generation(connection, generation)

    def generations(self) -> tuple[GenerationState, ...]:
        generations = self.tables.generations
        candidates = self.tables.candidates
        with self.database._transaction(write=False) as connection:
            gen_rows = (
                connection.execute(
                    select(generations).where(self.matching(generations)).order_by(generations.c.generation)
                )
                .mappings()
                .all()
            )
            if not gen_rows:
                return ()
            candidate_rows = (
                connection.execute(
                    select(candidates)
                    .where(self.matching(candidates))
                    .order_by(candidates.c.generation, candidates.c.candidate_index)
                )
                .mappings()
                .all()
            )
        by_generation: dict[int, list[RowMapping]] = {}
        for row in candidate_rows:
            by_generation.setdefault(int(row["generation"]), []).append(row)
        return tuple(generation_state(row, by_generation.get(int(row["generation"]), ())) for row in gen_rows)

    def tasks(self, *, split: SplitName | None = None) -> tuple[StoredTask, ...]:
        with self.database._transaction(write=False) as connection:
            return self.published_tasks(connection) if split is None else self.published_tasks(connection, split=split)

    def path(self, files_digest: str) -> Path:
        return self.files.path(self.scenario, files_digest)

    def task_files(self, files_digest: str) -> TaskFiles:
        return TaskFiles(self.scenario, files_digest)

    def write_document(self, *, key: str, document: str) -> None:
        if not key:
            raise TaskStoreError("a document needs a non-empty key")
        documents = self.tables.documents
        with self.database._transaction(write=True) as connection:
            existing = connection.execute(
                select(documents.c.document).where(self.matching(documents, document_key=key))
            ).scalar()
            if existing is None:
                connection.execute(documents.insert().values(**self.key, document_key=key, document=document))
            elif existing != document:
                raise TaskStoreError(f"document {key!r} is already saved with other text")

    def documents(self) -> Mapping[str, str]:
        documents = self.tables.documents
        with self.database._transaction(write=False) as connection:
            rows = connection.execute(
                select(documents.c.document_key, documents.c.document).where(self.matching(documents))
            )
            return {row.document_key: row.document for row in rows}

    def write_state_document(self, *, key: str, document: str) -> None:
        if not key:
            raise TaskStoreError("a state document needs a non-empty key")
        state_documents = self.tables.state_documents
        with self.database._transaction(write=True) as connection:
            connection.execute(state_documents.delete().where(self.matching(state_documents, document_key=key)))
            connection.execute(state_documents.insert().values(**self.key, document_key=key, document=document))

    def delete_state_document(self, *, key: str) -> None:
        state_documents = self.tables.state_documents
        with self.database._transaction(write=True) as connection:
            connection.execute(state_documents.delete().where(self.matching(state_documents, document_key=key)))

    def state_document(self, key: str) -> str | None:
        state_documents = self.tables.state_documents
        with self.database._transaction(write=False) as connection:
            document: str | None = connection.execute(
                select(state_documents.c.document).where(self.matching(state_documents, document_key=key))
            ).scalar()
        return document

    def state_document_keys(self, *, prefix: str = "") -> tuple[str, ...]:
        with self.database._transaction(write=False) as connection:
            key, condition = self.state_key_range(connection, prefix)
            return tuple(
                connection.execute(
                    select(self.tables.state_documents.c.document_key).where(condition).order_by(key)
                ).scalars()
            )

    def state_documents(self, *, prefix: str = "", nested: bool = True) -> Mapping[str, str]:
        state_documents = self.tables.state_documents
        with self.database._transaction(write=False) as connection:
            key, condition = self.state_key_range(connection, prefix)
            if not nested:
                condition = and_(condition, func.substr(key, len(prefix) + 1).not_like("%/%"))
            rows = connection.execute(
                select(state_documents.c.document_key, state_documents.c.document).where(condition).order_by(key)
            )
            return {row.document_key: row.document for row in rows}

    def latest_state_documents(self, *, prefix: str, count: int) -> Mapping[str, str]:
        state_documents = self.tables.state_documents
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
        state_documents = self.tables.state_documents
        key: ColumnElement[str] = state_documents.c.document_key
        if connection.dialect.name != "sqlite":
            # SQLite compares bytes; PostgreSQL does only under "C".
            key = key.collate("C")
        return key, and_(self.matching(state_documents), prefix_range(key, prefix))

    def write_files(self, directory: Path) -> str:
        return self.files.write(self.scenario, directory)

    def published_tasks(self, connection: Connection, **columns: object) -> tuple[StoredTask, ...]:
        """Read the published tasks of this store whose candidates have the given column values, in generation and
        candidate order. A name that several candidates published is the task of the first one."""
        candidates = self.tables.candidates
        rows = connection.execute(
            select(candidates.c.task_name, candidates.c.split, candidates.c.files_digest)
            .where(self.matching(candidates, **columns), candidates.c.split.is_not(None))
            .order_by(candidates.c.generation, candidates.c.candidate_index)
        ).mappings()
        tasks: dict[str, StoredTask] = {}
        for row in rows:
            tasks.setdefault(row["task_name"], StoredTask(row["task_name"], row["split"], row["files_digest"]))
        return tuple(tasks.values())

    def matching(self, table: Table, **columns: object) -> ColumnElement[bool]:
        """Select the rows of this store in ``table`` that have the given column values."""
        return and_(*(table.c[column] == value for column, value in {**self.key, **columns}.items()))

    def read_generation(self, connection: Connection, generation: int) -> GenerationState | None:
        """Read one generation and its candidates in the transaction of the caller."""
        row = (
            connection.execute(
                select(self.tables.generations).where(self.matching(self.tables.generations, generation=generation))
            )
            .mappings()
            .first()
        )
        if row is None:
            return None
        candidates = self.tables.candidates
        candidate_rows = (
            connection.execute(
                select(candidates)
                .where(self.matching(candidates, generation=generation))
                .order_by(candidates.c.candidate_index)
            )
            .mappings()
            .all()
        )
        return generation_state(row, candidate_rows)

    def require_generation(self, connection: Connection, generation: int) -> GenerationState:
        """Read one generation. Raise ``TaskStoreError`` if it does not exist."""
        state = self.read_generation(connection, generation)
        if state is None:
            raise TaskStoreError(f"generation {generation} of task store {self.name!r} does not exist")
        return state

    def require_candidate(self, connection: Connection, generation: int, index: int) -> RowMapping:
        """Read one candidate row. Raise ``TaskStoreError`` if it does not exist."""
        candidates = self.tables.candidates
        row = (
            connection.execute(
                select(candidates).where(self.matching(candidates, generation=generation, candidate_index=index))
            )
            .mappings()
            .first()
        )
        if row is None:
            raise TaskStoreError(f"generation {generation} of task store {self.name!r} has no candidate {index}")
        return row

    def write_outcome(self, connection: Connection, generation: int, index: int, **outcome: str) -> None:
        """Write the ``split`` or ``error`` of one candidate."""
        candidates = self.tables.candidates
        connection.execute(
            candidates.update()
            .where(self.matching(candidates, generation=generation, candidate_index=index))
            .values(**outcome)
        )


def generation_state(row: RowMapping, candidate_rows: Sequence[RowMapping]) -> GenerationState:
    """Build a generation checkpoint from its row and its candidate rows in index order."""
    candidates = tuple(
        TaskCandidate(candidate["task_name"], candidate["files_digest"], candidate["split"], candidate["error"])
        for candidate in candidate_rows
    )
    return GenerationState(
        generation=int(row["generation"]),
        source_record_ids=tuple(json.loads(row["source_record_ids_json"])),
        candidates=candidates if row["candidates_saved"] else None,
        is_complete=bool(row["is_complete"]),
    )
