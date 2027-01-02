"""PostgreSQL commits, settings, samples, tasks, evaluations, pooled transactions, and storage lifecycle.

Every per-scenario table is keyed by a store generation, so archiving a scenario retires its commits, settings,
samples and tasks together. Its records are record items in the storage's data store (RFC #1219). The database
alone holds a scenario's state; the local directory holds no scenario state.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Condition, RLock

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    MetaData,
    Select,
    String,
    Table,
    Text,
    and_,
    any_,
    bindparam,
    cast,
    func,
    inspect,
    select,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import DBAPIError
from sqlalchemy.schema import CreateSchema

from reef.core.closing import CloseErrors
from reef.core.errors import ScenarioDeletedError, ScenarioNotFoundError
from reef.core.trainer_stores import TrainerStores
from reef.protocol.base import ReefError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore, EvaluationTaskPins
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.automatic import PENDING_EVALUATIONS
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.scenario.evaluations import EvaluationKey, EvaluationPosition, EvaluationState, EvaluationStore
from reef.storage.scenario.item_storage import ItemScenarioStorage
from reef.storage.scenario.observer import CommitObserver
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.state_documents import StateStorageReads
from reef.storage.scenario.store import OwnerReads, ScenarioSettings
from reef.storage.scenario.task_import import TaskImport
from reef.storage.sql.data.store import PostgresDataStore
from reef.storage.sql.postgres_engine import postgres_engine
from reef.storage.sql.scenario.commits import COMMIT_WRITERS, SQLCommitHistory, commit_table
from reef.storage.sql.scenario.database import SQLScenarioDatabase
from reef.storage.sql.scenario.evaluations import (
    SQLEvaluationStore,
    active_task_digests,
    evaluation_digest_table,
    evaluation_key,
    evaluation_labels_table,
    evaluation_model_table,
    evaluation_pending_activation_table,
    evaluation_progress_table,
    evaluation_recipe_call_table,
    evaluation_start_table,
    evaluation_stop_reason_table,
    evaluation_table,
    newest_keys_query,
)
from reef.storage.sql.scenario.samples import SQLTrainingState, stage_record_log_table, stage_record_table
from reef.storage.sql.scenario.schema import (
    RECIPE_SETTING,
    SCENARIO_FIRST_VERSION,
    SCENARIO_SCHEMA_STEPS,
    SCENARIO_VERSION_TABLE,
    create_added_indexes,
    drop_retired_tables,
)
from reef.storage.sql.scenario.state_documents import SQLStateStorage, state_document_table
from reef.storage.sql.schema_upgrades import upgrade_schema
from reef.storage.sql.setup import (
    advisory_lock_key,
    advisory_lock_namespace_of,
    postgres_url,
    validate_postgres_schema,
)
from reef.storage.sql.statements import Statements
from reef.storage.sql.tables import ScopedTable

logger = logging.getLogger(__name__)

#: The longest wait for each lock of the drop of the retired tables. Requests of the scenarios wait behind it.
RETIRED_TABLES_LOCK_TIMEOUT = "5s"


def record_engine(database_url: str) -> Engine:
    """A connection pool of the record database at ``database_url``; the caller disposes it. ``ReefError`` without the
    PostgreSQL driver."""
    try:
        return postgres_engine(postgres_url(database_url))
    except ModuleNotFoundError:
        raise ReefError("PostgreSQL records require the reef-infra[postgres] extra") from None


def postgres_recipe_keys(database_url: str, schema: str) -> frozenset[str]:
    """The key (the SHA-256 of the name) of each scenario of the record ``schema`` that is not archived and stores a
    recipe (``RECIPE_SETTING``). It reads columns that every version of the tables has, and it writes nothing: the
    schema can be new, or of an earlier version."""
    validate_postgres_schema(schema)
    tables = MetaData(schema=schema)
    stores = Table("record_store", tables, Column("storage_id", String(32)), Column("active_key", String(64)))
    settings = Table("scenario_setting", tables, Column("storage_id", String(32)), Column("name", Text))
    engine = record_engine(database_url)
    try:
        with engine.connect() as connection:
            inspector = inspect(connection)
            if not all(inspector.has_table(table.name, schema=schema) for table in (stores, settings)):
                return frozenset()
            keys = connection.scalars(
                select(stores.c.active_key)
                .join(settings, settings.c.storage_id == stores.c.storage_id)
                .where(stores.c.active_key.is_not(None), settings.c.name == RECIPE_SETTING)
            )
            return frozenset(map(str, keys))
    finally:
        engine.dispose()


def active_keys(names: Collection[str]) -> list[str]:
    """The ``active_key`` of the active generation of each of ``names``."""
    return [hashlib.sha256(name.encode("utf-8")).hexdigest() for name in names]


class PostgresRecordDatabase:
    """Own a connection pool and shared tables in one deployment's SQL schema.

    Store generations isolate archived data from a newly created scenario with
    the same name. Sessions share this pool and return connections after each
    operation. Closing the database does not delete data.
    ``advisory_lock_namespace`` scopes the advisory lock keys (``advisory_lock_namespace_of``).
    """

    def __init__(
        self, database_url: str, *, schema: str = "reef_records", advisory_lock_namespace: str | None = None
    ) -> None:
        validate_postgres_schema(schema)
        self.advisory_lock_namespace = advisory_lock_namespace_of(schema, advisory_lock_namespace)
        #: True after ``close``; a transaction then raises ``RuntimeError``.
        self.closed = False
        self._schema = schema
        self.statements = Statements()
        metadata = MetaData(schema=schema)
        self._stores = Table(
            "record_store",
            metadata,
            Column("storage_id", String(32), primary_key=True),
            Column("active_key", String(64), unique=True),
            Column("name", Text, nullable=False),
            Column("archived_at", Float(53)),
        )
        self.settings_table = Table(
            "scenario_setting",
            metadata,
            Column("storage_id", String(32), ForeignKey("record_store.storage_id"), primary_key=True),
            Column("name", Text, primary_key=True),
            Column("value_json", Text, nullable=False),
        )
        self.state_document_table = state_document_table(metadata, foreign_key="record_store.storage_id")
        self.stage_record_table = stage_record_table(metadata, foreign_key="record_store.storage_id")
        stage_record_log_table(metadata, foreign_key="record_store.storage_id")
        self.evaluation_table = evaluation_table(metadata, foreign_key="record_store.storage_id")
        self.evaluation_start_table = evaluation_start_table(metadata, foreign_key="record_store.storage_id")
        self.evaluation_digest_table = evaluation_digest_table(metadata)
        self.evaluation_progress_table = evaluation_progress_table(metadata)
        self.evaluation_model_table = evaluation_model_table(metadata)
        self.evaluation_labels_table = evaluation_labels_table(metadata)
        self.evaluation_recipe_call_table = evaluation_recipe_call_table(metadata)
        self.evaluation_stop_reason_table = evaluation_stop_reason_table(metadata)
        self.evaluation_pending_activation_table = evaluation_pending_activation_table(metadata)
        self.commit_table = commit_table(metadata, foreign_key="record_store.storage_id")
        self._engine = record_engine(database_url)
        try:
            with self._engine.begin() as connection:
                # DDL check-then-create also needs serialization across service starts.
                key = advisory_lock_key("reef-record-schema", namespace=self.advisory_lock_namespace)
                connection.execute(select(func.pg_advisory_xact_lock(key)))
                connection.execute(CreateSchema(schema, if_not_exists=True))
                upgrade_schema(
                    connection,
                    metadata,
                    SCENARIO_SCHEMA_STEPS,
                    version_table=SCENARIO_VERSION_TABLE,
                    first_table=self._stores.name,
                    first_version=SCENARIO_FIRST_VERSION,
                )
                create_added_indexes(connection, metadata)
                self.drop_retired_tables(connection)
        except BaseException:
            self._engine.dispose()
            raise

    def drop_retired_tables(self, connection: Connection) -> None:
        """Drop the tables that no code uses (``SCENARIO_RETIRED_TABLES``). Their foreign keys make the drop lock
        ``record_store`` too, so it waits for a short time only (``RETIRED_TABLES_LOCK_TIMEOUT``). After a failure the
        tables stay until the next open."""
        try:
            with connection.begin_nested():
                connection.execute(select(func.set_config("lock_timeout", RETIRED_TABLES_LOCK_TIMEOUT, True)))
                drop_retired_tables(connection, self._schema)
        except DBAPIError as error:
            logger.warning("the retired tables of schema %s stay until the next open: %s", self._schema, error.orig)

    @property
    def schema(self) -> str:
        return self._schema

    def active_storage_id(self, connection: Connection, name: str) -> str | None:
        """The ID of the active generation of ``name`` in the snapshot of ``connection``, or None for a missing or
        archived name. It takes no lock."""
        key = hashlib.sha256(name.encode("utf-8")).hexdigest()
        stores = self._stores.c

        def build() -> Select[str]:
            active = (stores.active_key == bindparam("active_key"), stores.name == bindparam("scenario"))
            return select(stores.storage_id).where(*active)

        query = self.statements.get(("active storage",), build)
        storage_id = connection.execute(query, {"active_key": key, "scenario": name}).scalar_one_or_none()
        return None if storage_id is None else str(storage_id)

    def active_settings(self, connection: Connection, name: str) -> ScopedTable | None:
        """The settings rows of the active generation of ``name``, or None without one. It creates no generation."""
        storage_id = self.active_storage_id(connection, name)
        return None if storage_id is None else ScopedTable(self.settings_table, {"storage_id": storage_id})

    def stored_settings(self, name: str) -> ScenarioSettings | None:
        """Read the active generation and its settings in one statement. None for a missing or archived name."""
        stores, settings = self._stores, self.settings_table

        def build() -> Select[str, str]:
            return (
                select(settings.c.name, settings.c.value_json)
                .select_from(stores.outerjoin(settings, settings.c.storage_id == stores.c.storage_id))
                .where(stores.c.active_key == bindparam("active_key"), stores.c.name == bindparam("scenario"))
            )

        query = self.statements.get(("stored settings",), build)
        (active_key,) = active_keys([name])
        with self.transaction(single_read=True) as connection:
            rows = connection.execute(query, {"active_key": active_key, "scenario": name}).all()
        # A generation without settings gives one row without a name.
        return SQLScenarioDatabase.settings_of([row for row in rows if row[0] is not None]) if rows else None

    def stored_owners(self, names: Collection[str]) -> dict[str, str]:
        """The owner of each of ``names`` with an active generation (``OwnerReads.stored_owners``), in one query."""
        stores, settings = self._stores, self.settings_table
        owner_setting = and_(settings.c.storage_id == stores.c.storage_id, settings.c.name == "owner")
        query = (
            select(stores.c.name, settings.c.value_json)
            .select_from(stores.outerjoin(settings, owner_setting))
            .where(stores.c.active_key == any_(cast(active_keys(names), ARRAY(String))))
        )
        with self.transaction(single_read=True) as connection:
            rows = connection.execute(query).all()
        return {name: name if value_json is None else json.loads(value_json) for name, value_json in rows}

    def evaluation_store(
        self, database: SQLScenarioDatabase, storage_id: str, task_files: TaskFileStore | None = None
    ) -> SQLEvaluationStore:
        """The artifact evaluations of the generation ``storage_id``, in the transactions of ``database``."""
        scope = {"storage_id": storage_id}
        return SQLEvaluationStore(
            database,
            ScopedTable(self.evaluation_table, scope=scope),
            ScopedTable(self.evaluation_start_table, scope=scope),
            self.evaluation_digest_table,
            self.evaluation_progress_table,
            self.evaluation_recipe_call_table,
            self.evaluation_stop_reason_table,
            self.evaluation_pending_activation_table,
            self.evaluation_model_table,
            self.evaluation_labels_table,
            task_files,
        )

    def newest_evaluations(
        self,
        names: Collection[str],
        *,
        limit: int,
        state: EvaluationState | None,
        before: EvaluationPosition | None,
    ) -> tuple[tuple[str, EvaluationKey], ...]:
        """The newest evaluations of the active generations of ``names`` (``OwnerReads.newest_evaluations``), in one
        query. It reads at most ``limit`` index entries of each generation, and then sorts them: an index on the time
        alone would read the evaluations of every other owner too."""
        stores, table = self._stores, self.evaluation_table
        page = (
            newest_keys_query(table, limit=limit, state=state, before=before, dialect="postgresql")
            .where(table.c.storage_id == stores.c.storage_id)
            .correlate(stores)
            .lateral("page")
        )
        query = (
            select(stores.c.name, page.c.created_at, page.c.evaluation_id, page.c.finished_at)
            .select_from(stores.join(page, true()))
            .where(stores.c.active_key == any_(cast(active_keys(names), ARRAY(String))))
            .order_by(page.c.created_at.desc(), page.c.evaluation_id.collate("C").desc())
            .limit(limit)
        )
        with self.transaction(single_read=True) as connection:
            rows = connection.execute(query).all()
        return tuple((name, evaluation_key(*key)) for name, *key in rows)

    def read_trainer_stores(self, name: str) -> TrainerStores | None:
        """Read the ``TrainerStores`` of the active generation. A missing or archived name has none."""
        with self.transaction(read_only=True) as connection:
            settings = self.active_settings(connection, name)
            return None if settings is None else SQLScenarioDatabase.read_trainer_stores_in(connection, settings)

    def read_settings(self, name: str) -> ScenarioSettings:
        """The ``stored_settings`` of ``name``, or the defaults when it has none."""
        settings = self.stored_settings(name)
        return ScenarioSettings() if settings is None else settings

    def lock_generation(self, connection: Connection, name: str) -> tuple[str, str | None]:
        """Lock this schema's name until commit. Return the active key and the current ID, if any."""
        # No row exists at first open. Both creators and archivers must serialize before checking for one.
        lock_id = advisory_lock_key("reef-record-generation", name, namespace=self.advisory_lock_namespace)
        connection.execute(select(func.pg_advisory_xact_lock(lock_id)))
        key = hashlib.sha256(name.encode("utf-8")).hexdigest()
        active = connection.execute(
            select(self._stores.c.name, self._stores.c.storage_id)
            .where(self._stores.c.active_key == key)
            # FOR KEY SHARE conflicts with archive changing the unique key, but permits record writes.
            .with_for_update(read=True, key_share=True)
        ).one_or_none()
        if active is None:
            return key, None
        if active.name != name:
            raise ReefError("record store name hash collision")
        return key, str(active.storage_id)

    def storage_id(self, name: str) -> str:
        """Open or create a named store generation, safely across connections. ``ScenarioDeletedError`` for a name
        with no active generation and an archived one: a deleted scenario is not opened again."""
        if not isinstance(name, str) or not name:
            raise ValueError("record store name must be a non-empty string")
        with self.transaction() as connection:
            key, active = self.lock_generation(connection, name)
            if active is not None:
                return active
            archived = connection.execute(
                select(self._stores.c.storage_id)
                .where(self._stores.c.name == name, self._stores.c.active_key.is_(None))
                .limit(1)
            ).first()
            if archived is not None:
                raise ScenarioDeletedError(f"scenario {name!r} was deleted, and its storage is archived")
            created = connection.scalar(
                insert(self._stores)
                .values(storage_id=uuid.uuid4().hex, active_key=key, name=name)
                .on_conflict_do_nothing(index_elements=[self._stores.c.active_key])
                .returning(self._stores.c.storage_id)
            )
            if created is not None:
                return str(created)
            # Older workers can win the insert without taking the advisory lock.
            _, winner = self.lock_generation(connection, name)
            if winner is None:
                raise ScenarioDeletedError(f"scenario {name!r} was deleted, and its storage is archived")
            return winner

    @contextmanager
    def transaction(self, *, read_only: bool = False, single_read: bool = False) -> Iterator[Connection]:
        """Borrow a connection; readers get a consistent multi-query snapshot."""
        if self.closed:
            raise RuntimeError("PostgreSQL record database is closed")
        isolation = "AUTOCOMMIT" if single_read else "REPEATABLE READ" if read_only else "READ COMMITTED"
        with (
            self._engine.connect().execution_options(
                isolation_level=isolation, postgresql_readonly=read_only
            ) as connection,
            connection.begin(),
        ):
            yield connection

    def check_store(self, connection: Connection, storage_id: str, *, write: bool) -> None:
        """Serialize writers before sequence allocation and reject archived sessions."""
        statement = select(self._stores.c.active_key).where(self._stores.c.storage_id == storage_id)
        if write:
            # FOR NO KEY UPDATE serializes sequence allocation without blocking a generation lookup.
            statement = statement.with_for_update(key_share=True)
        if connection.execute(statement).scalar_one_or_none() is None:
            raise RuntimeError("PostgreSQL record store has been archived")

    def archive(self, name: str) -> str | None:
        """Retire a generation while preserving its records and retry receipts."""
        with self.transaction() as connection:
            _, storage_id = self.lock_generation(connection, name)
            if storage_id is not None:
                connection.execute(
                    self._stores.update()
                    .where(self._stores.c.storage_id == storage_id)
                    .values(active_key=None, archived_at=time.time())
                )
            return storage_id

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._engine.dispose()


class PostgresScenarioDatabase(SQLScenarioDatabase):
    """The state of one scenario generation in the PostgreSQL record database, with its transactions and conflict
    insertion.

    A URL creates an owned pool; a PostgresRecordDatabase shares its pool with
    other sessions. ``name`` identifies the scenario across restarts, and ``schema``
    isolates deployments when constructing from a URL. ``advisory_lock_namespace`` is for a URL too: a shared
    database has its own, and naming another one raises ``ValueError``.
    """

    def __init__(
        self,
        database: str | PostgresRecordDatabase,
        *,
        name: str = "default",
        schema: str = "reef_records",
        advisory_lock_namespace: str | None = None,
    ) -> None:
        self._owns_database = isinstance(database, str)
        if isinstance(database, str):
            database = PostgresRecordDatabase(database, schema=schema, advisory_lock_namespace=advisory_lock_namespace)
        elif advisory_lock_namespace is not None:
            raise ValueError("advisory_lock_namespace is for a database URL; a shared database has its own")
        self._database = database
        self._lock = RLock()
        self._closed = False
        try:
            self.storage_id = self._database.storage_id(name)
            super().__init__(self._database.settings_table, {"storage_id": self.storage_id})
        except BaseException:
            if self._owns_database:
                self._database.close()
            raise

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("PostgreSQL scenario database is closed")
            with self._database.transaction(read_only=not write) as connection:
                self._database.check_store(connection, self.storage_id, write=write)
                yield connection

    def _write_if_absent(
        self, connection: Connection, table: Table, values: Mapping[str, object] | Sequence[Mapping[str, object]]
    ) -> bool:
        rows = [dict(values)] if isinstance(values, Mapping) else [dict(row) for row in values]
        if not rows:
            return False
        # SQLAlchemy sends the rows in as many statements as the limit of one statement's parameters needs.
        statement = insert(table).on_conflict_do_nothing().returning(next(iter(table.primary_key)))
        return connection.execute(statement, rows).first() is not None

    def state_storage(self) -> SQLStateStorage:
        """Open the stores of state documents of this store generation."""
        return SQLStateStorage(self, self._database.state_document_table, {"storage_id": self.storage_id})

    def training_state(self) -> SQLTrainingState:
        """Open the training state of this store generation."""
        scope = {"storage_id": self.storage_id}
        return SQLTrainingState(
            self,
            ScopedTable(self._database.commit_table, scope=scope),
            ScopedTable(self._database.stage_record_table, scope=scope),
        )

    def evaluation_store(self, task_files: TaskFileStore | None = None) -> SQLEvaluationStore:
        """Open the artifact evaluations of this store generation."""
        return self._database.evaluation_store(self, self.storage_id, task_files)

    def commit_history(self) -> SQLCommitHistory:
        """Open the commit history of this store generation."""
        return SQLCommitHistory(
            self,
            ScopedTable(self._database.commit_table, scope={"storage_id": self.storage_id}),
            pending=self.state_storage().open(PENDING_EVALUATIONS),
            writers=self.state_storage().open(COMMIT_WRITERS),
            label=f"postgres://{self._database.schema}/record-store/{self.storage_id}/commits",
            durable=True,
        )

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._owns_database:
                    self._database.close()


class PostgresScenarioSnapshot(SQLScenarioDatabase):
    """The state of one scenario generation, as one open transaction of ``PostgresRecordDatabase`` reads it.

    Values: ``connection`` is the connection of the transaction, which its owner ends. ``storage_id`` is the ID of an
    active generation in the transaction's snapshot. Each read runs in the transaction. A write raises ``ReefError``.

    Purpose: ``PostgresScenarioStorage.state_reads`` reads the state documents of a scenario in it.
    """

    def __init__(self, database: PostgresRecordDatabase, connection: Connection, storage_id: str) -> None:
        super().__init__(database.settings_table, {"storage_id": storage_id})
        self.connection = connection

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[Connection]:
        if write:
            raise ReefError("a snapshot of a scenario takes no writes")
        yield self.connection

    def _write_if_absent(
        self, connection: Connection, table: Table, values: Mapping[str, object] | Sequence[Mapping[str, object]]
    ) -> bool:
        raise ReefError("a snapshot of a scenario takes no writes")

    def close(self) -> None:
        """The owner of the transaction ends it, so closing changes nothing."""


class PostgresScenarioStorage(ItemScenarioStorage, EvaluationTaskPins, OwnerReads):
    """Keep every scenario's commits, settings and tasks in one PostgreSQL schema, and its records as record items in
    ``data`` (``ItemRecordStore``).

    It keeps no scenario state in files under ``directory``. ``task_files`` keeps the files of published tasks. The
    default is a ``LocalTaskFileStore`` in ``directory/task-files``. ``data`` is the data store. The default is a
    ``PostgresDataStore`` in the schema ``<schema>_data`` of the same database, so that two record schemas do not
    share records; the storage closes a default data store with itself. ``advisory_lock_namespace`` scopes the
    advisory lock keys (``advisory_lock_namespace_of``), and a default data store uses ``<namespace>_data``.
    Deployment assembly gives its data store. Each name in busy_scenarios has one factory operation in progress.
    Each name in archiving_scenarios has its ``archive`` in progress, which is one of these operations. The
    condition protects both sets and the closing and closed flags. Close stops admission, waits for busy_scenarios
    to empty and releases the shared resources once. Operations on different names may run concurrently.
    """

    def __init__(
        self,
        database_url: str,
        directory: Path,
        *,
        schema: str = "reef_records",
        task_files: TaskFileStore | None = None,
        data: DataStore | None = None,
        observers: tuple[CommitObserver, ...] = (),
        task_import: TaskImport | None = None,
        advisory_lock_namespace: str | None = None,
    ) -> None:
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._database = PostgresRecordDatabase(
            database_url, schema=schema, advisory_lock_namespace=advisory_lock_namespace
        )
        self._schema = schema
        self.condition = Condition()
        self.busy_scenarios: set[str] = set()
        self.archiving_scenarios: set[str] = set()
        self.closing = False
        self.closed = False
        self.task_files = LocalTaskFileStore(self._directory / "task-files") if task_files is None else task_files
        self._owns_data = data is None
        try:
            if data is None:
                data = PostgresDataStore(
                    database_url,
                    self.task_files,
                    schema=f"{schema}_data",
                    advisory_lock_namespace=f"{self._database.advisory_lock_namespace}_data",
                )
            super().__init__(data, observers, task_import)
            self.data.evaluation_task_pins = self
        except BaseException:
            self._database.close()
            raise

    def pinned_task_digests(self) -> set[str]:
        """Active and recently ended evaluations of every current generation."""
        database = self._database
        stores = database._stores
        query = (
            active_task_digests(
                database.evaluation_table,
                database.evaluation_digest_table,
                finished_since=time.time() - self.work_retention_seconds,
            )
            .join(stores, stores.c.storage_id == database.evaluation_table.c.storage_id)
            .where(stores.c.active_key.is_not(None))
        )
        with database.transaction(single_read=True) as connection:
            return {digest for text in connection.scalars(query) for digest in json.loads(text)}

    @property
    def journals_automatic_evaluations(self) -> bool:
        return self.durable

    @property
    def durable(self) -> bool:
        return True

    @contextmanager
    def operation(self, scenario: str) -> Iterator[None]:
        """Reserve this name without holding the factory lock during database or file operations."""
        with self.condition:
            while scenario in self.busy_scenarios and not self.closing:
                self.condition.wait()
            if self.closing:
                raise RuntimeError("scenario storage is closed")
            self.busy_scenarios.add(scenario)
        try:
            yield
        finally:
            with self.condition:
                self.busy_scenarios.remove(scenario)
                self.condition.notify_all()

    def wait_for_archive(self, scenario: str) -> None:
        """Wait until no ``archive`` of ``scenario`` runs in this storage. It does not wait for the other operations,
        so a read that calls it waits for no writer. ``RuntimeError`` once ``close`` started."""
        with self.condition:
            while scenario in self.archiving_scenarios and not self.closing:
                self.condition.wait()
            if self.closing:
                raise RuntimeError("scenario storage is closed")

    def open(self, scenario: str) -> CommitHistoryScenarioStore:
        with self.operation(scenario):
            database = PostgresScenarioDatabase(self._database, name=scenario)
            try:
                return CommitHistoryScenarioStore(
                    scenario,
                    self.item_records(scenario, database.read_settings()),
                    database.commit_history(),
                    states=database.state_storage(),
                    training_state=database.training_state(),
                    evaluations=database.evaluation_store(self.data.task_files),
                    database=database,
                    observers=self.observers,
                )
            except BaseException:
                database.close()
                raise

    def read_settings(self, scenario: str) -> ScenarioSettings:
        with self.operation(scenario):
            return self._database.read_settings(scenario)

    def stored_owners(self, scenarios: Collection[str]) -> dict[str, str]:
        return self._database.stored_owners(scenarios)

    def newest_evaluations(
        self,
        scenarios: Collection[str],
        *,
        limit: int,
        state: EvaluationState | None = None,
        before: EvaluationPosition | None = None,
    ) -> tuple[tuple[str, EvaluationKey], ...]:
        return self._database.newest_evaluations(scenarios, limit=limit, state=state, before=before)

    @contextmanager
    def evaluation_reads(self, scenario: str) -> Iterator[EvaluationStore]:
        """Read the evaluations in one snapshot of the active generation. It does not reserve the name, so it waits for
        no writer of the scenario."""
        with self._database.transaction(read_only=True) as connection:
            storage_id = self._database.active_storage_id(connection, scenario)
            if storage_id is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            snapshot = PostgresScenarioSnapshot(self._database, connection, storage_id)
            yield self._database.evaluation_store(snapshot, storage_id)

    def holds_scenario(self, scenario: str) -> bool:
        self.wait_for_archive(scenario)
        with self._database.transaction(single_read=True) as connection:
            return self._database.active_storage_id(connection, scenario) is not None

    def stored_records(self, scenario: str, kept: ItemRecordStore | None = None) -> ItemRecordStore | None:
        with self.operation(scenario):
            settings = self._database.stored_settings(scenario)
            return None if settings is None else self.item_records(scenario, settings, kept)

    @contextmanager
    def state_reads(self, scenario: str) -> Iterator[StateStorageReads]:
        """Read the state documents in one snapshot of the active generation. It does not reserve the name, so it waits
        for no writer of the scenario. It waits for an ``archive`` of the scenario in this storage
        (``wait_for_archive``), as ``open`` does, so it does not read a scenario that this storage archives. A scenario
        without an active generation is opened.

        When the generation retires before the block ends, also in another process, the block raises
        ``RuntimeError`` at its end, as the next read of a session does: its reads can be older than the retirement."""
        self.wait_for_archive(scenario)
        with self._database.transaction(read_only=True) as connection:
            storage_id = self._database.active_storage_id(connection, scenario)
            if storage_id is not None:
                snapshot = PostgresScenarioSnapshot(self._database, connection, storage_id)
                yield SQLStateStorage(snapshot, self._database.state_document_table, {"storage_id": storage_id})
        if storage_id is not None:
            with self._database.transaction(single_read=True) as connection:
                self._database.check_store(connection, storage_id, write=False)
            return
        with super().state_reads(scenario) as reads:
            yield reads

    def write_settings(self, scenario: str, settings: ScenarioSettings) -> None:
        with self.operation(scenario), closing(PostgresScenarioDatabase(self._database, name=scenario)) as database:
            database.write_settings(settings)

    def read_trainer_stores(self, scenario: str) -> TrainerStores | None:
        with self.operation(scenario):
            return self._database.read_trainer_stores(scenario)

    def keep_trainer_stores(self, scenario: str, stores: TrainerStores) -> TrainerStores:
        with self.operation(scenario), closing(PostgresScenarioDatabase(self._database, name=scenario)) as database:
            return database.keep_trainer_stores(stores)

    def advance_owner_change(self, scenario: str, expected: ScenarioSettings) -> ScenarioSettings | None:
        with self.operation(scenario), self._database.transaction() as connection:
            _, storage_id = self._database.lock_generation(connection, scenario)
            if storage_id is None:
                return None
            self._database.check_store(connection, storage_id, write=True)
            settings = ScopedTable(self._database.settings_table, {"storage_id": storage_id})
            return SQLScenarioDatabase.advance_owner_change_in(connection, settings, expected)

    def archive(self, scenario: str) -> tuple[str, ...]:
        with self.operation(scenario):
            with self.condition:
                self.archiving_scenarios.add(scenario)
            try:
                self.data.delete_scenario(self._database.read_settings(scenario).owner or scenario, scenario)
                storage_id = self._database.archive(scenario)
                archived_files = self.task_files.archive(scenario)
            finally:
                with self.condition:
                    self.archiving_scenarios.remove(scenario)
                    self.condition.notify_all()
            if storage_id is None:
                return archived_files
            return (f"postgres://{self._schema}/record-store/{storage_id}", *archived_files)

    def close(self) -> None:
        with self.condition:
            self.closing = True
            self.condition.notify_all()
            while self.busy_scenarios:
                self.condition.wait()
            if not self.closed:
                self.closed = True
                errors = CloseErrors()
                errors.attempt(self._database.close)
                if self._owns_data:
                    # The data store shares the task file store, so it closes first.
                    errors.attempt(self.data.close)
                errors.attempt(self.task_files.close)
                errors.attempt(self.close_observers)
                errors.raise_first()
