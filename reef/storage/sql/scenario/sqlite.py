"""SQLite scenario databases and scenario storage.

Each scenario has one database file for its commits, settings, state documents, training state and evaluations. Its
records are record items in the storage's data store (RFC #1219).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import shutil
import time
import uuid
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import RLock
from weakref import WeakValueDictionary

from sqlalchemy import URL, Column, MetaData, Table, Text, create_engine, inspect, select
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DatabaseError, OperationalError
from sqlalchemy.pool import NullPool

from reef.core.closing import CloseErrors
from reef.core.errors import ScenarioDeletedError, ScenarioNotFoundError
from reef.core.trainer_stores import TrainerStores
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore, EvaluationTaskPins
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.automatic import PENDING_EVALUATIONS
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.scenario.evaluations import (
    EvaluationKey,
    EvaluationPosition,
    EvaluationState,
    EvaluationStore,
    list_order,
)
from reef.storage.scenario.item_storage import ItemScenarioStorage
from reef.storage.scenario.observer import CommitObserver
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.state_documents import StateStorageReads
from reef.storage.scenario.store import OwnerReads, ScenarioSettings
from reef.storage.scenario.task_import import TaskImport
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.commits import COMMIT_WRITERS, SQLCommitHistory, commit_table
from reef.storage.sql.scenario.database import SQLScenarioDatabase
from reef.storage.sql.scenario.evaluations import (
    SQLEvaluationStore,
    active_task_digests,
    evaluation_digest_table,
    evaluation_labels_table,
    evaluation_model_table,
    evaluation_pending_activation_table,
    evaluation_progress_table,
    evaluation_recipe_call_table,
    evaluation_start_table,
    evaluation_stop_reason_table,
    evaluation_table,
)
from reef.storage.sql.scenario.samples import SQLTrainingState, stage_record_log_table, stage_record_table
from reef.storage.sql.scenario.schema import (
    RECIPE_SETTING,
    SCENARIO_ADDED_INDEXES,
    SCENARIO_FIRST_VERSION,
    SCENARIO_RETIRED_TABLES,
    SCENARIO_SCHEMA_STEPS,
    SCENARIO_VERSION_TABLE,
    create_added_indexes,
    drop_retired_tables,
)
from reef.storage.sql.scenario.state_documents import SQLStateStorage, state_document_table
from reef.storage.sql.schema_upgrades import upgrade_schema
from reef.storage.sql.setup import configure_sqlite_wal
from reef.storage.sql.tables import ScopedTable

# Named memory databases share table locks; weak references release locks after their last store is gone.
memory_locks: WeakValueDictionary[str, RLock] = WeakValueDictionary()
memory_locks_lock = RLock()
_METADATA = MetaData()
# One database file holds one scenario, so its settings need no scenario column.
_SCENARIO_SETTING = Table(
    "scenario_setting",
    _METADATA,
    Column("name", Text, primary_key=True),
    Column("value_json", Text, nullable=False),
)
STATE_DOCUMENT_TABLE = state_document_table(_METADATA)
STAGE_RECORD_TABLE = ScopedTable(stage_record_table(_METADATA))
stage_record_log_table(_METADATA)
EVALUATION_TABLE = ScopedTable(evaluation_table(_METADATA))
EVALUATION_START_TABLE = ScopedTable(evaluation_start_table(_METADATA))
EVALUATION_DIGEST_TABLE = evaluation_digest_table(_METADATA)
EVALUATION_PROGRESS_TABLE = evaluation_progress_table(_METADATA)
EVALUATION_MODEL_TABLE = evaluation_model_table(_METADATA)
EVALUATION_LABELS_TABLE = evaluation_labels_table(_METADATA)
EVALUATION_RECIPE_CALL_TABLE = evaluation_recipe_call_table(_METADATA)
EVALUATION_STOP_REASON_TABLE = evaluation_stop_reason_table(_METADATA)
EVALUATION_PENDING_ACTIVATION_TABLE = evaluation_pending_activation_table(_METADATA)
COMMIT_TABLE = ScopedTable(commit_table(_METADATA))
# The added indexes of this layout, which ``is_current`` looks for.
ADDED_INDEX_NAMES = tuple(
    sorted(
        str(index.name)
        for table in _METADATA.tables.values()
        for index in table.indexes
        if index.name in SCENARIO_ADDED_INDEXES
    )
)


def sqlite_recipe_keys(directory: Path) -> frozenset[str]:
    """The key (the SHA-256 of the name) of each scenario with a database file in ``directory``, not archived, that
    stores a recipe (``RECIPE_SETTING``). It writes nothing: the directory can be missing, and a database can be of an
    earlier version. A file that goes during the read was archived, and one that is no database holds no scenario."""
    keys = set()
    row = select(_SCENARIO_SETTING.c.name).where(_SCENARIO_SETTING.c.name == RECIPE_SETTING)
    for database in sorted(directory.glob("*.sqlite3")):
        # Not a ``SQLiteScenarioDatabase``: its open upgrades the tables.
        engine = create_engine(
            URL.create("sqlite+pysqlite", database=database.resolve().as_uri(), query={"mode": "ro", "uri": "true"}),
            connect_args={"timeout": 30},
            poolclass=NullPool,
        )
        try:
            with engine.connect() as connection:
                if inspect(connection).has_table(_SCENARIO_SETTING.name) and connection.execute(row).first():
                    keys.add(database.stem)
        except OperationalError:
            if database.exists():
                raise
        except DatabaseError:
            continue
        finally:
            engine.dispose()
    return frozenset(keys)


class SQLiteScenarioDatabase(SQLScenarioDatabase):
    """The SQLite database of one scenario's state.

    A filesystem path makes the database durable. Without one it is in memory, for standalone and test
    construction; production callers pass a path.
    """

    _WAL_SWITCH_TIMEOUT = 30.0
    _WAL_RETRY_INTERVAL = 0.01

    def __init__(
        self,
        database: str | Path | None = None,
        *,
        memory_name: str | None = None,
        create: bool = True,
    ) -> None:
        """``database`` is the file; without it the database is in memory. ``memory_name`` names a shared in-memory
        database: every database of one name in this process reads and writes the same state while one of them is
        open. Transactions on one named memory database share a process-local lock across all instances. When
        ``create`` is false, a missing file fails instead of being created.

        The open makes the missing tables and runs the schema steps of an older database (``upgrade_schema``). A
        database that has them all is only read (``is_current``): the storage opens one for each read of the settings.
        ``ReefError`` when a later Reef wrote the tables."""
        if memory_name is not None and database is not None:
            raise ValueError("a database is in a file or in a named memory database, not both")
        if not create and (memory_name is not None or database is None or str(database) == ":memory:"):
            raise ValueError("create=False applies only to a file database")
        self._database = ":memory:" if database is None else str(database)
        if self._database != ":memory:" and create:
            Path(self._database).parent.mkdir(parents=True, exist_ok=True)
        if memory_name is None:
            self.transaction_lock = RLock()
        else:
            with memory_locks_lock:
                shared_lock = memory_locks.get(memory_name)
                if shared_lock is None:
                    shared_lock = RLock()
                    memory_locks[memory_name] = shared_lock
                self.transaction_lock = shared_lock
        super().__init__(_SCENARIO_SETTING)
        self.current_at: int | None = None
        self.settings_read: tuple[int, ScenarioSettings] | None = None
        if memory_name is not None:
            url = URL.create(
                "sqlite+pysqlite",
                database=f"file:{memory_name}",
                query={"mode": "memory", "cache": "shared", "uri": "true"},
            )
        elif create:
            url = URL.create("sqlite+pysqlite", database=self._database)
        else:
            url = URL.create(
                "sqlite+pysqlite",
                database=Path(self._database).resolve().as_uri(),
                query={"mode": "rw", "uri": "true"},
            )
        self._engine = create_engine(
            url,
            connect_args={"timeout": 30, "check_same_thread": False},
            poolclass=NullPool,
            hide_parameters=True,
        )
        # Hold one connection for the database's lifetime, including for :memory:.
        # The lock serializes all use across HTTP and training threads.
        self._connection = self._engine.connect()
        try:
            self._initialize()
        except BaseException:
            self.close()
            raise

    @property
    def database(self) -> str:
        return self._database

    def _enable_wal(self) -> None:
        """Switch the database to WAL with tuned pragmas, waiting out a concurrent opener."""
        configure_sqlite_wal(
            self._connection,
            self._database,
            timeout_seconds=self._WAL_SWITCH_TIMEOUT,
            retry_seconds=self._WAL_RETRY_INTERVAL,
        )

    def is_current(self) -> bool:
        """Whether an open has nothing to do: every table of this Reef and every index in ``SCENARIO_ADDED_INDEXES``
        exists, no table of ``SCENARIO_RETIRED_TABLES`` does, and the stored version is the current one. The database answers this
        at each open, since another process can replace the file or upgrade it. It takes no write lock.

        A table that exists is taken to have the columns and the other indexes of the stored version: a change of a
        table needs a ``SchemaStep``, and only a new table or an added index comes without one."""
        names = (*_METADATA.tables, SCENARIO_VERSION_TABLE, *ADDED_INDEX_NAMES)
        placeholders = ", ".join("?" * len(names))
        retired = ", ".join("?" * len(SCENARIO_RETIRED_TABLES))
        with self._transaction(write=False) as connection:
            # Tables and indexes share one namespace in sqlite_master, so one count checks both.
            present_count, retired_count = connection.exec_driver_sql(
                f"SELECT count(*) FILTER (WHERE name IN ({placeholders})), count(*) FILTER (WHERE name IN ({retired}))"
                " FROM sqlite_master WHERE type IN ('table', 'index')",
                (*names, *SCENARIO_RETIRED_TABLES),
            ).one()
            if present_count < len(names) or retired_count:
                return False
            stored = connection.exec_driver_sql(f"SELECT version FROM {SCENARIO_VERSION_TABLE}").scalar_one_or_none()
            return stored == SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)

    def ensure_current(self) -> None:
        """Ensure every table exists at the current schema version.

        Takes no write lock when ``is_current()`` is true. Otherwise starts ``BEGIN IMMEDIATE`` and runs
        ``upgrade_schema``. Raises ``ReefError`` when a later Reef wrote the tables.
        """
        with self.transaction_lock:
            version = self.data_version()
            if version == self.current_at:
                return
            if self.is_current():
                self.current_at = version
                return
            self.current_at = self.settings_read = None
            with self._connection.begin():
                # Serialize the table creation across concurrent openers.
                self._connection.exec_driver_sql("BEGIN IMMEDIATE")
                upgrade_schema(
                    self._connection,
                    _METADATA,
                    SCENARIO_SCHEMA_STEPS,
                    version_table=SCENARIO_VERSION_TABLE,
                    first_table=_SCENARIO_SETTING.name,
                    first_version=SCENARIO_FIRST_VERSION,
                )
                create_added_indexes(self._connection, _METADATA)
                drop_retired_tables(self._connection, None)

    def data_version(self) -> int:
        """SQLite's ``PRAGMA data_version`` of the connection: a number that changes when another connection, of this
        process or of another, commits a change to the database. A commit of this connection does not change it."""
        with self.transaction_lock:
            # The driver starts no transaction for a PRAGMA, so the connection's own cursor reads it.
            return int(self._connection.connection.execute("PRAGMA data_version").fetchone()[0])

    def read_settings(self) -> ScenarioSettings:
        """The scenario's settings; defaults when none are stored. The settings of the last read are the answer while
        no other connection has changed the database since (``data_version``) and this one has started no write."""
        with self.transaction_lock:
            version = self.data_version()
            read = self.settings_read
            if read is not None and read[0] == version:
                return read[1]
            settings = super().read_settings()
            # A change that came after ``version`` was read gives a new version, so the next read asks the database.
            self.settings_read = (version, settings)
            return settings

    def _initialize(self) -> None:
        with self.transaction_lock:
            if self._database != ":memory:":
                self._enable_wal()
                self._connection.commit()
            self.ensure_current()

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[Connection]:
        with self.transaction_lock, self._connection.begin():
            # The driver's legacy mode does not begin a transaction for SELECT.
            # Writes also lock before reading retry state across connections.
            self._connection.exec_driver_sql("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield self._connection
            finally:
                if write:
                    # The data version does not show a write of this connection.
                    self.current_at = self.settings_read = None

    def advance_owner_change(self, expected: ScenarioSettings) -> ScenarioSettings | None:
        with self._transaction(write=True) as connection:
            return self.advance_owner_change_in(connection, self._settings, expected)

    def _write_if_absent(
        self,
        connection: Connection,
        table: Table,
        values: Mapping[str, object] | Sequence[Mapping[str, object]],
    ) -> bool:
        return connection.execute(table.insert().prefix_with("OR IGNORE"), values).rowcount > 0

    def state_storage(self) -> SQLStateStorage:
        """Open the stores of state documents in this database."""
        return SQLStateStorage(self, STATE_DOCUMENT_TABLE)

    def training_state(self) -> SQLTrainingState:
        """Open the training state of the scenario in this database."""
        return SQLTrainingState(self, COMMIT_TABLE, STAGE_RECORD_TABLE)

    def evaluation_store(self, task_files: TaskFileStore | None = None) -> SQLEvaluationStore:
        """Open the artifact evaluations in this database."""
        return SQLEvaluationStore(
            self,
            EVALUATION_TABLE,
            EVALUATION_START_TABLE,
            EVALUATION_DIGEST_TABLE,
            EVALUATION_PROGRESS_TABLE,
            EVALUATION_RECIPE_CALL_TABLE,
            EVALUATION_STOP_REASON_TABLE,
            EVALUATION_PENDING_ACTIVATION_TABLE,
            EVALUATION_MODEL_TABLE,
            EVALUATION_LABELS_TABLE,
            task_files,
        )

    def commit_history(self) -> SQLCommitHistory:
        """Open the commit history in this database; it is durable unless the database is in memory."""
        return SQLCommitHistory(
            self,
            COMMIT_TABLE,
            pending=self.state_storage().open(PENDING_EVALUATIONS),
            writers=self.state_storage().open(COMMIT_WRITERS),
            label=f"{self._database}#scenario_commit",
            durable=self._database != ":memory:",
        )

    def close(self) -> None:
        with self.transaction_lock:
            self._connection.close()
            self._engine.dispose()

    def __enter__(self) -> SQLiteScenarioDatabase:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


#: Maximum number of idle scenario settings databases kept open per ``SQLiteScenarioStorage``.
#: Each WAL database can hold up to three file descriptors (main file, WAL, and SHM).
MAX_CACHED_SETTINGS_DATABASES = 64


class SQLiteScenarioStorage(ItemScenarioStorage, EvaluationTaskPins, OwnerReads):
    """Open hashed SQLite database paths and manage their lifecycle.

    Each scenario has one database file for its commits, settings, state documents, training state and evaluations.
    Its records are record items in ``data`` (``ItemRecordStore``). Without a directory, all state is in memory and
    lasts for the storage: every session of one scenario reads and writes the same memory database, as the services
    of one process share the store.
    ``task_files`` keeps the files of tasks. The default is a ``LocalTaskFileStore`` in
    ``directory/task-files``; without a directory, it uses a temporary directory. ``data`` is the data store. The
    default is a ``SQLiteDataStore`` in ``directory/data``, or in memory without a directory; the storage closes a
    default data store with itself.

    Values: ``settings_databases`` maps each cached scenario key (at most ``MAX_CACHED_SETTINGS_DATABASES`` entries,
    ordered from least to most recently used) to ``((st_dev, st_ino), database)``, where ``database`` is an open
    ``SQLiteScenarioDatabase`` created for ``state_reads`` and for settings reads and writes on that file. Entries are
    closed and removed on LRU eviction, file removal or replacement, ``ensure_current()`` failure, ``archive()``, and
    ``close()``.
    """

    def __init__(
        self,
        directory: Path | None = None,
        *,
        task_files: TaskFileStore | None = None,
        data: DataStore | None = None,
        observers: tuple[CommitObserver, ...] = (),
        task_import: TaskImport | None = None,
    ) -> None:
        self._directory = None if directory is None else Path(directory)
        self._lock = RLock()
        self._closed = False
        self._memory_settings: dict[str, ScenarioSettings] = {}
        self._memory_trainer_stores: dict[str, TrainerStores] = {}
        #: Without a directory: per scenario, the name of its memory database and one open database that keeps it
        #: alive between sessions. An archive drops both, so the next session starts a new database.
        self._memory_anchors: dict[str, tuple[str, SQLiteScenarioDatabase]] = {}
        #: Without a directory: the keys of the scenarios that ``archive`` archived. Their ID is not opened again.
        self._memory_archived: set[str] = set()
        #: With a directory: bounded LRU map from scenario key to ``((st_dev, st_ino), database)``.
        #: Size is at most ``MAX_CACHED_SETTINGS_DATABASES``; each entry holds an open, unclosed database.
        self.settings_databases: OrderedDict[str, tuple[tuple[int, int], SQLiteScenarioDatabase]] = OrderedDict()
        if task_files is None:
            task_files = LocalTaskFileStore(None if self._directory is None else self._directory / "task-files")
        self.task_files = task_files
        if self._directory is not None:
            self._directory.mkdir(parents=True, exist_ok=True)
        self._owns_data = data is None
        super().__init__(
            (
                SQLiteDataStore(None if self._directory is None else self._directory / "data", task_files)
                if data is None
                else data
            ),
            observers,
            task_import,
        )

        self.data.evaluation_task_pins = self

    def pinned_task_digests(self) -> set[str]:
        """Include unloaded scenarios. The current generation can start deferred rollouts and retries."""
        pins: set[str] = set()
        query = active_task_digests(
            EVALUATION_TABLE.table, EVALUATION_DIGEST_TABLE, finished_since=time.time() - self.work_retention_seconds
        )
        with self._lock:
            self._ensure_open()
            if self._directory is None:
                databases = (db for _, db in self._memory_anchors.values())
            else:
                databases = (
                    db
                    for path in self._directory.glob("*.sqlite3")
                    if len(path.stem) == 64 and (db := self.cached_settings_database(path.stem, path)) is not None
                )
            for database in databases:
                with database._transaction(write=False) as connection:
                    for text in connection.scalars(query):
                        pins.update(json.loads(text))
        return pins

    @property
    def journals_automatic_evaluations(self) -> bool:
        return self.durable

    @property
    def durable(self) -> bool:
        return self._directory is not None

    def read_settings(self, scenario: str) -> ScenarioSettings:
        settings = self.stored_settings(scenario)
        return ScenarioSettings() if settings is None else settings

    def stored_settings(self, scenario: str) -> ScenarioSettings | None:
        """The settings in the database of ``scenario``, or None when it has no database. Without a directory, None
        when none were written."""
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            if self._directory is None:
                return self._memory_settings.get(scenario)
            database = self._directory / f"{key}.sqlite3"
            if not database.exists():
                self.evict_settings_database(key)
                return None
            try:
                opened = self.cached_settings_database(key, database)
                return None if opened is None else opened.read_settings()
            except OperationalError:
                if not database.exists():
                    self.evict_settings_database(key)
                    return None
                raise

    def stored_owners(self, scenarios: Collection[str]) -> dict[str, str]:
        found = ((scenario, self.stored_settings(scenario)) for scenario in scenarios)
        return {scenario: settings.owner or scenario for scenario, settings in found if settings is not None}

    def newest_evaluations(
        self,
        scenarios: Collection[str],
        *,
        limit: int,
        state: EvaluationState | None = None,
        before: EvaluationPosition | None = None,
    ) -> tuple[tuple[str, EvaluationKey], ...]:
        found: list[tuple[str, EvaluationKey]] = []
        for scenario in scenarios:
            # The lock is free between two files, so a long list does not hold the writers back.
            with suppress(ScenarioNotFoundError), self.evaluation_reads(scenario) as store:
                found += [(scenario, key) for key in store.newest_keys(limit=limit, state=state, before=before)]
        return tuple(heapq.nlargest(limit, found, key=lambda entry: list_order(entry[1].position)))

    @contextmanager
    def evaluation_reads(self, scenario: str) -> Iterator[EvaluationStore]:
        """Read the evaluations in the cached settings database, under the lock of the storage."""
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            if self._directory is None:
                opened = self._memory_anchors[key][1] if key in self._memory_anchors else None
            else:
                path = self._directory / f"{key}.sqlite3"
                try:
                    opened = self.cached_settings_database(key, path)
                except OperationalError:
                    # Another process can archive the file while it opens.
                    if path.exists():
                        raise
                    opened = None
            if opened is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            yield opened.evaluation_store()

    def holds_scenario(self, scenario: str) -> bool:
        # The lock makes an archive of this storage end first.
        with self._lock:
            self._ensure_open()
            if self._directory is None:
                return scenario in self._memory_settings
            return (self._directory / f"{self._scenario_key(scenario)}.sqlite3").exists()

    def stored_records(self, scenario: str, kept: ItemRecordStore | None = None) -> ItemRecordStore | None:
        with self._lock:
            settings = self.stored_settings(scenario)
            return None if settings is None else self.item_records(scenario, settings, kept)

    @contextmanager
    def state_reads(self, scenario: str) -> Iterator[StateStorageReads]:
        """Read the state documents in the cached settings database, under the lock of the storage. A scenario without a
        database file is opened."""
        with self._lock:
            self._ensure_open()
            if self._directory is not None:
                key = self._scenario_key(scenario)
                opened = self.cached_settings_database(key, self._directory / f"{key}.sqlite3")
                if opened is not None:
                    yield opened.state_storage()
                    return
        with super().state_reads(scenario) as reads:
            yield reads

    def write_settings(self, scenario: str, settings: ScenarioSettings) -> None:
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            self.refuse_archived(scenario, key)
            if self._directory is None:
                self._memory_settings[scenario] = settings
                return
            self._write_database_settings(key, self._directory / f"{key}.sqlite3", settings)

    def read_trainer_stores(self, scenario: str) -> TrainerStores | None:
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            if self._directory is None:
                return self._memory_trainer_stores.get(scenario)
            opened = self.cached_settings_database(key, self._directory / f"{key}.sqlite3")
            return None if opened is None else opened.read_trainer_stores()

    def keep_trainer_stores(self, scenario: str, stores: TrainerStores) -> TrainerStores:
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            self.refuse_archived(scenario, key)
            if self._directory is None:
                return self._memory_trainer_stores.setdefault(scenario, stores)
            opened = self.cached_settings_database(key, self._directory / f"{key}.sqlite3")
            # Control opens the scenario's session first, which makes the database.
            return stores if opened is None else opened.keep_trainer_stores(stores)

    def advance_owner_change(self, scenario: str, expected: ScenarioSettings) -> ScenarioSettings | None:
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            if self._directory is None:
                current = self._memory_settings.get(scenario)
                changed = None if current is None else current.after_owner_step(expected)
                if changed is not None:
                    self._memory_settings[scenario] = changed
                return changed
            database = self._directory / f"{key}.sqlite3"
            if not database.exists():
                self.evict_settings_database(key)
                return None
            try:
                opened = self.cached_settings_database(key, database)
                if opened is None:
                    return None
                return opened.advance_owner_change(expected)
            except OperationalError:
                if not database.exists():
                    self.evict_settings_database(key)
                    return None
                raise

    def cached_settings_database(self, key: str, database: Path) -> SQLiteScenarioDatabase | None:
        """Return a cached settings database for ``key`` matching ``database``'s pre-open ``(st_dev, st_ino)``.

        Caller holds ``self._lock``. Only opens existing files (``create=False``) and returns ``None`` when the file
        is absent or removed during open. Calls ``ensure_current()`` on a cache hit so in-place schema changes are
        still detected; evicts and closes the cached handle if ``ensure_current()`` raises or the file identity
        changes.
        """
        try:
            current_stat = database.stat()
        except FileNotFoundError:
            self.evict_settings_database(key)
            return None
        identity = (current_stat.st_dev, current_stat.st_ino)
        cached = self.settings_databases.get(key)
        if cached is not None and cached[0] == identity:
            opened = cached[1]
            try:
                opened.ensure_current()
            except BaseException:
                self.evict_settings_database(key)
                raise
            self.settings_databases.move_to_end(key)
            return opened
        if cached is not None:
            self.evict_settings_database(key)
        try:
            opened = SQLiteScenarioDatabase(database, create=False)
        except OperationalError:
            if not database.exists():
                return None
            raise
        self.settings_databases[key] = (identity, opened)
        self.settings_databases.move_to_end(key)
        while len(self.settings_databases) > MAX_CACHED_SETTINGS_DATABASES:
            _, (_, evicted) = self.settings_databases.popitem(last=False)
            evicted.close()
        return opened

    def evict_settings_database(self, key: str) -> None:
        """Remove and close the cached settings database for ``key`` if present."""
        cached = self.settings_databases.pop(key, None)
        if cached is not None:
            cached[1].close()

    def refuse_archived(self, scenario: str, key: str) -> None:
        """Raise ``ScenarioDeletedError`` when ``archive`` archived ``scenario`` and no state of it exists, so no
        late writer makes a new store of a deleted scenario. A scenario ID is never used again after its delete. The
        caller holds the lock; the look runs only when the scenario has no database, on the path that would create
        one."""
        if self._directory is None:
            archived = key in self._memory_archived and key not in self._memory_anchors
        else:
            archived = not (self._directory / f"{key}.sqlite3").exists() and any(
                (self._directory / "archived").glob(f"{key}-*")
            )
        if archived:
            raise ScenarioDeletedError(f"scenario {scenario!r} was deleted, and its storage is archived")

    def open(self, scenario: str) -> CommitHistoryScenarioStore:
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            self.refuse_archived(scenario, key)
            if self._directory is None:
                if key not in self._memory_anchors:
                    name = f"reef-{key}-{uuid.uuid4().hex}"
                    self._memory_anchors[key] = (name, SQLiteScenarioDatabase(memory_name=name))
                # The anchor keeps the database.
                database = SQLiteScenarioDatabase(memory_name=self._memory_anchors[key][0])
                settings = self._memory_settings.get(scenario, ScenarioSettings())
            else:
                database = SQLiteScenarioDatabase(self._directory / f"{key}.sqlite3")
            try:
                if self._directory is not None:
                    settings = database.read_settings()
                return CommitHistoryScenarioStore(
                    scenario,
                    self.item_records(scenario, settings),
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

    def archive(self, scenario: str) -> tuple[str, ...]:
        with self._lock:
            self._ensure_open()
            self.data.delete_scenario(self.read_settings(scenario).owner or scenario, scenario)
            paths = self.state_paths(scenario)
            archived_files = self.task_files.archive(scenario)
            if self._directory is None:
                self._memory_settings.pop(scenario, None)
                self._memory_trainer_stores.pop(scenario, None)
                self._memory_archived.add(self._scenario_key(scenario))
                anchor = self._memory_anchors.pop(self._scenario_key(scenario), None)
                if anchor is not None:
                    anchor[1].close()
                return archived_files
            key = self._scenario_key(scenario)
            self.evict_settings_database(key)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            destination = self._directory / "archived" / f"{key}-{stamp}-{uuid.uuid4().hex}"
            moved: list[str] = []
            database = paths[0]
            if not database.exists():
                # An archive that stopped after it moved the database left one or both WAL files, which another
                # service can hold open with committed frames. They go beside that database: the newest archive that
                # has the database and none of the files left here.
                left = [path.name for path in paths[1:] if path.exists()]
                earlier = sorted(
                    path
                    for path in (self._directory / "archived").glob(f"{key}-*")
                    if (path / database.name).exists() and not any((path / name).exists() for name in left)
                )
                if earlier:
                    destination = earlier[-1]
            for path in paths:
                if not path.exists():
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                target = destination / path.name
                try:
                    shutil.move(str(path), str(target))
                except FileNotFoundError:
                    # SQLite removes a WAL file only after it folded its frames into the database, which moved
                    # first; a reader of another service that closes meanwhile makes it do so. Nothing is lost.
                    if path == database:
                        raise
                    continue
                moved.append(str(target))
            return (*moved, *archived_files)

    def state_paths(self, scenario: str) -> tuple[Path, ...]:
        """The local state paths of a scenario: its database and the WAL files of SQLite."""
        with self._lock:
            self._ensure_open()
            key = self._scenario_key(scenario)
            if self._directory is None:
                return ()
            return tuple(
                self._directory / name for name in (f"{key}.sqlite3", f"{key}.sqlite3-wal", f"{key}.sqlite3-shm")
            )

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                anchors = list(self._memory_anchors.values())
                self._memory_anchors.clear()
                cached_databases = [database for _, database in self.settings_databases.values()]
                self.settings_databases.clear()
                errors = CloseErrors()
                for _, anchor in anchors:
                    errors.attempt(anchor.close)
                for database in cached_databases:
                    errors.attempt(database.close)
                if self._owns_data:
                    # The data store shares the task file store, so it closes first.
                    errors.attempt(self.data.close)
                errors.attempt(self.task_files.close)
                errors.attempt(self.close_observers)
                errors.raise_first()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("scenario storage is closed")

    def _write_database_settings(self, key: str, database: Path, settings: ScenarioSettings) -> None:
        """Write settings into a scenario database, and give the database and its WAL files the owner-only mode."""
        opened = self.cached_settings_database(key, database)
        if opened is not None:
            opened.write_settings(settings)
        else:
            # Close the creation handle immediately so only handles with a pre-open file identity enter the cache.
            with SQLiteScenarioDatabase(database, create=True) as created:
                created.write_settings(settings)
        for path in (database, database.with_name(f"{database.name}-wal"), database.with_name(f"{database.name}-shm")):
            if path.exists():
                path.chmod(0o600)

    @staticmethod
    def _scenario_key(scenario: str) -> str:
        if not isinstance(scenario, str) or not scenario:
            raise ValueError("scenario must be a non-empty string")
        return hashlib.sha256(scenario.encode("utf-8")).hexdigest()
