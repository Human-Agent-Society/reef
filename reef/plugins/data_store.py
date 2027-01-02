"""The data of a deployment: its items, and the files and segments beside them.

Reef keeps the items of each owner (trajectories, tasks, records and artifacts of the library) in its own
``DataStore``, in SQLite or PostgreSQL (``storage.data_store``). A plugin and a deployment's own service read and
write items through it. ``TaskFileStore`` keeps the directories of tasks, ``SegmentStore`` the content that items
keep outside their rows, and the ``DirectoryStore`` of a segment store the data directories of training jobs:
implement them for another object store.

A store whose ``DataStore.create`` or ``ScenarioHolds.hold`` takes an expected set instance (RFC #2953) checks the
argument with ``check_expected_instances`` or ``check_expected_instance_id``. A store whose ``ScenarioHolds.release``
takes ``expected_generation`` or whose ``DataStore.update`` / ``DataStore.update_lists`` takes ``expected_revisions``
(RFC #3475) checks the argument with ``check_expected_generation`` or ``check_expected_revisions``. A store whose
``DataStore.replace_task`` takes ``expected_digest`` (RFC #1557) calls ``check_expected_digest`` on the item that it
holds locked, before it writes files. Reef passes each optional precondition keyword only when a client sends one, so
a store without the keyword serves unconditional writes.

``DataStore.trajectory_writes`` is None unless the store implements ``TrajectoryWrites`` (RFC #1519), which changes
trajectories and their sets in one transaction, and replaces content under a condition (RFC #3386). A caller checks it
before it changes anything. An implementation checks the arguments with ``check_publication`` and
``check_replacement_condition``, and adds a new set to its items with ``joining_items``. ``register_set`` of a recipe
round needs ``create_set``.

``DataStore.task_holds`` is None unless the store implements ``TaskHolds``, which ``register_tasks`` of a recipe round
needs to give stored tasks a split. An implementation checks the splits with ``check_one_split``.

A worker that requires its claim to cover the data commit uses ``TrajectoryPublisher`` with the queue and store on
one PostgreSQL database. Each ``TrajectoryReceipt`` identifies the committed group even after work cancellation.

The base classes of this kind: ``SegmentStore``, ``DirectoryStore``, ``TaskFileStore``.
"""

from reef.control.dispatcher import Dispatcher
from reef.core.evaluation.calls import EvaluationCallTotals
from reef.core.messages import DeclarativeMessage, Message
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import Plugin, PluginReference
from reef.core.records_types import RecordLoss
from reef.core.trajectory.index import RecordLink
from reef.core.work.data import MAX_ITEMS_PER_CREATE, MAX_QUERY_LIMIT, check_owner
from reef.core.work.jobs import JobLoader, JobPayload, JobRequestSummary, JobSource
from reef.storage.data.call_totals import EvaluationCallTotalStore
from reef.storage.data.deleted_items import DeletedItems, ItemLifecycle
from reef.storage.data.item_kinds import TASK_PARTITION_PREFIX, TaskFilesReference, copied_record, task_partition
from reef.storage.data.item_uses import ItemUses
from reef.storage.data.items import (
    DeletedItem,
    ItemConflictError,
    ItemDigestConflictError,
    ItemGroup,
    ItemNotFoundError,
    ItemRevisionConflictError,
    ItemUse,
    NewItem,
    ScenarioArchivedError,
    SetMembers,
    StoredItem,
    check_expected_digest,
    check_expected_revisions,
)
from reef.storage.data.job_data import JobDataReader, JobDataRef, LocalJobData, SampleBatches
from reef.storage.data.job_directories import JobDirectories, JobDirectoryUses
from reef.storage.data.local_tasks import (
    FilesDigest,
    LocalTaskFileStore,
    TaskDirectoryDigest,
    TaskLimitChecker,
    TaskLimitError,
    files_digest,
    task_directory_digest,
    task_file_order,
    task_limit_errors,
)
from reef.storage.data.metadata import ListChange, created_metadata, patched_metadata
from reef.storage.data.queries import ItemFilter
from reef.storage.data.record_retention import RecordRetentionStore
from reef.storage.data.segments import (
    DirectoryStore,
    SegmentLine,
    SegmentNotFoundError,
    SegmentStore,
    directory_key,
    segment_lines,
)
from reef.storage.data.sets import (
    HoldPreconditionError,
    ListedSet,
    ScenarioHold,
    ScenarioHolds,
    SetInUseError,
    SetNotFoundError,
    SetRevisionConflictError,
    StoredSet,
    StoredSets,
    check_expected_generation,
    check_expected_instance_id,
    check_expected_instances,
    held_sets,
)
from reef.storage.data.store import DataStore, EvaluationTaskPins
from reef.storage.data.sync import ScenarioUses
from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection, TaskCollectionStore
from reef.storage.data.task_holds import TaskHolds, check_one_split
from reef.storage.data.tasks import (
    MAX_TASK_DIRECTORY_ENTRIES,
    MAX_TASK_FILE_BYTES,
    MAX_TASK_FILES,
    TaskFilesNotFoundError,
    TaskFileStore,
    TaskStoreError,
)
from reef.storage.data.training_job import TrainingJob
from reef.storage.data.trajectory_writes import (
    ContentReplacement,
    TrajectoryPublication,
    TrajectoryWrites,
    check_publication,
    check_replacement_condition,
    joining_items,
)
from reef.storage.scenario.record_items import (
    RunCallStore,
    evaluation_call_item,
    record_item,
    run_call_summary,
    run_session_trajectories,
)
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.trajectory_publication import TrajectoryPublisher, TrajectoryReceipt

__all__ = [
    "MAX_ITEMS_PER_CREATE",
    "MAX_QUERY_LIMIT",
    "MAX_TASK_DIRECTORY_ENTRIES",
    "MAX_TASK_FILES",
    "MAX_TASK_FILE_BYTES",
    "TASK_PARTITION_PREFIX",
    "CollectionNotFoundError",
    "ContentReplacement",
    "DataStore",
    "DeclarativeMessage",
    "DeletedItem",
    "DeletedItems",
    "DirectoryStore",
    "Dispatcher",
    "EvaluationCallTotalStore",
    "EvaluationCallTotals",
    "EvaluationTaskPins",
    "FilesDigest",
    "HoldPreconditionError",
    "ItemConflictError",
    "ItemDigestConflictError",
    "ItemFilter",
    "ItemGroup",
    "ItemLifecycle",
    "ItemNotFoundError",
    "ItemRevisionConflictError",
    "ItemUse",
    "ItemUses",
    "JobDataReader",
    "JobDataRef",
    "JobDirectories",
    "JobDirectoryUses",
    "JobLoader",
    "JobPayload",
    "JobRequestSummary",
    "JobSource",
    "ListChange",
    "ListedSet",
    "LocalJobData",
    "LocalTaskFileStore",
    "Message",
    "NewItem",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PostgresDataStore",
    "RecordLink",
    "RecordLoss",
    "RecordRetentionStore",
    "RunCallStore",
    "SQLiteDataStore",
    "SampleBatches",
    "ScenarioArchivedError",
    "ScenarioHold",
    "ScenarioHolds",
    "ScenarioUses",
    "SegmentLine",
    "SegmentNotFoundError",
    "SegmentStore",
    "SetInUseError",
    "SetMembers",
    "SetNotFoundError",
    "SetRevisionConflictError",
    "StoredItem",
    "StoredSet",
    "StoredSets",
    "TaskCollection",
    "TaskCollectionStore",
    "TaskDirectoryDigest",
    "TaskFileStore",
    "TaskFilesNotFoundError",
    "TaskFilesReference",
    "TaskHolds",
    "TaskLimitChecker",
    "TaskLimitError",
    "TaskStoreError",
    "TrainingJob",
    "TrajectoryPublication",
    "TrajectoryPublisher",
    "TrajectoryReceipt",
    "TrajectoryWrites",
    "check_expected_digest",
    "check_expected_generation",
    "check_expected_instance_id",
    "check_expected_instances",
    "check_expected_revisions",
    "check_one_split",
    "check_owner",
    "check_publication",
    "check_replacement_condition",
    "copied_record",
    "created_metadata",
    "directory_key",
    "evaluation_call_item",
    "files_digest",
    "held_sets",
    "joining_items",
    "patched_metadata",
    "record_item",
    "run_call_summary",
    "run_session_trajectories",
    "segment_lines",
    "task_directory_digest",
    "task_file_order",
    "task_limit_errors",
    "task_partition",
]
