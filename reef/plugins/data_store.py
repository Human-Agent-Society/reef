"""A data store: the items of a deployment, and the files and segments beside them.

The data service of Reef calls a ``DataStore`` for each write and read of the items of an owner: trajectories, tasks,
records and artifacts of the library. A deployment names its class in ``storage.data_store``. ``TaskFileStore`` keeps
the directories of tasks, and ``SegmentStore`` the content that items keep outside their rows. Implement the store for
another database or object store.

The base classes of this kind: ``DataStore``, ``SegmentStore``, ``TaskFileStore``, ``DataServiceCredentials``,
``ScenarioUses``, ``JobDataReader``.
"""

from reef.control.dispatcher import Dispatcher
from reef.core.evaluation.calls import EvaluationCallTotals
from reef.core.messages import Message
from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.core.records_types import RecordLoss
from reef.core.trajectory.index import RecordLink
from reef.core.work.jobs import JobLoader, JobPayload, JobRequestSummary, JobSource
from reef.storage.data.item_kinds import TaskFilesReference
from reef.storage.data.items import (
    DeletedItem,
    ItemConflictError,
    ItemGroup,
    ItemNotFoundError,
    ItemUse,
    NewItem,
    ScenarioArchivedError,
    StoredItem,
)
from reef.storage.data.job_data import JobDataReader, JobDataRef, LocalJobData, SampleBatches
from reef.storage.data.segments import SegmentLine, SegmentNotFoundError, SegmentStore
from reef.storage.data.sets import ScenarioHold, SetNotFoundError, StoredSet
from reef.storage.data.store import DataStore, MemoryDataStore
from reef.storage.data.sync import ScenarioUses
from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection
from reef.storage.data.tasks import (
    LocalTaskFileStore,
    TaskConflictError,
    TaskFilesNotFoundError,
    TaskFileStore,
    TaskStoreError,
)
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.data_service import DataServiceCredentials
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore

__all__ = [
    "CollectionNotFoundError",
    "DataServiceCredentials",
    "DataStore",
    "DeletedItem",
    "Dispatcher",
    "EvaluationCallTotals",
    "ItemConflictError",
    "ItemGroup",
    "ItemNotFoundError",
    "ItemUse",
    "JobDataReader",
    "JobDataRef",
    "JobLoader",
    "JobPayload",
    "JobRequestSummary",
    "JobSource",
    "LocalJobData",
    "LocalTaskFileStore",
    "MemoryDataStore",
    "Message",
    "NewItem",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PostgresDataStore",
    "RecordLink",
    "RecordLoss",
    "SQLiteDataStore",
    "SampleBatches",
    "ScenarioArchivedError",
    "ScenarioHold",
    "ScenarioUses",
    "SegmentLine",
    "SegmentNotFoundError",
    "SegmentStore",
    "SetNotFoundError",
    "StoredItem",
    "StoredSet",
    "TaskCollection",
    "TaskConflictError",
    "TaskFileStore",
    "TaskFilesNotFoundError",
    "TaskFilesReference",
    "TaskStoreError",
    "TrainingJob",
]
