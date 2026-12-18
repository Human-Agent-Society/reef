"""The storage of one scenario: its records, commits, tasks, training state and evaluations.

Control opens one ``ScenarioStore`` for each scenario through the deployment's ``ScenarioStorage``, and reads and
writes the scenario through the stores of that session. Implement ``ScenarioStorage`` to keep scenarios in another
database. The other base classes are the stores of one session.

The base classes of this kind: ``ScenarioStorage``, ``ScenarioStore``, ``RecordStore``, ``CommitSnapshots``,
``EvaluationStore``, ``TaskStorage``, ``TaskStore``, ``TaskReads``, ``TaskStoreReads``, ``TrainingState``,
``SampleBatches``, ``SampleListing``.
"""

from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation.calls import EvaluationCallTotals
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.messages import Message
from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.core.records_types import RecordLoss
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import SnapshotRef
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
from reef.storage.data.job_data import JobDataReader, JobDataRef, SampleBatches
from reef.storage.data.segments import SegmentLine, SegmentNotFoundError, SegmentStore
from reef.storage.data.sets import ScenarioHold, SetNotFoundError, StoredSet
from reef.storage.data.store import DataStore
from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection
from reef.storage.data.tasks import (
    GenerationState,
    StoredTask,
    TaskCandidate,
    TaskConflictError,
    TaskFilesNotFoundError,
    TaskFileStore,
    TaskReads,
    TaskStorage,
    TaskStore,
    TaskStoreError,
    TaskStoreReads,
)
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commits import CommitHistoryError, CommitRecord, CommitSnapshots
from reef.storage.scenario.data_service import ServiceSampleListing, ServiceTaskReads, ServiceTaskStoreReads
from reef.storage.scenario.evaluations import (
    EvaluationRecipeCall,
    EvaluationStartConflictError,
    EvaluationStateConflictError,
    EvaluationStore,
    StoredEvaluation,
)
from reef.storage.scenario.records import AppendResult, RecordConflictError, RecordStore, StoredRecord
from reef.storage.scenario.samples import (
    ListedSample,
    MemoryTrainingState,
    SampleListing,
    SampleStore,
    StoredSample,
    TrainerSamples,
    TrainingState,
)
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore, ScenarioStoreConflictError

__all__ = [
    "AppendResult",
    "ArtifactEvaluationRequest",
    "ArtifactSelection",
    "CollectionNotFoundError",
    "CommitHistoryError",
    "CommitRecord",
    "CommitSnapshots",
    "DataStore",
    "DeletedItem",
    "EvaluationCallTotals",
    "EvaluationCollection",
    "EvaluationRecipeCall",
    "EvaluationStartConflictError",
    "EvaluationStateConflictError",
    "EvaluationStore",
    "GenerationState",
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
    "ListedSample",
    "MemoryTrainingState",
    "Message",
    "NewItem",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "RecordConflictError",
    "RecordLink",
    "RecordLoss",
    "RecordStore",
    "SampleBatches",
    "SampleListing",
    "SampleStore",
    "ScenarioArchivedError",
    "ScenarioHold",
    "ScenarioSettings",
    "ScenarioStorage",
    "ScenarioStore",
    "ScenarioStoreConflictError",
    "SegmentLine",
    "SegmentNotFoundError",
    "SegmentStore",
    "ServiceSampleListing",
    "ServiceTaskReads",
    "ServiceTaskStoreReads",
    "ServingConfig",
    "SetNotFoundError",
    "SnapshotRef",
    "StoredEvaluation",
    "StoredItem",
    "StoredRecord",
    "StoredSample",
    "StoredSet",
    "StoredTask",
    "TaskCandidate",
    "TaskCollection",
    "TaskConflictError",
    "TaskFileStore",
    "TaskFilesNotFoundError",
    "TaskFilesReference",
    "TaskReads",
    "TaskStorage",
    "TaskStore",
    "TaskStoreError",
    "TaskStoreReads",
    "TrainerSamples",
    "TrainingJob",
    "TrainingState",
]
