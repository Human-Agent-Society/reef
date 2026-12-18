"""The work queues between the services, their messages, and the workers that take their items.

The services of Reef talk only through queues: one service appends a work item, and a worker of another service takes
it, runs it and writes its result. ``WorkQueue`` is the store of the queues. ``QueueWorker`` is a worker of some kinds
of one queue, and ``ServiceWorker`` any background worker of a service. Each payload, result and progress entry is a
``Message``.

The base classes of this kind: ``WorkQueue``, ``QueueWorker``, ``ServiceWorker``, ``Message``, ``JobSource``,
``JobLoader``.
"""

from reef.control.operations.data_transfer import transfer_json
from reef.control.workers.scenario_deletes import DeletedScenarioFollower
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.messages import Message
from reef.core.training_request import TrainingRequest
from reef.core.work.data import DATA_EXPORT_KIND, DATA_EXPORT_KIND_CONTRACT, DATA_QUEUE, DataExportRequest, ItemCount
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_CONTRACT,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    RolloutResult,
    rollout_of,
)
from reef.core.work.inference import StartupReport
from reef.core.work.jobs import JobLoader, JobPayload, JobRequestSummary, JobSource
from reef.core.work.queue import NewWork, WorkItem, WorkLogLine
from reef.core.work.samples import SampleWork, SetToMake
from reef.data.worker import DataWorker
from reef.evaluation.service.worker import EvaluationRolloutWorker, TaskTemplateWorker
from reef.execution.workers import (
    ItemAttemptFailedError,
    ItemDeferredError,
    ItemFailedError,
    ItemHandedBackError,
    QueueWorker,
    ServiceWorker,
    WorkerStoppedError,
)
from reef.storage.coordination.store import instance_id
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkQueue
from reef.storage.data.store import MemoryDataStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore

__all__ = [
    "DATA_EXPORT_KIND",
    "DATA_EXPORT_KIND_CONTRACT",
    "DATA_QUEUE",
    "EVALUATIONS_CONTRACT",
    "EVALUATIONS_QUEUE",
    "EVALUATION_ROLLOUT_KIND_CONTRACT",
    "TASK_TEMPLATE_KIND",
    "DataExportRequest",
    "DataWorker",
    "DeletedScenarioFollower",
    "EvaluationCall",
    "EvaluationCallSummary",
    "EvaluationRollout",
    "EvaluationRolloutWorker",
    "ItemAttemptFailedError",
    "ItemCount",
    "ItemDeferredError",
    "ItemFailedError",
    "ItemHandedBackError",
    "JobLoader",
    "JobPayload",
    "JobRequestSummary",
    "JobSource",
    "MemoryDataStore",
    "Message",
    "NewWork",
    "PostgresDataStore",
    "QueueWorker",
    "RolloutResult",
    "SQLiteDataStore",
    "SampleWork",
    "ServiceWorker",
    "SetToMake",
    "StartupReport",
    "TaskTemplateWorker",
    "TrainingJob",
    "TrainingRequest",
    "WorkConflictError",
    "WorkItem",
    "WorkLeaseLostError",
    "WorkLogLine",
    "WorkQueue",
    "WorkerStoppedError",
    "instance_id",
    "rollout_of",
    "transfer_json",
]
