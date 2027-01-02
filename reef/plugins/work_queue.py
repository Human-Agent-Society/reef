"""The work queues between the services, their messages, and the workers that take their items.

The services of Reef talk only through queues: one service appends a work item, and a worker of another service takes
it, runs it and writes its result. ``WorkQueue`` is Reef's store of the queues, in SQLite or PostgreSQL
(``storage.coordination_backend``); a deployment's service appends and reads items through it, and
reads the number of open items of a queue in all scenarios (``WorkQueue.backlog``). Its part ``logs``
(``WorkLogs``) keeps the log lines of the attempts, and its part ``maintenance`` (``WorkMaintenance``) returns expired
work and deletes old final items. A queue with ``training_stops`` (``TrainingStops``) records each
``TrainingAttempt`` before dispatch and keeps its stop request until a worker confirms it. Its part
``job_records`` (``JobRecords``) keeps which stored records belong to each job, and a queue that shares a database with
the worker has ``job_locks`` (``JobLocks``).
Implement a ``QueueWorker`` to take the items of some kinds of one queue. Each payload, result and progress entry is a
``Message``.

The base classes of this kind: ``QueueWorker``.
"""

from reef.control.operations.data_transfer import transfer_json
from reef.control.recipe.rounds.worker import RoundTrialWorker
from reef.control.workers.scenario_deletes import DeletedScenarioFollower
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.messages import DeclarativeMessage, Message
from reef.core.training_jobs import TrainingAttempt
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
from reef.core.work.jobs import JobPayload, JobRequestSummary
from reef.core.work.queue import NewWork, WorkItem, WorkLogLine
from reef.data.worker import DataWorker
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.workers import (
    ItemAttemptFailedError,
    ItemDeferredError,
    ItemFailedError,
    ItemHandedBackError,
    ItemPendingError,
    QueueWorker,
    ServiceWorker,
    WorkerStoppedError,
)
from reef.storage.coordination.store import instance_id
from reef.storage.coordination.work_queue import (
    JobLocks,
    JobRecords,
    PrefixChanges,
    TrainingStops,
    WorkBacklog,
    WorkConflictError,
    WorkLeaseLostError,
    WorkLogs,
    WorkMaintenance,
    WorkQueue,
)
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
    "DeclarativeMessage",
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
    "ItemPendingError",
    "JobLocks",
    "JobPayload",
    "JobRecords",
    "JobRequestSummary",
    "Message",
    "NewWork",
    "PostgresDataStore",
    "PrefixChanges",
    "QueueWorker",
    "RolloutResult",
    "RoundTrialWorker",
    "SQLiteDataStore",
    "ServiceWorker",
    "StartupReport",
    "TaskTemplateWorker",
    "TrainingAttempt",
    "TrainingJob",
    "TrainingRequest",
    "TrainingStops",
    "WorkBacklog",
    "WorkConflictError",
    "WorkItem",
    "WorkLeaseLostError",
    "WorkLogLine",
    "WorkLogs",
    "WorkMaintenance",
    "WorkQueue",
    "WorkerStoppedError",
    "instance_id",
    "rollout_of",
    "transfer_json",
]
