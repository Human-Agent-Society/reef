"""Queue names, backend-specific work kinds and metadata shared by Data, Control and Training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from reef.protocol.base import JsonValue
from reef.protocol.message import (
    EmptyMessage,
    read_bool,
    read_object,
    read_optional_number,
    read_optional_object,
    read_texts,
)
from reef.protocol.queue import QueueContract, WorkItem, WorkKind
from reef.protocol.training.jobs import CheckPayload, CheckResult, JobPayload, JobResult, StoredCheckpoint

#: The queue of training jobs.
JOBS_QUEUE = "jobs"
#: The queue of the questions that control asks the training service.
CHECKS_QUEUE = "training_checks"
#: The key of a check item's ``metadata`` that holds when control last asked for its answer, in seconds.
ASKED_AT_KEY = "asked_at"
#: The key of a check item's ``metadata`` that is true once control read its answer.
ANSWER_READ_KEY = "answer_read"
#: The key of a job item's ``metadata`` that holds the names of the content that the training worker stored, or
#: was about to store, for the job's checkpoints: a list of strings.
STORED_CONTENT_KEY = "stored_content"
#: The key of a job item's ``metadata`` that holds the running job's progress, as its component reports it.
PROGRESS_METADATA_KEY = "progress"
#: The key of a job item's ``metadata`` that holds the experiment run that records the job.
EXPERIMENT_METADATA_KEY = "experiment"
#: The key of a failed job item's ``metadata`` that holds the metrics that the component reported for the job.
FAILED_METRICS_KEY = "failed_metrics"


JOB_PREFIX = "training_job:"
CHECK_PREFIX = "training_check:"


def job_kind(component_name: str) -> str:
    """The work-item kind of the jobs of the component named ``component_name``."""
    return JOB_PREFIX + component_name


def check_kind(component_name: str) -> str:
    """The work-item kind of the checks that the component named ``component_name`` answers."""
    return CHECK_PREFIX + component_name


#: The jobs of the ``jobs`` queue, one kind for each training component (``job_kind``).
JOB_KIND_CONTRACT = WorkKind(
    JOB_PREFIX + "{component}",
    "Run one training job on the named training component, and record each checkpoint that it stores.",
    JobPayload,
    JobResult,
    StoredCheckpoint,
)
#: The checks of the ``training_checks`` queue, one kind for each training component (``check_kind``).
CHECK_KIND_CONTRACT = WorkKind(
    CHECK_PREFIX + "{component}",
    "Ask the named training component whether it can train a job or read an artifact, or have it archive what it "
    "keeps for a deleted scenario.",
    CheckPayload,
    CheckResult,
    EmptyMessage,
)


@dataclass(frozen=True, slots=True)
class ExperimentRun:
    """The run of an experiment tracker that records the training of one scenario segment.

    Values: ``tracker`` names the tracker, such as ``"wandb"``; ``project`` and ``run_id`` name the run in it.
    These three are non-empty strings. ``entity`` is the tracker's account or team, and ``url`` the run's web page;
    each is None or a non-empty string, None when the tracker does not know it.

    Purpose: ``ExperimentTracker.experiment_run`` makes it. Control writes ``to_dict()`` into the work item of
    each training job that the run records (``reef.train.service.worker.JobExperimentRecorder``), and the job listing
    reads it back with ``from_dict``.
    """

    tracker: str
    project: str
    run_id: str
    entity: str | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        for value, name in ((self.tracker, "tracker"), (self.project, "project"), (self.run_id, "run_id")):
            if not isinstance(value, str) or not value:
                raise ValueError(f"an experiment run's {name} is a non-empty string")
        for optional, name in ((self.entity, "entity"), (self.url, "url")):
            if optional is not None and (not isinstance(optional, str) or not optional):
                raise ValueError(f"an experiment run's {name} is a non-empty string or None")

    def to_dict(self) -> dict[str, str | None]:
        """The run as ``{tracker, project, entity, run_id, url}``; ``from_dict`` of the result is an equal value."""
        return {
            "tracker": self.tracker,
            "project": self.project,
            "entity": self.entity,
            "run_id": self.run_id,
            "url": self.url,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ExperimentRun:
        """Read the object that ``to_dict`` wrote; ``ValueError`` for another key set or a malformed value."""
        keys = {"tracker", "project", "entity", "run_id", "url"}
        if set(value) != keys:
            raise ValueError(f"an experiment run has the keys {sorted(keys)}, not {sorted(value)}")
        tracker, project, run_id = value["tracker"], value["project"], value["run_id"]
        entity, url = value["entity"], value["url"]
        if not isinstance(tracker, str) or not isinstance(project, str) or not isinstance(run_id, str):
            raise ValueError("an experiment run's tracker, project and run_id are strings")
        if (entity is not None and not isinstance(entity, str)) or (url is not None and not isinstance(url, str)):
            raise ValueError("an experiment run's entity and url are strings or None")
        return cls(tracker, project, run_id, entity, url)


@dataclass(frozen=True)
class JobMetadata:
    """The metadata of a ``jobs`` item that the worker writes, parsed.

    Values: ``stored_content`` is the tuple of the non-empty names under ``STORED_CONTENT_KEY``, empty when the key
    is missing. ``progress`` is the JSON object under ``PROGRESS_METADATA_KEY``, or None when the key is missing or
    null. ``experiment`` is the ``ExperimentRun`` under ``EXPERIMENT_METADATA_KEY`` (``ExperimentRun.from_dict``),
    or None when the key is missing or null. ``failed_metrics`` is the JSON object under ``FAILED_METRICS_KEY``,
    ``{}`` when the key is missing or null. ``of`` raises ``ValueError`` for a value of another form; other keys,
    such as those that the store writes, are not read.

    Purpose: each reader of a job item's metadata reads it through ``of``: the training worker, ``status_from_item``,
    ``JobQueueComponent.job_progress``, the job listing and the sweep (``discard_ended_content``). Each key has its
    own writer, which writes it with ``WorkQueue.write_metadata``.
    """

    stored_content: tuple[str, ...] = ()
    progress: Mapping[str, JsonValue] | None = None
    experiment: ExperimentRun | None = None
    failed_metrics: Mapping[str, JsonValue] = field(default_factory=dict)

    @classmethod
    def of(cls, item: WorkItem) -> JobMetadata:
        """The metadata of the job item ``item``."""
        metadata = item.metadata
        experiment = read_optional_object(metadata, EXPERIMENT_METADATA_KEY)
        return cls(
            read_texts(metadata, STORED_CONTENT_KEY, ()),
            read_optional_object(metadata, PROGRESS_METADATA_KEY),
            None if experiment is None else ExperimentRun.from_dict(experiment),
            read_object(metadata, FAILED_METRICS_KEY, {}),
        )


@dataclass(frozen=True)
class CheckMetadata:
    """The metadata of a ``training_checks`` item that control writes, parsed.

    Values: ``asked_at`` is the finite number of seconds under ``ASKED_AT_KEY``, or None when the key is missing or
    null. ``answer_read`` is the boolean under ``ANSWER_READ_KEY``, False when the key is missing. ``of`` raises
    ``ValueError`` for a value of another form.

    Purpose: ``TrainingCheckWorker`` reads ``asked_at`` to drop a check that nobody waits for, and
    ``JobQueueComponent.require_checked`` reads ``answer_read`` to ask again after it read an answer.
    """

    asked_at: float | None = None
    answer_read: bool = False

    @classmethod
    def of(cls, item: WorkItem) -> CheckMetadata:
        """The metadata of the check item ``item``."""
        return cls(read_optional_number(item.metadata, ASKED_AT_KEY), read_bool(item.metadata, ANSWER_READ_KEY, False))


#: The contract of the ``jobs`` queue.
JOBS_CONTRACT = QueueContract(
    JOBS_QUEUE,
    "The training jobs that control's trainers submit and the training service runs, one component's jobs to its "
    "worker.",
    ("control",),
    ("training",),
    (JOB_KIND_CONTRACT,),
    {
        STORED_CONTENT_KEY: "A list of strings: the names of the content that the training worker stored, or was "
        "about to store, for the job's checkpoints. The worker and control's sweep of ended jobs read it.",
        PROGRESS_METADATA_KEY: "An object or null: what the training component reports about the running job "
        "(TrainingComponent.job_progress). The training worker writes it; control reads it as the progress of the "
        "running harness step.",
        EXPERIMENT_METADATA_KEY: "An object {tracker, project, entity, run_id, url}: the experiment run that "
        "records the job. Control writes it when its tracker records a commit of the job; the job listing reads it.",
        FAILED_METRICS_KEY: "An object: the metrics that the training component reported for a failed job, since a "
        "failed item has no result. Control reads them with the job's status.",
    },
)
#: The contract of the ``training_checks`` queue.
CHECKS_CONTRACT = QueueContract(
    CHECKS_QUEUE,
    "The questions that only a training component can answer, which control asks the training service.",
    ("control",),
    ("training",),
    (CHECK_KIND_CONTRACT,),
    {
        ASKED_AT_KEY: "A number: the time in seconds when control last asked for the answer. The check worker drops "
        "a job or artifact check that control did not ask for within UNASKED_CHECK_SECONDS.",
        ANSWER_READ_KEY: "A boolean: true once control read the answer, so that a later submit of the job asks "
        "again.",
    },
)
