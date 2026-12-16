"""Training jobs through the jobs queue: control adds jobs, the training service runs them.

Control builds no training component. ``JobQueueComponent`` is the component that a trainer's ``JobLoop`` sees. It
holds the backend's facts (``TrainingBackendFacts``) and the work queue: it answers from the facts, adds each
``TrainingJob`` to the ``jobs`` queue, and reads the job's ``JobStatus`` back from the queue item.
``TrainingJobWorker`` runs in the training service: it takes the jobs of its component, has the component run each
one, stores the files of each saved checkpoint in the artifact store, records the checkpoint in the item's
progress, and ends the item with the job. It runs the admission check of the job's component on each checkpoint
before it stores it (``ComponentChecks``), so no other process fetches a checkpoint to check it; a refused
checkpoint fails its job.

What only the component can answer, control asks through the ``training_checks`` queue, and
``TrainingCheckWorker`` answers in the training service. An item of that queue:

- ``kind`` is ``training_check:<component name>``;
- ``payload`` is a ``CheckPayload`` (``reef.train.service.messages``): a ``JobCheckPayload`` for
  ``TrainingComponent.check_job``, an ``ArtifactCheckPayload`` for ``TrainingComponent.check_remote_artifact``, or
  an ``ArchiveCheckPayload`` for ``TrainingComponent.archive_scenario`` of the item's scenario, which control adds
  when it deletes the scenario and whose answer nobody reads;
- ``result`` is a ``CheckResult``: the message of the component's ``ValueError``, or null;
- ``id`` is ``job:<job ID>`` for a job check, so control finds the check of a job in the queue,
  ``artifact:<random>`` for an artifact check, and ``archive_item_id`` for an archive;
- ``metadata["asked_at"]`` is the time in seconds when control last asked for the answer, and
  ``metadata["answer_read"]`` is true once control read it.

What bounds the life of a check item: the check worker fails a check that control did not ask for within
``UNASKED_CHECK_SECONDS`` instead of answering it, control cancels an artifact check that it stops waiting for,
and control's sweep deletes every final item after the work retention (``EndedWorkSweeper``).

A job's start can name a snapshot of its scenario (``SnapshotStart``). Both workers replace it by the component's
own start before the component reads the job (``resolved_job``), so the training service reads the scenario's
artifact store.

A jobs-queue item:

- ``id`` is the job ID, which ``JobLoop.job_id`` makes from the job's inputs;
- ``kind`` is ``training_job:<component name>``, so a worker takes only the jobs of its component;
- ``scenario`` is the job's scenario; the item has no ``serial_key``, so a free worker takes it at once;
- ``payload`` is the job (``JobPayload``): its backend, start, parameters, component and previous job, the
  reference of its job data directory (``JobDataRef.to_dict``), and the summary of its training request for the job
  listing;
- each ``progress`` entry is one ``StoredCheckpoint``, in step order, with the name of its stored content and the
  parts that it changed (``TrainingComponent.changed_parts``);
- ``result`` is a ``JobResult``, ``{"state": "finished", "metrics": {...}}``;
- ``metadata["progress"]`` is what the component reports about the running job
  (``TrainingComponent.job_progress``), or None; the training worker writes it whenever it changes;
- ``metadata["experiment"]``, when present, is the ``ExperimentRun`` that records the job, as ``to_dict`` gives
  it. Control writes it (``JobExperimentRecorder``) when its experiment tracker records a commit of the job, so the
  job listing of any service reads it from the item.

``JOBS_CONTRACT`` and ``CHECKS_CONTRACT`` state both queues; ``JobMetadata`` and ``CheckMetadata`` read the
metadata of their items.

A checkpoint's ``path`` is a path of the training service, which only the component reads. Control reads no
file of a checkpoint: the training worker stores the files of the checkpoint's ``artifact_path`` as content of the
scenario's artifact store (``RepositoryBackend.store_content``) under ``checkpoint_content``, and control commits
that content by name (``JobLoop.publish``). Before it stores a checkpoint, the worker writes the content's name
into the item's ``metadata["stored_content"]``, so the item names all content of its job, also content that no
progress entry names because the worker stopped or lost the job in between. The committer discards the content of
a checkpoint once its commit is recorded, and control's sweep discards every named content of an ended job before
it deletes the job's item (``discard_ended_content``), so content that no commit names lives at most the work
retention longer than its job.

Control reads no other file of the training service either. The files that record how a job ran
(``TrainingComponent.job_records``) are stored content too, under ``job_records_content``, which the worker
stores when the job ends and which stays for the pages of control. A scenario's own directories of a component
are moved aside by the training service, when control asks (``archive``).

The job's data is not in the item. Control writes it as a job data directory in the data store
(``reef.storage.data.job_data``) before it adds the item, and the training worker opens the directory from the data
store before the component runs the job.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from reef.artifact.artifact import Artifact, ArtifactError
from reef.artifact.components import ComponentChecks
from reef.artifact.repository import RegistrationAwareRepositoryBackendFactory, Repository, RepositoryBackendFactory
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import InternalError, ReefError
from reef.core.messages import (
    EmptyMessage,
    read_bool,
    read_object,
    read_optional_number,
    read_optional_object,
    read_texts,
)
from reef.core.training_request import SourceCounts, source_fields
from reef.core.weight_layout import ArtifactFormat
from reef.execution.workers import ItemFailedError, QueueWorker, WorkerStoppedError
from reef.observability.base import (
    ExperimentLogger,
    ExperimentRun,
    ExperimentTracker,
    TrainFromExperimentEvent,
    TrainingExperimentContext,
    TrainingExperimentEvent,
)
from reef.storage.coordination.contracts import QueueContract, WorkKind
from reef.storage.coordination.work_queue import JsonValue, WorkItem, WorkLeaseLostError, WorkQueue
from reef.storage.data.job_data import JobDataKind
from reef.storage.data.store import DataStore
from reef.train.component import (
    JobCheckPendingError,
    JobStatus,
    SavedCheckpoint,
    ScenarioRoot,
    SnapshotStart,
    TrainingBackendFacts,
    TrainingComponent,
    TrainingJob,
)
from reef.train.service.messages import (
    ArchiveCheckPayload,
    ArtifactCheckPayload,
    CheckPayload,
    CheckResult,
    JobCheckPayload,
    JobPayload,
    JobRequestSummary,
    JobResult,
    StoredCheckpoint,
)
from reef.train.training_requests import (
    REQUEST_CANCELLED_ERROR,
    TRAINING_REQUESTS_QUEUE,
    request_failure,
    request_of,
    training_request_kind,
)

logger = logging.getLogger(__name__)

#: The queue of training jobs.
JOBS_QUEUE = "jobs"
#: The queue of the questions that control asks the training service.
CHECKS_QUEUE = "training_checks"
#: The key of a check item's ``metadata`` that holds when control last asked for its answer, in seconds.
ASKED_AT_KEY = "asked_at"
#: The key of a check item's ``metadata`` that is true once control read its answer.
ANSWER_READ_KEY = "answer_read"
#: The seconds after which the check worker answers no check that control did not ask for again.
UNASKED_CHECK_SECONDS = 600.0
#: The error of a check that control stopped asking for.
UNASKED_CHECK_ERROR = "no trainer asked for this check any more"
#: The key of a job item's ``metadata`` that holds the names of the content that the training worker stored, or
#: was about to store, for the job's checkpoints: a list of strings.
STORED_CONTENT_KEY = "stored_content"
#: The key of a job item's ``metadata`` that holds the running job's progress, as its component reports it.
PROGRESS_METADATA_KEY = "progress"
#: The key of a job item's ``metadata`` that holds the experiment run that records the job.
EXPERIMENT_METADATA_KEY = "experiment"
#: The key of a failed job item's ``metadata`` that holds the metrics that the component reported for the job.
FAILED_METRICS_KEY = "failed_metrics"


def job_kind(component_name: str) -> str:
    """The work-item kind of the jobs of the component named ``component_name``."""
    return f"training_job:{component_name}"


def check_kind(component_name: str) -> str:
    """The work-item kind of the checks that the component named ``component_name`` answers."""
    return f"training_check:{component_name}"


#: The jobs of the ``jobs`` queue, one kind for each training component (``job_kind``).
JOB_KIND_CONTRACT = WorkKind(
    "training_job:{component}",
    "Run one training job on the named training component, and record each checkpoint that it stores.",
    JobPayload,
    JobResult,
    StoredCheckpoint,
)
#: The checks of the ``training_checks`` queue, one kind for each training component (``check_kind``).
CHECK_KIND_CONTRACT = WorkKind(
    "training_check:{component}",
    "Ask the named training component whether it can train a job or read an artifact, or have it archive what it "
    "keeps for a deleted scenario.",
    CheckPayload,
    CheckResult,
    EmptyMessage,
)


@dataclass(frozen=True)
class JobMetadata:
    """The metadata of a ``jobs`` item that this module writes, parsed.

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


def scenario_checks_key(scenario: str) -> str:
    """The serial key of the job checks and the archive requests of ``scenario`` in the ``training_checks`` queue.

    The queue gives the items of one key to workers one at a time, in the order of their creation. So the archive
    of a deleted scenario ends before any training service checks a job of a scenario that was created again under
    the name, whichever instance takes each item and however late the archive is tried again: an archive never
    moves the directory of the new scenario.
    """
    return f"scenario:{scenario}"


def checkpoint_content(
    job_id: str, step: int, *, attempt: int | None = None, created_sequence: int | None = None
) -> str:
    """Name a checkpoint of one job creation and attempt. Omitted identities select the earlier name formats."""
    if created_sequence is not None:
        if attempt is None:
            raise ValueError("a checkpoint of a job creation requires its attempt")
        return f"{job_id}:{step}:{created_sequence}:{attempt}:claimed-checkpoint"
    if attempt is None:
        return f"{job_id}:{step}"
    return f"{job_id}:{step}:{attempt}:checkpoint"


def job_records_content(job_id: str) -> str:
    """The name of the stored content that holds the record files of the job ``job_id``
    (``TrainingComponent.job_records``).

    The pages of control read a step's records by the step's row of the commit history, also after the job's
    queue item is gone. So this content does not end with the item: it lives until its scenario is deleted, when
    control discards all content of the scenario (``RepositoryBackend.discard_all_content``). The training worker
    stores it when the job ends, and discards it again when the job was cancelled meanwhile, so a job that ends
    after its scenario was deleted leaves none.
    """
    return f"{job_id}:records"


def resolved_job(
    component: TrainingComponent,
    job: TrainingJob,
    backends: RepositoryBackendFactory | None,
    local_artifact_dir: Path | None,
) -> TrainingJob:
    """``job`` with the start that ``component`` reads.

    A job whose start is the component's own is returned as it is. A start that names a snapshot
    (``SnapshotStart``) is replaced: the snapshot is read from the artifact store of the job's scenario
    (``backends``) and made local under ``local_artifact_dir``, and the component makes its start of the job's
    component of it, with ``root_start`` for a scenario root and ``snapshot_start`` for any other snapshot. The
    component can write the start into its own state, and the same snapshot gives the same start again.

    Raise ``ValueError`` when the component refuses the snapshot, or when ``backends`` is None. Raise
    ``InternalError`` when the component returns a start that names a snapshot.
    """
    named = SnapshotStart.from_text(job.start)
    if named is None:
        return job
    if backends is None:
        raise ValueError(f"job {job.job_id} starts from a snapshot, and this worker opens no artifact store")
    backend = backends(job.scenario)
    snapshot = Artifact(
        backend.resolve_snapshot(named.revision),
        Repository(backend, backend.current(), local_dir=local_artifact_dir),
    )
    materialized = snapshot.materialize()
    manifest = materialized.components
    # A snapshot of one component is that component, whatever the trainer calls it.
    whole = job.component is None or manifest is None or manifest.single
    artifact = materialized if whole else materialized.component(cast(str, job.component))
    if named.root is None:
        start = component.snapshot_start(artifact)
    else:
        start = component.root_start(ScenarioRoot(artifact, named.root))
    if SnapshotStart.from_text(start) is not None:
        raise InternalError(f"the {component.name} training component made a start that names a snapshot")
    return replace(job, start=start)


def status_from_item(item: WorkItem) -> JobStatus:
    """The ``JobStatus`` of the job in ``item``: running until the item is final, then finished or failed."""
    checkpoints = tuple(entry.checkpoint for entry in JOB_KIND_CONTRACT.progress_of(item))
    result = JOB_KIND_CONTRACT.result_of(item) if item.state == "finished" else None
    if result is not None:
        return JobStatus(item.id, "finished", checkpoints, metrics=result.metrics)
    if item.state == "failed":
        # A failed item always carries its error (``WorkItem``); a job that failed with metrics keeps them in the
        # item's metadata, since a failed item has no result.
        metrics = JobMetadata.of(item).failed_metrics
        return JobStatus(item.id, "failed", checkpoints, metrics=metrics, error=item.error)
    return JobStatus(item.id, "running", checkpoints)


#: The error of a job whose scenario was deleted.
SCENARIO_DELETED_ERROR = "the scenario was deleted"
#: The error of a job that a client cancelled.
JOB_CANCELLED_ERROR = REQUEST_CANCELLED_ERROR


def job_json(item: WorkItem) -> dict[str, JsonValue]:
    """The jobs-queue ``item`` as the JSON object that the job listing gives; ``ValueError`` for an item whose
    payload is not a ``JobPayload``.

    The object has these keys:

    - ``id``, ``state``, ``attempt_count`` and ``error``: the item's fields (``WorkItem``).
    - ``checkpoints``: the saved checkpoints that the job reported, in step order, each as ``StoredCheckpoint``
      gives it, with its ``changed_parts``. A progress entry that another release of Reef wrote in another form
      is left out: such a job reads as failed (``JobQueueComponent.status``).
    - ``result``: ``{"state": "finished", "metrics": {...}}`` once the job finished, else None.
    - ``parameters``: the job's parameters, a JSON object: the recipe's parameters for the kind of the job's
      samples, with the request's parameters merged in. They hold the training ``method`` and the
      ``scheduling`` when the recipe or the request gives them.
    - ``sources``: selected inputs and their counts at admission, when known. Sources may overlap.
      Automatic jobs have no explicit selection.
    - ``sample_count``: the number of samples in the job's data, an integer from 0.
    - ``sample_kind``: ``"trajectory"`` or ``"task"``, the kind of the job's samples, which one job never mixes;
      None for data with no sample.
    - ``request``: ``{id, text, parameters}`` of the training request (``POST /reef/train``) that the job
      trains, where ``parameters`` is the JSON object that the request gave, ``{}`` when it gave none; None for
      a job that the training mode ``auto`` made without a request.
    - ``train_from_artifact_id``: the artifact that the job started from.
    - ``created_at``, ``started_at`` and ``ended_at``: ISO 8601 UTC times of the item, when control added the job,
      when a worker first took it, and when it finished or failed. ``started_at`` is None until a worker takes the
      job, and ``ended_at`` until the job ends.
    - ``experiment``: ``{tracker, project, entity, run_id, url}`` of the experiment run that records the job
      (``ExperimentRun.to_dict``), once control's tracker recorded a commit of the job; else None, and always None
      without an experiment tracker.
    """
    payload = JOB_KIND_CONTRACT.payload_of(item)
    result = JOB_KIND_CONTRACT.result_of(item)
    experiment = JobMetadata.of(item).experiment
    return {
        "id": item.id,
        "state": item.state,
        "attempt_count": item.attempt_count,
        "checkpoints": [entry.to_json() for entry in listed_checkpoints(item)],
        "result": None if result is None else result.to_json(),
        "error": item.error,
        "parameters": dict(payload.parameters),
        "sample_count": payload.sample_count,
        **source_fields(payload.sources),
        "sample_kind": payload.sample_kind,
        "request": None if payload.request is None else payload.request.to_json(),
        "train_from_artifact_id": payload.train_from_artifact_id,
        "created_at": utc_time(item.created_at),
        "started_at": None if item.started_at is None else utc_time(item.started_at),
        "ended_at": None if item.ended_at is None else utc_time(item.ended_at),
        "experiment": None if experiment is None else cast(JsonValue, experiment.to_dict()),
    }


def listed_checkpoints(item: WorkItem) -> list[StoredCheckpoint]:
    """The progress entries of the job ``item`` that have the current form (``StoredCheckpoint``).

    Unlike ``WorkKind.progress_of``, which raises for the first entry of another form, this skips such an entry, so
    the job listing still shows a job that a release of Reef with another form of entry reported."""
    checkpoints = []
    for entry in item.progress:
        try:
            checkpoints.append(StoredCheckpoint.from_json(entry))
        except ValueError:
            continue
    return checkpoints


def utc_time(seconds: float) -> str:
    """The time ``seconds`` after the epoch as an ISO 8601 string in UTC, such as ``2026-10-31T08:15:00.250000+00:00``."""
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def scenario_jobs(queue: WorkQueue, scenario: str) -> list[dict[str, JsonValue]]:
    """The training jobs of ``scenario`` in ``queue``, oldest first, each as ``job_json`` gives it."""
    return [job_json(item) for item in queue.items(JOBS_QUEUE, scenario=scenario)]


def request_json(item: WorkItem) -> dict[str, JsonValue]:
    """The training request of the ``training_requests`` item ``item`` as ``GET /reef/scenarios/{scenario}/requests``
    lists it.

    JSON keys:

    - ``id``: the request's ID, which the ``request.id`` of its job repeats.
    - ``text``: what the person asked.
    - ``sources``: the selectors and counts at admission, when known.
    - ``sample_count``: the number of samples that the request names, 0 or more.
    - ``train_from``: the artifact that the job starts from, or None.
    - ``created_at``: the ISO 8601 UTC time at which control stored the request.
    - ``state``: ``queued`` while no commit consumed the request and its step did not fail; ``failed`` when its step
      failed or a person cancelled it, before or after a commit consumed it; ``consumed`` when a commit consumed it
      otherwise, so its job is in the scenario's jobs.
    - ``error``: what the failed step said, ``REQUEST_CANCELLED_ERROR`` for a cancelled request; None unless
      ``state`` is ``failed``.
    """
    request = request_of(item)
    failure = request_failure(item)
    return {
        "id": request.id,
        "text": request.text,
        "sample_count": len(request.samples),
        **source_fields(request.source_counts),
        "train_from": request.train_from,
        "created_at": utc_time(item.created_at),
        "state": "failed" if failure is not None else "consumed" if item.final else "queued",
        "error": failure,
    }


def scenario_requests(queue: WorkQueue, scenario: str) -> list[dict[str, JsonValue]]:
    """The training requests of ``scenario`` that ``queue`` keeps, oldest first, each as ``request_json`` gives it.
    The queue keeps a consumed request for its retention time."""
    return [
        request_json(item)
        for item in queue.items(TRAINING_REQUESTS_QUEUE, scenario=scenario, kind=training_request_kind(scenario))
    ]


def cancel_scenario_job(queue: WorkQueue, scenario: str, job_id: str) -> dict[str, JsonValue] | None:
    """Cancel the training job ``job_id`` of ``scenario``; return the job, as ``job_json`` gives it, after the cancel.

    A job that has not ended fails with ``JOB_CANCELLED_ERROR``: a queued job at once, and a running job's training
    worker cancels the run at its next poll. The trainer reads the failed job and records its end. A job that ended
    stays as it is. Return None when ``scenario`` has no job ``job_id``.
    """
    item = queue.read(JOBS_QUEUE, job_id)
    if item is None or item.scenario != scenario:
        return None
    cancelled = queue.cancel(JOBS_QUEUE, job_id, JOB_CANCELLED_ERROR)
    return job_json(item if cancelled is None else cancelled)


def unended_jobs(queue: WorkQueue, scenario: str) -> list[tuple[WorkItem, JobPayload]]:
    """The training jobs of ``scenario`` in ``queue`` that have not ended, oldest first, each with its payload."""
    return [
        (item, JOB_KIND_CONTRACT.payload_of(item))
        for item in queue.items(JOBS_QUEUE, scenario=scenario)
        if not item.final
    ]


def archive_item_id(scenario: str, component: str) -> str:
    """The ID of the ``training_checks`` item that asks the training service of ``component`` to archive what it
    keeps for the deleted ``scenario``: ``archive:<scenario>:<component>``."""
    return f"archive:{scenario}:{component}"


def cancel_scenario_jobs(queue: WorkQueue, scenario: str) -> int:
    """Cancel every training job of ``scenario`` that has not ended, also a job that a trainer added to the queue
    and whose submission no commit recorded yet; return how many. Control's cleanup of a deleted scenario calls it
    (``DeletedScenarioCleanup``), so that no job of the scenario keeps running and stores a checkpoint or its record
    files after the scenario is gone."""
    cancelled = 0
    for item in queue.items(JOBS_QUEUE, scenario=scenario):
        if not item.final:
            queue.cancel(JOBS_QUEUE, item.id, SCENARIO_DELETED_ERROR)
            cancelled += 1
    return cancelled


def cancel_request_jobs(queue: WorkQueue, scenario: str, request_id: str) -> dict[str, JsonValue] | None:
    """Cancel each training job of ``scenario`` that trains the request ``request_id``, as ``cancel_scenario_job``
    does; return the newest of them after the cancel, or None when the request has no job."""
    newest: dict[str, JsonValue] | None = None
    for item in queue.items(JOBS_QUEUE, scenario=scenario):
        request = JOB_KIND_CONTRACT.payload_of(item).request
        if request is not None and request.id == request_id:
            newest = cancel_scenario_job(queue, scenario, item.id)
    return newest


class JobQueueComponent(TrainingComponent):
    """The training component that control uses: it adds jobs to the jobs queue instead of running them.

    Values: ``facts`` are the facts of the backend whose component runs the jobs in the training service.
    ``queue`` is the work queue. ``answer_seconds`` is the longest time that ``check_remote_artifact`` waits for
    the training service, a positive number. A job goes to the queue under its scenario, with no serial key: the
    trainer decides which jobs of a scenario run at the same time (``JobLoop.accepts_job``).

    Each member, with ``component`` the backend's component of the same settings:

    - ``name``, ``artifact_format``, ``shares_scenarios``, ``concurrent_jobs``, ``parameters_schema`` and
      ``job_defaults`` are the facts' members, which equal the component's.
    - ``start_files`` is ``facts.start_files``. ``root_start(root)`` raises as ``component.root_start(root)`` does
      (``facts.check_root_start`` of ``root`` with ``files`` set to ``start_files``, so only those files are made
      local). Otherwise it returns the name of the root snapshot, ``SnapshotStart(revision, root.source).to_text()``.
      ``snapshot_start(artifact)`` raises as ``component.snapshot_start(artifact)`` does
      (``facts.check_import_start``), else returns ``SnapshotStart(revision).to_text()``. The training service
      makes the component's start of the snapshot when it takes a job that names it (``resolved_job``).
    - ``submit(job)`` adds ``job`` to the jobs queue after the training service accepted it
      (``component.check_job``). The view keeps no state of its own: the check of a job is the item
      ``job:<job ID>`` of the ``training_checks`` queue. A call adds the item when there is none, and raises
      ``JobCheckPendingError`` until the item has an answer that no call read. The call that reads the answer adds
      the job, or raises ``ValueError`` with the component's message for a refused job, or ``RuntimeError`` when
      the training service could not run the check; that error says so and is no refusal. A call after an answer
      was read, or after the check worker dropped the check as no longer asked for, queues the check again.
    - ``status(job_id)`` is the status of the job's queue item. An item that does not parse, such as one that
      another release wrote, is a failed job whose error names what does not parse; the view cancels the item, so
      no worker runs it further. ``cancel`` cancels the item.
    - ``check_remote_artifact(names)`` adds a check item and waits for its answer: it returns, raises
      ``ValueError`` with the component's message, raises ``RuntimeError`` when the training service could not run
      the check, or raises ``ArtifactError`` when it gave no answer within ``answer_seconds``.
    - ``changed_parts(start, checkpoint)`` is ``checkpoint.changed_parts``, which the training worker recorded.
    - ``import_start``, ``check_job`` and ``check_task_jobs`` raise ``InternalError``: control reaches the
      component only through the members above.

    Purpose: the dispatcher makes one for each backend whose facts its process holds, and control's trainers
    submit jobs and read their status through it (``JobLoop``). The training service runs the jobs with
    ``TrainingJobWorker`` and answers the checks with ``TrainingCheckWorker``.
    """

    def __init__(self, facts: TrainingBackendFacts, queue: WorkQueue, *, answer_seconds: float = 60.0) -> None:
        if not isinstance(facts, TrainingBackendFacts):
            raise TypeError(f"facts must be TrainingBackendFacts, got {type(facts).__name__}")
        if answer_seconds <= 0:
            raise ValueError("answer_seconds is positive")
        self.facts = facts
        self.queue = queue
        self.answer_seconds = answer_seconds

    @property
    def name(self) -> str:
        return self.facts.name

    @property
    def artifact_format(self) -> ArtifactFormat | None:
        return self.facts.artifact_format

    @property
    def shares_scenarios(self) -> bool:
        return self.facts.shares_scenarios

    @property
    def concurrent_jobs(self) -> bool:
        return self.facts.concurrent_jobs

    def parameters_schema(self, kind: JobDataKind) -> dict[str, Any] | None:
        return self.facts.parameters_schema(kind)

    def job_defaults(self, kind: JobDataKind) -> Mapping[str, Any]:
        return self.facts.job_defaults(kind)

    @property
    def start_files(self) -> tuple[str, ...] | None:
        return self.facts.start_files

    def root_start(self, root: ScenarioRoot) -> str:
        self.facts.check_root_start(replace(root, files=self.facts.start_files))
        return SnapshotStart(root.artifact.ref.revision, root.source).to_text()

    def snapshot_start(self, artifact: Artifact) -> str:
        if artifact.local_path is None:
            raise ValueError(f"artifact {artifact.ref.revision!r} has no local files to train from")
        self.facts.check_import_start(artifact.local_path)
        return SnapshotStart(artifact.ref.revision).to_text()

    def import_start(self, artifact_dir: Path) -> str:
        raise InternalError("control names the snapshot of a start (snapshot_start); the training service imports it")

    def check_job(self, job: TrainingJob) -> None:
        raise InternalError("the training service checks a job; control asks it in submit")

    def check_task_jobs(self, parameters: Mapping[str, Any]) -> None:
        raise InternalError("the training service checks the recipe's task jobs when it starts")

    def changed_parts(self, start: str, checkpoint: SavedCheckpoint) -> frozenset[str]:
        return checkpoint.changed_parts

    def job_progress(self, job_id: str) -> Mapping[str, JsonValue] | None:
        """The progress that the training worker last wrote into the job's item, or None."""
        item = self.queue.read(JOBS_QUEUE, job_id)
        return None if item is None else JobMetadata.of(item).progress

    def archive_scenario(self, scenario: str) -> None:
        """Ask the training service to move aside what its component keeps for the deleted ``scenario``. The
        request waits in the queue while no training service runs. A scenario ID is deleted once, so the request
        has one ID for each scenario and component (``archive_item_id``), and a second call adds nothing. Control's
        cleanup reads its state (``DeletedScenarioCleanup``)."""
        item_id = archive_item_id(scenario, self.name)
        self.queue.append(
            CHECK_KIND_CONTRACT.new_work(
                CHECKS_QUEUE,
                item_id,
                scenario,
                check_kind(self.name),
                CheckPayload(ArchiveCheckPayload()),
                serial_key=scenario_checks_key(scenario),
            )
        )

    def read_answer(self, item: WorkItem, subject: str) -> None:
        """Read the answer of the final check ``item`` about ``subject``: return when the component accepted, raise
        ``ValueError`` with its message when it refused, and ``RuntimeError`` when the check did not run."""
        result = CHECK_KIND_CONTRACT.result_of(item)
        if result is None:
            raise RuntimeError(
                f"the {self.name} training service could not check {subject}, so nothing was decided about it: "
                f"{item.error}"
            )
        if result.refusal is not None:
            raise ValueError(result.refusal)

    def require_checked(self, job: TrainingJob) -> None:
        """Return when the training service accepted ``job``; raise as ``submit`` does otherwise."""
        item_id = f"job:{job.job_id}"
        pending = JobCheckPendingError(f"the {self.name} training service has not checked job {job.job_id} yet")
        item = self.queue.read(CHECKS_QUEUE, item_id)
        if item is None:
            self.queue.append(
                CHECK_KIND_CONTRACT.new_work(
                    CHECKS_QUEUE,
                    item_id,
                    job.scenario,
                    check_kind(self.name),
                    CheckPayload(JobCheckPayload.of(job)),
                    serial_key=scenario_checks_key(job.scenario),
                )
            )
            raise pending
        self.queue.write_metadata(CHECKS_QUEUE, item_id, ASKED_AT_KEY, time.time())
        if not item.final:
            raise pending
        if CheckMetadata.of(item).answer_read or item.error == UNASKED_CHECK_ERROR:
            # The answer was for an earlier submit, or the check was dropped: ask again.
            self.queue.retry(CHECKS_QUEUE, item_id)
            self.queue.write_metadata(CHECKS_QUEUE, item_id, ANSWER_READ_KEY, False)
            raise pending
        self.queue.write_metadata(CHECKS_QUEUE, item_id, ANSWER_READ_KEY, True)
        self.read_answer(item, f"job {job.job_id}")

    def check_remote_artifact(self, names: Mapping[str, JsonValue]) -> None:
        # The check belongs to no scenario's work, so the item carries the backend's name in that place.
        item = self.queue.append(
            CHECK_KIND_CONTRACT.new_work(
                CHECKS_QUEUE,
                f"artifact:{uuid.uuid4().hex}",
                f"training:{self.name}",
                check_kind(self.name),
                CheckPayload(ArtifactCheckPayload(dict(names))),
            )
        )
        deadline = time.monotonic() + self.answer_seconds
        while not item.final:
            if time.monotonic() >= deadline:
                self.queue.cancel(CHECKS_QUEUE, item.id, "control stopped waiting")
                raise ArtifactError(
                    f"the {self.name} training service did not check the artifact within "
                    f"{self.answer_seconds:g} seconds; try again when it runs"
                )
            time.sleep(0.05)
            held = self.queue.read(CHECKS_QUEUE, item.id)
            if held is None:
                raise RuntimeError(f"the check of the artifact left the {CHECKS_QUEUE} queue without an answer")
            item = held
        self.read_answer(item, "the artifact")

    def submit(self, job: TrainingJob) -> None:
        """Add ``job`` to the jobs queue once the training service accepted it (see the class), with the summary
        of its training request, which the queue of training requests still holds, for the job listing.

        A job of a request that failed meanwhile, such as one that a client cancelled while control built the job's
        data, is cancelled as soon as it is in the queue. A cancel marks the request first and cancels its jobs
        second, so one of the two finds the job."""
        if job.backend != self.name:
            raise ValueError(f"the job is for {job.backend!r}, not the {self.name!r} training component")
        if self.queue.read(JOBS_QUEUE, job.job_id) is not None:
            return
        self.require_checked(job)
        request: JobRequestSummary | None = None
        sources: SourceCounts = ()
        if job.request_id is not None:
            held = self.queue.read(TRAINING_REQUESTS_QUEUE, job.request_id)
            filed = None if held is None or held.scenario != job.scenario else request_of(held)
            if filed is not None:
                sources = filed.source_counts
            text, parameters = ("", {}) if filed is None else (filed.text, dict(filed.parameters))
            request = JobRequestSummary(job.request_id, text, parameters)
        payload = JobPayload.of(job, request, sources)
        self.queue.append(
            JOB_KIND_CONTRACT.new_work(JOBS_QUEUE, job.job_id, job.scenario, job_kind(self.name), payload)
        )
        if job.request_id is not None:
            held = self.queue.read(TRAINING_REQUESTS_QUEUE, job.request_id)
            if held is not None and request_failure(held) is not None:
                self.queue.cancel(JOBS_QUEUE, job.job_id, JOB_CANCELLED_ERROR)

    def status(self, job_id: str) -> JobStatus:
        item = self.queue.read(JOBS_QUEUE, job_id)
        if item is None:
            raise KeyError(job_id)
        try:
            return status_from_item(item)
        except ValueError as exc:
            error = f"the job's queue item cannot be read; another release of Reef may have written it: {exc}"
            # An item that is not final still has a worker or a place in the queue: end it.
            self.queue.cancel(JOBS_QUEUE, job_id, error)
            return JobStatus(job_id, "failed", error=error)

    def cancel(self, job_id: str) -> None:
        self.queue.cancel(JOBS_QUEUE, job_id, "cancelled")


class JobExperimentRecorder(ExperimentTracker):
    """Control's experiment tracker: ``tracker``, which also writes into each training job's item the run that
    records the job.

    Values: ``tracker`` is the experiment tracker that records the scenarios' training, and not a
    ``JobExperimentRecorder``; ``queue`` holds the jobs queue. Every method but ``record`` is ``tracker``'s.

    ``record(event)`` gives ``event`` to ``tracker``. Then, for an event of a training job, it sets
    ``metadata["experiment"]`` of the job's item to ``tracker.experiment_run(event.context).to_dict()``
    (``WorkQueue.write_metadata``). Nothing is written when the tracker has no run for the event, or the queue
    has no such item, such as for a job that its component runs in the trainer's own process. Each commit of a
    job (its submission, its checkpoints and its end) records the same run, so a write after the first changes
    nothing.

    Purpose: the dispatcher of control wraps its tracker in it when the recipe trains with a training component.
    The tracker reports from control's report thread (``ExperimentReportQueue``), after each commit lands. The
    run is open in this process, so its URL is the one that the run gives; the job listing of any service reads
    it from the item (``job_json``).
    """

    def __init__(self, tracker: ExperimentTracker, queue: WorkQueue) -> None:
        if isinstance(tracker, JobExperimentRecorder):
            raise TypeError("a job experiment recorder wraps the tracker that records the training")
        self.tracker = tracker
        self.queue = queue

    @property
    def operational_metrics_enabled(self) -> bool:
        return self.tracker.operational_metrics_enabled

    def bind_scenario(
        self, *, scenario: str, recipe: str, source_artifacts: ArtifactSelection, run_segment: int
    ) -> ExperimentLogger:
        return self.tracker.bind_scenario(
            scenario=scenario, recipe=recipe, source_artifacts=source_artifacts, run_segment=run_segment
        )

    def correlation_metrics(self, context: TrainingExperimentContext) -> Mapping[str, Any]:
        return self.tracker.correlation_metrics(context)

    def experiment_run(self, context: TrainingExperimentContext) -> ExperimentRun | None:
        return self.tracker.experiment_run(context)

    def record(self, event: TrainingExperimentEvent) -> None:
        self.tracker.record(event)
        if event.training_job_id is None:
            return
        run = self.tracker.experiment_run(event.context)
        if run is not None:
            self.queue.write_metadata(
                JOBS_QUEUE, event.training_job_id, EXPERIMENT_METADATA_KEY, cast(JsonValue, run.to_dict())
            )

    def record_train_from(self, event: TrainFromExperimentEvent) -> None:
        self.tracker.record_train_from(event)

    def close(self) -> None:
        self.tracker.close()


class TrainingJobWorker(QueueWorker):
    """One worker of the training service: it takes the jobs of one component from the jobs queue and runs them.

    Values: as ``QueueWorker``, on the jobs of ``component``, which runs them; ``data_store`` is the data store,
    which keeps the data directory of each job; ``backends`` opens the artifact store of a scenario, where the
    worker stores the files of each checkpoint and reads the snapshot that a job's start names;
    ``checks`` are the admission checks of the scenarios' components; ``local_artifact_dir`` is where such a
    snapshot is made local (``resolved_job``). ``poll_seconds`` is also
    the wait between two looks at a running job; ``slots`` is the number of jobs that the worker runs at the same
    time.

    Purpose: the training service starts one per training component (``start``); ``stop`` stops taking jobs and
    closes the component, which the worker owns. Each job runs to its end on this worker unless the worker loses
    the lease. Cancellation stops the local run. A replacement sharing the same job directory can continue that
    run. The old worker stops its run when the replacement has independent runs. A component failure is final.
    A job whose scenario was deleted does not run on (``refuses_deleted_scenario``).
    """

    def __init__(
        self,
        component: TrainingComponent,
        queue: WorkQueue,
        data_store: DataStore,
        backends: RepositoryBackendFactory,
        *,
        checks: ComponentChecks,
        worker_id: str,
        local_artifact_dir: Path | None = None,
        poll_seconds: float = 0.5,
        slots: int = 1,
    ) -> None:
        if isinstance(component, JobQueueComponent):
            raise TypeError("a training worker runs jobs on the component itself, not on a jobs-queue component")
        if not isinstance(checks, ComponentChecks):
            raise TypeError(f"checks must be ComponentChecks, got {type(checks).__name__}")
        super().__init__(
            queue, JOBS_QUEUE, [job_kind(component.name)], worker_id=worker_id, poll_seconds=poll_seconds, slots=slots
        )
        self.component = component
        self.run_scope = component.run_scope
        self.lost_runs: set[tuple[str, int, int]] = set()
        self.lost_runs_lock = threading.Lock()
        self.data_store = data_store
        self.backends = backends
        self.checks = checks
        self.local_artifact_dir = local_artifact_dir

    def start(self) -> None:
        """Start the component's jobs in this process (``TrainingComponent.start_jobs``), then the worker."""
        if self.thread is None:
            self.component.start_jobs()
        super().start()

    def stop(self) -> None:
        """Stop taking jobs, give a job in progress back to the queue, wait for the thread, and close the
        component. Another worker continues the job."""
        super().stop()
        self.component.close()

    def run_once(self) -> bool:
        self.check_lost_runs()
        return super().run_once()

    def check_lost_runs(self, lost: WorkItem | None = None) -> None:
        """Stop the local runs of lost attempts that no attempt continues.

        ``lost_runs`` holds ``(job ID, created_sequence, attempt_count)`` of each lost attempt to check. The worker
        cancels the local run when the item is gone, when the item of the same creation is final, or when a
        replacement attempt has a different known run scope. It checks the entry again while the item of the same
        creation is not final and is queued, held by the lost attempt, or held by an attempt of this run scope. It
        forgets the entry in every other case. The queue row stays locked through cancellation, so another attempt
        cannot adopt this run in between. The worker's idle rounds and the polls of its active jobs both check.
        """
        with self.lost_runs_lock:
            if lost is not None:
                self.lost_runs.add((lost.id, lost.created_sequence, lost.attempt_count))
            for job_id, creation, attempt in tuple(self.lost_runs):
                with self.queue.locked_item(JOBS_QUEUE, job_id) as current:
                    same_creation = current is not None and current.created_sequence == creation
                    if (
                        current is None
                        or (same_creation and current.final)
                        or (
                            self.run_scope is not None
                            and current.run_scope is not None
                            and self.run_scope != current.run_scope
                        )
                    ):
                        self.component.cancel(job_id)
                    elif (
                        self.run_scope is not None
                        and same_creation
                        and (
                            current.state == "queued"
                            or current.attempt_count == attempt
                            or current.run_scope == self.run_scope
                        )
                    ):
                        continue
                self.lost_runs.remove((job_id, creation, attempt))

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        """Run the job of ``item`` on the component, and store and record its checkpoints, by step.

        The component gets the job with its own start (``resolved_job``). For each checkpoint that the item does
        not hold yet, the worker first runs the admission check of the job's component on the checkpoint's
        ``artifact_path`` (``ComponentChecks.validate``). A refusal (``ValueError`` or ``ReefError``) cancels the
        component's run, the worker stores the job's record files, and the job fails for good with the refusal's
        message. Earlier checkpoints stay recorded. The worker tracks each content name in metadata before
        storing the files. Each attempt uses its own name. The worker then appends the checkpoint reference and
        changed parts under the same lease. If it loses the lease, it discards only the content it staged. A
        worker that stops between the store and the append leaves the name for the sweep. The worker also copies
        the component's ``job_progress`` into the item's metadata when it changed, and it stores the job's record files
        (``job_records``) under ``job_records_content`` when the job ends. At each poll the worker
        reads the item. When control cancels this attempt, the component cancels its local run.
        After takeover, the worker cancels its local run if the replacement has a distinct run scope. A worker
        that continues a job reports only the steps absent from the item. When the worker stops, the job goes back to the queue, so another
        worker continues it at once: the component keeps running it, and that worker's ``submit`` continues from
        the job's latest checkpoint. Before the component gets the job, and after each store, the worker checks
        that the job's scenario still exists (``refuses_deleted_scenario``).
        """
        stored_names = list(JobMetadata.of(item).stored_content)
        if self.refuses_deleted_scenario(item):
            raise WorkLeaseLostError(f"the scenario of job {item.id} was deleted")
        queued = JOB_KIND_CONTRACT.payload_of(item).training_job(item.id, item.scenario, self.data_store)
        job = resolved_job(self.component, queued, self.backends, self.local_artifact_dir)
        self.check_job_claim(item, self.queue.read(JOBS_QUEUE, item.id))
        self.component.submit(job)
        reported = {entry.checkpoint.step for entry in JOB_KIND_CONTRACT.progress_of(item)}
        progress_count = len(item.progress)
        written_progress: Mapping[str, JsonValue] | None = None
        try:
            while True:
                self.check_lost_runs()
                job_progress = self.component.job_progress(job.job_id)
                status = self.component.status(job.job_id)
                if status.state != "running":
                    job_progress = None
                    self.store_records(item, job)
                if job_progress != written_progress:
                    value = None if job_progress is None else cast(JsonValue, dict(job_progress))
                    self.queue.write_metadata(JOBS_QUEUE, item.id, PROGRESS_METADATA_KEY, value, lease=item)
                    written_progress = job_progress
                for checkpoint in status.checkpoints:
                    if checkpoint.step in reported:
                        continue
                    if checkpoint.artifact_path is None:
                        raise InternalError(
                            f"the {self.component.name} training component reported a checkpoint with no directory"
                        )
                    try:
                        self.checks.validate(job.scenario, job.component, Path(checkpoint.artifact_path))
                    except (ValueError, ReefError) as exc:
                        with self.queue.locked_item(JOBS_QUEUE, item.id) as current:
                            self.check_job_claim(item, current)
                            self.component.cancel(job.job_id)
                        # A person reads the records of a refused job first.
                        self.store_records(item, job)
                        raise ItemFailedError(
                            f"the scenario's check refused checkpoint {checkpoint.step} of job {job.job_id}: {exc}"
                        ) from exc
                    content = checkpoint_content(
                        item.id, checkpoint.step, attempt=item.attempt_count, created_sequence=item.created_sequence
                    )
                    stored_names.append(content)
                    self.queue.write_metadata(
                        JOBS_QUEUE,
                        item.id,
                        STORED_CONTENT_KEY,
                        cast(JsonValue, list(stored_names)),
                        lease=item,
                    )
                    backend = self.backends(job.scenario)
                    backend.store_content(content, Path(checkpoint.artifact_path))
                    if self.refuses_deleted_scenario(item):
                        raise WorkLeaseLostError(f"the scenario of job {item.id} was deleted")
                    stored = replace(
                        checkpoint,
                        artifact_path=None,
                        content=content,
                        changed_parts=self.component.changed_parts(job.start, checkpoint),
                    )
                    try:
                        self.queue.append_progress(
                            JOBS_QUEUE,
                            item.id,
                            self.worker_id,
                            StoredCheckpoint(stored).to_json(),
                            number=progress_count,
                            claim=item,
                        )
                    except WorkLeaseLostError:
                        backend.discard_content(content)
                        raise
                    reported.add(checkpoint.step)
                    progress_count += 1
                if status.state == "finished":
                    return JobResult(dict(status.metrics)).to_json()
                if status.state == "failed":
                    if status.metrics:
                        self.queue.write_metadata(
                            JOBS_QUEUE, item.id, FAILED_METRICS_KEY, cast(JsonValue, dict(status.metrics)), lease=item
                        )
                    raise ItemFailedError(status.error or "the job failed")
                if self.stopped.wait(self.poll_seconds):
                    raise WorkerStoppedError
                # Control can cancel the job (a deleted scenario, a new training start): stop at the next poll.
                if lease_lost.is_set():
                    raise WorkLeaseLostError(f"job {item.id} is no longer held by {self.worker_id}")
                self.check_job_claim(item, self.queue.read(JOBS_QUEUE, item.id))
        except WorkLeaseLostError:
            self.check_lost_runs(item)
            raise

    def check_job_claim(self, item: WorkItem, current: WorkItem | None) -> None:
        """Raise WorkLeaseLostError unless the queue still assigns this attempt to this worker."""
        if (
            current is None
            or current.worker_id != self.worker_id
            or (current.created_sequence, current.attempt_count) != (item.created_sequence, item.attempt_count)
            or current.lease_expires_at is None
            or current.lease_expires_at < time.time()
        ):
            raise WorkLeaseLostError(f"job {item.id} is no longer held by {self.worker_id}")

    def store_records(self, item: WorkItem, job: TrainingJob) -> None:
        """Store the record files of the ended ``job`` of ``item`` (``TrainingComponent.job_records``) as the content
        ``job_records_content(item.id)``; nothing when the component kept none. Raise ``WorkLeaseLostError`` on loss
        of the claim. Discard a cancelled upload when this attempt published no checkpoint. A replacement attempt
        or a committed step may still read the shared record name."""
        records = self.component.job_records(job.job_id)
        if records is None:
            return
        self.check_job_claim(item, self.queue.read(JOBS_QUEUE, item.id))
        backend = self.backends(job.scenario)
        backend.store_content(job_records_content(item.id), records)
        if self.refuses_deleted_scenario(item):
            raise WorkLeaseLostError(f"the scenario of job {item.id} was deleted")
        current = self.queue.read(JOBS_QUEUE, item.id)
        if (
            current is not None
            and (current.created_sequence, current.attempt_count) == (item.created_sequence, item.attempt_count)
            and current.state == "failed"
            and not current.progress
        ):
            # Control cancelled this attempt, and no step names the records. The discard runs outside the queue's
            # lock: it can be a slow push, and only a retry of the final item could reuse the name meanwhile.
            backend.discard_content(job_records_content(item.id))
        self.check_job_claim(item, current)

    def refuses_deleted_scenario(self, item: WorkItem) -> bool:
        """Whether the scenario of the job ``item`` has no registration in the artifact store
        (``RegistrationAwareRepositoryBackendFactory.has_registration``, which builds no backend for a scenario
        that this process has not opened; else ``RepositoryBackend.metadata`` is None). The worker fails the attempt
        only while it holds the claim. It discards the deleted scenario's checkpoints, records, and other stored
        content, including files written after deletion. An item that now uses the same ID stays with its owner.

        The delete of a scenario archives the registration first, as the scenario's mark, and control's sweep then
        cancels the jobs that it finds in the queue and discards the scenario's content. A job that the sweep did
        not find, such as one that a trainer's cycle added after the look, still runs on a worker. Whatever that
        worker stores, before the discard or after it, it checks the registration after the store, and from the
        mark on it finds none: the job does not run on, and its content does not stay.
        """
        if isinstance(self.backends, RegistrationAwareRepositoryBackendFactory):
            registered = self.backends.has_registration(item.scenario)
        else:
            registered = self.backends(item.scenario).metadata() is not None
        if registered:
            return False
        logger.warning(
            "training worker %s stops job %s of deleted scenario %s", self.worker_id, item.id, item.scenario
        )
        with suppress(WorkLeaseLostError):
            self.queue.fail(JOBS_QUEUE, item.id, self.worker_id, SCENARIO_DELETED_ERROR, retryable=False, claim=item)
        self.backends(item.scenario).discard_all_content()
        self.backends.forget_scenario(item.scenario)
        return True


class TrainingCheckWorker(QueueWorker):
    """The worker of the training service that answers control's checks with one component.

    Values: as ``QueueWorker``, on the ``training_checks`` items of ``component``, one at a time; ``data_store``
    and ``backends`` with ``local_artifact_dir`` are those of ``TrainingJobWorker``, for the job of a job check.

    ``run_item`` answers ``{"refusal": None}`` when the component accepted and ``{"refusal": message}`` when it
    raised ``ValueError(message)``: ``check_job`` of the job with its own start (``resolved_job``) for a ``job``
    check, ``check_remote_artifact`` for an ``artifact`` check. An ``archive`` runs ``archive_scenario`` of the
    item's scenario, drops this service's backend of the scenario (``RepositoryBackendFactory.forget_scenario``), and
    answers ``{"refusal": None}``, however old it is. A payload that is no ``CheckPayload`` fails the item. So does a
    job or artifact check that control last asked for more than ``UNASKED_CHECK_SECONDS`` ago
    (``CheckMetadata.asked_at``, else the item's ``created_at``), with ``UNASKED_CHECK_ERROR``: nobody waits for it,
    so it imports no start.

    Purpose: the training service starts one beside each ``TrainingJobWorker``. It has no job slot, so a check is
    answered while jobs run. The job worker owns and closes the component.
    """

    def __init__(
        self,
        component: TrainingComponent,
        queue: WorkQueue,
        data_store: DataStore,
        backends: RepositoryBackendFactory | None,
        *,
        worker_id: str,
        local_artifact_dir: Path | None = None,
        poll_seconds: float = 0.2,
    ) -> None:
        if isinstance(component, JobQueueComponent):
            raise TypeError("a check worker asks the component itself, not a jobs-queue component")
        super().__init__(
            queue, CHECKS_QUEUE, [check_kind(component.name)], worker_id=worker_id, poll_seconds=poll_seconds
        )
        self.component = component
        self.data_store = data_store
        self.backends = backends
        self.local_artifact_dir = local_artifact_dir

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        check = CHECK_KIND_CONTRACT.payload_of(item).check
        if isinstance(check, ArchiveCheckPayload):
            # Nobody waits for this answer, and the request stays valid however long the service was down.
            self.component.archive_scenario(item.scenario)
            if self.backends is not None:
                self.backends.forget_scenario(item.scenario)
            return CheckResult(None).to_json()
        asked_at = CheckMetadata.of(item).asked_at
        if time.time() - (item.created_at if asked_at is None else asked_at) > UNASKED_CHECK_SECONDS:
            raise ItemFailedError(UNASKED_CHECK_ERROR)
        if isinstance(check, JobCheckPayload):
            job = check.job.training_job(check.job_id, item.scenario, self.data_store)
            try:
                self.component.check_job(resolved_job(self.component, job, self.backends, self.local_artifact_dir))
            except ValueError as exc:
                return CheckResult(str(exc)).to_json()
        else:
            try:
                self.component.check_remote_artifact(check.names)
            except ValueError as exc:
                return CheckResult(str(exc)).to_json()
        return CheckResult(None).to_json()


def discard_ended_content(
    queue: WorkQueue, backends: RepositoryBackendFactory, *, ended_before: float, give_up_before: float
) -> tuple[str, ...]:
    """Discard the stored content of every checkpoint of the job items that ended before ``ended_before``
    (seconds), and return the IDs of those items that must stay because their content could not be discarded.

    These are the items that ``WorkQueue.delete_final`` deletes next. The names are those that the training worker
    wrote into the item before it stored each checkpoint (``STORED_CONTENT_KEY``), so the content of a checkpoint
    that no commit took, or that no progress entry names, goes with its item. Discarding content that a commit
    discarded already changes nothing. A failure of one item, whatever it raises, is logged and leaves the other
    items alone. Such an item stays for the next sweep, unless it ended before ``give_up_before``: then it goes,
    and the log names the content that stays in the artifact store.
    """
    kept: list[str] = []
    for item in queue.items(JOBS_QUEUE):
        if not item.final or item.ended_at is None or item.ended_at >= ended_before:
            continue
        names: tuple[str, ...] = ()
        try:
            names = JobMetadata.of(item).stored_content
            if not names:
                # A job that stored nothing needs no artifact store: opening one can be a clone.
                continue
            backend = backends(item.scenario)
            for name in names:
                backend.discard_content(name)
        except Exception:
            # A sweep reads every scenario's backend, also a plugin's: one failure must not stop the others.
            if item.ended_at < give_up_before:
                logger.exception("gave up on the stored checkpoints %s of job %s; they stay stored", names, item.id)
            else:
                logger.exception("could not discard the stored checkpoints of job %s; the next sweep tries", item.id)
                kept.append(item.id)
    return tuple(kept)


__all__ = [
    "ANSWER_READ_KEY",
    "ASKED_AT_KEY",
    "CHECKS_CONTRACT",
    "CHECKS_QUEUE",
    "CHECK_KIND_CONTRACT",
    "EXPERIMENT_METADATA_KEY",
    "FAILED_METRICS_KEY",
    "JOBS_CONTRACT",
    "JOBS_QUEUE",
    "JOB_CANCELLED_ERROR",
    "JOB_KIND_CONTRACT",
    "PROGRESS_METADATA_KEY",
    "STORED_CONTENT_KEY",
    "UNASKED_CHECK_ERROR",
    "UNASKED_CHECK_SECONDS",
    "CheckMetadata",
    "JobExperimentRecorder",
    "JobMetadata",
    "JobQueueComponent",
    "TrainingCheckWorker",
    "TrainingJobWorker",
    "archive_item_id",
    "cancel_request_jobs",
    "cancel_scenario_job",
    "cancel_scenario_jobs",
    "check_kind",
    "checkpoint_content",
    "discard_ended_content",
    "job_json",
    "job_kind",
    "job_records_content",
    "request_json",
    "resolved_job",
    "scenario_jobs",
    "scenario_requests",
    "status_from_item",
    "unended_jobs",
]
