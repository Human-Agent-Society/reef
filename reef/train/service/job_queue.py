"""Job queue client, query helpers, and experiment recorder for training jobs."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from reef.artifact.artifact import Artifact, ArtifactError
from reef.artifact.backend import ArtifactBackend
from reef.artifact.repository import Repository
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import InternalError
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import SourceCounts, source_fields, utc_time
from reef.core.work.jobs import (
    ArchiveCheckPayload,
    ArtifactCheckPayload,
    CheckPayload,
    CheckResult,
    DraftCheckPayload,
    JobCheckPayload,
    JobPayload,
    JobRequestSummary,
    StoredCheckpoint,
)
from reef.core.work.queue import FINAL_STATES, WORK_STATES, WorkItem
from reef.core.work.training import (
    ANSWER_READ_KEY,
    ASKED_AT_KEY,
    CHECK_KIND_CONTRACT,
    CHECKS_QUEUE,
    EXPERIMENT_METADATA_KEY,
    JOB_KIND_CONTRACT,
    JOBS_QUEUE,
    CheckMetadata,
    ExperimentRun,
    JobMetadata,
    check_kind,
    job_kind,
)
from reef.core.work.training_requests import (
    REQUEST_CANCELLED_ERROR,
    TRAINING_REQUESTS_QUEUE,
    request_failure,
    request_json,
    request_of,
    training_request_kind,
)
from reef.observability.base import (
    ExperimentLogger,
    ExperimentTracker,
    TrainFromExperimentEvent,
    TrainingExperimentContext,
    TrainingExperimentEvent,
)
from reef.protocol.base import JsonValue, object_copy
from reef.storage.coordination.work_queue import ScenarioPages, WorkQueue, WorkRefusedError
from reef.storage.data.training_job import TrainingJob
from reef.train.component import (
    JobCheckPendingError,
    JobDraft,
    JobParameterResolver,
    ScenarioRoot,
    SnapshotStart,
    TrainingBackendFacts,
    TrainingComponent,
)

logger = logging.getLogger(__name__)


#: The seconds after which the check worker answers no check that control did not ask for again.
UNASKED_CHECK_SECONDS = 600.0


#: The error of a check that control stopped asking for.
UNASKED_CHECK_ERROR = "no trainer asked for this check any more"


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


def job_to_check(component: TrainingComponent, job: TrainingJob) -> TrainingJob:
    """``job`` with the parameters that ``component`` resolves (``JobParameterResolver``), or ``job`` itself for a
    component that resolves none.

    Raise ``ValueError`` when the component refuses the job, or when its answer is no JSON object: the parameters that
    it checks must be the ones that it reads from the queue.
    """
    if not isinstance(component, JobParameterResolver):
        return job
    resolved = component.resolved_parameters(job)
    try:
        return replace(job, parameters=object_copy(resolved))
    except ValueError as exc:
        raise ValueError(
            f"the {component.facts.name} training component resolved the parameters of job {job.job_id} to no JSON "
            "object with string keys and finite numbers"
        ) from exc


def resolved_job(
    component: TrainingComponent,
    job: TrainingJob,
    backends: ArtifactBackend | None,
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
    ref = backend.resolve_snapshot(named.revision)
    snapshot = Artifact(
        ref,
        Repository(backend, ref, local_dir=local_artifact_dir),
        metadata=backend.snapshot_metadata(ref),
    )
    manifest = snapshot.components
    # A snapshot of one component is that component, whatever the trainer calls it.
    selected = None if job.component is None or manifest is None or manifest.single else cast(str, job.component)
    start_files = component.facts.start_files
    if named.root is None:
        artifact = snapshot.component_files(selected, start_files)
        start = component.snapshot_start(artifact)
    else:
        start = component.root_start(ScenarioRoot(snapshot, named.root, component=selected, files=start_files))
    if SnapshotStart.from_text(start) is not None:
        raise InternalError(f"the {component.facts.name} training component made a start that names a snapshot")
    return replace(job, start=start)


def ordered_checkpoints(entries: Iterable[StoredCheckpoint], *, listing: bool = False) -> list[StoredCheckpoint]:
    """Read append-only progress in step order, collapsing a replay only if the payload agrees."""
    steps: dict[int, StoredCheckpoint] = {}
    for entry in entries:
        step = entry.checkpoint.step
        if steps.setdefault(step, entry) != entry and not listing:
            raise ValueError(f"conflicting saved checkpoints for step {step}")
    return [steps[step] for step in sorted(steps)]


def status_from_item(item: WorkItem) -> JobStatus:
    """The ``JobStatus`` of the job in ``item``: running until the item is final, then finished or failed."""
    checkpoints = tuple(entry.checkpoint for entry in ordered_checkpoints(JOB_KIND_CONTRACT.progress_of(item)))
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


#: The states of a job that has not ended.
OPEN_STATES = frozenset(WORK_STATES) - FINAL_STATES


def job_json(item: WorkItem) -> dict[str, JsonValue]:
    """The jobs-queue ``item`` as the JSON object that the job listing gives; ``ValueError`` for an item whose
    payload is not a ``JobPayload``.

    The object has these keys:

    - ``id``, ``state``, ``attempt_count`` and ``error``: the item's fields (``WorkItem``).
    - ``checkpoints``: the saved checkpoints that the job reported, in step order, each as ``StoredCheckpoint``
      gives it, with its ``changed_parts``. A progress entry that another release of Reef wrote in another form
      is left out: such a job reads as failed (``JobQueueComponent.status``).
    - ``result``: ``{"state": "finished", "metrics": {...}}`` once the job finished, else None.
    - ``parameters``: the job's parameters, a JSON object: the backend's defaults for the kind of the job's
      samples, with the request's parameters merged in. They hold the training ``method`` and the
      ``scheduling`` when one of the two gives them.
    - ``sources``: selected inputs and their counts at admission, when known. Sources may overlap.
      A job without a selection has none.
    - ``sample_count``: the number of samples in the job's data, an integer from 0.
    - ``sample_kind``: ``"trajectory"`` or ``"task"``, the kind of the job's samples, which one job never mixes;
      None for data with no sample.
    - ``request``: ``{id, text, parameters}`` of the training request (``POST /reef/train``) that the job
      trains, where ``parameters`` is the JSON object that the request gave, ``{}`` when it gave none; None for
      a job that an older Reef made without a request.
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
    # A conflicting replay fails this job's status. Keep the first payload visible in the diagnostic listing.
    return ordered_checkpoints(checkpoints, listing=True)


def scenario_job(queue: WorkQueue, scenario: str, job_id: str) -> dict[str, JsonValue] | None:
    """The training job ``job_id`` of ``scenario`` in ``queue``, as ``job_json`` gives it, or None when absent."""
    item = queue.read(JOBS_QUEUE, job_id)
    if item is None or item.scenario != scenario:
        return None
    return job_json(item)


def scenario_jobs(queue: WorkQueue, scenario: str, *, state: str | None = None) -> list[dict[str, JsonValue]]:
    """The training jobs of ``scenario`` in ``queue``, in ``state`` when it is given, oldest first, each as ``job_json``
    gives it."""
    states = None if state is None else (state,)
    return [job_json(item) for item in queue.items(JOBS_QUEUE, scenario=scenario, states=states)]


def jobs_page(
    queue: WorkQueue, scenarios: Collection[str], *, state: str | None, before_sequence: int | None, limit: int
) -> tuple[list[tuple[str, dict[str, JsonValue]]], int | None]:
    """At most ``limit`` training jobs of ``scenarios`` in ``state``, newest first, each as its scenario and its
    ``job_json``, and the ``before_sequence`` of the next page: None after the last job. ``NotImplementedError`` for a
    queue without ``ScenarioPages``."""
    if not isinstance(queue, ScenarioPages):
        raise NotImplementedError("this work queue cannot list the jobs of several scenarios")
    found = queue.scenarios_page(JOBS_QUEUE, scenarios, state=state, before_sequence=before_sequence, limit=limit)
    following = found[-1].created_sequence if len(found) == limit else None
    return [(item.scenario, job_json(item)) for item in found], following


def scenario_requests(queue: WorkQueue, scenario: str) -> list[dict[str, JsonValue]]:
    """The training requests of ``scenario`` that ``queue`` keeps, oldest first, each as ``request_json`` gives it.
    The queue keeps a consumed request for its retention time."""
    return [
        request_json(item)
        for item in queue.items(TRAINING_REQUESTS_QUEUE, scenario=scenario, kind=training_request_kind(scenario))
    ]


def cancel_scenario_job(queue: WorkQueue, scenario: str, job_id: str) -> dict[str, JsonValue] | None:
    """Cancel the training job ``job_id`` of ``scenario``; return the job, as ``job_json`` gives it, after the cancel.

    A job that has not ended fails with ``REQUEST_CANCELLED_ERROR``: a queued job at once, and a running job's training
    worker cancels the run at its next poll. The trainer reads the failed job and records its end. A job that ended
    stays as it is. Return None when ``scenario`` has no job ``job_id``.
    """
    item = queue.read(JOBS_QUEUE, job_id)
    if item is None or item.scenario != scenario:
        return None
    cancelled = queue.cancel(JOBS_QUEUE, job_id, REQUEST_CANCELLED_ERROR)
    return job_json(item if cancelled is None else cancelled)


def unended_jobs(queue: WorkQueue, scenario: str) -> list[tuple[WorkItem, JobPayload]]:
    """The training jobs of ``scenario`` in ``queue`` that have not ended, oldest first, each with its payload."""
    return [
        (item, JOB_KIND_CONTRACT.payload_of(item))
        for item in queue.items(JOBS_QUEUE, scenario=scenario, states=OPEN_STATES)
    ]


def archive_item_id(scenario: str, component: str) -> str:
    """The ID of the ``training_checks`` item that asks the training service of ``component`` to archive what it
    keeps for the deleted ``scenario``: ``archive:<scenario>:<component>``."""
    return f"archive:{scenario}:{component}"


def cancel_scenario_jobs(queue: WorkQueue, scenario: str) -> int:
    """Cancel every training job of ``scenario`` that has not ended, also a job that a trainer added to the queue
    and whose submission no commit recorded yet; return how many this call cancelled. Control's cleanup of a deleted
    scenario calls it (``DeletedScenarioCleanup``), so that no job of the scenario keeps running and stores a
    checkpoint or its record files after the scenario is gone."""
    cancelled = 0
    # One cancel for each job, not ``cancel_items``: a remote queue reads each job again, and the Data Service cancels
    # only the incarnation of that read. ``cancel_items`` sends IDs alone.
    for item in queue.items(JOBS_QUEUE, scenario=scenario, states=OPEN_STATES, payload=False):
        changed = queue.cancel(JOBS_QUEUE, item.id, SCENARIO_DELETED_ERROR)
        if changed is not None and changed.cancelled and changed.error == SCENARIO_DELETED_ERROR:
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

    - ``root_start(root)`` raises as ``component.root_start(root)`` does (``facts.check_root_start`` of ``root``
      with ``files`` set to ``facts.start_files``, so only those files are made local). Otherwise it returns the
      name of the root snapshot, ``SnapshotStart(revision, root.source).to_text()``.
      ``snapshot_start(artifact)`` raises as ``component.snapshot_start(artifact)`` does
      (``facts.check_import_start``), else returns ``SnapshotStart(revision).to_text()``. The training service
      makes the component's start of the snapshot when it takes a job that names it (``resolved_job``).
    - ``check_draft(draft)`` is the answer of ``component.check_draft(draft)``, which it asks and reads as ``submit``
      does the answer of ``check_job``, under ``DraftCheckPayload.item_id``. During a deployment, a Data Service of an
      earlier release refuses such a check. The draft is then accepted with ``facts.modalities``: ``submit`` still
      checks the whole job.
    - ``submit(job)`` adds ``job`` to the jobs queue after the training service accepted it
      (``component.check_job``). The view keeps no state of its own: the check of a job is the item
      ``JobCheckPayload.item_id`` of the ``training_checks`` queue. A call adds the item when there is none, and raises
      ``JobCheckPendingError`` until the item has an answer that no call read. The call that reads the answer adds
      the job, or raises ``ValueError`` with the component's message for a refused job, or ``RuntimeError`` when
      the training service could not run the check; that error says so and is no refusal. A call after an answer
      was read, or after the check worker dropped the check as no longer asked for, queues the check again. The job
      enters the queue with the parameters of the answer that accepted it, when the component resolved them
      (``JobParameterResolver``).
    - ``accepted_job(job_id)`` is the payload of the job's queue item, in any state of the item.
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
        super().__init__(facts)
        if answer_seconds <= 0:
            raise ValueError("answer_seconds is positive")
        self.queue = queue
        self.answer_seconds = answer_seconds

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
        raise InternalError("the training service checks the parameters of a task job in check_job")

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
        item_id = archive_item_id(scenario, self.facts.name)
        self.queue.append(
            CHECK_KIND_CONTRACT.new_work(
                CHECKS_QUEUE,
                item_id,
                scenario,
                check_kind(self.facts.name),
                CheckPayload(ArchiveCheckPayload()),
                serial_key=scenario_checks_key(scenario),
            )
        )

    def read_answer(self, item: WorkItem, subject: str) -> CheckResult:
        """Read the answer of the final check ``item`` about ``subject``: return it when the component accepted, raise
        ``ValueError`` with its message when it refused, and ``RuntimeError`` when the check did not run."""
        result = CHECK_KIND_CONTRACT.result_of(item)
        if result is None:
            raise RuntimeError(
                f"the {self.facts.name} training service could not check {subject}, so nothing was decided about it: "
                f"{item.error}"
            )
        if result.refusal is not None:
            raise ValueError(result.refusal)
        return result

    def check_answer(self, check: DraftCheckPayload | JobCheckPayload, scenario: str) -> CheckResult:
        """The answer of the training service that accepted ``check``, which ``scenario`` asks; raise as ``submit``
        does otherwise."""
        item_id = check.item_id
        pending = JobCheckPendingError(
            f"the {self.facts.name} training service has not checked job {check.job_id} yet"
        )
        item = self.queue.read(CHECKS_QUEUE, item_id)
        if item is None:
            self.queue.append(
                CHECK_KIND_CONTRACT.new_work(
                    CHECKS_QUEUE,
                    item_id,
                    scenario,
                    check_kind(self.facts.name),
                    CheckPayload(check),
                    serial_key=scenario_checks_key(scenario),
                )
            )
            raise pending
        self.queue.write_metadata(CHECKS_QUEUE, item_id, ASKED_AT_KEY, self.queue.current_time())
        if not item.final:
            raise pending
        if CheckMetadata.of(item).answer_read or item.error == UNASKED_CHECK_ERROR:
            # The answer was for an earlier submit, or the check was dropped: ask again.
            self.queue.retry(CHECKS_QUEUE, item_id)
            self.queue.write_metadata(CHECKS_QUEUE, item_id, ANSWER_READ_KEY, False)
            raise pending
        self.queue.write_metadata(CHECKS_QUEUE, item_id, ANSWER_READ_KEY, True)
        return self.read_answer(item, f"job {check.job_id}")

    def require_checked(self, job: TrainingJob) -> TrainingJob:
        """``job`` as the training service accepted it, with the parameters that it resolved; raise as ``submit`` does
        otherwise."""
        parameters = self.check_answer(JobCheckPayload.of(job), job.scenario).parameters
        return job if parameters is None else replace(job, parameters=parameters)

    def check_draft(self, draft: JobDraft) -> frozenset[str]:
        check = DraftCheckPayload(draft.job_id, dict(draft.parameters), draft.sample_kind)
        try:
            answer = self.check_answer(check, draft.scenario)
        except WorkRefusedError as exc:
            # The queue refused the check, not the component the job.
            logger.warning(
                "the queue takes no check of a draft; job %s is checked with its data: %s", draft.job_id, exc
            )
            return self.facts.modalities
        return frozenset(answer.modalities)

    def check_remote_artifact(self, names: Mapping[str, JsonValue]) -> None:
        # The check belongs to no scenario's work, so the item carries the backend's name in that place.
        item = self.queue.append(
            CHECK_KIND_CONTRACT.new_work(
                CHECKS_QUEUE,
                f"artifact:{uuid.uuid4().hex}",
                f"training:{self.facts.name}",
                check_kind(self.facts.name),
                CheckPayload(ArtifactCheckPayload(dict(names))),
            )
        )
        deadline = time.monotonic() + self.answer_seconds
        while not item.final:
            if time.monotonic() >= deadline:
                self.queue.cancel(CHECKS_QUEUE, item.id, "control stopped waiting")
                raise ArtifactError(
                    f"the {self.facts.name} training service did not check the artifact within "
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
        if job.backend != self.facts.name:
            raise ValueError(f"the job is for {job.backend!r}, not the {self.facts.name!r} training component")
        if self.queue.read(JOBS_QUEUE, job.job_id) is not None:
            return
        job = self.require_checked(job)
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
            JOB_KIND_CONTRACT.new_work(JOBS_QUEUE, job.job_id, job.scenario, job_kind(self.facts.name), payload)
        )
        if job.request_id is not None:
            held = self.queue.read(TRAINING_REQUESTS_QUEUE, job.request_id)
            if held is not None and request_failure(held) is not None:
                self.queue.cancel(JOBS_QUEUE, job.job_id, REQUEST_CANCELLED_ERROR)

    def accepted_job(self, job_id: str) -> JobPayload | None:
        item = self.queue.read(JOBS_QUEUE, job_id)
        return None if item is None else JOB_KIND_CONTRACT.payload_of(item)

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

    Purpose: the dispatcher of control wraps its tracker in it when the deployment has a training component.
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


__all__ = [
    "SCENARIO_DELETED_ERROR",
    "UNASKED_CHECK_ERROR",
    "UNASKED_CHECK_SECONDS",
    "JobExperimentRecorder",
    "JobQueueComponent",
    "archive_item_id",
    "cancel_request_jobs",
    "cancel_scenario_job",
    "cancel_scenario_jobs",
    "checkpoint_content",
    "job_json",
    "jobs_page",
    "listed_checkpoints",
    "resolved_job",
    "scenario_checks_key",
    "scenario_job",
    "scenario_jobs",
    "scenario_requests",
    "status_from_item",
    "unended_jobs",
]
