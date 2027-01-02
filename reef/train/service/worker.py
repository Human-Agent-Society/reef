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
- ``payload`` is a ``CheckPayload`` (``reef.core.work.jobs``): a ``DraftCheckPayload`` for
  ``TrainingComponent.check_draft``, a ``JobCheckPayload`` for ``TrainingComponent.check_job``, an ``ArtifactCheckPayload`` for ``TrainingComponent.check_remote_artifact``, or
  an ``ArchiveCheckPayload`` for ``TrainingComponent.archive_scenario`` of the item's scenario, which control adds
  when it deletes the scenario and whose answer nobody reads;
- ``result`` is a ``CheckResult``: the message of the component's ``ValueError``, or null, and the
  ``modalities`` of an accepted draft or the resolved ``parameters`` of an accepted job;
- ``id`` is the ``item_id`` of the payload for a draft and for a job check, so control finds the check of a job in the queue,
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
- the metrics of a checkpoint hold ``training_software`` when the component knows it (``checkpoint_software``). Control commits them,
  so each trained artifact names the software that trained it after its item is gone;
- ``metadata["progress"]`` is what the component reports about the running job
  (``TrainingComponent.job_progress``), or None; the training worker writes it whenever it changes;
- ``metadata["experiment"]``, when present, is the ``ExperimentRun`` that records the job, as ``to_dict`` gives
  it. Control writes it (``JobExperimentRecorder``) when its experiment tracker records a commit of the job, so the
  job listing of any service reads it from the item.

``JOBS_CONTRACT`` and ``CHECKS_CONTRACT`` state both queues; ``JobMetadata`` and ``CheckMetadata`` read the
metadata of their items.

A checkpoint's ``path`` is a path of the training service, which only the component reads. Control reads no
file of a checkpoint: the training worker stores the files of the checkpoint's ``artifact_path`` as content of the
scenario's artifact store (``StoredContents.store``) under ``checkpoint_content``, and control commits
that content by name (``JobLoop.publish``). Before it stores a checkpoint, the worker writes the content's name
into the item's ``metadata["stored_content"]``, so the item names all content of its job, also content that no
progress entry names because the worker stopped or lost the job in between. The committer discards the content of
a checkpoint once its commit is recorded, and control's sweep discards every named content of an ended job before
it deletes the job's item (``discard_ended_content``), so content that no commit names lives at most the work
retention longer than its job.

Control reads no other file of the training service either. The files that record how a job ran
(``TrainingComponent.job_records``) have a separate name per attempt. The worker records each upload in
``metadata["record_uploads"]``. The terminal queue transaction selects that attempt's completed upload or
explicit absence. Only selected records stay with the history of the scenario. A scenario's own directories of a component
are moved aside by the training service, when control asks (``archive``).

The job's data is not in the item. Control writes it as a job data directory in the data store
(``reef.storage.data.job_data``) before it adds the item, and the training worker opens the directory from the data
store before the component runs the job.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Collection, Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import cast

from reef.artifact.artifact import ArtifactError
from reef.artifact.backend import ArtifactBackend
from reef.artifact.components import ComponentChecks
from reef.core.training_jobs import JobStatus, TrainingAttempt
from reef.core.work.jobs import (
    ArchiveCheckPayload,
    CheckResult,
    DraftCheckPayload,
    JobCheckPayload,
    JobResult,
    StoredCheckpoint,
)
from reef.core.work.queue import FINAL_STATES, WorkItem
from reef.core.work.training import (
    CHECK_KIND_CONTRACT,
    CHECKS_QUEUE,
    FAILED_METRICS_KEY,
    JOB_KIND_CONTRACT,
    JOBS_QUEUE,
    PROGRESS_METADATA_KEY,
    RECORD_UPLOADS_KEY,
    STORED_CONTENT_KEY,
    CheckMetadata,
    JobMetadata,
    check_kind,
    job_kind,
    job_records_content,
    record_uploads,
)
from reef.execution.workers import IntervalWorker, ItemFailedError, QueueWorker, WorkerStoppedError
from reef.protocol.base import JsonValue, ReefError
from reef.storage.coordination.work_queue import TrainingStops, WorkLeaseLostError, WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.data.training_job import TrainingJob
from reef.train.component import JobDraft, RecoverableTrainingComponent, TrainingComponent
from reef.train.local_jobs import LocalJobComponent
from reef.train.service.job_queue import (
    SCENARIO_DELETED_ERROR,
    UNASKED_CHECK_ERROR,
    UNASKED_CHECK_SECONDS,
    JobQueueComponent,
    checkpoint_content,
    job_to_check,
    resolved_job,
)
from reef.train.software import TRAINING_SOFTWARE_KEY

logger = logging.getLogger(__name__)

#: How long a refused job can occupy a training slot for the sake of collecting final records.
REFUSAL_STOP_SECONDS = 5.0
#: The seconds between two looks at the status of a running job. One look reads two small files.
STATUS_LOOK_SECONDS = 0.05


class TrainingStopWorker(IntervalWorker):
    """Redeliver external stops independently of a blocked job submission.

    Values: one backend and run scope with a durable dispatch store. Each poll claims at most eight
    attempts, one at a time. The store schedules retries even if this process dies during delivery.
    ``counted`` is the last count of the stops and its time on the monotonic clock: the pending ones, and those of
    them that were delivered more than once. It is None before the first count and after one that failed.

    Purpose: the training service keeps delivering cancelled jobs' stops after worker replacement.
    """

    def __init__(
        self, component: RecoverableTrainingComponent, stops: TrainingStops, scope: str, poll_seconds: float
    ) -> None:
        super().__init__(
            thread_name="training-stops", interval_seconds=poll_seconds, round_error="could not deliver training stops"
        )
        self.component = component
        self.stops = stops
        self.kind = job_kind(component.facts.name)
        self.scope = scope
        self.counted: tuple[int, int, float] | None = None

    def count(self) -> int:
        """Count the stops for the health report and return how many are pending. The report reads no store, so a
        store that hangs does not hang the liveness probe."""
        counted_at = time.monotonic()
        try:
            pending, repeated = self.stops.counts(self.kind, self.scope)
        except BaseException:
            self.counted = None
            raise
        self.counted = (pending, repeated, counted_at)
        return pending

    def run_round(self) -> None:
        if self.count() == 0:
            return
        try:
            self.deliver()
        finally:
            self.count()

    def deliver(self) -> None:
        """Deliver the stops that are due, at most eight."""
        for _ in range(8):
            if self.stopped.is_set():
                return
            attempt = self.stops.take(self.kind, self.scope)
            if attempt is None:
                return
            # The claim already scheduled redelivery. IntervalWorker logs a backend failure.
            if self.component.stop_attempt(attempt) is True:
                self.stops.acknowledge(self.kind, self.scope, attempt)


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
        backends: ArtifactBackend,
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
        if queue.job_locks is None:
            raise ValueError("a training worker needs a queue that can lock its jobs")
        self.job_locks = queue.job_locks
        super().__init__(
            queue,
            JOBS_QUEUE,
            [job_kind(component.facts.name)],
            worker_id=worker_id,
            poll_seconds=poll_seconds,
            slots=slots,
        )
        self.component = component
        self.run_scope = component.run_scope
        self.stop_worker: TrainingStopWorker | None = None
        if isinstance(component, RecoverableTrainingComponent):
            if not self.run_scope or queue.training_stops is None:
                raise ValueError("recoverable training requires a run scope and durable stop storage")
            self.stop_worker = TrainingStopWorker(component, queue.training_stops, self.run_scope, poll_seconds)
        self.lost_runs: set[str] = set()
        self.releasing_runs: set[str] = set()
        self.lost_runs_lock = threading.Lock()
        self.data_store = data_store
        self.backends = backends
        self.checks = checks
        self.local_artifact_dir = local_artifact_dir

    def start(self) -> None:
        """Start the component's jobs in this process (``TrainingComponent.start_jobs``), then the worker.

        A ``LocalJobComponent`` starts with ``resume_existing=False``: the jobs queue decides which worker runs each
        job, and ``submit`` continues a job that another process left unended.
        """
        if self.thread is None:
            if isinstance(self.component, LocalJobComponent):
                self.component.start_jobs(resume_existing=False)
            else:
                self.component.start_jobs()
        if self.stop_worker is not None:
            self.stop_worker.start()
        super().start()

    def begin_stop(self) -> None:
        super().begin_stop()
        if self.stop_worker is not None:
            self.stop_worker.begin_stop()

    def drain(self, grace_seconds: float) -> bool:
        deadline = time.monotonic() + grace_seconds
        drained = super().drain(grace_seconds)
        if self.stop_worker is not None:
            drained = self.stop_worker.drain(max(0.0, deadline - time.monotonic())) and drained
        return drained

    def health_snapshot(self, *, max_poll_age_seconds: float | None = None) -> dict[str, object]:
        snapshot = super().health_snapshot(max_poll_age_seconds=max_poll_age_seconds)
        worker = self.stop_worker
        if worker is not None:
            pending, repeated, counted_at = worker.counted or (None, None, None)
            snapshot.update(
                training_stops_pending=pending,
                training_stops_repeated=repeated,
                training_stops_age_seconds=None if counted_at is None else round(time.monotonic() - counted_at, 3),
            )
            if not self.stopped.is_set() and (worker.thread is None or not worker.thread.is_alive()):
                snapshot["healthy"] = False
        return snapshot

    def stop(self) -> None:
        """Stop taking jobs, give a job in progress back to the queue, wait for the thread, and close the
        component. Another worker continues the job."""
        super().stop()
        if self.stop_worker is not None:
            self.stop_worker.stop()
        self.component.close()

    def run_once(self) -> bool:
        # A caller can run a single round directly, without starting the jobs thread.
        if self.stop_worker is not None and self.stop_worker.thread is None and not self.stopped.is_set():
            self.stop_worker.start()
        self.check_lost_runs()
        return super().run_once()

    def check_lost_runs(self, lost: WorkItem | None = None) -> None:
        """Stop the local runs of lost or failed attempts that no attempt continues, and release their resources.

        ``lost_runs`` holds the job ID of each run to check. The worker's idle rounds and the polls of its active jobs
        both check. The release can take long, so the worker holds neither ``lost_runs_lock`` nor the queue row then.
        ``releasing_runs`` holds the job ID meanwhile, so no other slot releases the same run. The worker logs an
        error of the cleanup, and a later check tries again.
        """
        if self.stop_worker is not None:
            # A job-ID cancellation could reach the successor of the lost attempt.
            if lost is not None:
                self.stop_worker.wake()
            return
        with self.lost_runs_lock:
            if lost is not None:
                self.lost_runs.add(lost.id)
            job_ids = tuple(self.lost_runs)
        for job_id in job_ids:
            try:
                resources = self.take_abandoned_run(job_id)
                if resources is not None:
                    try:
                        self.component.release_job_resources(resources)
                    finally:
                        with self.lost_runs_lock:
                            self.releasing_runs.remove(job_id)
            except Exception:
                logger.exception("worker %s could not clean up the run of job %s", self.worker_id, job_id)
                with self.lost_runs_lock:
                    self.lost_runs.add(job_id)

    def take_abandoned_run(self, job_id: str) -> object | None:
        """Cancel the local run of ``job_id`` if no attempt can continue it. Return its resources to release, or None.

        No attempt can continue the run when the item is gone or final, or has a different known run scope. In every
        other case an attempt can still adopt it, also one of a new item with the same ID, so the run stays in
        ``lost_runs``. The queue row stays locked while the worker cancels the run and reads its resources
        (``job_resources``). So no attempt adopts the run in between, and the release cannot reach the resources of a
        later attempt. The resources stay when the item finished and no other known run scope finished it: the next
        job can continue on them. The caller releases the returned resources and then clears ``releasing_runs``.
        """
        with self.lost_runs_lock:
            if job_id not in self.lost_runs or job_id in self.releasing_runs:
                # Another slot of this worker has checked the run, or releases it now.
                return None
            resources: object | None = None
            with self.job_locks.hold(job_id) as current:
                other_scope = (
                    self.run_scope is not None
                    and current is not None
                    and current.run_scope is not None
                    and self.run_scope != current.run_scope
                )
                if current is not None and not current.final and not other_scope:
                    return None
                self.component.cancel(job_id)
                if current is None or current.state == "failed" or other_scope:
                    resources = self.component.job_resources(job_id)
            self.lost_runs.remove(job_id)
            if resources is not None:
                self.releasing_runs.add(job_id)
        return resources

    def stop_refused_attempt(
        self, item: WorkItem, lease_lost: threading.Event, worker: TrainingStopWorker, attempt: TrainingAttempt
    ) -> bool:
        """Request a durable stop and wait briefly for records without calling the backend on the job thread.

        Acknowledgement removes the stop. A concurrent cancellation takes away our right to publish
        records. A timeout leaves the stop due, even after the job fails or its row is swept.
        """
        deadline = time.monotonic() + REFUSAL_STOP_SECONDS
        worker.stops.request_stop(item)
        worker.wake()
        logger.warning("waiting up to %gs for refused training attempt %s to stop", REFUSAL_STOP_SECONDS, attempt)
        while not self.stopped.is_set():
            if lease_lost.is_set():
                raise WorkLeaseLostError(f"job {item.id} is no longer held by {self.worker_id}")
            pending = worker.stops.pending(attempt)
            self.check_job_claim(item, self.queue.read(JOBS_QUEUE, item.id))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("stop unconfirmed at the deadline for %s, skipping records", attempt)
                return False
            if not pending:
                return True
            self.stopped.wait(min(remaining, self.poll_seconds, 0.25))
        raise WorkerStoppedError

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        """Run the job of ``item`` on the component, and store and record its checkpoints, by step.

        The component gets the job with its own start (``resolved_job``). For each checkpoint that the item does
        not hold yet, the worker first runs the admission check of the job's component on the checkpoint's
        ``artifact_path`` (``ComponentChecks.validate``). A refusal (``ValueError`` or ``ReefError``) cancels the
        component's run. The worker stores records if the stop is confirmed in time, fails the job with the refusal's message, and then
        releases the run's resources (``fail_attempt``). Earlier checkpoints stay recorded. The worker tracks each
        content name in metadata before storing the files. Each attempt uses its own name. The worker then appends
        the checkpoint reference and changed parts under the same lease. If it loses the lease, it discards only the
        content it staged. A worker that stops between the store and the append leaves the name for the sweep. The
        worker also copies the component's ``job_progress`` into the item's metadata when it changed, and it stores
        the job's record files (``job_records``) under ``job_records_content`` when the job ends. At each poll the
        worker reads the item. When control cancels this attempt, the component cancels its local run.
        After takeover, the worker cancels its local run if the replacement has a distinct run scope. A worker
        that continues a job reports only the steps absent from the item. When the worker stops, the job goes back to the queue, so another
        worker continues it at once: the component keeps running it, and that worker's ``submit`` continues from
        the job's latest checkpoint. Before the component gets the job, and after each store, the worker checks
        that the job's scenario still exists (``refuses_deleted_scenario``).
        """
        stored_names = list(JobMetadata.of(item).stored_content)
        if self.refuses_deleted_scenario(item):
            raise WorkLeaseLostError(f"the scenario of job {item.id} was deleted")
        # Declare the default before submission. If the provider fails or never confirms a stop,
        # failure needs no further queue read and cannot expose a legacy directory for this job ID.
        uploads = record_uploads(item)
        uploads[str(item.attempt_count)] = "absent"
        self.queue.write_metadata(JOBS_QUEUE, item.id, RECORD_UPLOADS_KEY, dict(uploads), lease=item)
        queued = JOB_KIND_CONTRACT.payload_of(item).training_job(
            item.id, item.scenario, self.data_store.job_directories
        )
        job = resolved_job(self.component, queued, self.backends, self.local_artifact_dir)
        self.check_job_claim(item, self.queue.read(JOBS_QUEUE, item.id))
        if self.stop_worker is None:
            self.component.submit(job)
        else:
            attempt = self.stop_worker.stops.record(item)
            self.stop_worker.component.submit_attempt(job, attempt)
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
                    with self.component.upload_checkpoint_dir(checkpoint) as artifact_dir:
                        try:
                            self.checks.validate(job.scenario, job.component, artifact_dir)
                        except (ValueError, ReefError) as exc:
                            if self.stop_worker is None:
                                with self.job_locks.hold(item.id) as current:
                                    self.check_job_claim(item, current)
                                    self.component.cancel(job.job_id)
                            elif status.state == "running" and not self.stop_refused_attempt(
                                item, lease_lost, self.stop_worker, attempt
                            ):
                                raise ItemFailedError(
                                    f"Stop unconfirmed at deadline, records skipped. The scenario's check "
                                    f"refused checkpoint {checkpoint.step} of job {job.job_id}: {exc}"
                                ) from exc
                            # A person reads the records of a refused job first.
                            if status.state == "running":
                                self.store_records(item, job)
                            raise ItemFailedError(
                                f"the scenario's check refused checkpoint {checkpoint.step} of job {job.job_id}: {exc}"
                            ) from exc
                        content = checkpoint_content(
                            item.id,
                            checkpoint.step,
                            attempt=item.attempt_count,
                            created_sequence=item.created_sequence,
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
                        self.store_content(item, content, artifact_dir)
                    software = self.component.checkpoint_software(job.job_id, checkpoint.step)
                    stored = replace(
                        checkpoint,
                        artifact_path=None,
                        content=content,
                        metrics=checkpoint.metrics
                        if software is None
                        else {TRAINING_SOFTWARE_KEY: dict(software), **checkpoint.metrics},
                        changed_parts=self.component.changed_parts(job.start, checkpoint),
                    )
                    try:
                        self.queue.append_progress(
                            JOBS_QUEUE,
                            item.id,
                            self.worker_id,
                            StoredCheckpoint.of(stored).to_json(),
                            number=progress_count,
                            claim=item,
                        )
                    except WorkLeaseLostError:
                        backend.contents.discard(content)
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
                if self.wait_for_news(status):
                    raise WorkerStoppedError
                # Control can cancel the job (a deleted scenario, a new training start): stop at the next poll.
                if lease_lost.is_set():
                    raise WorkLeaseLostError(f"job {item.id} is no longer held by {self.worker_id}")
                self.check_job_claim(item, self.queue.read(JOBS_QUEUE, item.id))
        except WorkLeaseLostError:
            self.check_lost_runs(item)
            raise

    def wait_for_news(self, status: JobStatus) -> bool:
        """Wait until the component reports another status than ``status``, which it reported last, or this worker
        stops, at most ``poll_seconds``. Return whether the worker stops. Another process can save a checkpoint, so
        only a look at the component's files finds it."""
        deadline = time.monotonic() + self.poll_seconds
        while (remaining := deadline - time.monotonic()) > 0:
            if self.stopped.wait(min(remaining, STATUS_LOOK_SECONDS)):
                return True
            if self.component.status(status.job_id) != status:
                return False
        return self.stopped.is_set()

    def finish_item(self, item: WorkItem, result: Mapping[str, JsonValue]) -> None:
        """Record the job's success. If the attempt is lost first, check its local run (``check_lost_runs``)."""
        try:
            super().finish_item(item, result)
        except WorkLeaseLostError:
            self.check_lost_runs(item)
            raise

    def fail_attempt(self, item: WorkItem, error: Exception, metadata: Mapping[str, JsonValue]) -> None:
        """Fail the attempt, then check its local run (``check_lost_runs``), even if the queue call raises.

        The local run can outlive the worker's error, and the run of a refused checkpoint can still hold resources.
        """
        try:
            super().fail_attempt(item, error, metadata)
        finally:
            self.check_lost_runs(item)

    def check_job_claim(self, item: WorkItem, current: WorkItem | None) -> None:
        """Raise WorkLeaseLostError unless the queue still assigns this attempt to this worker."""
        if (
            current is None
            or current.worker_id != self.worker_id
            or (current.created_sequence, current.attempt_count) != (item.created_sequence, item.attempt_count)
            or current.lease_expires_at is None
            or current.lease_expires_at < self.queue.current_time()
        ):
            raise WorkLeaseLostError(f"job {item.id} is no longer held by {self.worker_id}")

    def store_records(self, item: WorkItem, job: TrainingJob) -> None:
        """Register an attempt before its upload and mark it stored only after a successful write.

        The queue selects the records on finish or terminal failure. A lost lease cannot change another
        attempt's files. The sweep can retry the discard even if the worker dies during upload.
        """
        records = self.component.job_records(job.job_id)
        if records is None:
            return
        uploads = record_uploads(item)
        key = str(item.attempt_count)
        uploads[key] = "uploading"
        self.queue.write_metadata(JOBS_QUEUE, item.id, RECORD_UPLOADS_KEY, dict(uploads), lease=item)
        content = job_records_content(item.id, created_sequence=item.created_sequence, attempt=item.attempt_count)
        self.store_content(item, content, records)
        uploads[key] = "stored"
        try:
            self.queue.write_metadata(JOBS_QUEUE, item.id, RECORD_UPLOADS_KEY, dict(uploads), lease=item)
        except WorkLeaseLostError:
            self.backends(job.scenario).contents.discard(content)
            raise

    def store_content(self, item: WorkItem, name: str, directory: Path) -> None:
        """Store ``directory`` as the content ``name`` of the scenario of the job ``item``. Raise
        ``WorkLeaseLostError`` when the scenario was deleted, whose content does not stay
        (``refuses_deleted_scenario``)."""
        try:
            self.backends(item.scenario).contents.store(name, directory)
        except (ArtifactError, OSError) as exc:
            # A delete can remove the clone under a store, which then fails, also after its push.
            is_deleted = False
            try:
                # The cached backend cannot answer without its clone: a deleted scenario's is dropped first.
                self.backends.forget_scenario(item.scenario)
                is_deleted = self.refuses_deleted_scenario(item)
            except (ArtifactError, OSError):
                logger.exception("cannot tell whether the scenario %s was deleted under a store", item.scenario)
            if is_deleted:
                raise WorkLeaseLostError(f"the scenario of job {item.id} was deleted") from exc
            raise
        if self.refuses_deleted_scenario(item):
            raise WorkLeaseLostError(f"the scenario of job {item.id} was deleted")

    def refuses_deleted_scenario(self, item: WorkItem) -> bool:
        """Whether the scenario of the job ``item`` has no registration in the artifact store
        (``ArtifactBackend.has_registration``, which builds no backend for a scenario
        that this process has not opened). The worker fails the attempt
        only while it holds the claim. It discards the deleted scenario's checkpoints, records, and other stored
        content, including files written after deletion. An item that now uses the same ID stays with its owner.

        The delete of a scenario archives the registration first, as the scenario's mark, and control's sweep then
        cancels the jobs that it finds in the queue and discards the scenario's content. A job that the sweep did
        not find, such as one that a trainer's cycle added after the look, still runs on a worker. Whatever that
        worker stores, before the discard or after it, it checks the registration after the store, and from the
        mark on it finds none: the job does not run on, and its content does not stay.
        """
        if self.backends.has_registration(item.scenario):
            return False
        logger.warning(
            "training worker %s stops job %s of deleted scenario %s", self.worker_id, item.id, item.scenario
        )
        with suppress(WorkLeaseLostError):
            self.queue.fail(JOBS_QUEUE, item.id, self.worker_id, SCENARIO_DELETED_ERROR, retryable=False, claim=item)
        try:
            self.backends.open_deleted(item.scenario).contents.discard_all()
        finally:
            # Control's sweep discards what stays after an error.
            self.backends.forget_scenario(item.scenario)
        return True


class TrainingCheckWorker(QueueWorker):
    """The worker of the training service that answers control's checks with one component.

    Values: as ``QueueWorker``, on the ``training_checks`` items of ``component``, one at a time; ``data_store``
    and ``backends`` with ``local_artifact_dir`` are those of ``TrainingJobWorker``, for the job of a job check.

    ``run_item`` answers ``{"refusal": None}`` when the component accepted and ``{"refusal": message}`` when it
    raised ``ValueError(message)``: ``check_job`` of the job with its own start (``resolved_job``) for a ``job``
    check, whose accepted answer also holds the ``parameters`` that a ``JobParameterResolver`` resolved before it,
    ``check_remote_artifact`` for an ``artifact`` check, and ``check_draft`` for a ``draft`` check, whose
    accepted answer also holds ``modalities``. An ``archive`` runs ``archive_scenario`` of the
    item's scenario, drops this service's backend of the scenario (``ArtifactBackend.forget_scenario``), and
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
        backends: ArtifactBackend | None,
        *,
        worker_id: str,
        local_artifact_dir: Path | None = None,
        poll_seconds: float = 0.2,
    ) -> None:
        if isinstance(component, JobQueueComponent):
            raise TypeError("a check worker asks the component itself, not a jobs-queue component")
        super().__init__(
            queue, CHECKS_QUEUE, [check_kind(component.facts.name)], worker_id=worker_id, poll_seconds=poll_seconds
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
        if self.queue.current_time() - (item.created_at if asked_at is None else asked_at) > UNASKED_CHECK_SECONDS:
            raise ItemFailedError(UNASKED_CHECK_ERROR)
        if isinstance(check, DraftCheckPayload):
            draft = JobDraft(check.job_id, item.scenario, check.parameters, check.sample_kind)
            try:
                return CheckResult(None, tuple(sorted(self.component.check_draft(draft)))).to_json()
            except ValueError as exc:
                return CheckResult(str(exc)).to_json()
        if isinstance(check, JobCheckPayload):
            job = check.job.training_job(check.job_id, item.scenario, self.data_store.job_directories)
            try:
                self.component.check_modalities(job)
                checked = job_to_check(self.component, job)
                self.component.check_job(resolved_job(self.component, checked, self.backends, self.local_artifact_dir))
            except ValueError as exc:
                return CheckResult(str(exc)).to_json()
            return CheckResult(None, parameters=None if checked is job else checked.parameters).to_json()
        try:
            self.component.check_remote_artifact(check.names)
        except ValueError as exc:
            return CheckResult(str(exc)).to_json()
        return CheckResult(None).to_json()


def discard_ended_content(
    queue: WorkQueue,
    backends: ArtifactBackend,
    *,
    ended_before: float,
    give_up_before: float,
    held: Collection[str] = (),
) -> tuple[str, ...]:
    """Discard unselected record uploads and checkpoints of the job items that ended before ``ended_before``
    (seconds), and return the IDs of those items that must stay because their content could not be discarded.
    ``held`` names the items that stay with their content; the result does not name them.

    These are the items that ``WorkMaintenance.delete_final`` deletes next. The names are those that the training worker
    wrote into the item before it stored each checkpoint (``STORED_CONTENT_KEY``), so the content of a checkpoint
    that no commit took, or that no progress entry names, goes with its item. Discarding content that a commit
    discarded already changes nothing. A failure of one item, whatever it raises, is logged and leaves the other
    items alone. Such an item stays for the next sweep, unless it ended before ``give_up_before``: then it goes,
    and the log names the content that stays in the artifact store.
    """
    kept: list[str] = []
    for item in queue.items(JOBS_QUEUE, states=FINAL_STATES, payload=False):
        if not item.final or item.ended_at is None or item.ended_at >= ended_before or item.id in held:
            continue
        names: tuple[str, ...] = ()
        try:
            uploads = record_uploads(item)
            candidates = [
                job_records_content(item.id, created_sequence=item.created_sequence, attempt=int(attempt))
                for attempt, state in uploads.items()
                if state != "absent"
            ]
            names = JobMetadata.of(item).stored_content
            if candidates:
                retained = queue.job_records.retained(item.scenario, item.id)
                names = tuple(content for content in (*candidates, *names) if content != retained)
            if not names:
                # A job that stored nothing needs no artifact store: opening one can be a clone.
                continue
            backend = backends(item.scenario)
            for name in names:
                backend.contents.discard(name)
        except Exception:
            # A sweep reads every scenario's backend, also a plugin's: one failure must not stop the others.
            if item.ended_at < give_up_before:
                logger.exception("gave up on the stored content %s of job %s; they stay stored", names, item.id)
            else:
                logger.exception("could not discard the stored content of job %s; the next sweep tries", item.id)
                kept.append(item.id)
    return tuple(kept)


__all__ = [
    "TrainingCheckWorker",
    "TrainingJobWorker",
    "discard_ended_content",
]
