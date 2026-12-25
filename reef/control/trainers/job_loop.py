"""The control plane's side of training jobs: one trainer's job loop.

A trainer does not drive training steps. When a job's data is ready, the
pipeline's jobs class gives the job's data and parameters
(``Jobs.make_job_data`` and ``Jobs.job_parameters``), and the
``JobLoop`` submits the job to the trainer's ``TrainingComponent``. The trainer commits the
submission, which consumes the records of the job's data. While the job runs, the
trainer commits each checkpoint that it saves as an artifact. Training never
activates an artifact: the scenario's activation rule decides whether it
serves. The training component only trains; it evaluates no artifact. When the
job ends, the trainer commits its outcome. A failed job ends like a finished
one, so the records of its data do not train again.

A job continues the trainer's training start unless its request names another start (``train_from``, RFC #1324).
A job that continues the training start begins there and moves it to each checkpoint that it saves, so the next such
job continues where it ended; the trainer runs one such job at a time. A job with its own start never moves the
training start, and it runs beside the other jobs when the component allows it
(``TrainingBackendFacts.concurrent_jobs``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from reef.artifact.artifact import Artifact
from reef.control.trainers.memory_store import memory_data_store
from reef.control.trainers.training_slot import TrainingSlot
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.core.values import deep_merge
from reef.core.work.jobs import job_id_for, request_job_id
from reef.protocol.base import ReefError
from reef.protocol.training.job_data import JobData, JobOutcome
from reef.storage.data.job_data import JobDataRef, job_data_key
from reef.storage.data.store import DataStore
from reef.storage.data.training_job import TrainingJob
from reef.train.component import TrainingComponent
from reef.train.types.results import TrainingCommit

logger = logging.getLogger(__name__)

#: The key of a checkpoint commit's metrics that the job loop writes itself.
TRAINING_JOB_KEY = "training_job"


def require_count(value: object, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a non-negative int (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int")


@dataclass(frozen=True)
class RunningJob:
    """A job that a trainer submitted and has not seen end.

    Values: ``job_id`` is the job's non-empty ID. ``start`` is the non-empty start that the job trains from, as the
    training component reads it. ``checkpoints_handled`` is the number of its saved checkpoints that the trainer
    committed, a non-negative int. ``train_from`` is the non-empty ID of the artifact that the job's request named as
    its start, or None for a job that continues the training start. ``isolated`` is true for a candidate job with its
    own start whose checkpoints never activate automatically. ``cancelled`` is true for a job that continued the
    training start before the start changed (``JobLoop.started_from``, ``JobLoop.submit``): control cancelled it at the
    component, publishes none of its checkpoints any more, and commits its end as failed once the component reports it
    ended.
    Purpose: ``JobLoop`` makes the value; ``JobLoopState`` holds it.
    """

    job_id: str
    start: str
    checkpoints_handled: int = 0
    train_from: str | None = None
    isolated: bool = False
    cancelled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("RunningJob.job_id must be a non-empty string")
        if not isinstance(self.start, str) or not self.start:
            raise ValueError("RunningJob.start must be a non-empty string")
        require_count(self.checkpoints_handled, "RunningJob.checkpoints_handled")
        if self.train_from is not None and (not isinstance(self.train_from, str) or not self.train_from):
            raise ValueError("RunningJob.train_from must be a non-empty string or None")
        if not isinstance(self.isolated, bool) or (self.isolated and self.train_from is None):
            raise ValueError("RunningJob.isolated must be a boolean and requires train_from when true")
        if not isinstance(self.cancelled, bool) or (self.cancelled and self.train_from is not None):
            raise ValueError("RunningJob.cancelled must be a boolean, and only a job that continued the start is")

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "start": self.start,
            "checkpoints_handled": self.checkpoints_handled,
            "train_from": self.train_from,
            **({"isolated": True} if self.isolated else {}),
            **({"cancelled": True} if self.cancelled else {}),
        }


@dataclass(frozen=True)
class JobLoopState:
    """The state a trainer commits: its training start, the running jobs, and the jobs that ended.

    Values: ``start`` is the training start as the training component reads it, a non-empty string, or None until
    the first selection on a scenario created without weights. Only jobs with their own start can run then.
    ``jobs`` are the running jobs in the order of their submission, with distinct IDs. At most one of them
    continues the training start. ``finished_jobs`` is the number of jobs that ended, finished or
    failed, a non-negative int. ``last_job`` is the outcome of the last of them, and it is ``None`` exactly when
    ``finished_jobs`` is 0.
    ``component`` is the non-empty name of the component whose jobs the state tracks, or None. The trainer beside the
    owner of the scenario's unnamed stores (``TrainerStores``) names it: a Reef from before such trainers reads the
    newest training commit for its one trainer, and it refuses a state with this key, so it does not go on from the
    jobs and the start of another component.
    Purpose: ``JobLoop`` makes each next value, and the commit history stores it as ``to_dict()``; ``from_dict`` reads
    it back.
    """

    start: str | None
    jobs: tuple[RunningJob, ...] = ()
    finished_jobs: int = 0
    last_job: JobOutcome | None = None
    component: str | None = None

    def __post_init__(self) -> None:
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("JobLoopState.component must be a non-empty string or None")
        if self.start is not None and (not isinstance(self.start, str) or not self.start):
            raise ValueError("JobLoopState.start must be a non-empty string or None")
        if not isinstance(self.jobs, tuple) or not all(isinstance(job, RunningJob) for job in self.jobs):
            raise TypeError("JobLoopState.jobs must be a tuple of RunningJob")
        if len({job.job_id for job in self.jobs}) != len(self.jobs):
            raise ValueError("JobLoopState.jobs must have distinct job IDs")
        if self.start is None and any(job.train_from is None for job in self.jobs):
            raise ValueError("a continuing job needs a training start")
        if sum(job.train_from is None for job in self.jobs) > 1:
            raise ValueError("at most one job of JobLoopState.jobs continues the training start")
        require_count(self.finished_jobs, "JobLoopState.finished_jobs")
        if self.last_job is not None and not isinstance(self.last_job, JobOutcome):
            raise TypeError("JobLoopState.last_job must be a JobOutcome or None")
        if (self.last_job is None) != (self.finished_jobs == 0):
            raise ValueError("JobLoopState.last_job is None exactly when no job has ended")

    @property
    def continuing_job(self) -> RunningJob | None:
        """The running job that continues the training start, or None. A cancelled job continues no start."""
        return next((job for job in self.jobs if job.train_from is None and not job.cancelled), None)

    def to_dict(self) -> dict[str, Any]:
        """The value as a JSON object; ``from_dict`` of the result is an equal value."""
        return {
            "start": self.start,
            "jobs": [job.to_dict() for job in self.jobs],
            "finished_jobs": self.finished_jobs,
            "last_job": None if self.last_job is None else self.last_job.to_dict(),
            **({"component": self.component} if self.component is not None else {}),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> JobLoopState:
        """Read ``to_dict``'s object; ``ValueError`` for any other key set or a malformed value.

        A record from before RFC #1324 holds ``job``, one running job with no start of its own, or None. It reads as
        that job, which continues ``start``.
        """
        keys = {"start", "finished_jobs", "last_job"}
        given = set(value) - {"component"}
        if given == keys | {"job"}:
            job = value["job"]
            if job is not None and (not isinstance(job, Mapping) or set(job) != {"job_id", "checkpoints_handled"}):
                raise ValueError("a job loop state's job has the keys job_id and checkpoints_handled")
            jobs: tuple[RunningJob, ...] = (
                () if job is None else (RunningJob(job["job_id"], value["start"], job["checkpoints_handled"]),)
            )
        elif given == keys | {"jobs"}:
            job_keys = {"job_id", "start", "checkpoints_handled", "train_from"}
            if not isinstance(value["jobs"], list) or not all(
                isinstance(job, Mapping) and set(job) - {"isolated", "cancelled"} == job_keys for job in value["jobs"]
            ):
                raise ValueError(f"a job loop state's jobs each have the keys {sorted(job_keys)}")
            jobs = tuple(RunningJob(**job) for job in value["jobs"])
        else:
            raise ValueError(f"a job loop state has the keys {sorted(keys | {'jobs'})}, not {sorted(value)}")
        return cls(
            start=value["start"],
            jobs=jobs,
            finished_jobs=value["finished_jobs"],
            last_job=None if value["last_job"] is None else JobOutcome.from_dict(value["last_job"]),
            component=value.get("component"),
        )


@dataclass(frozen=True)
class JobCommit:
    """One commit that a job loop gives its trainer.

    Values: ``result`` is the ``TrainingCommit`` whose ``state`` is the next ``JobLoopState`` as a dict.
    ``trains_whole_request`` is true for a submission that recorded a job with other rows than the data that the
    trainer reserved: the job trains every sample that its request names, so the commit consumes all of them.
    Purpose: ``JobLoop.submit``, ``poll``, ``publish`` and ``end`` make it; the trainer commits ``result``.
    """

    result: TrainingCommit
    trains_whole_request: bool = False


class JobLoop:
    """Submit a trainer's jobs to its training component, and turn their checkpoints into commits. Weight training
    and harness evolution share it: each job carries the same fields (``TrainingJob``).

    ``component`` runs the jobs; ``scenario`` is the non-empty name of the
    trainer's scenario, which is part of each job's identity, so two scenarios
    never share a job. ``scenario_component`` is the scenario component that the jobs train, or None, and
    ``scenario_model`` the model that the scenario names, or None; each job carries both.
    ``data_store`` keeps the job data directory of each job that ``submit`` submits; None keeps
    them in a new temporary directory, for a process that keeps no state across restarts. ``submit`` and
    ``poll`` return the ``JobCommit`` that the trainer commits next. ``waiting_job`` is the job whose data
    directory ``submit`` wrote and that the component has not taken yet (``JobCheckPendingError``), or None.
    ``training_slot`` is the process's training, which each submission binds to ``scenario`` (``TrainingSlot.bind``),
    or None for a loop that binds nothing; ``training_life`` is the scenario's life when the loop was built, for which
    it binds. The binding comes before the job's data directory is written: a scenario whose job got this far has
    started to train, and it keeps the training for its life even when the write or the submission then fails, as a
    scenario that trains on its own keeps it from its load.
    """

    def __init__(
        self,
        component: TrainingComponent,
        *,
        scenario: str,
        scenario_component: str | None = None,
        scenario_model: str | None = None,
        data_store: DataStore | None = None,
        training_slot: TrainingSlot | None = None,
        state_component: str | None = None,
    ) -> None:
        if not isinstance(component, TrainingComponent):
            raise TypeError(f"component must be a TrainingComponent, got {type(component).__name__}")
        if not isinstance(scenario, str) or not scenario:
            raise ValueError("scenario must be a non-empty string")
        self.component = component
        self.scenario = scenario
        self.scenario_component = scenario_component
        self.scenario_model = scenario_model
        #: The component that the loop's states name (``JobLoopState.component``), or None.
        self.state_component = state_component
        #: The store that the loop made, which it closes (``close``); None when the caller gave one.
        self.own_data_store: DataStore | None = None
        if data_store is None:
            data_store = memory_data_store()
            self.own_data_store = data_store
        self.data_store = data_store
        self.waiting_job: TrainingJob | None = None
        #: The process's training, which each submission binds to the scenario; None binds nothing.
        self.training_slot = training_slot
        #: The life of the scenario that the loop serves (``TrainingSlot.life``): a delete ends it, and a later bind
        #: of the loop binds nothing.
        self.training_life = 0 if training_slot is None else training_slot.life(scenario)

    def bind_training(self) -> None:
        """Bind the process's training to the loop's scenario for the loop's life (``TrainingSlot.bind``); raise its
        ``ReefError`` when another scenario holds the training. A loop with no slot binds nothing."""
        if self.training_slot is not None:
            self.training_slot.bind(self.scenario, self.component, self.training_life)

    def check_training(self) -> None:
        """Raise the ``ReefError`` that ``bind_training`` would raise now, and bind nothing."""
        if self.training_slot is not None:
            self.training_slot.check(self.scenario, self.component)

    def close(self) -> None:
        """Close the data store that the loop made. A store that the caller gave stays open."""
        if self.own_data_store is not None:
            self.own_data_store.close()

    def job_id(
        self,
        state: JobLoopState,
        start: str,
        data: JobData,
        parameters: Mapping[str, Any],
        rows_key: str | None = None,
    ) -> str:
        """The ID of the job that ``state``'s trainer submits next.

        The job of a request is named by the backend, the scenario, the component and the request's ID alone
        (``request_job_id``). A request has one job for each component, whatever changed between two submissions, so a
        repeated submission finds the job that the component accepted before.

        The ID of an automatic job is a hash of the scenario, the start, the key of the data's rows, the parameters
        that the recipe gives, and the job's ordinal (``state.finished_jobs``). Two automatic jobs of one trainer never
        share an ID, even with the same data from the same start, and a repeated submission names the same job, also
        after the service restarts. The backend's own defaults (``TrainingBackendFacts.job_defaults``) are not in the
        hash, although ``submit`` sends them with the job: a change of the deployment's defaults must not make a
        resubmission a second job.

        ``rows_key`` is the ``job_data_key`` of ``data``, or None to compute it. It stands for the rows: it is their
        content hash, so data with equal rows keeps one ID. It reads one row at a time, and the rows themselves never
        enter the hashed string: their content can be gigabytes, and this runs in the control process.
        """
        backend = self.component.facts.name
        if data.request is not None:
            return request_job_id(backend, self.scenario, self.scenario_component, data.request.id)
        # The data's number is process-local, so the key of its rows names the data.
        identity = {
            "scenario": self.scenario,
            "job": state.finished_jobs,
            "samples": job_data_key(data) if rows_key is None else rows_key,
            # An automatic job has no request. The key stays, so that the IDs of the queued jobs stay the same.
            "request": None,
        }
        return job_id_for(backend, start, identity, parameters)

    def accepts_job(self, state: JobLoopState, *, continues: bool) -> bool:
        """Whether ``submit`` takes one more job now; ``continues`` is whether the job continues the training start.
        Such jobs run one at a time, since each begins where the one before ended; a cancelled one counts until its
        end is committed. So does every job of a component without ``TrainingBackendFacts.concurrent_jobs``."""
        if continues and state.start is None:
            return False
        if not self.component.facts.concurrent_jobs:
            return not state.jobs
        # A cancelled job that continued the start before runs until its end is committed: the next such job waits.
        return not continues or not any(job.train_from is None for job in state.jobs)

    def submit(
        self,
        state: JobLoopState,
        data: JobData,
        parameters: Mapping[str, Any],
        *,
        start: str | None = None,
        train_from: str | None = None,
        train_from_artifact_id: str | None = None,
        directory: JobDataRef | None = None,
    ) -> JobCommit:
        """Submit the job that trains ``data`` with ``parameters``; the result records the running job.

        A job whose request names a start gives the artifact's ID as ``train_from`` and what the component imported
        of it as ``start``. Any other job gives neither, and continues ``state.start``. The job runs under
        ``job_id``. ``parameters`` is the mapping that the pipeline's jobs class gives for ``data``, which encodes as
        JSON; the job trains with the component's own defaults of the data's kind under them
        (``TrainingBackendFacts.job_defaults``). The loop writes ``data`` as the job's data directory first, or takes
        ``directory``, the one that the pipeline wrote in batches for data that holds no sample. The directory
        holds no request: the job keeps only its ID (``TrainingJob.request_id``). ``train_from_artifact_id`` is the
        artifact of the training start, for the job listing of a job that continues it, or None.

        When the component accepted a job of this ID before (``TrainingComponent.accepted_job``), such as one whose
        answer was lost, the loop submits nothing and records that job, in any state, with the start that it has. A job
        that continues a training start that changed since is cancelled, as ``started_from`` does for a recorded job.

        The data of a request is built again for each submission, so the accepted job can have other rows, for example
        after a sample left the scenario. When it has a row for each sample that the request names, the result says
        so (``JobCommit.trains_whole_request``). Otherwise nothing tells which samples it trains, and the call raises
        ``ValueError``.

        Raise ``ValueError`` when ``accepts_job`` is false, and when the component refuses the job. Raise
        ``ReefError`` when another scenario holds the process's training (``bind_training``): the job is not written
        or submitted. Raise ``JobCheckPendingError`` while the component waits for the check of the job: a later call
        names the same job and submits it, and the data directory of the same rows is written once.
        """
        if (start is None) != (train_from is None):
            raise ValueError("a job names its start and the start's artifact together, or neither")
        request = data.request
        if request is not None and request.isolated and (train_from is None or train_from != request.train_from):
            raise ValueError("an isolated job must start from the artifact its request named")
        start = state.start if start is None else start
        if start is None:
            raise ValueError("select a training artifact or specify train_from before training")
        if not self.accepts_job(state, continues=train_from is None):
            raise ValueError("the trainer runs one such job at a time")
        # A scenario starts to train, and binds the training, with its first job.
        self.bind_training()
        backend = self.component.facts.name
        rows_key = job_data_key(data) if directory is None else directory.key
        job_id = self.job_id(state, start, data, parameters, rows_key)
        accepted, cancelled = self.component.accepted_job(job_id), False
        other_rows = accepted is not None and accepted.data["key"] != rows_key
        if accepted is None:
            waiting = self.waiting_job
            if directory is None and waiting is not None and waiting.data.key == rows_key:
                directory = waiting.data
            elif directory is None:
                directory = self.data_store.job_directories.write(data)
            # The component's own defaults go under the job's parameters here, after the ID. Data with no sample, such
            # as a harness step, has no kind and takes none.
            kind = data.sample_kind
            self.waiting_job = TrainingJob(
                job_id,
                backend,
                start,
                directory,
                parameters if kind is None else deep_merge(self.component.facts.job_defaults(kind), parameters),
                scenario=self.scenario,
                request_id=None if request is None else request.id,
                component=self.scenario_component,
                previous_job_id=None if state.last_job is None else state.last_job.job_id,
                train_from_artifact_id=train_from if train_from is not None else train_from_artifact_id,
                model=self.scenario_model,
            )
            self.component.submit(self.waiting_job)
        elif other_rows and not (
            isinstance(request, TrainingRequest) and accepted.sample_count == request.trained_count
        ):
            raise ValueError(
                f"job {job_id} was accepted before with other samples, and Reef does not know which samples of the "
                "request it trains"
            )
        elif accepted.start != start:
            start, cancelled = accepted.start, train_from is None
            if cancelled:
                self.component.cancel(job_id)
        self.waiting_job = None
        isolated = request is not None and request.isolated
        running = RunningJob(job_id, start, train_from=train_from, isolated=isolated, cancelled=cancelled)
        submitted = replace(state, jobs=(*state.jobs, running))
        event: dict[str, Any] = {"job_id": job_id, "backend": backend, "event": "submitted"}
        return JobCommit(
            TrainingCommit(state=submitted.to_dict(), metrics={"training_job": event}, training_job_id=job_id),
            trains_whole_request=other_rows,
        )

    def job_status(self, job_id: str) -> JobStatus:
        """The component's status of ``job_id``; a job the component does not know has failed."""
        try:
            return self.component.status(job_id)
        except KeyError:
            return JobStatus(
                job_id, "failed", error=f"training component {self.component.facts.name!r} has no such job"
            )

    def poll(self, state: JobLoopState) -> JobCommit | None:
        """The next commit about a running job of ``state``, or ``None`` while every job runs with nothing new.

        For the first job with news, in the order of submission, the result is the publication of its next
        unpublished checkpoint (``publish``) while one exists, else its end once it ended (``end``). A job the
        component does not know ends as failed; a cancelled job publishes no checkpoint and ends as failed.
        """
        for job in state.jobs:
            status = self.job_status(job.job_id)
            # A cancelled job's checkpoints train from a start that the trainer left: they publish nothing.
            if not job.cancelled and len(status.checkpoints) > job.checkpoints_handled:
                return self.publish(state, job, status.checkpoints[job.checkpoints_handled])
            if status.state != "running":
                return self.end(state, job, status)
        return None

    def publish(self, state: JobLoopState, job: RunningJob, checkpoint: SavedCheckpoint) -> JobCommit:
        """The commit that publishes ``checkpoint``, the next unpublished one of ``job``, as an artifact.

        ``job`` is a running job of ``state``. The commit publishes the checkpoint's stored ``content`` by name
        (``Artifact.stored``), so this process reads no file of the checkpoint, and
        the scenario's activation rule decides whether it serves. A job that continues the training start moves it to
        ``checkpoint.path``; the commit of any other job names the job's start (``TrainingCommit.train_from``). The
        commit's metrics are the checkpoint's training metrics and ``training_job``. Raise ``ValueError`` when a
        training metric is named ``training_job``: a metric is never overwritten, and for a checkpoint whose files
        no training service stored.
        """
        if checkpoint.content is None:
            raise ValueError(
                f"checkpoint {job.job_id}:{checkpoint.step} names no stored content; the training service stores "
                "a checkpoint before control commits it"
            )
        if TRAINING_JOB_KEY in checkpoint.metrics:
            raise ValueError(f"checkpoint {job.job_id}:{checkpoint.step}'s training metrics name {TRAINING_JOB_KEY!r}")
        handled = replace(job, checkpoints_handled=job.checkpoints_handled + 1)
        published = replace(
            state,
            start=checkpoint.path if job.train_from is None else state.start,
            jobs=tuple(handled if running is job else running for running in state.jobs),
        )
        metrics = {
            **dict(checkpoint.metrics),
            TRAINING_JOB_KEY: {
                "job_id": job.job_id,
                "backend": self.component.facts.name,
                "event": "checkpoint",
                "step": checkpoint.step,
            },
        }
        return JobCommit(
            TrainingCommit(
                state=published.to_dict(),
                metrics=metrics,
                artifact=Artifact.stored(checkpoint.content),
                training_job_id=job.job_id,
                train_from=job.train_from,
                isolated=job.isolated,
            )
        )

    def end(self, state: JobLoopState, job: RunningJob, status: JobStatus) -> JobCommit:
        """The commit that records the end of ``job``, a running job of ``state`` whose ended ``status`` the
        component reported.

        The job leaves ``jobs``, its outcome becomes ``last_job``, and ``finished_jobs`` grows by
        one. Raise ``ValueError`` when ``status`` is still running.
        """
        if status.state == "running":
            raise ValueError("a running job has not ended")
        if job.cancelled:
            # The job trained from a start that the trainer left, so none of its work counts.
            error = "the training start changed while the job ran: control cancelled it"
            outcome = JobOutcome(job.job_id, self.component.facts.name, "failed", status.metrics, error)
        else:
            outcome = JobOutcome(job.job_id, self.component.facts.name, status.state, status.metrics, status.error)
        ended = replace(
            state,
            jobs=tuple(running for running in state.jobs if running is not job),
            finished_jobs=state.finished_jobs + 1,
            last_job=outcome,
        )
        event = {key: value for key, value in outcome.to_dict().items() if key != "metrics"}
        return JobCommit(
            TrainingCommit(
                state=ended.to_dict(),
                metrics={**status.metrics, "training_job": event},
                training_job_id=job.job_id,
            )
        )

    def cancel(self, state: JobLoopState) -> None:
        """Cancel every running job of ``state`` at the component."""
        for job in state.jobs:
            self.component.cancel(job.job_id)

    def started_from(self, state: JobLoopState, start: str) -> JobLoopState:
        """The state after the training start is set to ``start``, which the component imported of a snapshot.

        The running job that continues the start before is cancelled at the component and stays, marked
        ``cancelled``, until ``poll`` commits its end as failed; the next job that continues the start starts from
        ``start``. The jobs with their own start keep running, and the jobs that ended stay counted.

        When the component does not cancel the job, the error is logged and the job is marked all the same. The job
        then runs to its end, but its checkpoints publish nothing and its end is committed as failed. So the state
        never keeps a job that continues the start before, also when a record already names ``start``.
        """
        continuing = state.continuing_job
        if continuing is not None:
            try:
                self.component.cancel(continuing.job_id)
            except (ReefError, OSError):
                logger.exception("trainer %s: the component did not cancel job %s", self.scenario, continuing.job_id)
        # The cancelled job stays until the component reports its end, so its end is committed as any job's is.
        jobs = tuple(replace(job, cancelled=True) if job is continuing else job for job in state.jobs)
        return replace(state, start=start, jobs=jobs)
