"""Data carriers and commit-history helpers for control trainers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from reef.core.components import WEIGHTS_COMPONENT
from reef.core.trainer_stores import TrainerStores
from reef.protocol.training.job_data import JobData
from reef.samples.generated_tasks.training import task_sample_prefix
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import consumed_sample_id
from reef.train.harness_backend.facts import HARNESS_COMPONENT
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import TrainingCommit


@dataclass(frozen=True)
class JobDataReservation:
    """Job data held while submission runs outside the trainer lock.

    Values: ``data`` is JobData. ``consumed_ids`` is None while the pipeline holds the reservation. Otherwise,
    ``data.request`` exists and ``consumed_ids == frozenset({data.request.id})``: a failed request released
    its samples and consumed only that request.
    Purpose: Trainer.reserve_job_data makes this phase; submit_job replaces it with PendingTrainingResult once
    submission or request skipping returns. It contains no training result or prepared commit.
    """

    data: JobData
    consumed_ids: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.data, JobData):
            raise TypeError("a reservation needs JobData")
        if self.consumed_ids is not None and (
            not isinstance(self.consumed_ids, frozenset)
            or self.data.request is None
            or self.consumed_ids != frozenset({self.data.request.id})
        ):
            raise ValueError("consumed_ids must name only the reserved request, or be None")

    @property
    def data_id(self) -> str:
        """The ID of the reserved data."""
        return self.data.data_id


@dataclass(frozen=True)
class PendingTrainingResult:
    """A completed submission or job update awaiting its durable scenario commit.

    Values: ``result`` is TrainingCommit. ``data`` is the reserved JobData for a submission or None for a polled
    job update. ``consumed_ids`` is None,
    or ``data.request`` exists and ``consumed_ids == frozenset({data.request.id})`` for a skipped request.
    ``prepared_commit`` is None until Trainer.prepare_commit prepares the commit. When set,
    ``result.state`` is a mapping, ``prepared_commit.algorithm_state == result.state`` and
    ``prepared_commit.training_job_id == result.training_job_id``.
    Purpose: Trainer.poll_jobs and Trainer.submit_job make this phase. prepare_commit acknowledges its data once and records the snapshot,
    which a retry of the preparation returns. Trainer.settle_commit reads it only after scenario settlement and then clears
    the pending phase.
    """

    data: JobData | None
    result: TrainingCommit
    consumed_ids: frozenset[str] | None = None
    prepared_commit: PreparedCommit | None = None

    def __post_init__(self) -> None:
        if self.data is not None and not isinstance(self.data, JobData):
            raise TypeError("data must be JobData or None")
        if not isinstance(self.result, TrainingCommit):
            raise TypeError("a pending result needs TrainingCommit")
        if self.consumed_ids is not None and (
            self.data is None
            or not isinstance(self.consumed_ids, frozenset)
            or self.data.request is None
            or self.consumed_ids != frozenset({self.data.request.id})
        ):
            raise ValueError("consumed_ids must name only the reserved request, or be None")
        if self.prepared_commit is not None:
            if not isinstance(self.result.state, Mapping):
                raise TypeError("a prepared training result needs a state mapping")
            if self.prepared_commit.algorithm_state != self.result.state:
                raise ValueError("prepared state must match the training result state")
            if self.prepared_commit.training_job_id != self.result.training_job_id:
                raise ValueError("prepared job ID must match the training result job ID")

    @property
    def data_id(self) -> str | None:
        """The ID of the submission's data, or None for a polled job update."""
        return None if self.data is None else self.data.data_id


@dataclass(frozen=True)
class CommittedJob:
    """What a trainer's commits say of one of its jobs.

    Values: ``request_id`` is the non-empty ID of the training request whose data the job trained, or None for an
    automatic job. ``artifact_id`` is the non-empty ID of the artifact that the job's newest committed checkpoint
    published, or None while the job published none. ``outcome`` is ``finished`` or ``failed`` once control
    committed the job's end, and None before: control commits each checkpoint of a job before its end, so a job with
    an outcome has its newest checkpoint committed. ``error`` is the non-empty error of a failed job, and None
    otherwise. ``generated_tasks`` contains the non-empty task names of the generated samples the submission
    consumed, without their pool use indices. It is empty for
    other samples or when no submission is available.

    Purpose: ``committed_jobs`` reads them from a trainer's commit records; the trainer gives the recipe the values of
    a job with the job's end (``JobEnded``), and a recipe round reads where its training stands
    (``reef.control.recipe.rounds.training``).
    """

    request_id: str | None = None
    artifact_id: str | None = None
    outcome: Literal["finished", "failed"] | None = None
    error: str | None = None
    generated_tasks: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for value in (self.request_id, self.artifact_id):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError("job request and artifact IDs must be non-empty strings or None")
        if self.outcome not in (None, "finished", "failed"):
            raise ValueError("a committed job outcome must be finished, failed or None")
        if self.outcome == "failed":
            if not isinstance(self.error, str) or not self.error:
                raise ValueError("a failed job needs a non-empty error")
        elif self.error is not None:
            raise ValueError("only a failed job has an error")
        if not isinstance(self.generated_tasks, frozenset) or any(
            not isinstance(name, str) or not name for name in self.generated_tasks
        ):
            raise ValueError("generated tasks must be a frozenset of non-empty names")


def job_component(record: CommitRecord) -> str | None:
    """The component of the job that the training commit ``record`` reports, by the backend that ran it: ``harness``
    for the harness backend, ``weights`` for a training backend. None for a commit that reports no job, such as the
    skip row of a failed request."""
    job = (record.metrics or {}).get("training_job")
    backend = job.get("backend") if isinstance(job, Mapping) else None
    if record.operation != "training" or backend is None:
        return None
    return HARNESS_COMPONENT if backend == HARNESS_COMPONENT else WEIGHTS_COMPONENT


def record_component(record: CommitRecord, stores: TrainerStores) -> str | None:
    """The component whose trainer ``record`` belongs to, in a scenario of several components: the one that it names,
    else the one of its job (``job_component``), else the owner of the unnamed commits, which is None while it is unknown.
    """
    return record.component or job_component(record) or stores.owner


def owns_record(record: CommitRecord, component: str, names: Sequence[str], stores: TrainerStores | None) -> bool:
    """Whether the training commit or the training start ``record`` belongs to the trainer of ``component`` in a scenario
    that serves the components ``names``. ``stores`` is the scenario's ``TrainerStores``, None in a scenario of one
    component, where a record without a component is the only trainer's."""
    if stores is not None and component in names:
        return record_component(record, stores) == component
    return record.component is None or (record.operation == "sync" and record.component == component)


def committed_jobs(
    records: Iterable[CommitRecord], earlier: Mapping[str, CommittedJob] | None = None
) -> dict[str, CommittedJob]:
    """The ``CommittedJob`` of each job that ``records`` name, by job ID. ``records`` are the training commits of one
    trainer in commit number order. A commit names its job's request in ``metrics["training_request"]``, a
    commit that saved a checkpoint names the artifact of its trainer's component, and the commit of a job's end
    names its outcome in ``metrics["training_job"]["event"]``. ``earlier`` is the result for the trainer's commits
    before ``records``, which the call does not change: the result is then that of all these commits."""
    jobs: dict[str, CommittedJob] = {} if earlier is None else dict(earlier)
    for record in records:
        job_id = record.training_job_id
        if job_id is None:
            continue
        known = jobs.get(job_id, CommittedJob())
        request = (record.metrics or {}).get("training_request")
        request_id = request.get("id") if isinstance(request, Mapping) else None
        artifact_ids = record.artifact_ids if record.checkpoint else None
        artifact_id = None
        if artifact_ids:
            # A commit that names no component can still name the artifact of each one.
            made = record.component or job_component(record)
            artifact_id = artifact_ids.get(made or "") or next(iter(artifact_ids.values()))
        tasks = known.generated_tasks
        if record.consumed_ids and not tasks:
            prefix = consumed_sample_id(task_sample_prefix(record.scenario, record.component or ""))
            tasks = frozenset(
                item.removeprefix(prefix).partition("@")[0] for item in record.consumed_ids if item.startswith(prefix)
            )
        # The commit of a job's end names its outcome (``JobLoop.end``); the others name ``submitted`` or
        # ``checkpoint``.
        event = (record.metrics or {}).get("training_job")
        ended = event.get("event") if isinstance(event, Mapping) else None
        outcome: Literal["finished", "failed"] | None = known.outcome
        error = known.error
        if ended == "finished":
            outcome, error = "finished", None
        elif ended == "failed":
            failure = event.get("error") if isinstance(event, Mapping) else None
            outcome, error = "failed", str(failure) if failure else "the job failed"
        jobs[job_id] = CommittedJob(
            request_id if isinstance(request_id, str) and request_id else known.request_id,
            artifact_id or known.artifact_id,
            outcome,
            error,
            tasks,
        )
    return jobs


__all__ = [
    "CommittedJob",
    "JobDataReservation",
    "PendingTrainingResult",
    "committed_jobs",
    "job_component",
    "record_component",
]
