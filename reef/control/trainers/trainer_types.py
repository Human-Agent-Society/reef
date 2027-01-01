"""Data carriers and commit-history helpers for control trainers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from reef.core.components import WEIGHTS_COMPONENT
from reef.core.trainer_stores import TrainerStores
from reef.core.training_request import TrainingRequest
from reef.storage.scenario.commits import CommitHistoryError, CommitRecord
from reef.train.harness_backend.facts import HARNESS_COMPONENT
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import TrainingCommit


@dataclass(frozen=True)
class PendingTrainingResult:
    """A completed submission or job update awaiting its durable scenario commit.

    Values: ``result`` is TrainingCommit. ``request`` is the reserved training request for a submission, or for the
    skip of a failed request, and None for a polled job update. ``consumed_ids`` is what the commit consumes: empty
    without ``request``, else the ID of ``request`` and the ``consumed_sample_id`` of each sample that the submitted job
    trains. ``prepared_commit`` is None until Trainer.prepare_commit prepares the commit. When set,
    ``result.state`` is a mapping, ``prepared_commit.algorithm_state == result.state`` and
    ``prepared_commit.training_job_id == result.training_job_id``.
    Purpose: Trainer.poll_jobs and Trainer.submit_job make this phase. prepare_commit consumes the request once and
    records the snapshot, which a retry of the preparation returns. Trainer.settle_commit reads it only after scenario
    settlement and then clears the pending phase.
    """

    result: TrainingCommit
    request: TrainingRequest | None = None
    consumed_ids: frozenset[str] = frozenset()
    prepared_commit: PreparedCommit | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.result, TrainingCommit):
            raise TypeError("a pending result needs TrainingCommit")
        if self.request is None and self.consumed_ids:
            raise ValueError("only the commit of a request consumes")
        if self.request is not None and self.request.id not in self.consumed_ids:
            raise ValueError("the commit of a request consumes the request")
        if self.prepared_commit is not None:
            if not isinstance(self.result.state, Mapping):
                raise TypeError("a prepared training result needs a state mapping")
            if self.prepared_commit.algorithm_state != self.result.state:
                raise ValueError("prepared state must match the training result state")
            if self.prepared_commit.training_job_id != self.result.training_job_id:
                raise ValueError("prepared job ID must match the training result job ID")


def request_of(pending: TrainingRequest | PendingTrainingResult | None) -> TrainingRequest | None:
    """The request of what is on the way to a trainer's next commit (``TrainerJobsBase.pending_commit``), or None."""
    return pending.request if isinstance(pending, PendingTrainingResult) else pending


@dataclass(frozen=True)
class CommittedJob:
    """What a trainer's commits say of one of its jobs.

    Values: ``request_id`` is the non-empty ID of the training request whose data the job trained, or None
    for a job that an older Reef started without one. ``artifact_id`` is the non-empty ID of the artifact that the job's greatest committed step
    published, or None while the job published none. ``outcome`` is ``finished`` or ``failed`` once control
    committed the job's end, and None before: control commits each checkpoint of a job before its end, so a job with
    an outcome has its newest checkpoint committed. ``error`` is the non-empty error of a failed job, and None
    otherwise.

    Purpose: ``committed_jobs`` reads them from a trainer's commit records. A recipe round reads where its training
    stands (``reef.control.recipe.rounds.training``), and the scenario which request made an artifact.
    """

    request_id: str | None = None
    artifact_id: str | None = None
    outcome: Literal["finished", "failed"] | None = None
    error: str | None = None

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


def checkpoint_step(record: CommitRecord) -> int:
    """The step with both checkpoint and job evidence in a retained training commit."""
    event = (record.metrics or {}).get("training_job")
    step = event.get("step") if isinstance(event, Mapping) else None
    if (
        not record.trained_artifact
        or not record.training_job_id
        or not isinstance(event, Mapping)
        or event.get("job_id") != record.training_job_id
        or event.get("event") != "checkpoint"
        or not isinstance(step, int)
        or isinstance(step, bool)
        or step < 0
    ):
        raise CommitHistoryError(
            f"cannot recover checkpoint step of job {record.training_job_id} at commit {record.commit_number}"
        )
    return step


def committed_jobs(records: Iterable[CommitRecord]) -> dict[str, CommittedJob]:
    """The ``CommittedJob`` of each job that ``records`` name, by job ID. ``records`` are the training commits of one
    trainer in commit number order. A commit names its job's request in ``metrics["training_request"]``, a
    commit that saved a checkpoint names the artifact of its trainer's component, and the commit of a job's end
    names its outcome in ``metrics["training_job"]["event"]``."""
    jobs: dict[str, CommittedJob] = {}
    greatest: dict[str, int] = {}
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
        # The commit of a job's end names its outcome (``JobLoop.end``); the others name ``submitted`` or
        # ``checkpoint``.
        event = (record.metrics or {}).get("training_job")
        ended = event.get("event") if isinstance(event, Mapping) else None
        # Recipe rounds select the furthest checkpoint, even when a lower step became readable later.
        # Old commits without a step retain their original publication-order behavior.
        step = event.get("step") if isinstance(event, Mapping) else None
        if artifact_id and isinstance(step, int) and not isinstance(step, bool):
            if step <= greatest.get(job_id, -1):
                artifact_id = None
            else:
                greatest[job_id] = step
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
        )
    return jobs


__all__ = [
    "CommittedJob",
    "PendingTrainingResult",
    "committed_jobs",
    "job_component",
    "record_component",
]
