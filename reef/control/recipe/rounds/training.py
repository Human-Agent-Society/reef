"""Where the training of a recipe run's ``train`` action stands (RFC #2370 §5).

A ``train`` action files a training request of the scenario, as ``POST /reef/train`` does. Its progress comes from
the scenario's commits (``committed_jobs``): the commit that submits a job names its request, each checkpoint
commit names the artifact that it published, and the commit of the job's end names its outcome. Control commits a
job's checkpoints before its end, so the end means that the newest checkpoint is committed. Before a job exists,
the request's item in the training request queue says whether the request waits or failed. The commits outlive the
queue items. The state that the commit of a job's end stores (``JobLoopState.last_job``) holds the metrics that the
training backend reported for the whole job; ``round_metrics`` says which of them a round reads.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from reef.control.scenario.scenario import Scenario
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer_types import committed_jobs
from reef.core.http.records import ROUND_REQUEST_PREFIX
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE, request_failure
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.commits import CommitRecord

TrainingState = Literal["queued", "running", "finished", "failed"]

#: The metric that maps each task of a task job to the rewards of its rollouts.
ROLLOUT_REWARDS = "rollout_rewards"


def round_request_id(run_id: str, key: str) -> str:
    """The ID of the training request of the ``train`` action ``key`` of the run ``run_id``. The run ID is unique, so
    the request ID is unique in the queue, and the prefix is one that a client may not use (``reserved_request_id``).
    """
    return f"{ROUND_REQUEST_PREFIX}{run_id}:{key}"


def round_metrics(metrics: Mapping[str, Any]) -> dict[str, JsonValue]:
    """The metrics of an ended job that a round reads: each metric that is one number, text or boolean, or null, and
    ``rollout_rewards``.

    Reef records a backend's metrics without reading them, and nothing limits their size. The other lists and objects
    are detail of the backend, such as the advantage of each sample or the token counts of each rollout; the
    scenario's commit history keeps them.
    """
    return {
        name: value
        for name, value in metrics.items()
        if name == ROLLOUT_REWARDS or value is None or isinstance(value, (str, int, float))
    }


def ended_job_metrics(records: Iterable[CommitRecord], job_id: str) -> dict[str, JsonValue]:
    """The ``round_metrics`` of the job ``job_id``, whose end is one of ``records``, the scenario's commits."""
    for record in reversed(tuple(records)):
        if record.training_job_id != job_id:
            continue
        state = record.algorithm_state
        if not isinstance(state, Mapping) or "last_job" not in state:
            continue
        ended = JobLoopState.from_dict(state).last_job
        if ended is not None and ended.job_id == job_id:
            return round_metrics(ended.metrics)
    raise ValueError(f"no commit records the end of the job {job_id!r}")


@dataclass(frozen=True)
class TrainingProgress:
    """Where one training request stands.

    Values: ``request_id`` is the non-empty ID of the request. ``state`` is:

    - ``queued`` while the request has no job;
    - ``running`` from the commit that submitted its newest job until the commit of that job's end;
    - ``finished`` once control committed that the newest job finished, after all its checkpoints;
    - ``failed`` when the request failed before it had a job, or control committed that the newest job failed,
      such as when a person cancelled it.

    ``job_id`` is the ID of the newest job of the request, or None before it has one. ``artifact_id`` is the artifact
    of the newest committed checkpoint of that job, or None while it has none: when ``state`` is ``finished``, the
    artifact of the job's last checkpoint, or None for a job that saved none. ``error`` says why the training failed exactly when ``state`` is ``failed``.
    ``metrics`` is the ``round_metrics`` of the job exactly when the job ended, in success or failure, and None before
    and for a request that failed without a job.

    Purpose: ``training_progress`` makes it; the ``train`` status route answers it, and the round loop waits on it
    (``RoundResume.done``).
    """

    request_id: str
    state: TrainingState
    job_id: str | None = None
    artifact_id: str | None = None
    error: str | None = None
    metrics: dict[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if (self.state == "failed") != (self.error is not None):
            raise ValueError("a training progress has an error exactly when it failed")
        if (self.ended and self.job_id is not None) != (self.metrics is not None):
            raise ValueError("a training progress has metrics exactly when its job ended")

    @property
    def ended(self) -> bool:
        """Whether the training ended, in success or failure."""
        return self.state in ("finished", "failed")

    def document(self) -> dict[str, JsonValue]:
        """The progress as the JSON object that the ``train`` status route answers."""
        return {
            "request_id": self.request_id,
            "state": self.state,
            "job_id": self.job_id,
            "artifact_id": self.artifact_id,
            "error": self.error,
            "metrics": self.metrics,
        }


def training_progress(
    current: Scenario, queue: WorkQueue, request_id: str, history: Sequence[CommitRecord] | None = None
) -> TrainingProgress | None:
    """The progress of the training request ``request_id`` of ``current``, or None when Reef keeps nothing of it.

    The newest job of the request decides once a commit submitted one; before that, the request's queue item.
    ``history`` holds the scenario's commits when the caller already read them, and None makes this call read them.
    The caller holds the scenario's lock.
    """
    records = current.store.history() if history is None else history
    jobs = [(job_id, job) for job_id, job in committed_jobs(records).items() if job.request_id == request_id]
    if jobs:
        job_id, job = jobs[-1]
        if job.outcome is None:
            return TrainingProgress(request_id, "running", job_id, job.artifact_id)
        metrics = ended_job_metrics(records, job_id)
        return TrainingProgress(request_id, job.outcome, job_id, job.artifact_id, job.error, metrics)
    item = queue.read(TRAINING_REQUESTS_QUEUE, request_id)
    if item is None or item.scenario != current.name:
        return None
    failure = request_failure(item)
    if failure is not None:
        return TrainingProgress(request_id, "failed", error=failure)
    return TrainingProgress(request_id, "queued")


def train_action_progress(
    current: Scenario, queue: WorkQueue, run_id: str, key: str, history: Sequence[CommitRecord] | None = None
) -> TrainingProgress | None:
    """The progress of the ``train`` action ``key`` of the run ``run_id``, or None when the run filed no such request,
    or Reef keeps nothing of it any more. ``history`` is that of ``training_progress``. The caller holds the
    scenario's lock."""
    return training_progress(current, queue, round_request_id(run_id, key), history)


__all__ = ["TrainingProgress", "round_request_id", "train_action_progress", "training_progress"]
