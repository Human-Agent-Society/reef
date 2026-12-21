"""Where the training of a recipe run's ``train`` action stands (RFC #2370 §5).

A ``train`` action files a training request of the scenario, as ``POST /reef/train`` does. Its progress comes from
the scenario's commits (``committed_jobs``): the commit that submits a job names its request, each checkpoint
commit names the artifact that it published, and the commit of the job's end names its outcome. Control commits a
job's checkpoints before its end, so the end means that the newest checkpoint is committed. Before a job exists,
the request's item in the training request queue says whether the request waits or failed. The commits outlive the
queue items.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from reef.control.recipe.round_store import ScenarioRounds
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.trainer_types import committed_jobs
from reef.core.http.records import RECIPE_CALL_PREFIX
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE, request_failure
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue

TrainingState = Literal["queued", "running", "finished", "failed"]


def round_request_id(run_id: str, key: str) -> str:
    """The ID of the training request of the ``train`` action ``key`` of the run ``run_id``. The run ID is unique, so
    the request ID is unique in the queue, and the prefix is one that a client may not use (``reserved_request_id``).
    """
    return f"{RECIPE_CALL_PREFIX}round:{run_id}:{key}"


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

    Purpose: ``training_progress`` makes it; the ``train`` status route answers it, and the round loop waits on it
    (``RoundResume.done``).
    """

    request_id: str
    state: TrainingState
    job_id: str | None = None
    artifact_id: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if (self.state == "failed") != (self.error is not None):
            raise ValueError("a training progress has an error exactly when it failed")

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
        }


def training_progress(current: Scenario, queue: WorkQueue, request_id: str) -> TrainingProgress | None:
    """The progress of the training request ``request_id`` of ``current``, or None when Reef keeps nothing of it.

    The newest job of the request decides once a commit submitted one; before that, the request's queue item. The
    caller holds the scenario's lock.
    """
    jobs = [
        (job_id, job)
        for job_id, job in committed_jobs(current.store.history()).items()
        if job.request_id == request_id
    ]
    if jobs:
        job_id, job = jobs[-1]
        if job.outcome == "failed":
            return TrainingProgress(request_id, "failed", job_id, job.artifact_id, job.error or "the job failed")
        if job.outcome == "finished":
            return TrainingProgress(request_id, "finished", job_id, job.artifact_id)
        return TrainingProgress(request_id, "running", job_id, job.artifact_id)
    item = queue.read(TRAINING_REQUESTS_QUEUE, request_id)
    if item is None or item.scenario != current.name:
        return None
    failure = request_failure(item)
    if failure is not None:
        return TrainingProgress(request_id, "failed", error=failure)
    return TrainingProgress(request_id, "queued")


def train_action_progress(
    current: Scenario, queue: WorkQueue, rounds: ScenarioRounds, key: str
) -> TrainingProgress | None:
    """The progress of the ``train`` action ``key`` of the run of ``rounds``, or None when the run took no such
    action. A reserved action whose request is not filed yet is queued; a filed request of which Reef keeps nothing
    any more failed. The caller holds the scenario's lock."""
    action = rounds.action(key)
    if action is None or action.kind != "train":
        return None
    # The request's ID follows from the run and the key, also while the action is reserved and has no result yet.
    request_id = round_request_id(rounds.run_id, key)
    progress = training_progress(current, queue, request_id)
    if progress is not None:
        return progress
    if action.result is None:
        # The key is reserved, and the call that reserved it has not filed the request yet.
        return TrainingProgress(request_id, "queued")
    return TrainingProgress(request_id, "failed", error="Reef keeps nothing of this training request any more")


__all__ = ["TrainingProgress", "round_request_id", "train_action_progress", "training_progress"]
