"""Where the training of a recipe run's ``train`` action stands (RFC #2370 §5).

A ``train`` action files a training request of the scenario, as ``POST /reef/train`` does. Its progress comes from
three places that Reef keeps anyway: the request's item in the training request queue, the newest job of the
request in the jobs queue, and the scenario's commits, which name the artifact of each job's committed checkpoints
(``committed_jobs``). The queues keep an ended item for their retention time; the commits keep the artifact after
that.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from reef.control.recipe.round_store import ScenarioRounds
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.trainer_types import committed_jobs
from reef.core.http.records import RECIPE_CALL_PREFIX
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE, request_failure
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue
from reef.train.service.job_queue import scenario_jobs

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
    - ``running`` while its newest job runs, or after the job finished while control has not committed the
      checkpoint that the job saved;
    - ``finished`` when the newest job finished and control committed its checkpoints;
    - ``failed`` when the request or its newest job failed, or a person cancelled either.

    ``job_id`` is the ID of the newest job of the request, or None before it has one. ``artifact_id`` is the artifact
    of the newest committed checkpoint of that job, or None while it has none; a finished job that saved no
    checkpoint has none. ``error`` says why the training failed exactly when ``state`` is ``failed``.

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

    The newest job of the request decides once it has one; before that, the request's item. When the queues no
    longer keep either, a commit that names the request's artifact says that it finished. The caller holds the
    scenario's lock.
    """
    jobs = [job for job in scenario_jobs(queue, current.name) if request_of(job) == request_id]
    artifacts = {
        job_id: job.artifact_id
        for job_id, job in committed_jobs(current.store.history()).items()
        if job.request_id == request_id
    }
    if jobs:
        job = jobs[-1]
        job_id = str(job["id"])
        artifact_id = artifacts.get(job_id)
        if job["state"] == "failed":
            return TrainingProgress(request_id, "failed", job_id, artifact_id, str(job["error"] or "the job failed"))
        saved = isinstance(job["checkpoints"], list) and bool(job["checkpoints"])
        if job["state"] == "finished" and (artifact_id is not None or not saved):
            return TrainingProgress(request_id, "finished", job_id, artifact_id)
        return TrainingProgress(request_id, "running", job_id, artifact_id)
    item = queue.read(TRAINING_REQUESTS_QUEUE, request_id)
    if item is not None and item.scenario == current.name:
        failure = request_failure(item)
        if failure is not None:
            return TrainingProgress(request_id, "failed", error=failure)
        return TrainingProgress(request_id, "queued")
    finished = [(job_id, artifact_id) for job_id, artifact_id in artifacts.items() if artifact_id is not None]
    if finished:
        job_id, artifact_id = finished[-1]
        return TrainingProgress(request_id, "finished", job_id, artifact_id)
    return None


def train_action_progress(
    current: Scenario, queue: WorkQueue, rounds: ScenarioRounds, key: str
) -> TrainingProgress | None:
    """The progress of the ``train`` action ``key`` of the run of ``rounds``, or None when the run took no such
    action. A request of which Reef keeps nothing any more failed. The caller holds the scenario's lock."""
    action = rounds.action(key)
    if action is None or action.kind != "train":
        return None
    request_id = str(action.result["request_id"])
    progress = training_progress(current, queue, request_id)
    if progress is None:
        return TrainingProgress(request_id, "failed", error="Reef keeps nothing of this training request any more")
    return progress


def request_of(job: Mapping[str, JsonValue]) -> str | None:
    """The ID of the training request of ``job``, a job as ``job_json`` gives it, or None for an automatic job."""
    request = job["request"]
    if not isinstance(request, dict):
        return None
    request_id = request.get("id")
    return request_id if isinstance(request_id, str) else None


__all__ = ["TrainingProgress", "round_request_id", "train_action_progress", "training_progress"]
