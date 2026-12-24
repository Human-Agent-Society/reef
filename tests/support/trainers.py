"""Trainers for tests: the trainer of a recipe."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tests.support.stored_checkpoints import store_checkpoints

from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import read_trainer_spec
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.builder import build_trainer
from reef.control.trainers.trainer import Trainer
from reef.control.training_requests import ScenarioTrainingRequests
from reef.storage.data.tasks import TaskStorage
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import TrainerSamples
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.job_values import ComponentArtifacts


def recipe_trainer(
    recipe: Recipe,
    live: LiveObjects,
    scenario: str,
    records: RecordStore,
    *,
    algorithm_state: Mapping[str, Any] | None = None,
    task_storage: TaskStorage | None = None,
    artifacts: ComponentArtifacts | None = None,
    samples: TrainerSamples | None = None,
    root: ScenarioRoot | None = None,
) -> Trainer:
    """The trainer that the scenario factory builds for ``recipe``, which is not a composite, on the objects of
    ``live``. Its job component runs the jobs on the trainer's own thread, so it stores its own checkpoints
    (``store_checkpoints``)."""
    spec = read_trainer_spec(recipe, live)
    if spec.job_component is not None:
        store_checkpoints(spec.job_component, scenario, root)
    return build_trainer(
        spec,
        scenario,
        records,
        algorithm_state=algorithm_state,
        task_storage=task_storage,
        artifacts=artifacts,
        samples=samples,
        root=root,
    )


def give_requests(training_requests: ScenarioTrainingRequests, trainer: Trainer) -> None:
    """Give ``trainer`` the queued requests that it did not consume, and finish the items of those that it consumed,
    as ``Scenario.refresh_requests`` does for the trainers of a scenario."""
    queued = training_requests.queued()
    consumed = trainer.consumed_among(request.id for request in queued)
    training_requests.settle(consumed)
    pending = tuple(request for request in queued if request.id not in consumed)
    trainer.queue_requests(pending, training_requests.failures())
