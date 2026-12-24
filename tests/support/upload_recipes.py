"""The older recipe form of the upload tests: recipes that train uploaded trajectories without a request, and the
dispatcher of their scenarios. These helpers end with the recipe classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from tests.support import trajectory_uploads
from tests.support.fixed_recipe import FixedRecipe
from tests.support.recipe_stages import job_sized_stages
from tests.support.runtime_stubs import RecordedJob

from reef.artifact.backend import ArtifactBackend, DefaultStart
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.live_objects import LiveObjects
from reef.protocol.training.job_data import JobData
from reef.samples.base import NoSamples
from reef.train.jobs.base import Jobs


class UploadJobData(Jobs):
    accepts_trajectories = True

    def make_job_data(self, samples, data_id):
        return JobData(data_id, samples)


class RecordOnlyJobData(UploadJobData):
    accepts_trajectories = False


class RenderingSamples(NoSamples):
    """Renders an uploaded trajectory by marking it, and refuses one whose session is ``bad``."""

    def uploaded_sample(self, trajectory):
        if trajectory.trajectory["session_id"] == "bad":
            raise ValueError("it has no agent step")
        return trajectory.with_training(tokens=[1, 2], loss_mask=[1], rollout_log_probs=[])


@dataclass(frozen=True, kw_only=True)
class UploadRecipe(WeightTrainingRecipe):
    """A weight recipe whose stages are ``task_stage`` and ``batch_stage``, with two samples in a job.

    ``dispatcher_for`` gives its scenarios an ``UploadComponent``: the jobs go into ``batches``, and a new scenario
    starts from ``start``.
    """

    batch_stage: type[Jobs] = UploadJobData
    task_stage: type[NoSamples] = NoSamples
    batches: list[RecordedJob] = field(default_factory=list)
    #: The content of a new scenario's root snapshot.
    start: DefaultStart = field(default_factory=DefaultStart)

    def __post_init__(self) -> None:
        if self.pipeline_stages is None:
            # An uploaded trajectory is one sample, so two uploads make one job's data.
            stages = job_sized_stages(PipelineSpec(self.task_stage, self.batch_stage), job_samples=2)
            object.__setattr__(self, "pipeline_stages", stages)
        super().__post_init__()

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(NoSamples, UploadJobData)


def dispatcher_for(
    tmp_path: Path,
    recipe: Recipe | None = None,
    factory: ArtifactBackend | None = None,
    live: LiveObjects | None = None,
) -> Dispatcher:
    """``trajectory_uploads.dispatcher_for`` whose scenarios run ``recipe``, when it is given. Without ``live``, the scenarios of an
    ``UploadRecipe`` train on its ``UploadComponent``."""
    if live is None and isinstance(recipe, UploadRecipe):
        live = trajectory_uploads.upload_live(recipe.batches, recipe.start)
    recipes = None if recipe is None else FixedRecipe(recipe)
    return trajectory_uploads.dispatcher_for(tmp_path, factory, live, recipes=recipes)
