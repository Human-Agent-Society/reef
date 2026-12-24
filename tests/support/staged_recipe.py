"""A recipe with stages, for tests of recipe configuration."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples

from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSpec


@dataclass(frozen=True)
class StagedRecipe(WeightTrainingRecipe):
    """A recipe that declares its stages; their config comes from the pipeline section."""

    _: KW_ONLY
    name: str = "staged"

    @classmethod
    def default_parameters(cls, algorithm_backend):
        return {kind: {"objective": "sft"} for kind in ("trajectory", "task")}

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(samples=ThresholdSamples, jobs=ThresholdJobData)
