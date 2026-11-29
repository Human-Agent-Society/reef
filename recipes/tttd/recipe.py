"""TTT-Discover backend recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from recipes.tttd.report import TTTDGroupedRolloutReport
from recipes.tttd.stages import TTTDJobData, TTTDSamples
from reef.core.job_data import SAMPLE_KINDS, SampleKind
from reef.core.reports import ReportBase
from reef.recipe.base import WeightTrainingRecipe
from reef.train.objectives import RecipeObjectives
from reef.train.pipeline import PipelineSpec


@dataclass(frozen=True, kw_only=True)
class TTTDRecipe(WeightTrainingRecipe):
    """TTT-Discover: one complete step grid, one optimizer step, on the adaptive-entropic objective.

    The recipe binds the objective, the step schedule, and the report
    contract. Its stages are ``TTTDSamples`` and ``TTTDJobData``. The
    deployment writes the step grid in ``pipeline.record2sample.config``;
    ``TTTDJobData`` reads it from ``TTTDSamples``.
    """

    name: str = "tttd"
    objectives: ClassVar[Mapping[str, RecipeObjectives]] = {
        "slime": RecipeObjectives(
            {"tttd": "recipes.tttd.slime:TttdObjective"}, {"tttd": "recipes.tttd.slime:TttdAlgorithm"}
        ),
        "tinker": RecipeObjectives(
            {"tttd": "recipes.tttd.tinker:TttdTinkerObjective"}, {"tttd": "recipes.tttd.tinker:TttdTinkerLoss"}
        ),
    }

    @property
    def report_type(self) -> type[ReportBase]:
        # One rollout addressed into its exact step grid; the record-to-sample
        # stage adds the check against the scenario's grid.
        return TTTDGroupedRolloutReport

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        return {kind: {"objective": "tttd"} for kind in SAMPLE_KINDS}

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(record2sample=TTTDSamples, sample2job=TTTDJobData)
