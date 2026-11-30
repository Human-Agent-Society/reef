"""Self-Distillation Policy Optimization recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from recipes.sdpo.report import SDPOReport
from recipes.sdpo.stages import SDPOJobData, SDPOSamples
from reef.core.job_data import SAMPLE_KINDS, SampleKind
from reef.core.reports import ReportBase
from reef.recipe.base import WeightTrainingRecipe
from reef.train.objectives import RecipeObjectives
from reef.train.pipeline import PipelineSpec


@dataclass(frozen=True, kw_only=True)
class SDPORecipe(WeightTrainingRecipe):
    """Self-Distillation Policy Optimization (arXiv:2601.20802) on Reef.

    The served model is its own teacher: it reads the question with a
    successful sibling's response, or the environment's feedback, and its
    next-token distributions over the student's on-policy response become the
    target of a per-token divergence. A step is a complete sampling grid,
    ``groups_per_step`` questions by ``rollouts_per_group`` attempts from one
    policy artifact; each report carries one rollout's receipt, its score and
    its coordinates, and the grid trains as one optimizer step once complete.

    The recipe binds the objective, the step schedule, and the report
    contract. Its stages are ``SDPOSamples`` and ``SDPOJobData``. A deployment
    sets the grid and the teacher's windows in ``recipe.samples``, and the
    choice of demonstration and feedback in ``recipe.jobs``. The training
    component renders the student and the teacher sequences with the model's
    chat template.

    The objective's options, such as the divergence, the top-K and the
    teacher's update rate, are the ``--sdpo-*`` flags of Slime; a deployment
    sets them in ``recipe.objective``.
    """

    name: str = "sdpo"
    objectives: ClassVar[Mapping[str, RecipeObjectives]] = {
        "slime": RecipeObjectives(
            {"sdpo": "recipes.sdpo.slime:SdpoObjective"}, {"sdpo": "recipes.sdpo.slime:SdpoAlgorithm"}
        ),
    }
    refused_sections: ClassVar[Mapping[str, str]] = {
        "optimization": "set the SDPO objective's options in recipe.objective"
    }

    @property
    def report_type(self) -> type[ReportBase]:
        return SDPOReport

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        return {kind: {"objective": "sdpo"} for kind in SAMPLE_KINDS}

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(record2sample=SDPOSamples, sample2job=SDPOJobData)
