"""Self-Distillation Fine-Tuning recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from recipes.sdft.stages import SDFTSamples
from reef.core.job_data import SAMPLE_KINDS, SampleKind
from reef.core.reports import ReportBase, TeacherContextReport
from reef.recipe.base import WeightTrainingRecipe
from reef.train.objectives import RecipeObjectives
from reef.train.pipeline import PipelineSpec
from reef.train.sample2job import DistillJobData


@dataclass(frozen=True, kw_only=True)
class SDFTRecipe(WeightTrainingRecipe):
    """Self-Distillation Fine-Tuning (arXiv:2601.19897) on Reef.

    The served model is its own teacher: it reads the request with a
    demonstration added and its next-token distributions over the student's
    on-policy response become the target of a per-token KL. Each report
    carries one rollout's receipt and the demonstration as ``teacher_context``; with
    a Slime ``--global-batch-size`` of 1 a report trains as soon as it arrives.

    The recipe binds the objective, the step schedule, and the report
    contract. Its stages are ``SDFTSamples`` and ``DistillJobData``; the deployment's ``pipeline`` section gives their config.
    ``pipeline.record2sample.config`` takes ``max_teacher_tokens`` and
    ``context_template``; the training component renders the student and the
    teacher sequences with the model's chat template. A batch holds Slime's
    ``--global-batch-size`` of samples; each sample is its own DP
    unit.

    Objective settings such as the KL direction belong to the training
    backend; for Slime they are ``--sdft-*`` flags in ``training.options``.
    """

    name: str = "sdft"
    objectives: ClassVar[Mapping[str, RecipeObjectives]] = {
        "slime": RecipeObjectives(
            {"sdft": "recipes.sdft.slime:SdftObjective"}, {"sdft": "recipes.sdft.slime:SdftAlgorithm"}
        ),
    }
    refused_sections: ClassVar[Mapping[str, str]] = {
        "optimization": (
            "SDFT objective options are backend-owned; configure the Slime implementation with training.options"
        )
    }

    @property
    def report_type(self) -> type[ReportBase]:
        return TeacherContextReport

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        return {kind: {"objective": "sdft"} for kind in SAMPLE_KINDS}

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(record2sample=SDFTSamples, sample2job=DistillJobData)
