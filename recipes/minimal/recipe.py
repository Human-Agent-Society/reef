"""The minimal weight recipe: fine-tune the served model on the agent runs that a client reports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.job_data import SampleKind
from reef.recipe import WeightTrainingRecipe
from reef.samples import ReportSamples
from reef.train.pipeline import PipelineSpec
from reef.train.sample2job import DistillJobData


@dataclass(frozen=True, kw_only=True)
class MinimalRecipe(WeightTrainingRecipe):
    """Fine-tune the served model on each agent run that a client reports.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``minimal``.
    Purpose: a deployment selects it as ``recipes.minimal.recipe:MinimalRecipe``. Each report becomes one trajectory
    sample of the run that it references, and each job trains the built-in ``sft`` objective. The objective does not
    read the report's score, so a client reports only the runs that the model should learn.
    """

    name: str = "minimal"

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(record2sample=ReportSamples, sample2job=DistillJobData)

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        return {"trajectory": {"objective": "sft"}}
