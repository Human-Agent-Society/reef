"""The minimal weight recipe: fine-tune the served model on the agent runs that pass the client's check."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from reef.core.config import config_option
from reef.core.job_data import Sample, SampleKind
from reef.core.plugins import PluginSettings
from reef.core.reports import ReportBase
from reef.recipe import WeightTrainingRecipe
from reef.samples import ReportContext, ReportSamples, SkippedReport
from reef.samples.context import PipelineContext
from reef.train.pipeline import PipelineSpec
from reef.train.sample2job import DistillJobData


# control: what a client reports. Control parses each report with this type, and refuses one that does not parse.
@dataclass(frozen=True)
class RunReport(ReportBase):
    """The report of one agent run.

    Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
    Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
    """

    score: float


@dataclass(frozen=True)
class PassedRunsSettings(PluginSettings):
    """The config of ``PassedRuns``, under ``recipe.samples``: the lowest score that trains."""

    min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")


# samples: what a report becomes. The samples service calls make_sample once for each report.
class PassedRuns(ReportSamples):
    """Each run whose score is at least ``min_score`` becomes one trajectory sample: every reply of the served model
    in the run. A run with a lower score trains nothing."""

    def __init__(self, context: PipelineContext, settings: PassedRunsSettings) -> None:
        super().__init__(context)
        self.min_score = settings.min_score

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        return cls(context, PassedRunsSettings.parse(config, plugin_class=cls))

    def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
        if context.score is None or context.score < self.min_score:
            return SkippedReport(f"the score {context.score} is below min_score {self.min_score}")
        return super().make_sample(context)


# The recipe class names what each service uses.
@dataclass(frozen=True, kw_only=True)
class MinimalRecipe(WeightTrainingRecipe):
    """Fine-tune the served model on each agent run that passes the client's check.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``minimal``.
    Purpose: a deployment selects it as ``recipes.minimal.recipe:MinimalRecipe``. A client reports every run with
    the score of its check (``RunReport``). Each run that scores at least ``min_score`` becomes one trajectory sample
    (``PassedRuns``), and each job trains the built-in ``sft`` objective on its samples.
    """

    name: str = "minimal"

    @property
    def report_type(self) -> type[ReportBase]:
        # control: the type of each report.
        return RunReport

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        # samples: the class that makes the samples. control: the class that makes each job's data, here the default.
        return PipelineSpec(record2sample=PassedRuns, sample2job=DistillJobData)

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        # training: the objective of each job, here the built-in sft.
        return {"trajectory": {"objective": "sft"}}
