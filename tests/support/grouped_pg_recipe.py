"""Recipe stages that group reports by ``metadata.comparison_set``, and a weight recipe that only Slime trains. They end
with the recipe classes."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace

from tests.support.grouped_pg import PgAlgorithm

from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.trainers.pipeline import TrainingPipeline
from reef.protocol.records import AgentRecord
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from reef.samples.reports import GroupDecision, ReportGrouping, ReportSamples
from reef.train.jobs.base import Jobs


def comparison_set_id(report: AgentRecord) -> str | None:
    metadata = report.payload.get("metadata", {})
    set_id = metadata.get("comparison_set") if isinstance(metadata, Mapping) else None
    return set_id if isinstance(set_id, str) and set_id else None


class ComparisonSetGrouping(ReportGrouping):
    """Reports with one ``metadata.comparison_set`` form one group, ready at two members."""

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        return comparison_set_id(context.report), None

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        return GroupDecision.READY if len(members) >= 2 else GroupDecision.INCOMPLETE


class ComparisonSetSamples(ReportSamples):
    """One report as one sample in its comparison set (``ComparisonSetGrouping``)."""

    settings_type = SampleAssemblySettings
    settings: SampleAssemblySettings

    def make_grouping(self) -> ComparisonSetGrouping:
        return ComparisonSetGrouping()

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        set_id = comparison_set_id(context.report)
        if set_id is None:
            raise ValueError("grouped training requires metadata.comparison_set")
        return replace(SampleAssembly(self.settings).build(context, context.require_score()), group_id=set_id)


class GroupedPolicyJobData(Jobs):
    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


def grouped_policy_pipeline(
    context: PipelineContext, buffer_size: int | None = None, job_samples: int | None = None
) -> TrainingPipeline:
    """Reports grouped by ``metadata.comparison_set``, two to a group."""
    return TrainingPipeline(
        context,
        samples=ComparisonSetSamples(context),
        jobs=GroupedPolicyJobData(context, buffer_size, job_samples),
    )


@dataclass(frozen=True, kw_only=True)
class SlimeOnlyRecipe(WeightTrainingRecipe):
    """A weight recipe whose algorithm has a Slime class only: the test family ``pg``.

    Every cookbook recipe names a built-in algorithm, so the tests that need a recipe that some backend cannot train
    name this one, as ``tests.support.grouped_pg_recipe:SlimeOnlyRecipe``.
    """

    __test__ = False

    name: str = "slime_only"
    algorithm = PgAlgorithm
