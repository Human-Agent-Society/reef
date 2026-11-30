"""Shared test-only grouped-pg processor and training objective.

Group-relative pg is the shape a cookbook grouped method would register: a
processor that groups reports by ``metadata.comparison_set`` and an objective
that turns the resulting ``JobData`` into group-relative
advantages. Both live here rather than in ``reef`` because no bundled recipe
uses them — the grouping machinery they exercise (group keys, slots, the
``ReportGrouping.decide`` barrier, ``JobData`` through the trainer and the
runtime) IS production code, and these suites are what keep it pinned.

``GROUPED_PG_OBJECTIVE`` is the dotted ``module:Objective`` spelling the
resolver (``reef.train.slime_backend.objectives.resolve_objective``) accepts, so tests exercise
the same custom-objective path a reader's package would.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Hashable, Mapping
from dataclasses import replace
from typing import Any, Self

from reef.core.records_types import AgentRecord
from reef.core.trajectories import trajectory_reward
from reef.samples import GroupDecision, Record2Sample, ReportContext, ReportGrouping, ReportSamples
from reef.samples.assembly import SampleAssembly, SampleAssemblySettings
from reef.samples.context import PipelineContext
from reef.train.pipeline import TrainingPipeline
from reef.train.sample2job import Sample2Job, Sample2JobSettings
from reef.train.slime_backend.algorithm import SlimeAlgorithm
from reef.train.slime_backend.objectives import SlimeObjective
from reef.train.slime_backend.schedule import next_steps
from reef.train.slime_backend.signals import TrainingSignal
from reef.train.types import JobData, Sample, TrajectorySample, trajectory_groups

GROUPED_PG_OBJECTIVE = "tests.support.grouped_pg:GroupedPolicyObjective"
PG_FAMILY = "tests.support.grouped_pg:PgAlgorithm"


class PgAlgorithm(SlimeAlgorithm):
    """The ``pg`` family: Slime's ``policy_loss`` with one advantage for each sample."""

    loss_family = "pg"
    loss_type = "policy_loss"
    advantages = "required"

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        pass


class GroupedPolicyObjective(SlimeObjective):
    name = "test-grouped-pg"
    loss_family = "pg"
    rollout_unit = "comparison_set"

    def prepare(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        advantages: list[float] = []
        for comparison_set in trajectory_groups(batch):
            rewards = [trajectory_reward(sample) for sample in comparison_set]
            mean = sum(rewards) / len(rewards)
            std = (sum((reward - mean) ** 2 for reward in rewards) / len(rewards)) ** 0.5
            advantages.extend((reward - mean) / std if std else 0.0 for reward in rewards)
        steps = next_steps(state)
        normalized = tuple(advantages)
        return TrainingSignal("train", {"steps": steps}, {"advantages": normalized}, normalized)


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

    def __init__(self, context: PipelineContext, settings: SampleAssemblySettings | None = None) -> None:
        super().__init__(context, ComparisonSetGrouping())
        self.assembly = SampleAssembly(SampleAssemblySettings() if settings is None else settings)

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        return cls(context, SampleAssemblySettings.parse(config, plugin_class=cls))

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        set_id = comparison_set_id(context.report)
        if set_id is None:
            raise ValueError("grouped training requires metadata.comparison_set")
        return replace(self.assembly.build(context, context.require_score()), group_id=set_id)


class GroupedPolicyJobData(Sample2Job):
    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        record2sample: Record2Sample,
        environ: Mapping[str, str],
    ) -> Self:
        settings = Sample2JobSettings.parse(config, plugin_class=cls)
        return cls(context, settings.buffer_size, settings.job_samples)

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


def grouped_policy_pipeline(
    context: PipelineContext, buffer_size: int | None = None, job_samples: int | None = None
) -> TrainingPipeline:
    """Reports grouped by ``metadata.comparison_set``, two to a group."""
    return TrainingPipeline(
        context,
        record2sample=ComparisonSetSamples(context),
        sample2job=GroupedPolicyJobData(context, buffer_size, job_samples),
    )
