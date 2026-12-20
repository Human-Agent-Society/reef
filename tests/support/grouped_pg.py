"""Shared test-only grouped-pg processor and training algorithm.

Group-relative pg is the shape a cookbook grouped method would register: a
processor that groups reports by ``metadata.comparison_set`` and an algorithm
that turns the resulting ``JobData`` into group-relative
advantages. Both live here rather than in ``reef`` because no bundled recipe
uses them — the grouping machinery they exercise (group keys, slots, the
``ReportGrouping.decide`` barrier, ``JobData`` through the trainer and the
runtime) IS production code, and these suites are what keep it pinned.

``GROUPED_PG_OBJECTIVE`` is the dotted ``module:Class`` spelling the
resolver (``reef.train.slime_backend.objectives.resolve_objective``) accepts, so tests exercise
the same by-reference path a reader's package would.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Self

from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.records import AgentRecord
from reef.protocol.training.job_data import JobData, Sample, TrajectorySample, trajectory_groups
from reef.samples import GroupDecision, ReportContext, ReportGrouping, ReportSamples, Samples
from reef.samples.context import PipelineContext
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.train.jobs import Jobs, JobsSettings
from reef.train.objectives import TrainingSignal
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.schedule import next_steps

GROUPED_PG_OBJECTIVE = "tests.support.grouped_pg:GroupedPolicyObjective"
PG_FAMILY = "tests.support.grouped_pg:PgAlgorithm"


class PgAlgorithm(SlimeAlgorithm):
    """The ``pg`` family: Slime's ``policy_loss`` with one advantage for each sample."""

    loss_family = "pg"
    loss_type = "policy_loss"
    advantages = "required"

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        pass


class GroupedPolicyObjective(PgAlgorithm):
    """Group-relative advantages on the ``pg`` family: another name for the loss of its base."""

    name = "test-grouped-pg"
    rollout_unit = "comparison_set"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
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
    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        samples: Samples,
        environ: Mapping[str, str],
    ) -> Self:
        settings = JobsSettings.parse(config, plugin_class=cls)
        return cls(context, settings.buffer_size, settings.job_samples)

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
    name this one, as ``tests.support.grouped_pg:SlimeOnlyRecipe``.
    """

    __test__ = False

    name: str = "slime_only"
    algorithm = PgAlgorithm
