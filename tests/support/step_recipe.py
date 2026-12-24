"""A weight recipe whose reports form steps, for the tests of what every recipe class shares.

A step is ``groups_per_step`` groups of ``rollouts_per_group`` scored rollouts. It trains as one job when each place has
a report, and it is discarded when its rollouts come from more than one artifact. The recipe names the built-in
algorithm ``tttd``, which Slime and Tinker both have. ``tests.support.step_recipe:StepRecipe`` is the reference by
which a test loads it as a deployment does.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from reef.control.recipe.base import WeightTrainingRecipe
from reef.core.config import config_option
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from reef.samples.reports import GroupDecision, ReportGrouping, ReportSamples
from reef.train.jobs.base import Jobs


@dataclass(frozen=True)
class StepReport(ScoredRolloutReport):
    """One rollout's score and its place in its step."""

    score: float
    step: int
    group: int
    rollout: int


@dataclass(frozen=True)
class StepSettings(SampleAssemblySettings):
    groups_per_step: int = config_option(2, help="The groups of one step.")
    rollouts_per_group: int = config_option(3, help="The rollouts of one group.")


class StepGrouping(ReportGrouping):
    """One step is one group of reports, and a (group, rollout) pair is one slot of it."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.failed_steps: dict[int, list[str]] = {}

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        parsed: Any = context.parsed_report
        return parsed.step, (parsed.group, parsed.rollout)

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        if len(members) < self.size:
            return GroupDecision.INCOMPLETE
        artifacts = {member.ends[0].artifact_id for member in members} - {None}
        if len(artifacts) <= 1:
            return GroupDecision.READY
        self.failed_steps[int(str(key))] = sorted(str(artifact) for artifact in artifacts)
        return GroupDecision.DISCARD

    def status(self) -> Mapping[str, Any]:
        return {
            "failed_steps": [
                {"step": step, "artifact_ids": artifacts} for step, artifacts in sorted(self.failed_steps.items())
            ]
        }


class StepSamples(ReportSamples):
    """One rollout as one sample, whose ``group_id`` is its group; a step becomes ready as a whole."""

    settings_type: ClassVar[type[StepSettings]] = StepSettings
    settings: StepSettings
    exclusive_sources = True

    def make_grouping(self) -> StepGrouping:
        return StepGrouping(self.settings.groups_per_step * self.settings.rollouts_per_group)

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        parsed: Any = context.parsed_report
        sample = SampleAssembly(self.settings).build(context, context.require_score())
        return replace(sample, group_id=str(parsed.group))


class StepJobData(Jobs):
    """The samples of one step, as they come."""

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


@dataclass(frozen=True, kw_only=True)
class StepRecipe(WeightTrainingRecipe):
    __test__ = False

    name: str = "step"
    report = StepReport
    samples = StepSamples
    jobs = StepJobData
    algorithm = "tttd"
