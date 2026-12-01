"""Samples: what a report becomes in TTT-Discover, one rollout as one sample, held until its step is complete.

The samples service calls ``make_sample`` once for each stored report, with the report and the model call that it
references. The sample is the rollout: the model call as a trajectory, with the report's score as its reward. Its
metadata holds the rollout's place in the grid: the step, the group and the rollout number.

A rollout does not train by itself. TTT-Discover compares the rollouts of one group with each other, and one
optimizer step trains one complete step of the search: ``groups_per_step`` groups of ``rollouts_per_group``
rollouts, which the policy of one artifact sampled. ``TTTDGrouping`` holds the samples of a step until every slot
of its grid has a report. It discards a complete step whose rollouts come from more than one artifact.

The deployment writes the grid one time, under ``recipe.samples`` (``TTTDSettings``). The job-data stage reads
the grid from this stage (``jobs.py``).
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self

from reef.core.config import config_option
from reef.samples import GroupDecision, ReportContext, ReportGrouping, ReportSamples
from reef.samples.assembly import SampleAssembly, SampleAssemblySettings
from reef.samples.context import PipelineContext
from reef.train.types import TrajectorySample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TTTDSettings(SampleAssemblySettings):
    """The settings of ``TTTDSamples``, which a deployment sets under ``recipe.samples``: the grid of one step.

    Values: ``groups_per_step`` is a positive int; ``rollouts_per_group`` is an int of at least two; the other keys
    are as in ``SampleAssemblySettings``. The constructor refuses other values.
    Purpose: ``TTTDSamples`` parses its config with it and reads it as ``self.settings``.
    """

    groups_per_step: int = config_option(8, help="The comparison groups in one step.")
    rollouts_per_group: int = config_option(
        64, help="The sibling rollouts in each group; at least two, since a group of one has no relative reward."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.groups_per_step <= 0:
            raise ValueError("groups_per_step must be positive")
        if self.rollouts_per_group < 2:
            raise ValueError("rollouts_per_group must be at least two")


class TTTDGrouping(ReportGrouping):
    """When the reports of a step train: one step is one group, and a (group, rollout) pair is one slot.

    Values: ``groups_per_step`` and ``rollouts_per_group`` are the grid of ``TTTDSettings``.
    ``failed_step_versions`` maps each discarded step to the artifacts that its rollouts came from.
    Purpose: ``TTTDSamples`` makes one for its base class, which calls ``placement`` for each report and ``decide``
    with the reports of one step. A slot keeps its first report; a later report of that slot ends without
    training.
    """

    def __init__(self, groups_per_step: int, rollouts_per_group: int) -> None:
        self.groups_per_step = groups_per_step
        self.rollouts_per_group = rollouts_per_group
        self.failed_step_versions: dict[int, tuple[str, ...]] = {}

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        parsed: Any = context.parsed_report
        return parsed.step, (parsed.group, parsed.rollout)

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        # 1. The barrier: a step trains only when each of its groups_per_step x rollouts_per_group slots has a
        #    report. A group with a part of its rollouts gives no valid relative reward.
        expected_count = self.groups_per_step * self.rollouts_per_group
        if len(members) != expected_count:
            return GroupDecision.INCOMPLETE
        # 2. One policy sampled the step. The rewards of rollouts from different artifacts are not comparable, so
        #    a step whose reports span artifacts is discarded as a whole.
        versions = {member.ends[0].artifact_id for member in members} - {None}
        if len(versions) <= 1:
            return GroupDecision.READY
        if not isinstance(key, int):
            raise TypeError(f"TTTD step key must be an integer, got {key!r}")
        step = key
        ordered_versions = tuple(sorted(versions))
        self.failed_step_versions[step] = ordered_versions
        logger.error(
            "TTTD step %d failed because its %d reports span artifacts %s",
            step,
            expected_count,
            list(ordered_versions),
        )
        return GroupDecision.DISCARD

    def status(self) -> Mapping[str, Any]:
        """The discarded steps, under ``failed_steps``, each with the artifacts that its rollouts came from."""
        return {
            "failed_steps": [
                {
                    "step": step,
                    "reason": "mixed_artifact_ids",
                    "artifact_ids": list(versions),
                }
                for step, versions in sorted(self.failed_step_versions.items())
            ]
        }


class TTTDSamples(ReportSamples):
    """TTT-Discover's samples stage: one rollout becomes one sample, and a complete step becomes ready as a whole.

    Values: the fields of ``ReportSamples``; ``settings`` is a ``TTTDSettings``, and ``groups_per_step`` and
    ``rollouts_per_group`` are its grid. The grouping is a ``TTTDGrouping`` of that grid. A report that ends owns
    its inference records.
    Purpose: ``TTTDRecipe.samples`` names it. ``make_sample`` returns the rollout as a trajectory sample with its
    grid coordinates and its artifact in the metadata ``tttd``. It raises ``ValueError`` for a report without the
    recipe's report type, and for a report that announces another grid than the scenario's. ``TTTDJobData`` reads
    the grid from this stage.

    The stage has a constructor of its own because its grouping needs the grid of the settings.
    """

    settings_type: ClassVar[type[TTTDSettings]] = TTTDSettings
    settings: TTTDSettings

    def __init__(self, context: PipelineContext, settings: TTTDSettings) -> None:
        super().__init__(
            context,
            TTTDGrouping(settings.groups_per_step, settings.rollouts_per_group),
            exclusive_sources=True,
        )
        self.settings = settings
        #: The comparison groups in one step.
        self.groups_per_step = settings.groups_per_step
        #: The sibling rollouts in each group.
        self.rollouts_per_group = settings.rollouts_per_group
        self.assembly = SampleAssembly(settings)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        return cls(context, cls.settings_type.parse(config, plugin_class=cls))

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        parsed: Any = context.parsed_report
        if parsed is None:
            raise ValueError("TTTD requires the recipe's report schema")
        # 1. The report announces its grid, which must be the scenario's grid: the barrier counts the slots of
        #    the scenario's grid.
        if parsed.groups_per_step != self.groups_per_step or parsed.rollouts_per_group != self.rollouts_per_group:
            raise ValueError(
                f"report announces a {parsed.groups_per_step}x{parsed.rollouts_per_group} grid; "
                f"this scenario trains on {self.groups_per_step}x{self.rollouts_per_group}"
            )
        # 2. The sample is the rollout: the model call that the report references, as a trajectory with the
        #    report's score as its reward. A report without a finite score is refused.
        sample = self.assembly.build(context, context.require_score())
        # 3. The sample keeps its place in the grid, from which the job-data stage lays the step out again, and
        #    the artifact that sampled it.
        return sample.with_metadata(
            tttd={
                "step": parsed.step,
                "group": parsed.group,
                "rollout": parsed.rollout,
                "artifact_id": context.ends[0].artifact_id,
            }
        )


__all__ = ["TTTDGrouping", "TTTDSamples", "TTTDSettings"]
