"""Control: what a client reports to TTT-Discover, one rollout's score and its place in the step's grid.

Control parses each ``POST /reef/report`` body with this type before it stores the report. A body that does not
parse gets 400, and the message names the field.

One step of TTT-Discover is a grid: ``groups_per_step`` comparison groups, each of ``rollouts_per_group`` sibling
rollouts. A report gives one rollout: its score, the step, and its group and rollout numbers in the grid. It also
announces the size of the grid. Control checks that the coordinates fit the announced grid. The samples service
checks that the announced grid is the grid of the scenario (``reef.samples.tttd``).
"""

from dataclasses import dataclass

from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.protocol.reports import ReportValidationError

__all__ = ["TTTDGroupedRolloutReport"]


@dataclass(frozen=True)
class TTTDGroupedRolloutReport(ScoredRolloutReport):
    """The report of one rollout of a TTT-Discover step.

    Values: ``score`` is the report's top-level ``score``, a finite number. The other fields are keys of the
    report's ``metadata``. ``step`` is at least 0, ``groups_per_step`` at least 1 and ``rollouts_per_group`` at
    least 2. ``group`` is from 0 to ``groups_per_step`` - 1, and ``rollout`` from 0 to ``rollouts_per_group`` - 1.
    ``algorithm`` is ``tttd`` or ``ttt-discover``. ``comparison_set`` is ``tttd-step-<step>-group-<group>``; a
    report that leaves it out gets that value. ``validate`` refuses other values.
    Purpose: a recipe names it, and so does ``register_set`` of a round. Control parses each report with it, and
    ``TTTDSamples`` reads the parsed value.
    """

    score: float
    step: int
    group: int
    rollout: int
    groups_per_step: int
    rollouts_per_group: int
    algorithm: str = "tttd"
    comparison_set: str = ""

    def __post_init__(self) -> None:
        if not self.comparison_set:
            object.__setattr__(self, "comparison_set", f"tttd-step-{self.step}-group-{self.group}")
        super().__post_init__()

    def validate(self) -> None:
        if self.algorithm not in ("tttd", "ttt-discover"):
            raise ReportValidationError("metadata.algorithm must be 'tttd' or 'ttt-discover'")
        if self.step < 0 or self.groups_per_step < 1 or self.rollouts_per_group < 2:
            raise ReportValidationError(
                "metadata grid requires step >= 0, groups_per_step >= 1, rollouts_per_group >= 2"
            )
        if not 0 <= self.group < self.groups_per_step:
            raise ReportValidationError("metadata.group must sit inside metadata.groups_per_step")
        if not 0 <= self.rollout < self.rollouts_per_group:
            raise ReportValidationError("metadata.rollout must sit inside metadata.rollouts_per_group")
        if self.comparison_set != f"tttd-step-{self.step}-group-{self.group}":
            raise ReportValidationError("metadata.comparison_set must echo the coordinates")
