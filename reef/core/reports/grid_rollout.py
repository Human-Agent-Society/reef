"""The report of one rollout in a sampling grid: its score, its coordinates, and the text its teacher may read.

A client samples a grid from one policy: ``group`` counts the questions of a sampling step and ``rollout`` counts
the attempts at one question. The coordinates let the samples class wait for the complete grid
(``reef.samples.grid``) and let the jobs class find the attempts at the same question, of which a correct one becomes
the demonstration for the others (``reef.train.jobs.grid``).
"""

from dataclasses import dataclass

from reef.core.reports.base import ReportValidationError
from reef.core.reports.teacher_context import TeacherContextReport

__all__ = ["GridRolloutReport"]


@dataclass(frozen=True, kw_only=True)
class GridRolloutReport(TeacherContextReport):
    """The report of one rollout: its score, its coordinates in the step's grid, and the environment's feedback.

    Values: the fields of ``TeacherContextReport``, of which ``score`` is the rollout's score and
    ``teacher_context`` the environment's feedback on the rollout, or empty; and ``step``, ``group`` and
    ``rollout``, three ints of at least 0 under the report's ``metadata``: the sampling step, the question in the
    step, and the attempt at the question. The report's references name the one model call of the rollout.
    Purpose: control parses each report with it and refuses one without the coordinates. ``GridGrouping`` places
    the report by them, and ``GridSamples`` copies them into the sample.
    """

    step: int
    group: int
    rollout: int

    def validate(self) -> None:
        if self.step < 0 or self.group < 0 or self.rollout < 0:
            raise ReportValidationError("step, group and rollout must be non-negative")
