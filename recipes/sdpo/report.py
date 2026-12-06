"""Control: what a client reports to SDPO, one scored attempt and its place in the sampling step.

Control parses each ``POST /reef/report`` body with ``SDPOReport`` before it stores the report. A body that does
not parse gets 400, and the message names the field. The samples service reads the stored reports of one step
together (``samples.py``).

SDPO samples each question several times from one policy. A step is a grid: ``group`` counts the questions and
``rollout`` counts the attempts at one question. The coordinates let the recipe find the attempts at the same
question, of which a correct one becomes the demonstration for the others (``jobs.py``).
"""

from dataclasses import dataclass

from reef.core.reports import ReportValidationError, TeacherContextReport


@dataclass(frozen=True, kw_only=True)
class SDPOReport(TeacherContextReport):
    """The report of one attempt: its score, its coordinates in the step's grid, and the environment's feedback.

    Values: the fields of ``TeacherContextReport``, of which ``score`` is the attempt's score and
    ``teacher_context`` the environment's feedback on the attempt, or empty; and ``step``, ``group`` and
    ``rollout``, three ints of at least 0 under the report's ``metadata``: the sampling step, the question in the
    step, and the attempt at the question. The report's references name the one model call of the attempt.
    Purpose: control parses each report with it and refuses one without the coordinates. ``SDPOGrouping`` places
    the report by them, and ``SDPOSamples`` copies them into the sample.
    """

    step: int
    group: int
    rollout: int

    def validate(self) -> None:
        if self.step < 0 or self.group < 0 or self.rollout < 0:
            raise ReportValidationError("SDPO step, group and rollout must be non-negative")


__all__ = ["SDPOReport"]
