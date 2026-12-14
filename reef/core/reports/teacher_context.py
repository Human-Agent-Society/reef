"""The report contract of distillation and SFT: one rollout and the text its teacher sees."""

from dataclasses import dataclass

from reef.core.reports.base import Report

__all__ = ["TeacherContextReport"]


@dataclass(frozen=True)
class TeacherContextReport(Report):
    """One recorded request and the privileged text added to its teacher prompt.

    The distillation algorithms make a teacher score the student's own sample,
    and ``teacher_context`` is what the teacher reads beyond the student's request:
    for SDFT a demonstration of the response, for SDPO the environment
    feedback the rollout produced (``GridRolloutReport``). On-policy distillation from a separate
    teacher reads no privileged text and leaves it empty. SFT trains on the
    demonstration itself, unless it is configured to train on the recorded
    response. ``score`` is optional metadata a
    harness may record beside the teacher context; the recipes distil the teacher
    and never train on it.
    """

    teacher_context: str = ""
    score: float | None = None
