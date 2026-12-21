"""Concrete reports on the base class ``Report`` in ``reef.protocol.reports``.

A report is the second thing a harness sends Reef, after the inference it
refers to (``AgentRecord``). The shared reports live in ``core`` because the service
validates a report at ingress, the scenario binds its type, the recipe
declares it, and the samples classes rehydrate it — packages that do not depend
on each other. ``ScoredRolloutReport`` is the shared score-only vocabulary, ``TeacherContextReport`` the shared
vocabulary of distillation (a rollout and the text its teacher sees), and
``GridRolloutReport`` a teacher-context report with the rollout's place in a
sampling grid. ``TTTDGroupedRolloutReport`` is TTT-Discover's scored rollout with its place in a step's grid. A
report type of a recipe that is not built in lives with that recipe.
``shared_report_type`` gives the one contract of a scenario whose components
declare several.
"""

from reef.core.reports.any_component import AnyComponentReport, shared_report_type
from reef.core.reports.grid_rollout import GridRolloutReport
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.reports.tttd import TTTDGroupedRolloutReport

__all__ = [
    "AnyComponentReport",
    "GridRolloutReport",
    "ScoredRolloutReport",
    "TTTDGroupedRolloutReport",
    "TeacherContextReport",
    "shared_report_type",
]
