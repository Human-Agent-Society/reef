"""Concrete reports and plugin resolution for the base class in ``reef.protocol.reports``.

A report is the second thing a harness sends Reef, after the inference it
refers to (``AgentRecord``); both live in ``core`` because the service
validates a report at ingress, the scenario binds its type, the recipe
declares it, and the samples classes rehydrate it — packages that do not depend
on each other. ``Report`` is the contract; ``ScoredRolloutReport`` is
the shared score-only vocabulary, ``TeacherContextReport`` the shared
vocabulary of distillation (a rollout and the text its teacher sees), and
``GridRolloutReport`` a teacher-context report with the rollout's place in a
sampling grid; method-specific contracts live with their method packages.
``shared_report_type`` gives the one contract of a scenario whose components
declare several.
"""

from reef.core.reports.any_component import AnyComponentReport, shared_report_type
from reef.core.reports.base import Report, ReportValidationError, report_class_for, validate_report_payload
from reef.core.reports.grid_rollout import GridRolloutReport
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport

__all__ = [
    "AnyComponentReport",
    "GridRolloutReport",
    "Report",
    "ReportValidationError",
    "ScoredRolloutReport",
    "TeacherContextReport",
    "report_class_for",
    "shared_report_type",
    "validate_report_payload",
]
