"""Typed report contracts: the schema of the feedback a harness sends.

A report is the second thing a harness sends Reef, after the inference it
refers to (``AgentRecord``); both live in ``core`` because the service
validates a report at ingress, the scenario binds its type, the recipe
declares it, and the samples classes rehydrate it — packages that do not depend
on each other. ``Report`` is the contract; ``ScoredRolloutReport`` is
the shared score-only vocabulary and ``TeacherContextReport`` the shared
vocabulary of the distilling recipes (a rollout and the text its teacher
sees); method-specific contracts live with their method packages.
``shared_report_type`` gives the one contract of a scenario whose components
declare several.
"""

from reef.core.compat import older_names
from reef.core.reports.any_component import AnyComponentReport, shared_report_type
from reef.core.reports.base import Report, ReportValidationError, validate_report_payload
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport

__all__ = [
    "AnyComponentReport",
    "Report",
    "ReportValidationError",
    "ScoredRolloutReport",
    "TeacherContextReport",
    "shared_report_type",
    "validate_report_payload",
]

#: The older names of the classes that this package exports (``reef.core.compat``).
__getattr__ = older_names(__name__, globals(), {"ReportBase": "Report"})
