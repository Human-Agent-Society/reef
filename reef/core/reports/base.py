"""Resolve a configured report class and preserve the original report imports."""

from reef.core.plugins import import_plugin_class
from reef.protocol.reports import (
    JSON_SCHEMA_DIALECT,
    JSON_SCHEMA_TYPES,
    Report,
    ReportValidationError,
    validate_report_payload,
)

__all__ = [
    "JSON_SCHEMA_DIALECT",
    "JSON_SCHEMA_TYPES",
    "Report",
    "ReportValidationError",
    "report_class_for",
    "validate_report_payload",
]


def report_class_for(reference: str) -> type[Report]:
    """The ``Report`` subclass that ``reference``, a ``package.module:ClassName``, names.

    Raise ``PluginConfigError`` when ``reference`` has another form, when the class does not import, or when it is
    not a concrete ``Report`` subclass (``import_plugin_class``).
    """
    return import_plugin_class(reference, Report, setting="report")
