"""The report contract of a scenario that several components share."""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

from reef.core.reports.base import JSON_SCHEMA_DIALECT, Report, ReportValidationError

__all__ = ["AnyComponentReport", "any_component_report", "shared_report_type"]


class AnyComponentReport(Report):
    """A report contract that a payload meets when any of ``report_types`` parses it.

    Values: the class is a contract only, and no instance of it is made. ``report_types`` holds the contracts of
    the components, in order and without a repeat; ``any_component_report`` makes each subclass with its own.

    ``from_dict(payload)`` returns the report of the first of ``report_types`` that parses ``payload``. It raises
    ``ReportValidationError`` when none does; the message names each contract with its refusal.

    Purpose: the scenario factory binds it as the ingress contract of a scenario whose components declare
    different contracts (``reef.control.scenario.factory.scenario_report_type``). Each trainer parses with its own
    component's contract, so ingress refuses only a report that no component takes.
    """

    report_types: ClassVar[tuple[type[Report], ...]] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Report:
        refusals = []
        for report_type in cls.report_types:
            try:
                return report_type.from_dict(payload)
            except ReportValidationError as exc:
                refusals.append(f"{report_type.__name__}: {exc}")
        raise ReportValidationError("no component accepts this report: " + "; ".join(refusals))

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """The JSON Schema of the bodies that any of ``report_types`` takes: ``anyOf`` their schemas, without their
        ``$schema`` keys, and ``title`` the class name. With no ``report_types``, the schema takes no body."""
        schema: dict[str, Any] = {"$schema": JSON_SCHEMA_DIALECT, "title": cls.__name__}
        members = [
            {key: value for key, value in report_type.json_schema().items() if key != "$schema"}
            for report_type in cls.report_types
        ]
        if members:
            schema["anyOf"] = members
        else:
            schema["not"] = {}
        return schema


@functools.cache
def any_component_report(report_types: tuple[type[Report], ...]) -> type[Report]:
    """The contract a payload meets when any of ``report_types`` parses it, named after them. The same
    ``report_types`` give the same class at every call."""
    name = "AnyOf" + "".join(item.__name__ for item in report_types)
    return type(name, (AnyComponentReport,), {"report_types": report_types})


def shared_report_type(report_types: Iterable[type[Report] | None]) -> type[Report] | None:
    """The one report contract of a scenario whose components declare ``report_types``, in order.

    ``None`` entries declare no contract and are left out, and so is a repeat. The result is ``None`` when no
    contract is left, which keeps ingress open. It is the contract itself when one is left. Else it is the
    ``any_component_report`` of the contracts that are left.
    """
    declared: list[type[Report]] = []
    for report_type in report_types:
        if report_type is not None and report_type not in declared:
            declared.append(report_type)
    if not declared:
        return None
    if len(declared) == 1:
        return declared[0]
    # The cache hashes the report classes themselves. Each class is an instance of type.
    key: tuple[type, ...] = tuple(declared)
    return any_component_report(key)
