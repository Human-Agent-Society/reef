"""The base contract and wire codec for typed reports.

A report type declares its fields. Annotate them and the base class derives
everything else — parsing, per-field validation with messages that name the
broken field, and the wire body. Cross-field rules go in an optional
:meth:`Report.validate` hook, which runs on both parse and construction.

The declaration is shared by every party that touches the wire:

- Producers build the exact report body with :meth:`Report.to_dict`.
- The service parses a recipe's declared type before durable storage.
- Clients read its JSON Schema (:meth:`Report.json_schema`) in ``GET /reef/scenarios/{scenario}/contract``.
- Samples classes receive the parsed instance through their report context and
  rehydrate the same type during durable replay.

The report type is a floor, not a ceiling: parsing validates declared fields
and ignores everything else, so producers may attach extra ``feedback`` and
``metadata`` keys freely. Shared concrete contracts live in this package;
methods declare specialized contracts in their own package.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import inspect
import math
import types
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.errors import ConfigError, ReefError

__all__ = [
    "Report",
    "ReportValidationError",
    "report_class_for",
]

_MISSING = object()

#: The JSON Schema dialect of ``Report.json_schema``.
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
#: The JSON Schema type of each normalized report annotation (``_report_annotation``).
JSON_SCHEMA_TYPES: dict[type, str] = {float: "number", int: "integer", str: "string", bool: "boolean", dict: "object"}


class ReportValidationError(ReefError):
    """A report violates its schema or reference contract.

    The message names the offending field and rule, because it travels to
    the HTTP 400 body at ingress and explicit failures during record replay.
    """


def validate_report_payload(payload: Mapping[str, Any]) -> None:
    """Reject removed eligibility controls and malformed optional scores."""
    metadata = payload.get("metadata")
    training = metadata.get("training") if isinstance(metadata, Mapping) else None
    if isinstance(training, Mapping) and "eligible" in training:
        raise ReportValidationError("metadata.training.eligible is not supported; reports cannot opt out of training")
    if payload.get("score") is not None:
        _checked(payload["score"], float, False, "score")


@dataclass(frozen=True)
class Report:
    """One typed report: wire dict in, typed fields out.

    Subclasses declare fields and, when the contract has cross-field rules,
    override :meth:`validate`. ``score`` occupies the payload's top-level
    score channel; every other field lives under ``metadata``. Field types are
    enforced from the annotations: ``float`` (finite), ``int`` (integral),
    ``str``, ``bool``, ``Mapping[str, str]``, each optionally ``| None``.
    Parsing is pure, cheap, and payload-only; deployment-relative checks (does
    the announced value match this scenario's configuration?) belong to the
    samples class.

    A subclass is a frozen dataclass. A field without a default is required.
    A ``float`` field takes any JSON number, and an ``int`` field takes a
    number with an integral value; neither takes a boolean. A ``str`` or
    ``bool`` field takes no value of another type. ``null`` passes only for a
    ``| None`` field. Another annotation, another union included, raises
    ``TypeError`` at the first parse or ``to_dict`` of the type.
    """

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Cross-field rules; raise :class:`ReportValidationError`. Runs on parse and construction."""

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Report:
        """Parse a normalized report payload; raise :class:`ReportValidationError` naming any broken field."""
        validate_report_payload(payload)
        kwargs: dict[str, Any] = {}
        for spec in cls._wire_specs():
            value = _read(payload, spec.path)
            if value is _MISSING:
                if spec.required:
                    raise ReportValidationError(f"{spec.path} is required")
                continue
            kwargs[spec.name] = _checked(value, spec.annotation, spec.nullable, spec.path)
        return cls(**kwargs)

    def report_payload(self) -> dict[str, Any]:
        """The report-type-owned wire fields; defaults are omitted."""
        body: dict[str, Any] = {}
        for spec in type(self)._wire_specs():
            value = getattr(self, spec.name)
            if not spec.required and value == spec.default:
                continue
            _write(body, spec.path, value)
        return body

    def to_dict(
        self,
        *,
        references: Sequence[str] = (),
        agent_record_id: str | None = None,
    ) -> dict[str, Any]:
        """The complete ``POST /reef/report`` body for this report.

        Extra ``feedback``/``metadata`` keys are the producer's to add on
        the returned dict — the report type only owns its declared fields.
        """
        body = self.report_payload()
        if references:
            body["references"] = list(references)
        if agent_record_id is not None:
            body["agent_record_id"] = agent_record_id
        return body

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """The JSON Schema (draft 2020-12) of the ``POST /reef/report`` bodies that control takes for this type.

        Control's rules for every report: each key is optional, and other keys pass. ``references`` is a list of
        distinct strings. ``score`` is a number or ``null``, ``feedback`` a string, an object or ``null``, and
        ``agent_record_id`` a string that is not blank. ``metadata`` is an object without ``training.eligible``.

        Each declared field then sets its key: ``score`` at the top level, another field under ``metadata``. The key
        takes the field's JSON type, also ``null`` for a ``| None`` field, and the default as ``default``. A field
        without a default is required; ``metadata`` is then required too. A ``null`` score counts as no score, so it
        passes when ``score`` has a default and fails when it has none.

        ``title`` is the class name, and ``description`` the first paragraph of the class docstring, when it has one.
        The schema cannot express these rules of control: the rules of ``validate()``, a finite number, and a
        reference that names a stored inference of the scenario and no call inside another referenced trajectory.
        Control refuses each body that the schema refuses, and it can also refuse a valid body for these rules.
        """
        metadata: dict[str, Any] = {
            "type": "object",
            "not": {
                "required": ["training"],
                "properties": {"training": {"type": "object", "required": ["eligible"]}},
            },
        }
        properties: dict[str, Any] = {
            "references": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
            "score": {"type": ["number", "null"]},
            "feedback": {"type": ["string", "object", "null"]},
            "metadata": metadata,
            "agent_record_id": {"type": "string", "pattern": "\\S"},
        }
        required: list[str] = []
        metadata_properties: dict[str, Any] = {}
        metadata_required: list[str] = []
        for spec in cls._wire_specs():
            json_type = JSON_SCHEMA_TYPES[spec.annotation]
            # The service drops a null score before parsing, so null means the default.
            nullable = not spec.required if spec.name == "score" else spec.nullable
            field_schema: dict[str, Any] = {"type": [json_type, "null"] if nullable else json_type}
            if spec.annotation is dict:
                field_schema["additionalProperties"] = {"type": "string"}
            if not spec.required:
                field_schema["default"] = dict(spec.default) if isinstance(spec.default, Mapping) else spec.default
            if spec.name == "score":
                properties["score"] = field_schema
                if spec.required:
                    required.append("score")
            else:
                metadata_properties[spec.name] = field_schema
                if spec.required:
                    metadata_required.append(spec.name)
        if metadata_properties:
            metadata["properties"] = metadata_properties
        if metadata_required:
            metadata["required"] = metadata_required
            required.append("metadata")
        schema: dict[str, Any] = {"$schema": JSON_SCHEMA_DIALECT, "title": cls.__name__}
        # dataclass() writes the signature as the docstring of a class that has none.
        if cls.__doc__ and not cls.__doc__.startswith(f"{cls.__name__}("):
            schema["description"] = " ".join(inspect.cleandoc(cls.__doc__).split("\n\n")[0].split())
        schema["type"] = "object"
        schema["properties"] = properties
        if required:
            schema["required"] = required
        return schema

    @classmethod
    @functools.cache
    def _wire_specs(cls) -> tuple[_WireSpec, ...]:
        hints = typing.get_type_hints(cls)
        specs = []
        for field in dataclasses.fields(cls):
            if field.default is not dataclasses.MISSING:
                default = field.default
            elif field.default_factory is not dataclasses.MISSING:
                default = field.default_factory()
            else:
                default = None
            annotation, nullable = _report_annotation(hints[field.name], f"{cls.__name__}.{field.name}")
            specs.append(
                _WireSpec(
                    name=field.name,
                    path=_default_path(field.name),
                    annotation=annotation,
                    nullable=nullable,
                    required=field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING,
                    default=default,
                )
            )
        return tuple(specs)


#: The older name of ``Report``.
ReportBase = Report


@dataclass(frozen=True)
class _WireSpec:
    name: str
    path: str
    annotation: type
    nullable: bool
    required: bool
    default: Any


def _default_path(name: str) -> str:
    """``score`` is top-level; every method field lives under ``metadata``."""
    return "score" if name == "score" else f"metadata.{name}"


def _read(payload: Mapping[str, Any], path: str) -> Any:
    node: Any = payload
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return _MISSING
        node = node[key]
    return node


def _write(body: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    node = body
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def _report_annotation(annotation: Any, label: str) -> tuple[type, bool]:
    """Normalize one supported report annotation or reject the declaration."""
    nullable = False
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        arms = typing.get_args(annotation)
        concrete = [arm for arm in arms if arm is not type(None)]
        nullable = len(concrete) < len(arms)
        if not nullable or len(concrete) != 1:
            raise TypeError(
                f"{label} has unsupported report annotation {annotation!r}; "
                "use one supported type, optionally followed by | None"
            )
        annotation = concrete[0]
    if annotation in (float, int, str, bool):
        return annotation, nullable
    if typing.get_origin(annotation) in (Mapping, dict) and typing.get_args(annotation) == (str, str):
        return dict, nullable
    raise TypeError(
        f"{label} has unsupported report annotation {annotation!r}; "
        "supported types are float, int, str, bool, and Mapping[str, str], optionally | None"
    )


def _checked(value: Any, annotation: type, nullable: bool, path: str) -> Any:
    """Validate ``value`` against a field annotation; raise naming ``path``."""
    if value is None and nullable:
        return None
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ReportValidationError(f"{path} must be a number")
        if not math.isfinite(value):
            raise ReportValidationError(f"{path} must be finite")
        return float(value)
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ReportValidationError(f"{path} must be an integer")
        if not float(value).is_integer():
            raise ReportValidationError(f"{path} must be an integer")
        return int(value)
    if annotation is str:
        if not isinstance(value, str):
            raise ReportValidationError(f"{path} must be a string")
        return value
    if annotation is bool:
        if not isinstance(value, bool):
            raise ReportValidationError(f"{path} must be a boolean")
        return value
    if annotation is dict:
        if not isinstance(value, Mapping) or not all(
            isinstance(key, str) and isinstance(item, str) for key, item in value.items()
        ):
            raise ReportValidationError(f"{path} must map strings to strings")
        return dict(value)
    raise AssertionError(f"unhandled normalized report annotation: {annotation!r}")


def report_class_for(reference: object) -> type[Report]:
    """The ``Report`` subclass that ``reference``, a ``package.module:ClassName``, names.

    Raise ``ConfigError`` when ``reference`` is not such a string, when the class does not import, or when it is not
    a ``Report`` subclass.
    """
    module_name, _, attribute = reference.partition(":") if isinstance(reference, str) else ("", "", "")
    if not module_name or not attribute:
        raise ConfigError(f"a report type is a 'package.module:ClassName', not {reference!r}")
    try:
        candidate = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(f"cannot import report type {reference!r}: {exc}") from exc
    if not (isinstance(candidate, type) and issubclass(candidate, Report)):
        raise ConfigError(f"report type {reference!r} is not a Report class")
    return candidate
