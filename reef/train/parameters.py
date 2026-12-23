"""Shared job-parameter validation helpers and JSON Schema builders for training backends.

``reef.train.slime_backend.parameters`` and ``reef.train.tinker_backend.parameters``
share these helpers so common validation rules and JSON Schema definitions stay
in one place.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from reef.train.learning_rate import LEARNING_RATE_DECAY_STYLES, LearningRateSchedule

OBJECTIVE_SCHEMA: dict[str, Any] = {
    "type": "string",
    "minLength": 1,
    "description": ("An algorithm of the recipe, a built-in one, or a 'package.module:WeightAlgorithm' reference."),
}
LEARNING_RATE_SCHEDULE_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "description": "The learning-rate schedule that the job selects; null or absent keeps the active schedule.",
    "additionalProperties": False,
    "required": ["name", "peak_learning_rate"],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "peak_learning_rate": {"type": "number", "exclusiveMinimum": 0},
        "warmup_steps": {"type": "integer", "minimum": 0},
        "decay_style": {"enum": list(LEARNING_RATE_DECAY_STYLES)},
        "decay_steps": {"type": "integer", "minimum": 0},
        "min_learning_rate": {"type": "number", "minimum": 0},
        "initial_learning_rate": {"type": "number", "minimum": 0},
    },
}
SCHEDULING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "How the job's data becomes optimizer steps.",
    "additionalProperties": False,
    "properties": {
        "epochs": {"type": "integer", "minimum": 1},
        "shuffle": {"type": "boolean"},
        "remainder": {"enum": ["partial", "drop", "error"]},
        "packing_length": {"type": ["integer", "null"], "minimum": 1},
    },
}
SAVE_INTERVAL_SCHEMA: dict[str, Any] = {"type": ["integer", "null"], "minimum": 1}
HARBOR_BASE_PROPERTIES: dict[str, Any] = {
    "sandbox": {
        "type": "string",
        "minLength": 1,
        "description": "The Harbor environment: docker, e2b or modal.",
    },
    "concurrency": {"type": "integer", "minimum": 1},
    "agent": {"type": ["object", "null"]},
    "agent_host": {"type": ["string", "null"], "minLength": 1},
    "verifier_timeout_reward": {"type": ["number", "null"]},
    "scaffold_tolerance": {"type": "integer", "minimum": 0},
}


def harbor_rollout_schema(
    *,
    description: str,
    required: Sequence[str] = (),
    extra_properties: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Harbor rollout JSON Schema object from the shared base properties."""
    properties = dict(HARBOR_BASE_PROPERTIES)
    if extra_properties is not None:
        properties.update(extra_properties)
    schema: dict[str, Any] = {
        "type": "object",
        "description": description,
        "additionalProperties": False,
        "properties": properties,
    }
    if required:
        schema["required"] = list(required)
    return schema


def job_parameters_schema(properties: Mapping[str, Any], *, required: Sequence[str]) -> dict[str, Any]:
    """Wrap backend parameter ``properties`` and ``required`` names in a Draft 2020-12 object schema."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": list(required),
        "properties": dict(properties),
    }


def require_objective_parameter(parameters: Mapping[str, Any], backend: str) -> str:
    """Return the non-empty ``objective`` string from ``parameters``, or raise ``ValueError``."""
    objective = parameters.get("objective")
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError(
            f"a {backend} job needs the objective parameter: a name or a 'package.module:WeightAlgorithm' path"
        )
    return objective


def parse_optional_learning_rate_schedule(parameters: Mapping[str, Any]) -> LearningRateSchedule | None:
    """Parse ``parameters['learning_rate_schedule']`` when present and not None."""
    schedule = parameters.get("learning_rate_schedule")
    if schedule is None:
        return None
    return LearningRateSchedule.from_dict(schedule)


def check_positive_int(name: str, value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive ``int`` (not a ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int")


def check_save_interval(value: int | None) -> None:
    """Raise ``ValueError`` unless ``value`` is None or a positive ``int`` (not a ``bool``)."""
    if value is not None:
        check_positive_int("save_interval", value)


def check_finite_number(name: str, value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is a finite ``int`` or ``float`` (not a ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


__all__ = [
    "HARBOR_BASE_PROPERTIES",
    "LEARNING_RATE_SCHEDULE_SCHEMA",
    "OBJECTIVE_SCHEMA",
    "SAVE_INTERVAL_SCHEMA",
    "SCHEDULING_SCHEMA",
    "check_finite_number",
    "check_positive_int",
    "check_save_interval",
    "harbor_rollout_schema",
    "job_parameters_schema",
    "parse_optional_learning_rate_schedule",
    "require_objective_parameter",
]
