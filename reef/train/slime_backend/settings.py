"""What the Reef server's runtime factory builds the Slime component from, and its JSON form for each job's driver."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from reef.train.slime_backend.reef_adapters.train_groups import DEFAULT_TRAIN_TIMEOUT_S

#: The teacher options that the deployment's teacher engine sets, by name without the family prefix.
TEACHER_OPTIONS = frozenset({"teacher-url", "teacher-model-path", "teacher-timeout"})


@dataclass(frozen=True)
class SlimeSettings:
    """What the Reef server's runtime factory builds the Slime component from.

    ``arguments`` are the native Slime arguments, with Reef's retention
    options, and without a loss family. ``teacher_options`` are the options
    that the deployment's teacher engine sets, by name without the family
    prefix: ``TEACHER_OPTIONS``, or empty without a teacher engine. A job's
    driver gives each option to the workers as the flag
    ``--<loss_family>-<name>`` of the job's family, with the job's own
    ``algorithm_options`` (``job_slime_arguments``).
    ``execution`` holds the deployment's ``execution`` and ``executors``
    sections, which select the training workers' executor. ``ray_address``
    and ``namespace`` name the Ray cluster the workers run on.
    ``train_timeout_s`` bounds one worker call, in seconds. The strings are
    non-empty and the timeout is positive. ``SlimeComponentFactory`` makes the
    value; ``SlimeTrainingComponent`` reads it and hands it to each job's driver, whose
    ``start_slime_runner`` reads it.
    """

    arguments: tuple[str, ...]
    execution: Mapping[str, Any]
    ray_address: str
    namespace: str
    train_timeout_s: float = DEFAULT_TRAIN_TIMEOUT_S
    teacher_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.teacher_options, Mapping) or set(self.teacher_options) - TEACHER_OPTIONS:
            raise ValueError(f"SlimeSettings.teacher_options holds only {', '.join(sorted(TEACHER_OPTIONS))}")
        for name, value in (("ray_address", self.ray_address), ("namespace", self.namespace)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"SlimeSettings.{name} must be a non-empty string")
        if not isinstance(self.execution, Mapping) or set(self.execution) - {"execution", "executors"}:
            raise ValueError("SlimeSettings.execution holds only the execution and executors sections")
        if isinstance(self.train_timeout_s, bool) or not isinstance(self.train_timeout_s, int | float):
            raise ValueError("SlimeSettings.train_timeout_s must be a number")
        if not self.train_timeout_s > 0:
            raise ValueError("SlimeSettings.train_timeout_s must be positive")


def settings_to_json(settings: SlimeSettings) -> dict[str, Any]:
    """``settings`` as a JSON object, which ``settings_from_json`` reads back."""
    value = asdict(settings)
    return {
        **value,
        "arguments": list(settings.arguments),
        "execution": dict(settings.execution),
        "teacher_options": dict(settings.teacher_options),
    }


def settings_from_json(value: Mapping[str, Any]) -> SlimeSettings:
    return SlimeSettings(**{**value, "arguments": tuple(value["arguments"])})
