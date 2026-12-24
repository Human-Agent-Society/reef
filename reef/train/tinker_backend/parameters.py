"""The parameters of a Tinker job: their shape, their validation and their JSON Schema."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from reef.protocol.samples import SampleKind
from reef.train.learning_rate import LearningRateSchedule
from reef.train.parameters import (
    LEARNING_RATE_SCHEDULE_SCHEMA,
    OBJECTIVE_SCHEMA,
    SAVE_INTERVAL_SCHEMA,
    SCHEDULING_SCHEMA,
    check_finite_number,
    check_positive_int,
    check_save_interval,
    harbor_rollout_schema,
    job_parameters_schema,
    parse_optional_learning_rate_schedule,
    require_objective_parameter,
)
from reef.train.step_scheduling import StepScheduling
from reef.train.task_rollouts import RolloutSettings, task_rollout_settings
from reef.train.tinker_backend.settings import TinkerServiceSettings


@dataclass(frozen=True)
class TinkerJobDefaults:
    """The defaults that a job on a Tinker-compatible service takes for the parameters that it does not name.

    Values: ``batch_size`` is a positive int, ``learning_rate`` a finite positive number and ``kl_coef`` a finite
    non-negative number, as ``TinkerJobParameters`` requires each of them.

    Purpose: ``of`` reads them from a deployment's ``TinkerServiceSettings``, and ``parameters`` is the mapping
    with which the Tinker and the Spindle facts answer ``job_defaults``
    (``reef.train.component.TrainingBackendFacts``). Control merges that mapping under the recipe's parameters,
    and ``TinkerJobParameters.from_parameters`` applies the same values to a job whose parameters still name none.
    """

    batch_size: int
    learning_rate: float
    kl_coef: float

    def __post_init__(self) -> None:
        check_positive_int("batch_size", self.batch_size)
        for name, rate in (("learning_rate", self.learning_rate), ("kl_coef", self.kl_coef)):
            check_finite_number(name, rate)
        if self.learning_rate <= 0 or self.kl_coef < 0:
            raise ValueError("learning_rate must be positive and kl_coef non-negative")

    @classmethod
    def of(cls, settings: TinkerServiceSettings) -> Self:
        """The defaults of a deployment whose ``training.options`` are ``settings``."""
        return cls(settings.batch_size, settings.learning_rate, settings.kl_coef)

    @property
    def parameters(self) -> dict[str, Any]:
        """The defaults as job parameters, one key for each: ``tinker_parameters_schema`` admits every one."""
        return {"batch_size": self.batch_size, "learning_rate": self.learning_rate, "kl_coef": self.kl_coef}


@dataclass(frozen=True)
class TinkerJobParameters:
    """The parameters of one Tinker job, with the component's defaults for those the job leaves out.

    Values: ``objective`` is a non-empty name or ``package.module:Name`` reference; the component resolves it
    (``TinkerJobComponent.job_parameters``). ``learning_rate_schedule`` is the schedule that the job selects, or None
    to keep the active one. ``scheduling`` is the cut of the job's data into optimizer steps. ``batch_size`` is a positive int,
    the rollouts of one optimizer step; ``learning_rate`` is finite and positive; ``kl_coef`` is finite and
    non-negative; ``save_interval`` is a positive int, the optimizer steps between two saved checkpoints, or None for
    one checkpoint when the job ends; ``rollout`` is the rollouts of a task job, or None for a job of trajectories.
    A job takes no ``algorithm_options``: its parameters may hold only an empty one.
    Purpose: ``from_parameters`` makes it when a Tinker component checks and when it runs a job; the run reads it.
    """

    objective: str
    learning_rate_schedule: LearningRateSchedule | None
    scheduling: StepScheduling
    batch_size: int
    learning_rate: float
    kl_coef: float
    save_interval: int | None
    rollout: RolloutSettings | None

    def __post_init__(self) -> None:
        check_positive_int("batch_size", self.batch_size)
        check_save_interval(self.save_interval)
        for name, rate in (("learning_rate", self.learning_rate), ("kl_coef", self.kl_coef)):
            check_finite_number(name, rate)
        if self.learning_rate <= 0 or self.kl_coef < 0:
            raise ValueError("learning_rate must be positive and kl_coef non-negative")

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any], config: TinkerServiceSettings) -> TinkerJobParameters:
        """``parameters`` over the defaults of ``config``. ``ValueError``: a key is unknown, a value is malformed, or
        ``algorithm_options`` is not empty."""
        if parameters.get("algorithm_options"):
            raise ValueError(
                "Tinker and Spindle jobs take no algorithm_options: they apply no options of an algorithm, so "
                "remove recipe.algorithm (only Slime takes it) and the request's algorithm_options"
            )
        unknown = set(parameters) - set(cls.__dataclass_fields__) - {"algorithm_options"}
        if unknown:
            raise ValueError(f"Tinker jobs accept no parameters {sorted(unknown)}")
        return cls(
            require_objective_parameter(parameters, "Tinker"),
            parse_optional_learning_rate_schedule(parameters),
            StepScheduling.from_parameter(parameters.get("scheduling", {})),
            parameters.get("batch_size", config.batch_size),
            parameters.get("learning_rate", config.learning_rate),
            parameters.get("kl_coef", config.kl_coef),
            parameters.get("save_interval"),
            (
                None
                if parameters.get("rollout") is None
                else task_rollout_settings(parameters, "rollout", RolloutSettings)
            ),
        )


def tinker_parameters_schema(kind: SampleKind) -> dict[str, Any]:
    """The JSON Schema of a Tinker job's parameters, for a job of ``kind`` samples: a task job requires ``rollout``."""
    rollout = harbor_rollout_schema(
        description="Where a task job's samples come from: the Harbor rollouts of its tasks.",
        required=("rollouts_per_task",),
        extra_properties={
            "rollouts_per_task": {"type": "integer", "minimum": 2},
            "max_failed_fraction": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "description": "The largest fraction of the job's rollouts that may fail; null sets no limit.",
            },
            "step_deadline_seconds": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "description": (
                    "Launch cutoff in seconds checked between task batches; the first batch always runs. "
                    "Null sets no cutoff."
                ),
            },
        },
    )
    properties: dict[str, Any] = {
        "objective": OBJECTIVE_SCHEMA,
        "learning_rate_schedule": LEARNING_RATE_SCHEDULE_SCHEMA,
        "scheduling": SCHEDULING_SCHEMA,
        "batch_size": {"type": "integer", "minimum": 1, "description": "The rollouts of one optimizer step."},
        "learning_rate": {"type": "number", "exclusiveMinimum": 0},
        "kl_coef": {"type": "number", "minimum": 0},
        "save_interval": SAVE_INTERVAL_SCHEMA,
        "algorithm_options": {
            "type": "object",
            "maxProperties": 0,
            "description": "Tinker applies no options of an algorithm: the object is empty when present.",
        },
        "rollout": rollout if kind == "task" else {"type": "null"},
    }
    return job_parameters_schema(properties, required=["objective", "rollout"] if kind == "task" else ["objective"])
