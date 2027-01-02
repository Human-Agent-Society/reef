"""The parameters of a Slime job: their shape, their validation and their JSON Schema."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from reef.protocol.samples import SampleKind
from reef.train.learning_rate import LearningRateSchedule
from reef.train.parameters import (
    LEARNING_RATE_SCHEDULE_SCHEMA,
    OBJECTIVE_SCHEMA,
    SAVE_INTERVAL_SCHEMA,
    SCHEDULING_SCHEMA,
    check_save_interval,
    harbor_rollout_schema,
    job_parameters_schema,
    parse_optional_learning_rate_schedule,
    require_objective_parameter,
)
from reef.train.slime_backend.dataset import DatasetSettings
from reef.train.step_scheduling import StepScheduling
from reef.train.task_rollouts import HarborSettings, task_rollout_settings

logger = logging.getLogger(__name__)


#: Only trajectory jobs can run a critic. File datasets and Harbor tasks both use Slime's actor-only loop.
CRITIC_OPTIONS = frozenset({"critic-lr", "critic-steps-per-actor", "num-critic-only-steps"})
#: These control new generations. Temperature and top-p also affect training on existing trajectories.
GENERATION_OPTIONS = frozenset(
    {"over-sampling-batch-size", "rollout-top-k", "rollout-max-response-len", "rollout-max-context-len"}
)

#: The Slime flags that a job's ``options`` set: the training hyperparameters. The deployment's ``training.options``
#: refuses them (``SlimeDeployment.prepare``), so each has one source. Every other flag stays in the deployment: it
#: sizes or places the workers and the rollout engines, which outlive one job.
SLIME_JOB_OPTIONS = frozenset(
    {
        *CRITIC_OPTIONS,
        *GENERATION_OPTIONS,
        # Batches and iterations.
        "global-batch-size",
        "rollout-batch-size",
        "n-samples-per-prompt",
        "num-rollout",
        "num-epoch",
        "num-steps-per-rollout",
        # Optimizer and learning rate.
        "optimizer",
        "lr",
        "min-lr",
        "lr-decay-style",
        "lr-decay-iters",
        "lr-warmup-iters",
        "lr-warmup-fraction",
        "lr-warmup-init",
        "override-opt-param-scheduler",
        "use-checkpoint-opt-param-scheduler",
        "adam-beta1",
        "adam-beta2",
        "adam-eps",
        "weight-decay",
        "clip-grad",
        "attention-dropout",
        "hidden-dropout",
        # Loss and advantages.
        "loss-type",
        "advantage-estimator",
        "pg-loss-type",
        "eps-clip",
        "eps-clip-high",
        "eps-clip-c",
        "kl-coef",
        "use-kl-loss",
        "kl-loss-coef",
        "kl-loss-type",
        "entropy-coef",
        "gamma",
        "lambd",
        "use-tis",
        "tis-clip",
        "tis-clip-low",
        "disable-compute-advantages-and-returns",
        "disable-grpo-std-normalization",
        "disable-rewards-normalization",
        "calculate-per-token-loss",
        "use-score-centering",
        "score-centering",
        "score-centering-top-k",
        "score-centering-min-tail-mass",
        # Rollout sampling.
        "rollout-temperature",
        "rollout-top-p",
    }
)


@dataclass(frozen=True)
class SlimeHarborSettings(HarborSettings):
    """``HarborSettings`` of a Slime task job.

    ``max_weights_age`` applies to a job whose rollouts overlap training: the most steps that the job may train between
    the weights that sample a task and the step that trains it, a positive int, or None for no limit.
    """

    max_weights_age: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        age = self.max_weights_age
        if age is not None and (type(age) is not int or age < 1):
            raise ValueError(f"max_weights_age must be a positive int or None, got {age!r}")


@dataclass(frozen=True)
class SlimeJobParameters:
    """The parameters of one Slime job.

    Values: ``objective`` is a non-empty name or ``package.module:Name`` reference; the component resolves it
    (``SlimeJobs.job_parameters``). ``learning_rate_schedule`` is the schedule that the job selects, or None to keep
    the active one. ``scheduling`` is the cut of the job's data into optimizer steps. ``save_interval`` is a positive
    int: the optimizer steps between two saved checkpoints, in rollouts for a dataset job, or None for one checkpoint
    when the job ends. ``dataset`` is the prompt dataset of a dataset job, or None. ``harbor`` says how to run the
    Harbor rollouts of a task job's tasks, or is None. It reads nothing of ``objective``, which says only how the
    samples train. ``load_optimizer_state`` says whether the workers load the optimizer state of the checkpoint that
    the job continues: True loads it (the checkpoint must hold it), False starts Adam again, and None loads it when
    the checkpoint holds it (``check_start_checkpoint``). With True or None, a job that trains on the workers that
    saved the checkpoint keeps their optimizer state (``SlimeTrainingComponent.continues_job``). ``options`` maps each
    Slime flag of ``SLIME_JOB_OPTIONS``, without its leading ``--``, to a string, a number or a boolean: the job's
    training hyperparameters, which the job's driver adds to the deployment's flags (``job_arguments``).
    ``algorithm_options`` maps each option name of the objective's algorithm, without the loss family's prefix, to a
    string, a number or a boolean; the job's driver gives each one to the workers as the flag
    ``--<loss_family>-<name>`` (``job_slime_arguments``). Purpose: ``from_parameters`` makes it from a job's
    parameters; ``SlimeJobs.job_parameters`` checks the objective, and ``SlimeJobs.check_job``,
    ``start_slime_runner`` and ``SlimeJobRunner.run`` read it.
    """

    objective: str
    learning_rate_schedule: LearningRateSchedule | None
    scheduling: StepScheduling
    save_interval: int | None
    dataset: DatasetSettings | None
    harbor: SlimeHarborSettings | None
    load_optimizer_state: bool | None = None
    algorithm_options: Mapping[str, object] = field(default_factory=dict)
    options: Mapping[str, object] = field(default_factory=dict)
    resume_step: int = 0

    def __post_init__(self) -> None:
        if type(self.resume_step) is not int or self.resume_step < 0:
            raise ValueError("resume_step must be a nonnegative integer")
        if not isinstance(self.options, Mapping) or not all(
            isinstance(value, str | int | float | bool) for value in self.options.values()
        ):
            raise ValueError("options must map Slime flag names to strings, numbers or booleans")
        others = sorted(set(self.options) - SLIME_JOB_OPTIONS)
        if others:
            raise ValueError(
                f"a job's options set only training hyperparameters; set {', '.join(others)} in the deployment's "
                "training.options"
            )
        options = self.algorithm_options
        if not isinstance(options, Mapping) or not all(
            isinstance(name, str) and name and isinstance(value, str | int | float | bool)
            for name, value in options.items()
        ):
            raise ValueError("algorithm_options must map non-empty option names to strings, numbers or booleans")
        if self.load_optimizer_state is not None and not isinstance(self.load_optimizer_state, bool):
            raise ValueError("load_optimizer_state must be true, false or null")
        check_save_interval(self.save_interval)

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any], *, is_submitted: bool = False) -> SlimeJobParameters:
        """``parameters`` as this value. ``ValueError``: a key is unknown, or a value is missing or malformed.

        ``harbor.step_deadline_seconds`` is a key of Tinker's rollouts that Slime never applied, and an earlier Reef
        accepted it. Null reads as absent. Another value is refused for a new job. With ``is_submitted``, for a job that
        a Reef accepted before, it is left out with a warning, so that the job goes on as it started.
        """
        harbor = parameters.get("harbor")
        if isinstance(harbor, Mapping) and (is_submitted or harbor.get("step_deadline_seconds") is None):
            parameters = {**parameters, "harbor": without_step_deadline(harbor)}
        unknown = set(parameters) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Slime jobs accept no parameters {sorted(unknown)}")
        job = cls(
            require_objective_parameter(parameters, "Slime"),
            parse_optional_learning_rate_schedule(parameters),
            StepScheduling.from_parameter(parameters.get("scheduling", {})),
            parameters.get("save_interval"),
            DatasetSettings.from_parameters(parameters) if "dataset" in parameters else None,
            task_rollout_settings(parameters, "harbor", SlimeHarborSettings) if "harbor" in parameters else None,
            parameters.get("load_optimizer_state"),
            parameters.get("algorithm_options", {}),
            parameters.get("options", {}),
            parameters.get("resume_step", 0),
        )
        if not is_submitted:
            kind = "task" if job.harbor is not None else "dataset" if job.dataset is not None else "trajectory"
            misplaced = job.options.keys() & (GENERATION_OPTIONS if kind == "trajectory" else CRITIC_OPTIONS)
            if misplaced:
                logger.warning(
                    "Remove %s from the %s job's options. These flags will be refused for this job kind in a future release.",
                    ", ".join(sorted(misplaced)),
                    kind,
                )
        return job


def without_step_deadline(harbor: Mapping[str, Any]) -> dict[str, Any]:
    """The ``harbor`` settings of an accepted job without ``step_deadline_seconds``, which Slime never applied. A value
    other than null is logged."""
    kept = dict(harbor)
    deadline = kept.pop("step_deadline_seconds", None)
    if deadline is not None:
        logger.warning("Slime does not apply harbor.step_deadline_seconds (%s)", deadline)
    return kept


DATASET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "The prompt dataset of a job without samples, which Slime rolls out and rewards.",
    "additionalProperties": False,
    "required": ["path"],
    "properties": {
        "path": {"type": "string", "minLength": 1, "description": "An absolute path to a JSONL file."},
        "epochs": {"type": "integer", "minimum": 1},
    },
}
HARBOR_SCHEMA: dict[str, Any] = harbor_rollout_schema(
    description="How to run the Harbor rollouts of a task job's tasks.",
    extra_properties={
        "max_failed_fraction": {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
            "description": "The largest fraction of the job's rollouts that may fail; null sets no limit.",
        },
        "max_weights_age": {
            "type": ["integer", "null"],
            "minimum": 1,
            "description": (
                "For rollouts that overlap training: the most steps between the weights that sample a task and the "
                "step that trains it. A step waits for the tasks that would pass it; null sets no limit."
            ),
        },
    },
)


def slime_parameters_schema(kind: SampleKind) -> dict[str, Any]:
    """The JSON Schema of a Slime job's parameters, for a job of ``kind`` samples.

    A job without samples, a dataset job, takes the ``trajectory`` parameters, so the ``trajectory`` schema
    holds ``dataset``. The ``task`` schema requires ``harbor``.
    """
    properties: dict[str, Any] = {
        "objective": OBJECTIVE_SCHEMA,
        "learning_rate_schedule": LEARNING_RATE_SCHEDULE_SCHEMA,
        "scheduling": SCHEDULING_SCHEMA,
        "save_interval": SAVE_INTERVAL_SCHEMA,
        "algorithm_options": {
            "type": "object",
            "description": (
                "The options of the objective's algorithm, by name without the loss family's prefix: each option "
                "becomes the Slime flag --<loss_family>-<name>."
            ),
            "propertyNames": {"minLength": 1},
            "additionalProperties": {"type": ["string", "number", "boolean"]},
        },
        "options": {
            "type": "object",
            "description": (
                "The job's training hyperparameters: Slime flags without their leading --, such as "
                "global-batch-size and lr. The deployment's training.options sets every other flag."
            ),
            "propertyNames": {"enum": sorted(SLIME_JOB_OPTIONS)},
            "additionalProperties": {"type": ["string", "number", "boolean"]},
        },
        "load_optimizer_state": {
            "type": ["boolean", "null"],
            "description": (
                "Whether the workers load the optimizer state of the checkpoint that the job continues: true needs "
                "a checkpoint that holds it, false starts Adam again, and null loads it when the checkpoint holds it."
            ),
        },
    }
    if kind == "task":
        properties["harbor"] = HARBOR_SCHEMA
    else:
        properties["dataset"] = DATASET_SCHEMA
    properties["resume_step"] = {
        "type": "integer",
        "minimum": 0,
        "default": 0,
        "description": "Completed trajectory batches, dataset rollouts or task rollouts in the original input plan. This does not restore optimizer or scheduler state.",
    }
    return job_parameters_schema(properties, required=["objective", "harbor"] if kind == "task" else ["objective"])
