"""Slime's training objectives: what a job's ``objective`` parameter names.

A job's ``objective`` names the algorithm that trains the job: a name that the
recipe provides (``WeightTrainingRecipe.objectives``), a built-in name (``sft``
and ``slime_dataset``), or a ``package.module:Name`` reference
(``resolve_objective``). The class that a name resolves to is a
``SlimeAlgorithm``, which prepares each job itself (``prepare_job``), or, in
the older form, a ``SlimeObjective`` that prepares each job and names its loss
family. This module imports no torch, Ray or Slime, so a service validates a
job without the GPU stack.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from reef.core.job_data import JobData, trajectories
from reef.core.plugins import import_plugin_class
from reef.train.objectives import BackendObjective, RecipeObjectives, resolution_choices
from reef.train.slime_backend.algorithm import SlimeAlgorithm
from reef.train.slime_backend.group_advantages import GroupAdvantageRule
from reef.train.slime_backend.schedule import RolloutUnit, StepScheduling, next_steps
from reef.train.slime_backend.signals import TrainingSignal


class SlimeObjective(BackendObjective, ABC):
    """A method's data preparation and its Slime loss family.

    Values: a subclass declares a non-empty ``name``, the name that a job's
    ``objective`` gives, and ``loss_family``, the name of a loss family that
    ``resolve_loss_family`` resolves.
    ``supports_multiple_epochs`` is whether the loss stays valid when a job
    trains its data more than once. Old-policy log-probs are computed once
    before the first pass, so later passes are off-policy: a clipped PPO-style
    ratio tolerates that, an unclipped one does not. ``rollout_unit`` is the
    rows that one optimizer step keeps together: ``"sample"`` or
    ``"comparison_set"``. Two attributes apply to task jobs only, so an
    objective that sets either has the ``slime`` loss family.
    ``advantage_rule`` is the rule that turns the rewards of each prompt
    group of a task job into advantages, or None for Slime's own reward step
    (``reef.train.slime_backend.task_advantages``). ``carries_samples`` says
    whether a task job of the objective trains the job data's delayed samples
    (``JobData.delayed``) in its first optimizer step; such an objective
    declares its ``advantage_rule``, since Slime's own reward step would center
    the delayed samples with the task rollouts.

    Purpose: ``prepare_slime_job`` calls ``prepare`` with a job's complete data, so
    group-relative statistics do not depend on the data-parallel partitioning.
    ``prepare`` returns the proposed objective state; the component commits it
    with the job's last checkpoint. Model-dependent terms stay in the loss family.
    A task job calls no ``prepare``: its driver reads ``advantage_rule`` and
    ``carries_samples``.

    The module that defines a subclass imports no torch, Ray or Slime at module
    scope: a service without the GPU stack resolves the recipe's objective to
    read ``loss_family``.
    """

    backend: ClassVar[str] = "slime"
    name: str = ""
    loss_family: str = ""
    supports_multiple_epochs: bool = False
    rollout_unit: RolloutUnit = "sample"
    advantage_rule: GroupAdvantageRule | None = None
    carries_samples: bool = False

    def validate_scheduling(self, scheduling: StepScheduling) -> None:
        """Raise ``ValueError`` for a job schedule whose passes this objective's loss cannot train correctly.

        The default refuses ``epochs`` above 1 without ``supports_multiple_epochs``.
        """
        if scheduling.epochs > 1 and not self.supports_multiple_epochs:
            raise ValueError(
                f"objective {self.name!r} does not support {scheduling.epochs} epochs per job: "
                "its loss is not clipped for off-policy passes"
            )

    @abstractmethod
    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """Prepare a job's full data without mutating it or committing objective state."""


class AlgorithmObjective(SlimeObjective):
    """The objective of a job whose ``objective`` names a ``SlimeAlgorithm``: the algorithm's own values.

    Values: ``algorithm`` is the algorithm. ``name`` is its ``objective_name()``; ``loss_family``,
    ``supports_multiple_epochs`` and ``rollout_unit`` are the algorithm's.
    Purpose: ``resolve_objective`` makes one, so that the component reads an algorithm as it reads an objective.
    ``prepare`` is the algorithm's ``prepare_job``, and ``validate_scheduling`` is the algorithm's.
    """

    def __init__(self, algorithm: SlimeAlgorithm) -> None:
        self.algorithm = algorithm
        self.name = algorithm.objective_name()
        self.loss_family = algorithm.loss_family
        self.supports_multiple_epochs = algorithm.supports_multiple_epochs
        self.rollout_unit = algorithm.rollout_unit

    def validate_scheduling(self, scheduling: StepScheduling) -> None:
        self.algorithm.validate_scheduling(scheduling)

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        return self.algorithm.prepare_job(data, state)


#: The ``WeightTrainingRecipe.objectives`` key of a recipe's Slime objectives and loss families.
OBJECTIVES_KEY = "slime"


def check_objective(objective: SlimeObjective, name: str | None = None) -> SlimeObjective:
    """``objective`` when it declares a non-empty ``name`` (equal to ``name`` when given), a non-empty
    ``loss_family``, a bool ``supports_multiple_epochs``, and an ``advantage_rule`` and ``carries_samples`` that
    keep the rules of ``SlimeObjective``; else ``ValueError``."""
    if not isinstance(objective.name, str) or not objective.name.strip():
        raise ValueError("an objective must declare a non-empty name")
    if not isinstance(objective.loss_family, str) or not objective.loss_family.strip():
        raise ValueError("an objective must declare a non-empty loss_family")
    if not isinstance(objective.supports_multiple_epochs, bool):
        raise ValueError("an objective must declare supports_multiple_epochs as a bool")
    if objective.advantage_rule is not None and not isinstance(objective.advantage_rule, GroupAdvantageRule):
        raise ValueError("an objective's advantage_rule must be a GroupAdvantageRule or None")
    if not isinstance(objective.carries_samples, bool):
        raise ValueError("an objective must declare carries_samples as a bool")
    if (objective.advantage_rule is not None or objective.carries_samples) and objective.loss_family != "slime":
        raise ValueError(
            "an objective with advantage_rule or carries_samples trains task jobs, which need the 'slime' loss family"
        )
    if objective.carries_samples and objective.advantage_rule is None:
        raise ValueError(
            "an objective that carries samples declares its advantage_rule: Slime's own reward step would center "
            "the delayed samples with the task rollouts"
        )
    if name is not None and objective.name != name:
        raise ValueError(f"the recipe provides objective {name!r} as a class whose name is {objective.name!r}")
    return objective


def resolve_objective(objective: str, recipe: RecipeObjectives) -> SlimeObjective:
    """The objective that a job's ``objective`` parameter names, for a recipe that provides ``recipe``.

    The order is fixed: a name of ``recipe.objectives``, then a built-in name (``BUILTIN_OBJECTIVES``), then a
    ``package.module:Name`` class reference. A class is imported (``reef.core.plugins.import_plugin_class``) and
    built without arguments. A ``SlimeAlgorithm`` class gives its ``AlgorithmObjective``; a ``SlimeObjective``
    class gives its instance. ``ValueError``: the name is unknown, or the class breaks the objective contract
    (``check_objective``); ``PluginConfigError``, a ``ValueError``: a reference is malformed, its module does not
    import, or it names no concrete ``SlimeAlgorithm`` or ``SlimeObjective`` class.
    """
    reference = recipe.objectives.get(objective)
    if reference is None:
        builtin = BUILTIN_OBJECTIVES.get(objective)
        if builtin is not None:
            return builtin
        if ":" not in objective:
            raise ValueError(
                f"unknown Slime objective {objective!r}: "
                f"{resolution_choices(recipe.objectives, BUILTIN_OBJECTIVES)}; "
                "or name a 'package.module:Algorithm' class"
            )
        reference = objective
    declared = import_plugin_class(
        reference,
        (SlimeAlgorithm, SlimeObjective),  # type: ignore[type-abstract]  # the bases are values; the result is concrete
        setting="Slime objective",
    )
    resolved: SlimeObjective
    if issubclass(declared, SlimeAlgorithm):
        resolved = AlgorithmObjective(declared())
    elif issubclass(declared, SlimeObjective):
        resolved = declared()
    else:
        raise TypeError(f"{reference!r} is no SlimeAlgorithm or SlimeObjective class")
    return check_objective(resolved, None if reference == objective else objective)


class SftObjective(SlimeObjective):
    """Train all samples in the data with the same weight. A sample has no advantage."""

    name = "sft"
    loss_family = "sft"
    # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
    supports_multiple_epochs = True

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        steps = next_steps(state)
        return TrainingSignal("train", {"steps": steps}, {"steps": steps, "samples": len(trajectories(data))})


class SlimeDatasetObjective(SlimeObjective):
    """Leave a dataset job's or a task job's advantages and loss to Slime (the ``slime`` loss family)."""

    name = "slime_dataset"
    loss_family = "slime"

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        raise RuntimeError("a dataset job trains on Slime's own rollouts; Reef prepares no training signal for it")


#: Slime's built-in objectives by name.
BUILTIN_OBJECTIVES: Mapping[str, SlimeObjective] = MappingProxyType(
    {"sft": SftObjective(), "slime_dataset": SlimeDatasetObjective()}
)
