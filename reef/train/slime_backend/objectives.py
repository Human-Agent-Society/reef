"""Slime's training objectives: what a job's ``objective`` parameter names.

A ``SlimeObjective`` owns a method's data preparation and its choice of Slime
loss family. A job names one by a name that the recipe provides
(``WeightTrainingRecipe.objectives``), by a built-in name (``sft`` and
``slime_dataset``), or by a ``package.module:Objective`` reference
(``resolve_objective``). This module imports no torch, Ray or Slime, so a
service validates a job without the GPU stack.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from reef.core.job_data import JobData, trajectories
from reef.core.plugins import import_plugin_class
from reef.train.objectives import BackendObjective, RecipeObjectives, resolution_choices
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
    ``"comparison_set"``.

    Purpose: ``prepare_slime_job`` calls ``prepare`` with a job's complete data, so
    group-relative statistics do not depend on the data-parallel partitioning.
    ``prepare`` returns the proposed objective state; the component commits it
    with the job's last checkpoint. Model-dependent terms stay in the loss family.

    The module that defines a subclass imports no torch, Ray or Slime at module
    scope: a service without the GPU stack resolves the recipe's objective to
    read ``loss_family``.
    """

    backend: ClassVar[str] = "slime"
    name: str = ""
    loss_family: str = ""
    supports_multiple_epochs: bool = False
    rollout_unit: RolloutUnit = "sample"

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


#: The ``WeightTrainingRecipe.objectives`` key of a recipe's Slime objectives and loss families.
OBJECTIVES_KEY = "slime"


def check_objective(objective: SlimeObjective, name: str | None = None) -> SlimeObjective:
    """``objective`` when it declares a non-empty ``name`` (equal to ``name`` when given), a non-empty
    ``loss_family`` and a bool ``supports_multiple_epochs``; else ``ValueError``."""
    if not isinstance(objective.name, str) or not objective.name.strip():
        raise ValueError("an objective must declare a non-empty name")
    if not isinstance(objective.loss_family, str) or not objective.loss_family.strip():
        raise ValueError("an objective must declare a non-empty loss_family")
    if not isinstance(objective.supports_multiple_epochs, bool):
        raise ValueError("an objective must declare supports_multiple_epochs as a bool")
    if name is not None and objective.name != name:
        raise ValueError(f"the recipe provides objective {name!r} as a class whose name is {objective.name!r}")
    return objective


def resolve_objective(objective: str, recipe: RecipeObjectives) -> SlimeObjective:
    """The objective that a job's ``objective`` parameter names, for a recipe that provides ``recipe``.

    The order is fixed: a name of ``recipe.objectives``, then a built-in name (``BUILTIN_OBJECTIVES``), then a
    ``package.module:Objective`` class reference. A class is imported (``reef.core.plugins.import_plugin_class``) and
    built without arguments. ``ValueError``: the name is unknown, or the class breaks the objective contract
    (``check_objective``); ``PluginConfigError``, a ``ValueError``: a reference is malformed, its module does not
    import, or it names no concrete ``SlimeObjective`` class.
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
                "or name a 'package.module:Objective' class"
            )
        reference = objective
    objective_class = import_plugin_class(
        reference,
        SlimeObjective,  # type: ignore[type-abstract]  # the base is a value; the result is concrete
        setting="Slime objective",
    )
    return check_objective(objective_class(), None if reference == objective else objective)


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
