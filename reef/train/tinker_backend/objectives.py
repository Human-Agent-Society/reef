"""Tinker's training objectives: what a job's ``objective`` parameter names.

A job's ``objective`` names the algorithm that trains the job: a name that the
recipe provides (``WeightTrainingRecipe.objectives``), the built-in name
``sft``, or a ``package.module:Name`` reference (``resolve_objective``). The
class that a name resolves to is a ``TinkerAlgorithm``, which prepares each job
itself (``prepare_job``), or, in the older form, a ``TinkerObjective`` that
prepares each job and names its loss family. This module imports no Tinker SDK.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from reef.core.job_data import JobData, trajectories
from reef.core.plugins import import_plugin_class
from reef.train.objectives import BackendObjective, RecipeObjectives, resolution_choices
from reef.train.tinker_backend.losses import TinkerAlgorithm
from reef.train.tinker_backend.schedule import RolloutUnit, StepScheduling, next_steps
from reef.train.tinker_backend.signals import TrainingSignal


class TinkerObjective(BackendObjective, ABC):
    """A method's data preparation and its Tinker loss family.

    Values: a subclass declares a non-empty ``name``, the name that a job's
    ``objective`` gives, and ``loss_family``, the name of a loss family that
    ``resolve_loss_family`` resolves.
    ``supports_multiple_epochs`` is whether the loss stays valid when a job
    trains its data more than once. ``rollout_unit`` is the
    rows that one optimizer step keeps together: ``"sample"`` or
    ``"comparison_set"``.

    Purpose: ``prepare_tinker_job`` calls ``prepare`` with a job's complete data.
    ``prepare`` returns the proposed objective state; the component commits it
    with the job's last checkpoint. Model-dependent terms stay in the loss family.
    """

    backend: ClassVar[str] = "tinker"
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


class AlgorithmObjective(TinkerObjective):
    """The objective of a job whose ``objective`` names a ``TinkerAlgorithm``: the algorithm's own values.

    Values: ``algorithm`` is the algorithm. ``name`` is its ``objective_name()``; ``loss_family``,
    ``supports_multiple_epochs`` and ``rollout_unit`` are the algorithm's.
    Purpose: ``resolve_objective`` makes one, so that the component reads an algorithm as it reads an objective.
    ``prepare`` is the algorithm's ``prepare_job``, and ``validate_scheduling`` is the algorithm's.
    """

    def __init__(self, algorithm: TinkerAlgorithm) -> None:
        self.algorithm = algorithm
        self.name = algorithm.objective_name()
        self.loss_family = algorithm.loss_family
        self.supports_multiple_epochs = algorithm.supports_multiple_epochs
        self.rollout_unit = algorithm.rollout_unit

    def validate_scheduling(self, scheduling: StepScheduling) -> None:
        self.algorithm.validate_scheduling(scheduling)

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        return self.algorithm.prepare_job(data, state)


#: The ``WeightTrainingRecipe.objectives`` key of a recipe's Tinker objectives and loss families.
OBJECTIVES_KEY = "tinker"


def check_objective(objective: TinkerObjective, name: str | None = None) -> TinkerObjective:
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


def resolve_objective(objective: str, recipe: RecipeObjectives) -> TinkerObjective:
    """The objective that a job's ``objective`` parameter names, for a recipe that provides ``recipe``.

    The order is fixed: a name of ``recipe.objectives``, then a built-in name (``BUILTIN_OBJECTIVES``), then a
    ``package.module:Name`` class reference. A class is imported (``reef.core.plugins.import_plugin_class``) and
    built without arguments. A ``TinkerAlgorithm`` class gives its ``AlgorithmObjective``; a ``TinkerObjective``
    class gives its instance. ``ValueError``: the name is unknown, or the class breaks the objective contract
    (``check_objective``); ``PluginConfigError``, a ``ValueError``: a reference is malformed, its module does not
    import, or it names no concrete ``TinkerAlgorithm`` or ``TinkerObjective`` class.
    """
    reference = recipe.objectives.get(objective)
    if reference is None:
        builtin = BUILTIN_OBJECTIVES.get(objective)
        if builtin is not None:
            return builtin
        if ":" not in objective:
            raise ValueError(
                f"unknown Tinker objective {objective!r}: "
                f"{resolution_choices(recipe.objectives, BUILTIN_OBJECTIVES)}; "
                "or name a 'package.module:WeightAlgorithm' class"
            )
        reference = objective
    declared = import_plugin_class(
        reference,
        (TinkerAlgorithm, TinkerObjective),  # type: ignore[type-abstract]  # the bases are values; the result is concrete
        setting="Tinker objective",
    )
    resolved: TinkerObjective
    if issubclass(declared, TinkerAlgorithm):
        resolved = AlgorithmObjective(declared())
    elif issubclass(declared, TinkerObjective):
        resolved = declared()
    else:
        raise TypeError(f"{reference!r} is no TinkerAlgorithm or TinkerObjective class")
    return check_objective(resolved, None if reference == objective else objective)


class SftObjective(TinkerObjective):
    """Train all samples in the data with the same weight, on Tinker's ``cross_entropy``."""

    name = "sft"
    loss_family = "sft"
    # The target is fixed and the loss reads no old-policy log probs. Thus each pass trains the same loss.
    supports_multiple_epochs = True

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        steps = next_steps(state)
        return TrainingSignal("train", {"steps": steps}, {"steps": steps, "samples": len(trajectories(data))})


#: Tinker's built-in objectives by name.
BUILTIN_OBJECTIVES: Mapping[str, TinkerObjective] = MappingProxyType({"sft": SftObjective()})
