"""The algorithms that a recipe provides to one training backend.

A recipe names its algorithm class in ``WeightTrainingRecipe.algorithm``; the class derives
``WeightTrainingRecipe.objectives`` from it, and the service passes the selected backend's declaration in the
training component's config. Each backend resolves a job's ``objective`` through it first, then through its
built-in objectives, then as a ``package.module:Name`` reference (``reef.train.slime_backend.objectives``,
``reef.train.tinker_backend.objectives``). This module imports no backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from reef.core.job_data import JobData, trajectories


class BackendObjective:
    """The base of each training backend's objective class: what a recipe's ``objective`` names.

    Values: ``backend`` is the key of the backend in ``WeightTrainingRecipe.objectives``, which the backend's own
    base class sets (``slime``, or ``tinker`` for Tinker and Spindle). A concrete class declares ``name``, the
    non-empty value of a job's ``objective`` parameter, and ``loss_family``, the name of its algorithm.
    Purpose: ``declared_objectives`` reads the three values of the classes that a recipe names.
    """

    backend: ClassVar[str] = ""
    name: str = ""
    loss_family: str = ""


@dataclass(frozen=True, slots=True)
class TrainingSignal:
    """What an algorithm's ``prepare_job`` returns for one job: whether the job trains, and what its loss reads.

    Values: ``action`` is ``train`` or ``skip``. ``next_algorithm_state`` is the algorithm's state after the job,
    which the ``prepare_job`` of the next job gets. A ``skip`` job trains nothing and saves no checkpoint, so the
    component does not keep its ``next_algorithm_state``. ``metrics`` is the algorithm's telemetry, which the job
    reports in its metrics. ``advantages`` has one value for each trajectory, in the order of the job's data, or
    is None for a loss that reads none.
    Purpose: ``BackendAlgorithm.prepare_job`` of each backend returns it, and the backend's component reads it
    before it trains the job. The Slime and the Tinker backend use this one type.
    """

    action: Literal["train", "skip"]
    next_algorithm_state: Mapping[str, Any]
    metrics: Mapping[str, Any] = field(default_factory=dict)
    advantages: tuple[float, ...] | None = None


class WeightAlgorithm:
    """The base class of a weight recipe's ``algorithm``: how one job trains the weights.

    An algorithm has a name and two parts. :meth:`prepare_job` runs once for each job, before the training, and
    says whether the job trains and what its loss reads. The loss runs at each optimizer step in the training
    backend, where the model is. Each backend takes a loss in its own form, so each has a subclass that says how
    a class gives its loss: ``SlimeAlgorithm`` and ``TinkerAlgorithm``. An algorithm of a recipe subclasses the
    one of its backend.

    Values: ``backend`` is the key of the backend, as in ``BackendObjective``. A concrete class declares
    ``name``, the algorithm's non-empty name: the value of a job's ``objective`` parameter that selects the
    algorithm. ``loss_family`` is the name of the loss on the backend, and the prefix of its options there; a
    class that declares only ``name`` has it as ``loss_family`` too. A subclass of an algorithm that gives another
    ``name`` keeps the ``loss_family`` of its base: another job name for the same loss. A class that declares
    only ``loss_family`` has it as its name (``objective_name``).
    Purpose: ``declared_objectives`` reads the values of the classes that a recipe names, and the training
    component of the backend calls :meth:`prepare_job` and the loss.
    """

    backend: ClassVar[str] = ""
    loss_family: str = ""
    name: str = ""

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name and not cls.loss_family:
            cls.loss_family = cls.name

    @classmethod
    def objective_name(cls) -> str:
        """The value of a job's ``objective`` parameter that selects the algorithm: ``name``, else ``loss_family``."""
        return cls.name or cls.loss_family

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """What one job trains, from the job's complete data and the algorithm's state after the jobs before.

        The result says whether the job trains, gives each sample's advantage when the loss reads one, and
        proposes the next state; the component commits the state with the job's last checkpoint. The method
        gets the complete data, so a statistic over a group of samples does not depend on how the backend cuts
        the job into optimizer steps. It mutates neither argument, and it runs without a model and without a GPU.
        Default: every job trains, without advantages, and the state counts the jobs (``steps``).
        """
        steps = next_steps(state)
        return TrainingSignal("train", {"steps": steps}, {"steps": steps, "samples": len(trajectories(data))})


#: The older names of ``WeightAlgorithm``.
Algorithm = WeightAlgorithm
BackendAlgorithm = WeightAlgorithm


def next_steps(state: Mapping[str, Any]) -> int:
    """The step counter of an algorithm's ``state`` plus one. ``ValueError``: it is not a non-negative int."""
    steps = state.get("steps", 0)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("algorithm state 'steps' must be a non-negative integer")
    return steps + 1


def check_reference_table(table: Mapping[str, str], setting: str) -> Mapping[str, str]:
    """A copy of ``table``. ``ValueError`` unless each key is a non-empty name without ``:`` and each
    value is a ``package.module:Name`` reference."""
    if not isinstance(table, Mapping):
        raise ValueError(f"{setting} must map names to 'package.module:Name' references")
    for name, reference in table.items():
        if not isinstance(name, str) or not name.strip() or ":" in name:
            raise ValueError(f"{setting} has the name {name!r}: a name is non-empty and has no ':'")
        if not isinstance(reference, str) or not all(reference.partition(":")[::2]):
            raise ValueError(f"{setting}[{name!r}] must be a 'package.module:Name' reference, not {reference!r}")
    return dict(table)


@dataclass(frozen=True)
class RecipeObjectives:
    """The objectives and loss families that a recipe provides to one training backend.

    Values: ``objectives`` maps an objective name to the ``package.module:Objective`` reference of the backend's
    objective class, and ``loss_families`` maps a loss family name to the ``package.module:Family`` reference of the
    backend's loss family class. A name is non-empty and has no ``:``; the class that a reference names declares
    that name (its ``name``, or its ``loss_family``), which the backend checks when it imports the class. Purpose: a
    recipe declares one for each backend in ``WeightTrainingRecipe.objectives``; the backend's training component
    gets the one of its backend (``to_json``, ``from_json``) and resolves names through it.
    """

    objectives: Mapping[str, str] = field(default_factory=dict)
    loss_families: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "objectives", check_reference_table(self.objectives, "objectives"))
        object.__setattr__(self, "loss_families", check_reference_table(self.loss_families, "loss_families"))

    def to_json(self) -> dict[str, dict[str, str]]:
        """This value as a JSON object, which ``from_json`` reads back."""
        return {"objectives": dict(self.objectives), "loss_families": dict(self.loss_families)}

    @classmethod
    def from_json(cls, value: Mapping[str, Mapping[str, str]]) -> RecipeObjectives:
        """The value of a ``to_json`` object. ``ValueError``: a key is unknown, or a table is malformed."""
        unknown = set(value) - {"objectives", "loss_families"}
        if unknown:
            raise ValueError(f"recipe objectives take no keys {sorted(unknown)}")
        return cls(value.get("objectives", {}), value.get("loss_families", {}))


#: The declaration of a recipe that provides no objective.
NO_RECIPE_OBJECTIVES = RecipeObjectives()


def resolution_choices(recipe_names: Mapping[str, str], builtin_names: Mapping[str, object]) -> str:
    """The names that a backend resolves, for an error message: the recipe's, then the built-in ones."""
    provided = ", ".join(sorted(recipe_names)) or "none"
    return f"the recipe provides {provided}; the built-in ones are {', '.join(sorted(builtin_names))}"


#: What a recipe's ``algorithm`` attribute holds: no algorithm, a built-in name or a reference, or its classes.
AlgorithmDeclaration = None | str | type[BackendAlgorithm] | tuple[type[BackendAlgorithm], ...]
#: What the older ``objective`` attribute of a recipe holds: nothing, a name, or its objective classes.
ObjectiveDeclaration = None | str | type[BackendObjective] | tuple[type[BackendObjective], ...]


def class_reference(declared: type) -> str:
    """The ``package.module:Name`` reference of a class, by which another process imports it."""
    return f"{declared.__module__}:{declared.__qualname__}"


def declared_algorithms(algorithm: AlgorithmDeclaration) -> tuple[str | None, dict[str, RecipeObjectives]]:
    """The name of each job's objective and the declaration for each backend, of a recipe that names ``algorithm``.

    ``algorithm`` is None (the recipe trains no job by default), a name (a built-in algorithm such as ``sft``, or
    a ``package.module:Name`` reference), one algorithm class, or one class for each backend. The name of a class
    is its ``objective_name()``. The class of one backend goes into that backend's ``RecipeObjectives`` by
    reference, under its name as the objective and under its ``loss_family`` as the loss family.
    ``TypeError``: a value of another type, an empty name, a class without ``loss_family``, two classes of one
    backend, or classes whose names differ.
    """
    if algorithm is None:
        return None, {}
    if isinstance(algorithm, str):
        if not algorithm.strip():
            raise TypeError("a recipe's algorithm is a non-empty name, or its algorithm classes")
        return algorithm, {}
    by_backend: dict[str, type[BackendAlgorithm]] = {}
    for declared in algorithm if isinstance(algorithm, tuple) else (algorithm,):
        if not (isinstance(declared, type) and issubclass(declared, BackendAlgorithm)):
            raise TypeError(f"a recipe's algorithm is a name or algorithm classes, not {declared!r}")
        if not declared.backend or not declared.loss_family:
            raise TypeError(f"{declared.__name__} declares no name: an algorithm class sets name")
        if declared.backend in by_backend:
            raise TypeError(f"a recipe names one algorithm for each backend, and two for {declared.backend}")
        by_backend[declared.backend] = declared
    names = {declared.objective_name() for declared in by_backend.values()}
    if len(names) != 1:
        raise TypeError(f"the algorithm classes of a recipe have one name, not {sorted(names)}")
    (name,) = names
    return name, {
        backend: RecipeObjectives({name: class_reference(declared)}, {declared.loss_family: class_reference(declared)})
        for backend, declared in by_backend.items()
    }


def declared_objectives(
    objective: ObjectiveDeclaration, algorithm: AlgorithmDeclaration
) -> tuple[str | None, dict[str, RecipeObjectives]]:
    """The objective's name and the declaration for each backend, of a recipe that names ``objective`` and ``algorithm``.

    Without ``objective``, the result is ``declared_algorithms(algorithm)``: the algorithm is the whole training
    of a job. The rest is the older form, in which a separate objective class prepares each job.
    ``objective`` is a name (a built-in objective, or a ``package.module:Name`` reference), one objective class,
    or one class for each backend. ``algorithm`` is then None (each objective's ``loss_family`` names a built-in
    algorithm), that name, one algorithm class, or one class for each backend. The classes of one backend go into
    that backend's ``RecipeObjectives`` by reference.
    ``TypeError``: a value of another type; the classes of an objective disagree on the name, or two are of one
    backend; an algorithm without an objective class of its backend whose ``loss_family`` is the algorithm's name.
    """
    if objective is None:
        return declared_algorithms(algorithm)
    if isinstance(objective, str):
        if not objective.strip():
            raise TypeError("a recipe's objective is a non-empty name, or its objective classes")
        if algorithm is not None and not isinstance(algorithm, str):
            raise TypeError(
                f"the objective {objective!r} is named, not declared: name the objective's class to give it an "
                "algorithm class"
            )
        return objective, {}
    objective_classes = objective if isinstance(objective, tuple) else (objective,)
    by_backend: dict[str, type[BackendObjective]] = {}
    for declared in objective_classes:
        if not (isinstance(declared, type) and issubclass(declared, BackendObjective)):
            raise TypeError(f"a recipe's objective is a name or objective classes, not {declared!r}")
        if not declared.backend or not declared.name:
            raise TypeError(f"{declared.__name__} declares no name: an objective class sets name and loss_family")
        if declared.backend in by_backend:
            raise TypeError(f"a recipe names one objective for each backend, and two for {declared.backend}")
        by_backend[declared.backend] = declared
    names = {declared.name for declared in objective_classes}
    if len(names) != 1:
        raise TypeError(f"the objective classes of a recipe have one name, not {sorted(names)}")
    algorithm_tables: dict[str, dict[str, str]] = {backend: {} for backend in by_backend}
    if isinstance(algorithm, str):
        for declared in objective_classes:
            if declared.loss_family != algorithm:
                raise TypeError(
                    f"{declared.__name__} trains the algorithm {declared.loss_family!r}, not {algorithm!r}"
                )
    elif algorithm is not None:
        for provided in algorithm if isinstance(algorithm, tuple) else (algorithm,):
            if not (isinstance(provided, type) and issubclass(provided, BackendAlgorithm)):
                raise TypeError(f"a recipe's algorithm is a name or algorithm classes, not {provided!r}")
            trained = by_backend.get(provided.backend)
            if trained is None or trained.loss_family != provided.loss_family or not provided.loss_family:
                raise TypeError(
                    f"{provided.__name__} is no algorithm of the recipe's objective on {provided.backend or 'a backend'}: "
                    "the objective class of that backend names it as its loss_family"
                )
            algorithm_tables[provided.backend][provided.loss_family] = class_reference(provided)
    (name,) = names
    return name, {
        backend: RecipeObjectives({name: class_reference(declared)}, algorithm_tables[backend])
        for backend, declared in by_backend.items()
    }
