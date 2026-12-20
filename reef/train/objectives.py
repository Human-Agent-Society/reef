"""The algorithms of a weight recipe, the ``objective`` of its jobs, and their resolution on a training backend.

A recipe names its algorithm in ``WeightTrainingRecipe.algorithm``: a built-in name, or one class for each backend.
Each job's ``objective`` parameter is the name, or the ``package.module:Name`` reference of the class for the
deployment's backend (``job_objective``). A name must be a built-in name of the backend (``check_objective_name``);
control checks it when it mounts a recipe. The backend resolves the objective to one algorithm instance
(``resolve_algorithm``): through its built-in names first, then as a reference that its environment imports
(``reef.train.slime_backend.objectives``, ``reef.train.tinker_backend.objectives``). This module imports no backend.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, TypeVar

from reef.core.plugins import import_plugin_class
from reef.protocol.training.job_data import JobData, trajectories
from reef.train.step_scheduling import StepScheduling


@dataclass(frozen=True, slots=True)
class TrainingSignal:
    """What an algorithm's ``prepare_job`` returns for one job: whether the job trains, and what its loss reads.

    Values: ``action`` is ``train`` or ``skip``. ``next_algorithm_state`` is the algorithm's state after the job,
    which the ``prepare_job`` of the next job gets. A ``skip`` job trains nothing and saves no checkpoint, so the
    component does not keep its ``next_algorithm_state``. ``metrics`` is the algorithm's telemetry, which the job
    reports in its metrics. ``advantages`` has one value for each trajectory, in the order of the job's data, or
    is None for a loss that reads none.
    Purpose: ``WeightAlgorithm.prepare_job`` of each backend returns it, and the backend's component reads it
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

    Values: ``backend`` is the key of the backends that run the class, which the backend's own base class sets
    (``slime``, or ``tinker`` for Tinker and Spindle); a backend states its key as
    ``TrainingBackendFacts.algorithm_backend``. A concrete class declares ``name``, the algorithm's non-empty name.
    A job's ``objective`` parameter selects a built-in algorithm by its name, and any other class by its
    ``package.module:Name`` reference (``job_objective``). ``loss_family`` is the name of the loss on the backend,
    and the prefix of its options there; a class that declares only ``name`` has it as ``loss_family`` too. A
    subclass of an algorithm that gives another ``name`` keeps the ``loss_family`` of its base: another algorithm
    with the same loss. A class that declares only ``loss_family`` has it as its name (``objective_name``).
    Purpose: ``declared_classes`` reads the values of the classes that a recipe names. The training component
    of the backend resolves a job's ``objective`` to one instance (``resolve_algorithm``), and calls its
    :meth:`prepare_job` and its loss.
    """

    backend: ClassVar[str] = ""
    loss_family: str = ""
    name: str = ""
    #: Whether the loss stays valid when a job trains its data more than once. Old-policy log-probs are computed
    #: once before the first pass, so later passes are off-policy: a clipped PPO-style ratio tolerates that, an
    #: unclipped one does not.
    supports_multiple_epochs: bool = False
    #: The rows that one optimizer step keeps together: ``"sample"`` or ``"comparison_set"``.
    rollout_unit: Literal["sample", "comparison_set"] = "sample"
    #: How many artifacts the data of a job may lag behind the served one: a non-negative int, or None for data of
    #: any age. 0 trains only the data of the served artifact: an on-policy loss. Control marks the
    #: samples past the bound stale (``reef.samples.staleness.lags_behind``), and no job trains them. A recipe file
    #: sets another bound as ``recipe.algorithm.max-artifact-lag``.
    max_artifact_lag: ClassVar[int | None] = 0

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name and not cls.loss_family:
            cls.loss_family = cls.name

    @classmethod
    def objective_name(cls) -> str:
        """The algorithm's name: ``name``, else ``loss_family``. A job selects a built-in algorithm by it."""
        return cls.name or cls.loss_family

    def validate_scheduling(self, scheduling: StepScheduling) -> None:
        """Raise ``ValueError`` for a job schedule whose passes this algorithm's loss cannot train correctly.

        ``scheduling`` is the job's ``StepScheduling``, the same type on every backend. The default refuses ``epochs`` above 1
        without ``supports_multiple_epochs``.
        """
        if scheduling.epochs > 1 and not self.supports_multiple_epochs:
            raise ValueError(
                f"objective {self.objective_name()!r} does not support {scheduling.epochs} epochs per job: "
                "its loss is not clipped for off-policy passes"
            )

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


def next_steps(state: Mapping[str, Any]) -> int:
    """The step counter of an algorithm's ``state`` plus one. ``ValueError``: it is not a non-negative int."""
    steps = state.get("steps", 0)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("algorithm state 'steps' must be a non-negative integer")
    return steps + 1


#: What a recipe's ``algorithm`` attribute holds: no algorithm, a built-in name or a reference, or its classes.
AlgorithmDeclaration = None | str | type[WeightAlgorithm] | tuple[type[WeightAlgorithm], ...]


def class_reference(declared: type) -> str:
    """The ``package.module:Name`` reference of a class, by which another process imports it."""
    return f"{declared.__module__}:{declared.__qualname__}"


def declared_classes(algorithm: AlgorithmDeclaration) -> dict[str, type[WeightAlgorithm]]:
    """The algorithm class of each backend that a recipe's ``algorithm`` names, by its ``WeightAlgorithm.backend``.

    ``algorithm`` is None (the recipe trains no job by default), a non-empty name (a built-in algorithm such as
    ``sft``, or a ``package.module:Name`` reference), one algorithm class, or one class for each backend. The result
    is empty for None and for a name. ``TypeError``: a value of another type, an empty name, a class without
    ``backend`` or without a name, or two classes of one backend.
    """
    if algorithm is None:
        return {}
    if isinstance(algorithm, str):
        if not algorithm.strip():
            raise TypeError("a recipe's algorithm is a non-empty name, or its algorithm classes")
        return {}
    by_backend: dict[str, type[WeightAlgorithm]] = {}
    for declared in algorithm if isinstance(algorithm, tuple) else (algorithm,):
        if not (isinstance(declared, type) and issubclass(declared, WeightAlgorithm)):
            raise TypeError(f"a recipe's algorithm is a name or algorithm classes, not {declared!r}")
        if not declared.backend or not declared.loss_family:
            raise TypeError(f"{declared.__name__} declares no name: an algorithm class sets name")
        if declared.backend in by_backend:
            raise TypeError(f"a recipe names one algorithm for each backend, and two for {declared.backend}")
        by_backend[declared.backend] = declared
    return by_backend


def declared_max_artifact_lag(algorithm: AlgorithmDeclaration) -> int | None:
    """The ``WeightAlgorithm.max_artifact_lag`` of the classes that a recipe's ``algorithm`` names, and the default of
    ``WeightAlgorithm`` for no algorithm and for a name. ``TypeError``: ``declared_classes`` refuses ``algorithm``, or
    two classes of it declare different bounds."""
    bounds = {declared.max_artifact_lag for declared in declared_classes(algorithm).values()}
    if len(bounds) > 1:
        raise TypeError("a recipe's algorithm classes declare one max_artifact_lag for every backend")
    return bounds.pop() if bounds else WeightAlgorithm.max_artifact_lag


def job_objective(algorithm: AlgorithmDeclaration, algorithm_backend: str | None) -> str | None:
    """The ``objective`` parameter of a job that trains a recipe's ``algorithm`` on a training backend whose
    algorithm classes have the ``WeightAlgorithm.backend`` key ``algorithm_backend``.

    ``algorithm_backend`` is the backend's ``TrainingBackendFacts.algorithm_backend``: None for a backend that
    resolves only its built-in names. The result is None for no algorithm, the name itself for a name, and the
    ``package.module:Name`` reference (``class_reference``) of the class of that backend for algorithm classes.
    ``TypeError``: ``declared_classes`` refuses ``algorithm``. ``ValueError``: ``algorithm`` names classes and none of
    them is of that backend.
    """
    classes = declared_classes(algorithm)
    if algorithm is None or isinstance(algorithm, str):
        return algorithm
    declared = None if algorithm_backend is None else classes.get(algorithm_backend)
    if declared is None:
        provided = ", ".join(f"{backend} ({cls.__name__})" for backend, cls in sorted(classes.items()))
        backend = (
            "a backend that runs only its built-in algorithms" if algorithm_backend is None else algorithm_backend
        )
        raise ValueError(f"the recipe's algorithm has a class for {provided}, and none for {backend}")
    return class_reference(declared)


def check_objective_name(objective: str, builtin_names: Collection[str], backend: str) -> None:
    """Raise ``ValueError`` when a job's ``objective`` is a name that is not in ``builtin_names``.

    ``objective`` is a name when it holds no ``:``; else it is a ``package.module:Name`` reference, which the check
    accepts without an import: the backend imports it when it resolves the objective (``resolve_algorithm``).
    ``builtin_names`` are the backend's built-in names (``TrainingBackendFacts.builtin_algorithms``), and
    ``backend`` names the backend in the message, which lists those names.
    """
    if ":" in objective or objective in builtin_names:
        return
    names = f"the built-in ones are {', '.join(sorted(builtin_names))}" if builtin_names else "it has no built-in one"
    raise ValueError(
        f"unknown {backend} objective {objective!r}: {names}; or name a 'package.module:WeightAlgorithm' class"
    )


#: A subclass of ``WeightAlgorithm``: the base class of one backend's algorithms.
AlgorithmT = TypeVar("AlgorithmT", bound=WeightAlgorithm)


def resolve_algorithm(objective: str, builtins: Mapping[str, str], base: type[AlgorithmT]) -> AlgorithmT:
    """The algorithm that a job's ``objective`` parameter names, on the backend of ``base``.

    ``objective`` is a name of ``builtins`` (the backend's built-in names, as references), else itself a
    ``package.module:Name`` reference, such as the class of a recipe's algorithm (``job_objective``). The class is
    imported (``reef.core.plugins.import_plugin_class``) and built without arguments, at each call.
    ``ValueError``: the name is unknown (``check_objective_name``); the algorithm declares no name (and so no
    ``loss_family``), or a ``supports_multiple_epochs`` that is not a bool; or a name of ``builtins`` gives a class of
    another name. ``PluginConfigError``, a ``ValueError``: a reference is malformed, its module does not import, or it
    names no concrete subclass of ``base``.
    """
    backend = base.backend.capitalize()
    check_objective_name(objective, builtins, backend)
    reference = builtins.get(objective, objective)
    algorithm = import_plugin_class(reference, base, setting=f"{backend} objective")()
    name = algorithm.objective_name()
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{reference!r} must declare a non-empty name")
    if not isinstance(algorithm.supports_multiple_epochs, bool):
        raise ValueError(f"{reference!r} must declare supports_multiple_epochs as a bool")
    if reference != objective and name != objective:
        raise ValueError(f"the built-in objective {objective!r} is a class whose name is {name!r}")
    return algorithm
