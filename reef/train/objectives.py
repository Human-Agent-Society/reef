"""The training algorithms, the ``objective`` of a job, and their resolution on a training backend.

A job's ``objective`` parameter names its algorithm: a built-in name of the backend (``check_objective_name``), or the
``package.module:Name`` reference of a class. The backend resolves the objective to one algorithm instance
(``resolve_algorithm``): through its built-in names first, then as a reference that its environment imports
(``reef.train.slime_backend.objectives``, ``reef.train.tinker_backend.objectives``). This module imports no backend.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, TypeVar

from reef.core.plugins import import_plugin_class
from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.samples import TrajectorySample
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
    """The base class of an algorithm: how one job trains the weights.

    An algorithm has a name and two parts. :meth:`prepare_job` runs once for each job, before the training, and
    says whether the job trains and what its loss reads. The loss runs at each optimizer step in the training
    backend, where the model is. Each backend takes a loss in its own form, so each has a subclass that says how
    a class gives its loss: ``SlimeAlgorithm`` and ``TinkerAlgorithm``. A new algorithm subclasses the one of its
    backend.

    Values: ``backend`` is the key of the backends that run the class, which the backend's own base class sets
    (``slime``, or ``tinker`` for Tinker and Spindle); a backend states its key as
    ``TrainingBackendFacts.algorithm_backend``. A concrete class declares ``name``, the algorithm's non-empty name.
    A job's ``objective`` parameter selects a built-in algorithm by its name, and any other class by its
    ``package.module:Name`` reference. ``loss_family`` is the name of the loss on the backend,
    and the prefix of its options there; a class that declares only ``name`` has it as ``loss_family`` too. A
    subclass of an algorithm that gives another ``name`` keeps the ``loss_family`` of its base: another algorithm
    with the same loss. A class that declares only ``loss_family`` has it as its name (``objective_name``).
    Purpose: the training component of the backend resolves a job's ``objective`` to one instance (``resolve_algorithm``), and calls its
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


def group_attempts(group: Sequence[TrajectorySample]) -> tuple[tuple[TrajectorySample, ...], ...]:
    """Partition a comparison group's samples into attempts, grouping consecutive segments of one attempt.

    ``reef.core.trajectory.rendering.rendered_job_data`` splits a multi-turn trajectory that does not extend one
    prefix into ``n >= 2`` consecutive samples marked ``training["segment"] = {"index": i, "count": n}`` for
    ``0 <= i < n``. Unsegmented samples remain 1-element tuples. ``ValueError``: a segment mark is malformed,
    does not start at index 0, is truncated before ``count`` samples, breaks the consecutive
    ``0..count - 1`` run with matching ``count``, or crosses a ``group_id`` boundary.
    """

    def segment_mark(sample: TrajectorySample) -> tuple[int, int] | None:
        segment = sample.training.get("segment")
        if segment is None:
            return None
        if not isinstance(segment, Mapping) or set(segment) != {"index", "count"}:
            raise ValueError("training segment must be a mapping with keys 'index' and 'count'")
        index, count = segment["index"], segment["count"]
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 2
            or not 0 <= index < count
        ):
            raise ValueError(
                "training segment must hold integer index and count with count >= 2 and 0 <= index < count, "
                f"got {segment!r}"
            )
        return index, count

    attempts: list[tuple[TrajectorySample, ...]] = []
    position = 0
    while position < len(group):
        first = segment_mark(group[position])
        if first is None:
            attempts.append((group[position],))
            position += 1
            continue
        index, count = first
        if index != 0:
            raise ValueError(f"multi-segment attempt must start at segment index 0, got index {index} of {count}")
        end = position + count
        if end > len(group):
            raise ValueError(
                f"multi-segment attempt declares {count} segments, "
                f"but only {len(group) - position} remain in the group"
            )
        for offset in range(1, count):
            mark = segment_mark(group[position + offset])
            if mark != (offset, count):
                raise ValueError(
                    f"expected segment {offset} of {count} at group offset {position + offset}, got {mark!r}"
                )
            if group[position + offset].group_id != group[position].group_id:
                raise ValueError(
                    "segments of one attempt must share the same group_id, "
                    f"got {group[position].group_id!r} and {group[position + offset].group_id!r}"
                )
        attempts.append(tuple(group[position:end]))
        position = end
    return tuple(attempts)


def attempt_reward(attempt: Sequence[TrajectorySample]) -> float:
    """The shared finite reward of an attempt's segments.

    Reads ``trajectory_reward`` on every segment so a missing, non-finite, or mismatched reward cannot hide behind
    the first segment. ``ValueError``: the attempt is empty, a segment has no finite reward, or segments disagree
    on the reward.
    """
    if not attempt:
        raise ValueError("an attempt must contain at least one sample")
    rewards = [trajectory_reward(sample) for sample in attempt]
    reward = rewards[0]
    if any(other != reward for other in rewards[1:]):
        raise ValueError(f"segments of one attempt must share the same reward, got {rewards!r}")
    return reward


def next_steps(state: Mapping[str, Any]) -> int:
    """The step counter of an algorithm's ``state`` plus one. ``ValueError``: it is not a non-negative int."""
    steps = state.get("steps", 0)
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("algorithm state 'steps' must be a non-negative integer")
    return steps + 1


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
    ``package.module:Name`` reference. The class is imported (``reef.core.plugins.import_plugin_class``) and built
    without arguments, at each call. ``ValueError``: the name is unknown (``check_objective_name``); the algorithm
    declares no name (and so no ``loss_family``), a ``supports_multiple_epochs`` that is not a bool, or a
    ``max_artifact_lag``, which nothing reads; or a name of ``builtins`` gives a class of another name.
    ``PluginConfigError``, a ``ValueError``: a reference is malformed, its module does not import, or it names no
    concrete subclass of ``base``.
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
    if any("max_artifact_lag" in vars(declared) for declared in type(algorithm).__mro__):
        raise ValueError(
            f"{reference!r} declares max_artifact_lag, which has no effect; the recipe leaves old data out"
        )
    if reference != objective and name != objective:
        raise ValueError(f"the built-in objective {objective!r} is a class whose name is {name!r}")
    return algorithm
