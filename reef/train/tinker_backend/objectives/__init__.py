"""The objectives of the Tinker backend, and Tinker's algorithms by the name that a job's ``objective`` parameter gives.

``base`` is the base class of every algorithm (``TinkerAlgorithm``): each names its Tinker loss and shapes its
inputs. ``losses`` holds the built-in losses, ``group_mean_baseline`` the built-in algorithm of the reward minus the
group's mean reward, and ``tttd`` the built-in TTT-Discover algorithm.

A job's ``objective`` names the ``TinkerAlgorithm`` that trains the job, which is also the job's loss: the built-in
name ``sft``, ``group_mean_baseline`` or ``tttd``, or the ``package.module:Name`` reference of a class, such as a recipe's algorithm
(``resolve_objective``). This module imports no Tinker SDK.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from reef.core.plugins import class_reference
from reef.train.objectives import resolve_algorithm
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm
from reef.train.tinker_backend.objectives.group_mean_baseline import GroupMeanBaselineAlgorithm
from reef.train.tinker_backend.objectives.losses import CrossEntropyLoss
from reef.train.tinker_backend.objectives.tttd import TttdTinkerAlgorithm

#: The built-in algorithms that a job names, as references. ``importance_sampling`` is no job's name: a recipe's
#: algorithm subclasses ``ImportanceSamplingLoss`` and gives its own name.
BUILTIN_ALGORITHMS: Mapping[str, str] = MappingProxyType(
    {
        "sft": class_reference(CrossEntropyLoss),
        "group_mean_baseline": class_reference(GroupMeanBaselineAlgorithm),
        "tttd": class_reference(TttdTinkerAlgorithm),
    }
)


def resolve_objective(objective: str) -> TinkerAlgorithm:
    """The new instance of the algorithm that a job's ``objective`` parameter names
    (``reef.train.objectives.resolve_algorithm``)."""
    return resolve_algorithm(objective, BUILTIN_ALGORITHMS, TinkerAlgorithm)  # type: ignore[type-abstract]
