"""The objectives of the Slime backend, and Slime's algorithms by the name that a job's ``objective`` parameter gives.

``base`` is the base class of every algorithm (``SlimeAlgorithm``), and ``loss_families`` resolves an algorithm by its
loss family. ``sft``, ``native``, ``importance_sampling/`` and ``sao/`` are the built-in loss families,
``score_centering/`` is a correction that a compatible family adds to its loss, and ``distill/`` is the base of the
distillation algorithms. ``sdft/``, ``opd/``, ``opsd/`` and ``sdpo/`` are the built-in distillation algorithms, each
a ``distill/`` subclass with its worker module. ``tttd/`` (TTT-Discover) and ``openclawrl/`` (OpenClaw-RL) are
built-in algorithms, each with its worker module.

A job's ``objective`` names the ``SlimeAlgorithm`` that trains the job: a built-in name (``BUILTIN_ALGORITHMS``), or
the ``package.module:Name`` reference of a class, such as a recipe's algorithm (``resolve_objective``). The driver
and the workers import the algorithm's loss family by its built-in name or its reference
(``reef.train.slime_backend.objectives.loss_families``). This module imports no torch, Ray or Slime, so a service validates a
job without the GPU stack.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from reef.train.objectives import resolve_algorithm
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES

#: The built-in algorithms that a job names, as references. ``slime_dataset`` is the algorithm of the ``slime`` loss
#: family. The families ``importance_sampling`` and ``slime`` are no job's name. Each other name is also the name of
#: its loss family.
BUILTIN_ALGORITHMS: Mapping[str, str] = MappingProxyType(
    {
        "sft": BUILTIN_LOSS_FAMILIES["sft"],
        "slime_dataset": BUILTIN_LOSS_FAMILIES["slime"],
        "sao": BUILTIN_LOSS_FAMILIES["sao"],
        "sdft": BUILTIN_LOSS_FAMILIES["sdft"],
        "opd": BUILTIN_LOSS_FAMILIES["opd"],
        "opsd": BUILTIN_LOSS_FAMILIES["opsd"],
        "sdpo": BUILTIN_LOSS_FAMILIES["sdpo"],
        "tttd": BUILTIN_LOSS_FAMILIES["tttd"],
        "openclawrl": BUILTIN_LOSS_FAMILIES["openclawrl"],
    }
)


def resolve_objective(objective: str) -> SlimeAlgorithm:
    """The new instance of the algorithm that a job's ``objective`` parameter names
    (``reef.train.objectives.resolve_algorithm``)."""
    return resolve_algorithm(objective, BUILTIN_ALGORITHMS, SlimeAlgorithm)  # type: ignore[type-abstract]
