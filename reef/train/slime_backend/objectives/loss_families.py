"""Slime's loss families: their resolution in the service, the driver and the workers.

A loss family is a :class:`~reef.train.slime_backend.objectives.base.SlimeAlgorithm`. The family of a job's
algorithm is the algorithm's own class. The driver and the workers name it by a built-in name
(``BUILTIN_LOSS_FAMILIES``) when the class is that built-in family, and else by the ``package.module:SPEC``
reference of the class, where ``SPEC`` is a family class with a zero-argument constructor
(:func:`loss_family_reference`).

The driver stamps the family's reference on ``args.loss_family_ref``, and a worker process imports it
(:func:`resolve_args_loss_family`). This module never imports a method package by itself, and it imports no torch,
Ray or Slime.
"""

from __future__ import annotations

import functools
import importlib
from argparse import Namespace
from collections.abc import Mapping
from types import MappingProxyType

from reef.core.errors import InternalError
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import class_reference, import_plugin_class
from reef.train.slime_backend.objectives.base import WORKER_FUNCTION_ARGUMENTS, SlimeAlgorithm


class UnknownLossFamilyError(InternalError, RuntimeError):
    """Raised when the driver is asked to boot an unsupported loss family."""


#: The built-in families by name, as the references that the driver and the workers import.
BUILTIN_LOSS_FAMILIES: Mapping[str, str] = MappingProxyType(
    {
        "sft": "reef.train.slime_backend.objectives.sft:SftAlgorithm",
        "importance_sampling": "reef.train.slime_backend.objectives.importance_sampling:ImportanceSamplingAlgorithm",
        "slime": "reef.train.slime_backend.objectives.native:SlimeNativeAlgorithm",
        "sao": "reef.train.slime_backend.objectives.sao.algorithm:SaoAlgorithm",
        "sdft": "reef.train.slime_backend.objectives.sdft.algorithm:SdftAlgorithm",
        "opd": "reef.train.slime_backend.objectives.opd.algorithm:OpdAlgorithm",
        "opsd": "reef.train.slime_backend.objectives.opsd.algorithm:OpsdAlgorithm",
        "sdpo": "reef.train.slime_backend.objectives.sdpo.algorithm:SdpoAlgorithm",
        "tttd": "reef.train.slime_backend.objectives.tttd.algorithm:TttdAlgorithm",
        "openclawrl": "reef.train.slime_backend.objectives.openclawrl.algorithm:OpenclawrlAlgorithm",
    }
)


def loss_family_reference(family: SlimeAlgorithm) -> str:
    """The name or the reference by which the driver and the workers import the loss family of ``family``.

    ``family`` is a job's algorithm. The result is its ``loss_family`` when its class is the built-in family of that
    name, and else the ``package.module:SPEC`` reference of its class (``class_reference``).
    """
    reference = class_reference(type(family))
    return family.loss_family if BUILTIN_LOSS_FAMILIES.get(family.loss_family) == reference else reference


@functools.cache
def family_of_reference(reference: str) -> SlimeAlgorithm:
    """The family of the class ``reference``, built once in each process without arguments.

    ``UnknownLossFamilyError``: the reference is malformed or does not import, it names no concrete
    ``SlimeAlgorithm`` class, or the family declares no name.
    """
    try:
        family_class = import_plugin_class(
            reference,
            SlimeAlgorithm,  # type: ignore[type-abstract]  # the base is a value; the result is concrete
            setting="loss family",
        )
    except PluginConfigError as exc:
        raise UnknownLossFamilyError(str(exc)) from exc
    spec = family_class()
    if not isinstance(spec.loss_family, str) or not spec.loss_family.strip():
        raise UnknownLossFamilyError(f"loss family {reference!r} must declare a non-empty loss_family")
    # A wrong worker function fails here, in the training service, and not when a GPU worker starts.
    problems = spec.worker_function_problems()
    if problems:
        raise UnknownLossFamilyError("; ".join(problems))
    return spec


def resolve_loss_family(loss_family: str) -> SlimeAlgorithm:
    """The family that ``loss_family`` names: a built-in name, or else a ``package.module:SPEC`` reference.

    ``UnknownLossFamilyError``: the name is unknown, the reference does not resolve (``family_of_reference``), or a
    named family's class declares another name.
    """
    reference = BUILTIN_LOSS_FAMILIES.get(loss_family)
    if reference is None:
        if ":" not in loss_family:
            raise UnknownLossFamilyError(
                f"unsupported Slime loss family {loss_family!r}: the built-in ones are "
                f"{', '.join(sorted(BUILTIN_LOSS_FAMILIES))}; or name a 'package.module:SPEC' class"
            )
        reference = loss_family
    spec = family_of_reference(reference)
    if reference != loss_family and spec.loss_family != loss_family:
        raise UnknownLossFamilyError(
            f"loss family {loss_family!r} is the class {reference!r}, whose loss_family is {spec.loss_family!r}"
        )
    return spec


def resolve_args_loss_family(args: Namespace) -> SlimeAlgorithm:
    """Resolve the loss family a worker's ``args`` names.

    The driver stamps the canonical ``loss_family``, and the family's
    reference on ``loss_family_ref`` when it has one, so a fresh worker process
    imports the family by its reference. The reference wins when present.
    """
    return resolve_loss_family(getattr(args, "loss_family_ref", None) or args.loss_family)


def resolve_objective_paths(args: Namespace) -> None:
    """Set the dotted path of each worker function of the algorithm on ``args`` (worker-side).

    Called when a worker starts. The functions are the ones that the family's class names in its attributes
    (``SlimeAlgorithm.worker_functions``). The worker imports each one and sets its path on the argument of its
    kind (``WORKER_FUNCTION_ARGUMENTS``), where Slime and Reef's actor find it. An argument of a function that the class does not name stays unset.

    ``RuntimeError``: a reference names a module that does not import, or a function that its module does not
    hold; or the family needs a function that its class does not name. The message names the class and the
    attribute.
    """
    loss_family = getattr(args, "loss_family", None)
    if not loss_family:
        return
    spec = resolve_args_loss_family(args)
    class_name = type(spec).__name__
    missing = sorted(spec.needed_worker_functions() - set(spec.worker_functions()))
    if missing:
        raise RuntimeError(
            f"{class_name} names no worker function in {', '.join(missing)}: the loss family {loss_family!r} needs it"
        )
    # The worker imports each function now, so that a wrong reference fails at the worker's start and not at its
    # first optimizer step.
    paths: dict[str, str] = {}
    for attribute, reference in spec.worker_functions().items():
        function_module, _, function_name = reference.partition(":")
        try:
            getattr(importlib.import_module(function_module), function_name)
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                f"{class_name}.{attribute} names {reference!r}, which the worker cannot import: {error}"
            ) from error
        paths[WORKER_FUNCTION_ARGUMENTS[attribute]] = f"{function_module}.{function_name}"
    for arg_name, function_path in paths.items():
        setattr(args, arg_name, function_path)
