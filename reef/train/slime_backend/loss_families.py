"""Slime's loss families: their resolution in the service, the driver and the workers.

A loss family is a :class:`~reef.train.slime_backend.algorithm.SlimeAlgorithm`. An objective names its family in
``loss_family``: a name that the recipe provides (``WeightTrainingRecipe.objectives``), a built-in name
(``BUILTIN_LOSS_FAMILIES``), or a ``package.module:SPEC`` reference, where ``SPEC`` is a family class with a
zero-argument constructor.

A worker process starts without the recipe's declaration. The driver therefore stamps the family's reference on
``args.loss_family_ref`` (:func:`loss_family_reference`), and the worker imports it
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
from reef.core.plugins import PluginConfigError, import_plugin_class
from reef.train.objectives import NO_RECIPE_OBJECTIVES, RecipeObjectives, resolution_choices
from reef.train.slime_backend.algorithm import WORKER_FUNCTION_ARGUMENTS, WORKER_HOOKS, SlimeAlgorithm


class UnknownLossFamilyError(InternalError, RuntimeError):
    """Raised when the driver is asked to boot an unsupported loss family."""


#: The built-in families by name, as the references that the driver and the workers import.
BUILTIN_LOSS_FAMILIES: Mapping[str, str] = MappingProxyType(
    {
        "sft": "reef.train.slime_backend.sft:SftAlgorithm",
        "importance_sampling": "reef.train.slime_backend.importance_sampling:ImportanceSamplingAlgorithm",
        "slime": "reef.train.slime_backend.native:SlimeNativeAlgorithm",
    }
)


def loss_family_reference(loss_family: str, recipe: RecipeObjectives = NO_RECIPE_OBJECTIVES) -> str | None:
    """The ``package.module:SPEC`` reference that ``loss_family`` names, for a recipe that provides ``recipe``.

    The order is fixed: a name of ``recipe.loss_families``, then a built-in name, then ``loss_family`` itself when
    it is a reference. None for another name.
    """
    reference = recipe.loss_families.get(loss_family) or BUILTIN_LOSS_FAMILIES.get(loss_family)
    if reference is None and ":" in loss_family:
        return loss_family
    return reference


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
    return spec


def resolve_loss_family(loss_family: str, recipe: RecipeObjectives = NO_RECIPE_OBJECTIVES) -> SlimeAlgorithm:
    """The family that ``loss_family`` names, for a recipe that provides ``recipe``, in the order of
    ``loss_family_reference``.

    ``UnknownLossFamilyError``: the name is unknown, the reference does not resolve (``family_of_reference``), or a
    named family's class declares another name.
    """
    reference = loss_family_reference(loss_family, recipe)
    if reference is None:
        raise UnknownLossFamilyError(
            f"unsupported Slime loss family {loss_family!r}: "
            f"{resolution_choices(recipe.loss_families, BUILTIN_LOSS_FAMILIES)}; "
            "or name a 'package.module:SPEC' class"
        )
    spec = family_of_reference(reference)
    if reference != loss_family and spec.loss_family != loss_family:
        raise UnknownLossFamilyError(
            f"loss family {loss_family!r} is the class {reference!r}, whose loss_family is {spec.loss_family!r}"
        )
    return spec


def resolve_args_loss_family(args: Namespace) -> SlimeAlgorithm:
    """Resolve the loss family a worker's ``args`` names.

    The driver stamps the canonical ``loss_family``, and the family's
    reference on ``loss_family_ref`` when it has one: the recipe's
    declaration does not travel with the Namespace, so a fresh worker process
    imports the family by its reference. The reference wins when present.
    """
    return resolve_loss_family(getattr(args, "loss_family_ref", None) or args.loss_family)


def resolve_objective_paths(args: Namespace) -> None:
    """Set the dotted path of each worker function of the algorithm on ``args`` (worker-side).

    Called when a worker starts, and when a job switches the worker to another family. The functions are the
    ones that the family's class names in its attributes (``SlimeAlgorithm.worker_functions``). The worker
    imports each one and sets its path on the argument of its kind (``WORKER_FUNCTION_ARGUMENTS``), where Slime
    and Reef's actor find it.

    The older form: the worker first imports the family's worker module
    (``SlimeAlgorithm.worker_module_path``), whose ``@worker_hook`` decorators register its functions. A family
    without that module registers none. A function that the class names replaces a registered one of the same
    argument.

    ``RuntimeError``: a reference names a module that does not import, or a function that its module does not
    hold; or the family needs a function that its class does not name and its worker module does not register.
    The message names the class and the attribute. An import failure from inside a worker module of the older
    form propagates, so a broken worker dependency cannot silently disable the training objective.
    """
    loss_family = getattr(args, "loss_family", None)
    if not loss_family:
        return
    spec = resolve_args_loss_family(args)
    class_name = type(spec).__name__

    # The older form: the functions that the family's worker module registers.
    module_path = spec.worker_module_path()
    try:
        importlib.import_module(module_path)
    except ModuleNotFoundError as error:
        if error.name != module_path:
            raise
        paths: dict[str, str] = {}
    else:
        paths = {
            arg_name: f"{module_path}.{fn_name}" for arg_name, fn_name in WORKER_HOOKS.get(module_path, {}).items()
        }

    # The functions that the class names. The worker imports each one now, so that a wrong reference fails at
    # the worker's start and not at its first optimizer step.
    for attribute, reference in spec.worker_functions().items():
        function_module, _, function_name = reference.partition(":")
        try:
            getattr(importlib.import_module(function_module), function_name)
        except (ImportError, AttributeError) as error:
            raise RuntimeError(
                f"{class_name}.{attribute} names {reference!r}, which the worker cannot import: {error}"
            ) from error
        paths[WORKER_FUNCTION_ARGUMENTS[attribute]] = f"{function_module}.{function_name}"

    required_arguments = set(spec.required_objective_hooks)
    if spec.loss_type == "custom_loss":
        required_arguments.add("custom_loss_function_path")
    if spec.uses_pg_loss_primitive:
        required_arguments.add("custom_pg_loss_function_path")
    missing_arguments = required_arguments.difference(paths)
    if missing_arguments:
        attributes = [
            attribute for attribute, argument in WORKER_FUNCTION_ARGUMENTS.items() if argument in missing_arguments
        ]
        raise RuntimeError(
            f"{class_name} names no worker function in {', '.join(attributes)}, and its worker module "
            f"{module_path} registers none: the loss family {loss_family!r} needs "
            f"{', '.join(sorted(missing_arguments))}"
        )
    for arg_name, function_path in paths.items():
        setattr(args, arg_name, function_path)


def reset_objective_paths(args: Namespace) -> None:
    """Clear the path of every worker function on ``args``, before another family resolves its own.

    A job of another loss family re-points the worker (see
    ``worker_hooks.switch_loss_family``); a function of the previous family
    that the next one does not have must not stay on ``args``.
    """
    registered = {arg_name for hooks in WORKER_HOOKS.values() for arg_name in hooks}
    for arg_name in registered.union(WORKER_FUNCTION_ARGUMENTS.values()):
        setattr(args, arg_name, None)
