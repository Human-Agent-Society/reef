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
from reef.train.slime_backend.algorithm import WORKER_HOOKS, SlimeAlgorithm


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
    """Resolve custom objective function paths onto ``args`` (worker-side).

    Called during worker init.  Imports the algorithm's worker module
    (``SlimeAlgorithm.worker_module_path``: the module that the class names in
    ``worker_module``, else ``objective`` beside the class's module), which
    triggers its ``@worker_hook`` decorators, and projects each registered
    dotted path onto ``args``.  A family without a worker module is
    skipped when it declares no hooks.  Import failures raised from
    inside a worker module propagate so a broken worker dependency cannot
    silently disable the training objective.
    """
    loss_family = getattr(args, "loss_family", None)
    if not loss_family:
        return
    spec = resolve_args_loss_family(args)
    required_hooks = set(spec.required_objective_hooks)
    if spec.loss_type == "custom_loss":
        required_hooks.add("custom_loss_function_path")
    if spec.uses_pg_loss_primitive:
        required_hooks.add("custom_pg_loss_function_path")

    module_path = spec.worker_module_path()
    try:
        importlib.import_module(module_path)
    except ModuleNotFoundError as error:
        if error.name == module_path:
            if not required_hooks:
                return
            hooks = ", ".join(sorted(required_hooks))
            raise RuntimeError(
                f"loss family {loss_family!r} requires objective hooks {hooks}, but {module_path} is missing"
            ) from error
        raise

    registered = WORKER_HOOKS.get(module_path, {})
    missing_hooks = required_hooks.difference(registered)
    if missing_hooks:
        hooks = ", ".join(sorted(missing_hooks))
        raise RuntimeError(f"loss family {loss_family!r} did not register required objective hooks: {hooks}")
    for arg_name, fn_name in registered.items():
        setattr(args, arg_name, f"{module_path}.{fn_name}")


def reset_objective_paths(args: Namespace) -> None:
    """Clear every objective hook path a family registered in this worker, before another family resolves its own.

    A job of another loss family re-points the worker (see
    ``worker_hooks.switch_loss_family``); a hook the previous family
    registered and the next one does not must not stay on ``args``.
    """
    for arg_name in {name for hooks in WORKER_HOOKS.values() for name in hooks}:
        setattr(args, arg_name, None)
