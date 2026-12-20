"""Load selected component schemas, translate public paths, and validate their values.

Field declarations own types and defaults. Layout translation maps public YAML
sections and references onto those declarations without interpreting native backend options.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from reef.config.loading import interpolate_config_values
from reef.config.recipe_settings import recipe_config_arguments
from reef.config.settings import recipe_owned_config, service_config_arguments
from reef.config.training import training_recipe_config
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.config import RECIPE_STAGE_KEYS, stage_config_in_pipeline
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import weight_training_selection
from reef.control.recipe.registry import recipe_class_for
from reef.control.recipe.stages import pipeline_section
from reef.core.activation import ActivationRule
from reef.core.config import (
    ConfigArgument,
    config_arguments,
    config_metadata,
    config_value,
    interpolate_config,
    parse_config_values,
)
from reef.core.errors import DeployConfigError
from reef.core.plugins import PluginConfigError, PluginReference
from reef.evaluation.activation import EvaluationActivation, activation_setting
from reef.execution.executor.config import ExecutorSettings, WorkerResources, executor_settings
from reef.inference.registry import RuntimeFactory
from reef.storage.scenario.store import RECIPE_FILE_SECTIONS

_MISSING = object()
#: Appended to unknown-section and unknown-field errors.
LAYOUT_HINT = "see the configuration layout in docs/reference/configuration.rst"
#: The sections of a recipe object, which a scenario mounts (``ScenarioSettings.recipe``). A deployment file holds
#: none of them.
RECIPE_SECTIONS = ("recipe", *RECIPE_FILE_SECTIONS)
#: The sections of a deployment file.
DEPLOYMENT_SECTIONS = frozenset(
    {
        "reef",
        "inference",
        "teacher",
        "training",
        "storage",
        "data",
        "evaluation",
        "execution",
        "executors",
        "generator",
        "task_import",
        "observability",
        "harness",
        "sandbox",
    }
)
#: The settings that moved to the ``sandbox`` section: each old public path, and what a deployment file sets instead.
MOVED_SETTINGS: Mapping[tuple[str, ...], str] = {
    ("harness", "executor"): "sandbox.harness-runs.provider (local is now none, and sandbox is now host)",
    ("harness", "sandbox"): "sandbox.harness-runs, beside its provider",
    ("harness", "agent", "sandbox"): "sandbox.harness-agent.provider (bwrap and seatbelt are now host)",
    ("generator", "environment"): "sandbox.tasks.provider",
}
#: The deployment's model settings that RFC #1972 removed: each scenario names its model. A path matches with a hyphen
#: or an underscore in each name.
REMOVED_MODEL_SETTINGS = (
    ("inference", "model_path"),
    ("inference", "upstream_model"),
    ("inference", "remote", "model_path"),
)
#: What a deployment file does in place of a removed model setting.
MODEL_SETTING_REPLACEMENT = (
    "each scenario names its model: the recipe file's model, reef scenario mount --model, or the model of "
    "POST /reef/scenarios (docs/user-guide/recipes/recipe-file.rst#the-model)"
)
#: Public paths whose values move to another resolved path: the recipe's own fields, and the deployment's runtime.
SECTION_PATHS: Mapping[tuple[str, ...], tuple[str, ...]] = {
    ("recipe", "config"): ("reef", "data"),
    ("inference", "runtime"): ("reef", "runtime"),
}


@dataclass(frozen=True)
class DeploymentSettings:
    """Deployment-wide defaults; selected components declare their own fields."""

    run_dir: str = field(
        default=".reef/run",
        metadata=config_metadata(
            "Log directory of the processes that reef serve starts.",
            path=("run_dir",),
            public_path=("reef", "run_dir"),
        ),
    )
    ready_timeout: int = field(
        default=30,
        metadata=config_metadata(
            (
                "Readiness deadline of the Reef server in seconds; with Slime or Reef's serving "
                "engines it is at least training.ready-timeout. When set, it is also the deadline of "
                "a standalone local engine."
            ),
            path=("ready_timeout",),
            public_path=("reef", "ready_timeout"),
        ),
    )


def deployment_config_arguments() -> tuple[ConfigArgument, ...]:
    return config_arguments(DeploymentSettings)


def _take(values: dict[str, Any], path: tuple[str, ...]) -> Any:
    """Remove the value at ``path`` from ``values`` and return it, or ``_MISSING``. An object between the section and
    the value that the removal leaves empty is removed too, so it does not read as an unknown field."""
    node = values
    parents: list[tuple[dict[str, Any], str]] = []
    for index, part in enumerate(path):
        spellings = tuple(dict.fromkeys((part, part.replace("_", "-"))))
        present = [name for name in spellings if name in node]
        if len(present) > 1:
            raise DeployConfigError(f"duplicate config field: {'.'.join(path)}")
        if not present:
            return _MISSING
        key = present[0]
        if index == len(path) - 1:
            value = node.pop(key)
            # The section itself stays: an empty known section is allowed.
            for parent, name in reversed(parents[1:]):
                if parent[name]:
                    break
                parent.pop(name)
            return value
        parents.append((node, key))
        node = node[key]
        if not isinstance(node, dict):
            raise DeployConfigError(f"{'.'.join(path[:index + 1])} must be an object")
    return _MISSING


def _put(values: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node = values
    for part in path[:-1]:
        node = node.setdefault(part, {})
    node[path[-1]] = value


def _unknown(values: Mapping[str, Any], prefix: str = "") -> list[str]:
    """The path of each value left in ``values``: each leaf, and each empty object."""
    paths = []
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            paths.extend(_unknown(value, path))
        else:
            paths.append(path)
    return paths


def translate_layout(config: Mapping[str, Any], *, recipe: bool = False) -> dict[str, Any]:
    """Translate a deployment file's public sections to the resolved deployment layout; with ``recipe``, the sections
    of a recipe object (``RECIPE_SECTIONS``) alone.

    Raise ``DeployConfigError`` for an unknown section or field, for a setting that moved (``MOVED_SETTINGS``), for a
    removed model setting (``REMOVED_MODEL_SETTINGS``), and for a deployment file with a recipe section: a scenario
    mounts its recipe.
    """
    try:
        pending = copy.deepcopy(stage_config_in_pipeline(config) if recipe else dict(config))
    except RecipeConfigError as exc:
        raise DeployConfigError(str(exc)) from exc
    for path, replacement in MOVED_SETTINGS.items():
        node: Any = pending
        for part in path:
            node = node.get(part) if isinstance(node, Mapping) else None
        if node is not None:
            raise DeployConfigError(f"{'.'.join(path)} moved: set {replacement}")
    for path in REMOVED_MODEL_SETTINGS:
        node = pending
        for part in path:
            node = (
                next((value for key, value in node.items() if str(key).replace("-", "_") == part), None)
                if isinstance(node, Mapping)
                else None
            )
        if node is not None:
            name = ".".join(part.replace("_", "-") for part in path)
            raise DeployConfigError(f"{name} was removed: {MODEL_SETTING_REPLACEMENT}")
    # A section name, like a field name, can use a hyphen for an underscore.
    given = {section.replace("-", "_") for section in pending}
    if recipe:
        known_sections = set(RECIPE_SECTIONS)
    else:
        moved = sorted(given & set(RECIPE_SECTIONS))
        if moved:
            raise DeployConfigError(
                f"the deployment file holds no recipe: move its {', '.join(moved)} section{'s' if len(moved) > 1 else ''} "
                "to a recipe file, and mount it on a scenario with reef scenario mount "
                "(docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)"
            )
        known_sections = set(DEPLOYMENT_SECTIONS)
    extra = given - known_sections
    if extra:
        raise DeployConfigError(f"unknown config sections: {', '.join(sorted(extra))}; {LAYOUT_HINT}")
    resolved: dict[str, Any] = {"reef": {"host": "127.0.0.1"}, "run_dir": ".reef/run"}
    if recipe:
        resolved["reef"]["recipe"] = "recipe"
    for argument in (*service_config_arguments(), *recipe_config_arguments(), *deployment_config_arguments()):
        path = argument.public_path or argument.path
        value = _take(pending, path)
        if value is not _MISSING:
            _put(resolved, argument.path, value)
    for path, target in (
        *SECTION_PATHS.items(),
        (("execution",), ("execution",)),
        (("executors",), ("executors",)),
    ):
        value = _take(pending, path)
        if value is not _MISSING:
            _put(resolved, target, value)
    # Empty known sections and subsections are allowed; unknown empty objects are still typos.
    subsections = {
        ".".join(part.replace("-", "_") for part in (argument.public_path or argument.path)[:end])
        for argument in (*service_config_arguments(), *recipe_config_arguments(), *deployment_config_arguments())
        for end in range(2, len(argument.public_path or argument.path))
    }
    for section, content in pending.items():
        if not isinstance(content, Mapping):
            raise DeployConfigError(f"{section} must be an object")
        paths = [path for path in _unknown({section: content}) if path.replace("-", "_") not in subsections]
        if content and paths:
            raise DeployConfigError(f"unknown config fields: {', '.join(paths)}; {LAYOUT_HINT}")
    return resolved


def translate_override_key(key: str) -> str:
    """The resolved spelling of the command-line override ``key``: ``recipe.samples.<path>`` and
    ``recipe.jobs.<path>`` name the config of the recipe's stages, under ``pipeline``. Another key is unchanged."""
    for name, stage in RECIPE_STAGE_KEYS.items():
        prefix = f"recipe.{name}."
        if key.startswith(prefix):
            return f"pipeline.{stage}.config.{key.removeprefix(prefix)}"
    return key


def public_name(argument: ConfigArgument) -> str:
    """The hyphenated public spelling a diagnostic or error uses for one declared field."""
    return ".".join(argument.public_path or argument.path).replace("_", "-")


def reject_null_settings(config: Mapping[str, Any], arguments: tuple[ConfigArgument, ...]) -> None:
    """Treat an explicit ``null`` as a value: only an optional declaration accepts it.

    Omitting a field selects its default; writing ``null`` where the field is
    not optional is an error rather than a silent fallback to that default.
    """
    for argument in (*service_config_arguments(), *recipe_config_arguments(), *arguments):
        node: Any = config
        for key in argument.path[:-1]:
            node = node.get(key) if isinstance(node, Mapping) else None
        explicit_null = isinstance(node, Mapping) and argument.path[-1] in node and node[argument.path[-1]] is None
        if explicit_null and not argument.nullable:
            raise DeployConfigError(f"{public_name(argument)} does not accept null; omit the field to use its default")


def translate_recipe_fields(config: dict[str, Any], arguments: tuple[ConfigArgument, ...]) -> dict[str, Any]:
    """Translate selected recipe fields and owned sections from their public namespace."""
    recipe_arguments = [argument for argument in arguments if argument.public_path[:2] == ("recipe", "config")]
    if not recipe_arguments:
        return config
    resolved = copy.deepcopy(config)
    recipe_values = resolved.get("reef", {}).pop("data", {})
    if not isinstance(recipe_values, Mapping):
        raise DeployConfigError("recipe.config must be an object")
    by_name = {argument.name: argument for argument in recipe_arguments}
    seen = set()
    for name, value in recipe_values.items():
        name = name.replace("-", "_")
        if name in seen:
            raise DeployConfigError(f"duplicate recipe.config field: {name}")
        seen.add(name)
        if name not in by_name:
            raise DeployConfigError(f"unknown recipe.config field: {name}")
        _put(resolved, by_name[name].path, value)
    return resolved


def normalize_component_layout(config: dict[str, Any], arguments: tuple[ConfigArgument, ...]) -> dict[str, Any]:
    """Accept YAML field spellings from the selected component declarations."""
    resolved = translate_recipe_fields(config, arguments)
    for argument in arguments:
        node: Any = resolved
        for part in argument.path[:-1]:
            if not isinstance(node, dict):
                break
            node = node.get(part)
        if isinstance(node, dict):
            value = _take(node, (argument.path[-1],))
            if value is not _MISSING:
                node[argument.path[-1]] = value
    return resolved


def translate_references(config: dict[str, Any], arguments: tuple[ConfigArgument, ...]) -> dict[str, Any]:
    """Resolve public config references through the same field path declarations."""
    paths = {
        ".".join(argument.public_path or argument.path): ".".join(argument.path)
        for argument in (*service_config_arguments(), *arguments)
    }
    paths.update({".".join(public): ".".join(internal) for public, internal in SECTION_PATHS.items()})
    paths.update({f"recipe.{key}": f"pipeline.{stage}.config" for key, stage in RECIPE_STAGE_KEYS.items()})

    def convert(value: Any) -> Any:
        if isinstance(value, str):

            def replace_reference(match: re.Match[str]) -> str:
                reference = match.group(1).replace("-", "_")
                for source in sorted(paths, key=len, reverse=True):
                    if reference == source or reference.startswith(source + "."):
                        return "${" + paths[source] + match.group(1)[len(source) :] + "}"
                return match.group(0)

            return re.sub(r"\$\{([^}]+)\}", replace_reference, value)
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return convert(config)


_EXECUTION_ROLES = ("training", "rollout", "evolution", "generator")


def class_reference(declared: type) -> str:
    """The ``package.module:ClassName`` of the class ``declared``."""
    return f"{declared.__module__}:{declared.__qualname__}"


def named_stages(pipeline: object, recipe_type: type[Recipe]) -> dict[str, Any]:
    """The ``pipeline`` section ``pipeline``, with each stage that names no ``module`` naming the class that
    ``recipe_type`` declares for it (``Recipe.pipeline_spec``).

    Each stage keeps its ``config``. The section spells each stage with its new key (``pipeline_section``). The
    class that a stage names is the class the recipe builds for it, so the stages that the recipe builds do not
    change. Raise ``DeployConfigError`` for a section or a stage that is not an object.
    """
    try:
        section = pipeline_section(pipeline)
    except PluginConfigError as exc:
        raise DeployConfigError(str(exc)) from exc
    spec = recipe_type.pipeline_spec()
    for stage, declared in (("samples", spec.samples), ("jobs", spec.jobs)):
        value = section.get(stage) or {}
        if not isinstance(value, Mapping):
            raise DeployConfigError(f"pipeline.{stage} must be an object")
        if "module" not in value:
            section[stage] = {**value, "module": class_reference(declared)}
    return section


def default_activation(recipe_type: type[Recipe]) -> dict[str, Any]:
    """The ``activation`` section of the rule that ``recipe_type`` activates new artifacts with when the deployment
    sets none.

    A ``WeightTrainingRecipe`` decides with its ``evaluation`` class: the class itself when it is an
    ``ActivationRule``, else an ``EvaluationActivation`` of it (``WeightTrainingRecipe.activation_rule``). Any other
    recipe, a composite too, activates with ``always``.
    """
    if not issubclass(recipe_type, WeightTrainingRecipe):
        return {"module": "always", "config": {}}
    evaluation = recipe_type.evaluation
    if issubclass(evaluation, ActivationRule):
        return activation_setting(PluginReference(evaluation, {}))
    return {"module": class_reference(EvaluationActivation), "config": {"evaluation": class_reference(evaluation)}}


def name_recipe_classes(config: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the resolved deployment ``config`` that names each stage class, the report type and the activation
    rule of the recipe.

    It changes only a deployment whose ``reef.recipe`` is a ``package.module:ClassName``: a bare name is ``recipe``
    or a YAML preset, which sets its stages in its own file. The ``pipeline`` section names the stage classes of that
    recipe class (``named_stages``), ``report`` names its report type when the file sets none and the class
    declares one, and ``activation`` names its rule when the file sets none (``default_activation``). For a
    ``CompositeRecipe``, each component's ``pipeline`` section and ``report`` name the classes of that component's
    recipe, and a top-level ``pipeline`` section, which belongs to the component that trains weights, names that
    component's classes. Thus a process can read these classes from the configuration, without
    the recipe class.
    """
    reference = config.get("reef", {}).get("recipe")
    recipe_type = recipe_class_for(reference) if isinstance(reference, str) and ":" in reference else None
    if recipe_type is None:
        return dict(config)
    named = copy.deepcopy(dict(config))
    if named.get("activation") is None:
        named["activation"] = default_activation(recipe_type)
    weight_training = weight_training_selection(recipe_type, named.setdefault("reef", {}))
    if not issubclass(recipe_type, CompositeRecipe):
        named["pipeline"] = named_stages(named.get("pipeline"), recipe_type)
        if named.get("report") is None and recipe_type.report is not None:
            named["report"] = class_reference(recipe_type.report)
        return named
    components = named.get("reef", {}).get("components", {})
    for section in components.values():
        # The recipe loader reports a component that is not an object or names no recipe class.
        if not isinstance(section, dict) or not isinstance(section.get("implementation"), str):
            continue
        component_type = recipe_class_for(section["implementation"])
        if component_type is None:
            continue
        component_config = section.setdefault("config", {})
        component_config["pipeline"] = named_stages(component_config.get("pipeline"), component_type)
        if section.get("report") is None and component_type.report is not None:
            section["report"] = class_reference(component_type.report)
    if named.get("pipeline") is not None and weight_training is not None:
        named["pipeline"] = named_stages(named["pipeline"], weight_training[0])
    return named


def selected_weight_training(
    recipe_type: type[Recipe], config: Mapping[str, Any]
) -> type[WeightTrainingRecipe] | None:
    """The class a deployment of ``recipe_type`` trains weights with: itself, or a component it names."""
    reef = config.get("reef", {})
    if not isinstance(reef, Mapping):
        return None
    selected = weight_training_selection(recipe_type, reef)
    return None if selected is None else selected[0]


def _recipe_definition(config: Mapping[str, Any]) -> tuple[type[Recipe] | None, tuple[str, ...]]:
    reference = config_value(config, "reef", "recipe", expand=False)
    if isinstance(reference, str) and (":" in reference or reference == "recipe"):
        recipe_type = recipe_class_for(reference)
        prefix = (
            ("reef",)
            if recipe_type is not None and issubclass(recipe_type, WeightTrainingRecipe)
            else ("reef", "data")
        )
        return recipe_type, prefix
    # A separately stored named preset is resolved by the recipe registry;
    # do not advertise fields for a class that the launcher has not selected.
    return None, ()


def component_config_arguments(config: Mapping[str, Any]) -> tuple[ConfigArgument, ...]:
    """Inspect only the selected class; never construct a recipe or runtime."""
    arguments: list[ConfigArgument] = list(deployment_config_arguments())
    recipe_type, prefix = _recipe_definition(config)
    if recipe_type is not None:
        arguments.extend(
            replace(argument, public_path=("recipe", "config", argument.name))
            for argument in config_arguments(recipe_type, prefix=prefix)
        )
        arguments.extend(
            ConfigArgument(
                section,
                ("reef", section),
                "object",
                False,
                {},
                f"Recipe-owned {section} configuration.",
                public_path=("recipe", "config", section),
            )
            for section in recipe_type.config_sections
        )
    arguments.append(
        ConfigArgument(
            "runtime_type",
            ("reef", "runtime", "type"),
            "str",
            True,
            None,
            "The runtime factory of a deployment that trains no weights: inference_proxy, tinker or another "
            "registered type.",
            public_path=("inference", "runtime", "type"),
        )
    )
    runtime = config.get("reef", {}).get("runtime", {})
    if isinstance(runtime, Mapping) and isinstance(runtime.get("type"), str):
        factory = RuntimeFactory.named(runtime["type"])
        settings_type = factory.config_type()
        if settings_type is not None:
            arguments.extend(
                replace(argument, public_path=("inference", "runtime", argument.name))
                for argument in config_arguments(settings_type, prefix=("reef", "runtime"))
            )
    for role in _EXECUTION_ROLES:
        prefix = ("execution", role)
        arguments.extend(config_arguments(ExecutorSettings, prefix=prefix))
        arguments.extend(config_arguments(WorkerResources, prefix=(*prefix, "resources")))
    profiles = config.get("executors", {})
    if isinstance(profiles, Mapping):
        for name in profiles:
            prefix = ("executors", name)
            arguments.extend(config_arguments(ExecutorSettings, prefix=prefix))
            arguments.extend(config_arguments(WorkerResources, prefix=(*prefix, "resources")))
    # Namespaces may reuse field names; every flag is a full path.
    public_flags = {
        flag for argument in service_config_arguments() for flag in (*argument.flags, *argument.negative_flags)
    }
    seen = public_flags | {"--provider", "--model", "--config", "-c", "--help", "-h"}
    for argument in arguments:
        for flag in (*argument.flags, *argument.negative_flags):
            if flag in seen:
                raise ValueError(f"component config flag conflicts with an existing setting: {flag}")
            seen.add(flag)
    return tuple(arguments)


def normalize_component_config(config: Mapping[str, Any], arguments: tuple[ConfigArgument, ...]) -> dict[str, Any]:
    """Validate supplied component fields, preserving omission and opaque maps."""
    normalized = copy.deepcopy(dict(config))
    for argument in arguments:
        node: Any = normalized
        for key in argument.path[:-1]:
            if not isinstance(node, Mapping):
                break
            node = node.get(key)
        if not isinstance(node, dict) or argument.path[-1] not in node:
            continue
        value = node[argument.path[-1]]
        # Flat recipe YAML has historically treated an empty key as omitted.
        if value is None and argument.path[:1] == ("reef",) and len(argument.path) == 2:
            continue
        value = interpolate_config_values(normalized, value)
        node[argument.path[-1]] = parse_config_values((argument,), {argument.name: value})[argument.name]
    recipe_type, _ = _recipe_definition(normalized)
    if recipe_type is not None and issubclass(recipe_type, WeightTrainingRecipe):
        training_recipe_config(recipe_type, recipe_owned_config(normalized["reef"]), model_path="")
    elif recipe_type is not None:
        data = normalized.get("reef", {}).get("data", {})
        parse_config_values(config_arguments(recipe_type), data, include_defaults=False)
    runtime = normalized.get("reef", {}).get("runtime")
    if runtime is not None and runtime != {}:
        if not isinstance(runtime, Mapping) or not isinstance(runtime.get("type"), str):
            raise ValueError("reef.runtime must be an object with a runtime type")
        runtime = dict(runtime)
        runtime["type"] = interpolate_config(normalized, runtime["type"])
        factory = RuntimeFactory.named(runtime["type"])
        factory.parse_config(runtime, os.environ)
    execution = normalized.get("execution", {})
    if not isinstance(execution, Mapping) or set(execution) - set(_EXECUTION_ROLES):
        raise ValueError("execution must be an object with training, rollout, evolution or generator roles")
    for selection in execution.values():
        executor_settings(normalized, selection)
    return normalized
