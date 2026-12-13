"""Parsing and validation for recipe YAML configuration and environment."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from reef.control.recipe.base import Recipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.registry import recipe_class_for
from reef.control.recipe.stages import pipeline_section
from reef.core.plugins import PluginConfigError


def load_recipe_config(path: str | Path) -> dict[str, Any]:
    """Load a recipe file in the public layout and return its flat recipe config."""
    config_path = Path(path)
    try:
        loaded = yaml.safe_load(config_path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise RecipeConfigError(f"cannot load recipe config {config_path}: {exc}") from exc
    return recipe_config_from_file_layout(loaded)


def recipe_config_from_mapping(loaded: Any) -> dict[str, Any]:
    """Validate a flat recipe config: the internal config a Recipe reads, never a user file's layout."""
    if not isinstance(loaded, Mapping):
        raise RecipeConfigError("recipe config must be a YAML object")
    config = dict(loaded)
    if not isinstance(config.get("implementation"), str) or not config["implementation"]:
        raise RecipeConfigError("recipe config must contain a non-empty 'implementation'")
    for section in ("data", "runtime", "model", "rollout", "optimization"):
        value = config.get(section, {})
        if not isinstance(value, Mapping):
            raise RecipeConfigError(f"recipe config '{section}' must be an object")
        config[section] = dict(value)
    return config


def runs_without_training(recipe_class: type[Recipe]) -> bool:
    """Whether the class defines a call and needs no training component of its own."""
    return recipe_class.trained_component is None and (
        recipe_class.run is not Recipe.run or recipe_class.next_step is not Recipe.next_step
    )


def recipe_on_trainer(config: Mapping[str, Any]) -> dict[str, Any]:
    """Register a directly mounted callable by class name on the record-only trainer.

    Use the same policy and name checks as for a file that lists the callable in ``recipes``.
    """
    section = config.get("recipe")
    if not isinstance(section, Mapping):
        return dict(config)
    reference = section.get("implementation")
    selected = recipe_class_for(reference) if isinstance(reference, str) else None
    if selected is None or not runs_without_training(selected):
        return dict(config)
    recipes = config.get("recipes", {})
    if not isinstance(recipes, Mapping):
        raise RecipeConfigError("recipes must be an object")
    name = selected.__name__
    if name in recipes:
        raise RecipeConfigError(f"duplicate recipe name: {name}")
    trainer = dict(section)
    called = {"implementation": reference, "config": trainer.pop("config", {})}
    return {**config, "recipe": {**trainer, "implementation": "recipe"}, "recipes": {**recipes, name: called}}


#: The keys of a file's ``recipe`` section that hold the config of a recipe's stage, and the key of that stage in
#: the ``pipeline`` section.
RECIPE_STAGE_KEYS: Mapping[str, str] = {"samples": "samples", "jobs": "jobs"}


def stage_config_in_pipeline(config: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``config``, a file's sections, with ``recipe.samples`` and ``recipe.jobs`` moved into ``pipeline``.

    ``recipe.samples`` becomes ``pipeline.samples.config``, the config of the recipe's samples class, and
    ``recipe.jobs`` becomes ``pipeline.jobs.config``, the config of its jobs class. Carry the named recipes and
    their policy with the stages of the trainer that runs them. Raise ``RecipeConfigError`` for an invalid
    section or for two sources of the same setting.
    """
    resolved = dict(config)
    if isinstance(resolved.get("pipeline"), Mapping):
        try:
            resolved["pipeline"] = pipeline_section(resolved["pipeline"])
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc
    if "run-policy" in resolved:
        if "run_policy" in resolved:
            raise RecipeConfigError("duplicate config section: run_policy")
        resolved["run_policy"] = resolved.pop("run-policy")
    stages = resolved.get("pipeline", {})
    if not isinstance(stages, Mapping):
        raise RecipeConfigError("pipeline must be an object")
    if ("recipes" in stages or "run_policy" in stages) and ("recipes" in resolved or "run_policy" in resolved):
        raise RecipeConfigError("recipes and run_policy belong together beside pipeline")
    pipeline = dict(stages)
    if "run_policy" in resolved and "recipes" not in resolved:
        raise RecipeConfigError("run_policy requires recipes")
    if "recipes" in resolved:
        if pipeline.get("procedure") is not None:
            raise RecipeConfigError("recipes and pipeline.procedure cannot be combined")
        for key in ("recipes", "run_policy"):
            if key in resolved:
                value = resolved.pop(key)
                if not isinstance(value, Mapping):
                    raise RecipeConfigError(f"{key} must be an object")
                pipeline[key] = dict(value)
        resolved["pipeline"] = pipeline
    recipe = resolved.get("recipe")
    if not isinstance(recipe, Mapping) or not any(key in recipe for key in RECIPE_STAGE_KEYS):
        return resolved
    recipe = dict(recipe)
    for key, stage in RECIPE_STAGE_KEYS.items():
        if key not in recipe:
            continue
        stage_section = pipeline.get(stage) or {}
        if not isinstance(stage_section, Mapping):
            raise RecipeConfigError(f"pipeline.{stage} must be an object")
        if "config" in stage_section:
            raise RecipeConfigError(f"recipe.{key} and pipeline.{stage}.config both set the {stage} config; keep one")
        pipeline[stage] = {**stage_section, "config": recipe.pop(key)}
    resolved["recipe"] = recipe
    resolved["pipeline"] = pipeline
    return resolved


def recipe_config_from_section(section: Any, path: str, framework_sections: tuple[str, ...] = ()) -> dict[str, Any]:
    """Read a ``{implementation, config, report}`` section into a flat recipe config, before validation.

    ``path`` names the section in error messages: ``recipe`` in a file, or
    ``components.<name>`` in a composite recipe. A field under ``config`` goes
    to ``data`` unless the recipe class declares it in ``config_sections`` or
    the caller names it in ``framework_sections``.
    """
    implementation = section.get("implementation") if isinstance(section, Mapping) else None
    recipe_type = recipe_class_for(implementation) if isinstance(implementation, str) else None
    if not isinstance(section, Mapping) or recipe_type is None:
        raise RecipeConfigError(
            f"{path}.implementation must name a recipe class; "
            "see the configuration layout in docs/reference/configuration.rst"
        )
    for key in section:
        if key not in ("implementation", "config", "report"):
            raise RecipeConfigError(
                f"{path}.{key} is not accepted: {path} takes implementation, config and report; "
                f"recipe fields go under {path}.config"
            )
    sections = (*recipe_type.config_sections, *framework_sections)
    resolved = recipe_fields(section.get("config", {}), sections, path)
    resolved["implementation"] = implementation
    if section.get("report") is not None:
        resolved["report"] = section["report"]
    return resolved


def recipe_fields(supplied: Mapping[str, Any], sections: tuple[str, ...], path: str) -> dict[str, Any]:
    """Separate a recipe's named sections from its fields, for both mounted and called recipes."""
    if not isinstance(supplied, Mapping):
        raise RecipeConfigError(f"{path}.config must be an object")
    data: dict[str, Any] = {}
    resolved: dict[str, Any] = {"data": data}
    for name, value in supplied.items():
        if not isinstance(name, str):
            raise RecipeConfigError(f"{path}.config field names must be strings")
        name = name.replace("-", "_")
        target = resolved if name in sections else data
        if name in target:
            raise RecipeConfigError(f"duplicate {path}.config field: {name}")
        target[name] = value
    for name in sections:
        if name in resolved and not isinstance(resolved[name], Mapping):
            raise RecipeConfigError(f"{path}.config.{name} must be an object")
    return resolved


def recipe_config_from_file_layout(loaded: Any) -> dict[str, Any]:
    """Read a recipe file's public sections into a flat recipe config.

    The file selects its class under ``recipe.implementation``, its fields under
    ``recipe.config``, the config of its stages under ``recipe.samples`` and
    ``recipe.jobs`` (``stage_config_in_pipeline``) and its report type under ``recipe.report``. A standalone file
    names its model in the ``inference`` section; a deployment supplies its already resolved runtime instead.
    """
    if not isinstance(loaded, Mapping):
        raise RecipeConfigError("recipe config must be a YAML object")
    if "recipes" in loaded or "run_policy" in loaded or "run-policy" in loaded:
        loaded = recipe_on_trainer(loaded)
    config = stage_config_in_pipeline(loaded)
    resolved = recipe_config_from_section(config.get("recipe"), "recipe")
    for section in ("execution", "executors", "pipeline", "activation"):
        if section in config:
            resolved[section] = config[section]
    # A deployment provides its already resolved runtime. Standalone recipe
    # files carry the model identifier for their embedding driver instead.
    inference = config.get("inference", {})
    if not isinstance(inference, Mapping):
        raise RecipeConfigError("inference must be an object")
    if "reef" not in config:
        # An explicit model, even null, is kept so that it is not replaced by the deployment's model.
        supplied_names = [
            name for name in ("upstream-model", "upstream_model", "model-path", "model_path") if name in inference
        ]
        if supplied_names:
            resolved["model"] = {"path": inference[supplied_names[0]]}
    return recipe_config_from_mapping(resolved)
