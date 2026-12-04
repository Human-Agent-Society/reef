"""Parsing and validation for recipe YAML configuration and environment."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from reef.core.plugins import PluginConfigError
from reef.recipe.errors import RecipeConfigError
from reef.train.pipeline import pipeline_section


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


#: The keys of a file's ``recipe`` section that hold the config of a recipe's stage, and the key of that stage in
#: the ``pipeline`` section.
RECIPE_STAGE_KEYS: Mapping[str, str] = {"samples": "samples", "jobs": "jobs"}


def stage_config_in_pipeline(config: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``config``, a file's sections, with ``recipe.samples`` and ``recipe.jobs`` moved into ``pipeline``.

    ``recipe.samples`` becomes ``pipeline.samples.config``, the config of the recipe's samples class, and
    ``recipe.jobs`` becomes ``pipeline.jobs.config``, the config of its jobs class. A ``pipeline`` section that
    writes the older key of a stage (``record2sample``, ``sample2job``) gets the new one. The rest of the file is
    copied as it is. ``RecipeConfigError``: ``recipe``, ``pipeline`` or a stage section is not an object, the
    ``pipeline`` section sets one stage under both spellings, or the file sets the config of one stage in both
    places.
    """
    resolved = dict(config)
    if isinstance(resolved.get("pipeline"), Mapping):
        try:
            resolved["pipeline"] = pipeline_section(resolved["pipeline"])
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc
    recipe = resolved.get("recipe")
    if not isinstance(recipe, Mapping) or not any(key in recipe for key in RECIPE_STAGE_KEYS):
        return resolved
    recipe = dict(recipe)
    stages = resolved.get("pipeline") or {}
    if not isinstance(stages, Mapping):
        raise RecipeConfigError("pipeline must be an object")
    pipeline = dict(stages)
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
    """Read a ``{implementation, config, runtime, report}`` section into a flat recipe config, before validation.

    ``path`` names the section in error messages: ``recipe`` in a file, or
    ``components.<name>`` in a composite recipe. A field under ``config`` goes
    to ``data`` unless the recipe class declares it in ``config_sections`` or
    the caller names it in ``framework_sections``.
    """
    from reef.recipe.registry import recipe_class_for

    implementation = section.get("implementation") if isinstance(section, Mapping) else None
    recipe_type = recipe_class_for(implementation) if isinstance(implementation, str) else None
    if not isinstance(section, Mapping) or recipe_type is None:
        raise RecipeConfigError(
            f"{path}.implementation must name a recipe class; "
            "see the configuration layout in docs/reference/configuration.rst"
        )
    for key in section:
        if key not in ("implementation", "config", "runtime", "report"):
            raise RecipeConfigError(
                f"{path}.{key} is not accepted: {path} takes implementation, config, runtime and report; "
                f"recipe fields go under {path}.config"
            )
    supplied = section.get("config", {})
    if not isinstance(supplied, Mapping):
        raise RecipeConfigError(f"{path}.config must be an object")
    sections = (*recipe_type.config_sections, *framework_sections)
    data: dict[str, Any] = {}
    resolved: dict[str, Any] = {"implementation": implementation, "data": data}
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
    if "runtime" in section:
        resolved["runtime"] = section["runtime"]
    if section.get("report") is not None:
        resolved["report"] = section["report"]
    return resolved


def recipe_config_from_file_layout(loaded: Any) -> dict[str, Any]:
    """Read a recipe file's public sections into a flat recipe config.

    The file selects its class under ``recipe.implementation``, its fields under
    ``recipe.config``, the config of its stages under ``recipe.samples`` and
    ``recipe.jobs`` (``stage_config_in_pipeline``), its runtime under
    ``recipe.runtime`` and its report type under ``recipe.report``. A standalone file names its model in the ``inference``
    section; a deployment supplies its already resolved runtime instead.
    """
    if not isinstance(loaded, Mapping):
        raise RecipeConfigError("recipe config must be a YAML object")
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
