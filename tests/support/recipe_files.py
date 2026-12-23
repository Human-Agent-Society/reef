"""The recipe files of the methods that Reef ships as classes of its own packages, as the tests load them.

A recipe file makes SFT, the generated-task method or a distillation algorithm from ``WeightTrainingRecipe``: it
names the report type, the samples and jobs classes, and the job parameters. ``SFT_MOUNT``,
``GENERATED_TASKS_MOUNT``, ``SDFT_MOUNT``, ``OPD_MOUNT`` and ``SDPO_MOUNT`` are the recipe objects that a scenario
mounts (``ScenarioSettings.recipe``); ``sft_recipe``, ``generated_task_recipe`` and ``mounted_recipe`` load the same
recipes from a flat config, with the test's keys merged over the file's.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.config import recipe_config_from_mapping, recipe_config_from_section, stage_config_in_pipeline
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
from reef.core.values import deep_merge

WEIGHT_TRAINING_RECIPE = "reef.plugins.samples:WeightTrainingRecipe"

SFT_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.plugins.samples:TeacherContextReport",
    "config": {"job_parameters": {"objective": "sft"}, "job_parameter_kinds": ["trajectory"]},
    "pipeline": {
        "samples": {"module": "reef.samples.sft:SFTSamples"},
        "jobs": {"module": "reef.train.jobs.sft:SFTJobData"},
    },
}

GENERATED_TASKS_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.plugins.samples:ScoredRolloutReport",
    "pipeline": {
        "samples": {"module": "reef.plugins.samples:GeneratedTaskSamples"},
        "jobs": {"module": "reef.train.jobs.generated_tasks:GeneratedTaskJobData"},
    },
}


#: The recipe file of the built-in ``sdft`` algorithm: a report's demonstration goes into the teacher's request.
SDFT_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.plugins.samples:TeacherContextReport",
    "config": {"job_parameters": {"objective": "sdft"}},
    "pipeline": {"samples": {"module": "reef.samples.distill:DemonstrationSamples"}},
}

#: The recipe file of the built-in ``opd`` algorithm: the teacher scores the student's own sequence.
OPD_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.plugins.samples:TeacherContextReport",
    "config": {"job_parameters": {"objective": "opd"}},
    "pipeline": {"samples": {"module": "recipes.opd.samples:StudentSequenceSamples"}},
}

#: The recipe file of the built-in ``sdpo`` algorithm: a sampling grid, with a correct sibling's reply as each
#: teacher's demonstration.
SDPO_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "recipes.sdpo.report:GridRolloutReport",
    "config": {"job_parameters": {"objective": "sdpo"}},
    "pipeline": {
        "samples": {"module": "recipes.sdpo.samples:GridSamples"},
        "jobs": {"module": "recipes.sdpo.jobs:SiblingDemonstrationJobData"},
    },
}


def flat_config(mount: Mapping[str, Any]) -> dict[str, Any]:
    """The flat recipe config of ``mount``: its ``config`` fields under ``data``, and its other sections."""
    flat = {key: value for key, value in mount.items() if key not in ("implementation", "config")}
    return {**flat, "data": dict(mount.get("config", {}))}


def sft_recipe(config: Mapping[str, Any] | None = None) -> WeightTrainingRecipe:
    """The SFT recipe file, loaded with the flat ``config`` merged over it (``deep_merge``)."""
    return load_recipe(WeightTrainingRecipe, deep_merge(flat_config(SFT_MOUNT), config or {}), {})


def generated_task_recipe(config: Mapping[str, Any] | None = None) -> WeightTrainingRecipe:
    """The generated-task recipe file, loaded with the flat ``config`` merged over it (``deep_merge``)."""
    return load_recipe(WeightTrainingRecipe, deep_merge(flat_config(GENERATED_TASKS_MOUNT), config or {}), {})


def mounted_recipe(mount: Mapping[str, Any], config: Mapping[str, Any] | None = None) -> WeightTrainingRecipe:
    """The recipe file ``mount``, loaded with the flat ``config`` merged over it (``deep_merge``)."""
    return load_recipe(WeightTrainingRecipe, deep_merge(flat_config(mount), config or {}), {})


def recipe_config_from_file_layout(loaded: Any) -> dict[str, Any]:
    """Read a recipe file's public sections into a flat recipe config.

    The file selects its class under ``recipe.implementation``, its fields under
    ``recipe.config``, the config of its stages under ``recipe.samples`` and
    ``recipe.jobs`` (``stage_config_in_pipeline``) and its report type under ``recipe.report``. A standalone file
    names its model in the ``inference`` section; a deployment supplies its already resolved runtime instead.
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


def load_recipe_config(path: Path) -> dict[str, Any]:
    """The flat recipe config of the recipe file at ``path``, in the public layout (``recipe_config_from_file_layout``)."""
    return recipe_config_from_file_layout(yaml.safe_load(path.read_text(encoding="utf-8")))
