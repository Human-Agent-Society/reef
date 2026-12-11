"""The recipe files of the methods that Reef ships as classes of its own packages, as the tests load them.

A recipe file makes SFT, the generated-task method or a distillation algorithm from ``WeightTrainingRecipe``: it
names the report type, the samples and jobs classes, and the job parameters. ``SFT_MOUNT``,
``GENERATED_TASKS_MOUNT``, ``SDFT_MOUNT``, ``OPD_MOUNT``, ``OPSD_MOUNT`` and ``SDPO_MOUNT`` are the recipe objects
that a scenario mounts (``ScenarioSettings.recipe``); ``sft_recipe``, ``generated_task_recipe`` and
``mounted_recipe`` load the same recipes from a flat config, with the test's keys merged over the file's.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.control.recipe import WeightTrainingRecipe, load_recipe
from reef.core.values import deep_merge

WEIGHT_TRAINING_RECIPE = "reef.control.recipe:WeightTrainingRecipe"

SFT_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.core.reports:TeacherContextReport",
    "config": {"job_parameters": {"objective": "sft"}, "job_parameter_kinds": ["trajectory"]},
    "pipeline": {
        "samples": {"module": "reef.samples.sft:SFTSamples"},
        "jobs": {"module": "reef.train.jobs.sft:SFTJobData"},
    },
}

GENERATED_TASKS_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.core.reports:ScoredRolloutReport",
    "pipeline": {
        "samples": {"module": "reef.samples.generated_tasks:GeneratedTaskSamples"},
        "jobs": {"module": "reef.train.jobs.generated_tasks:GeneratedTaskJobData"},
    },
}


#: The recipe file of the built-in ``sdft`` algorithm: a report's demonstration goes into the teacher's request.
SDFT_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.core.reports:TeacherContextReport",
    "config": {"job_parameters": {"objective": "sdft"}},
    "pipeline": {"samples": {"module": "reef.samples.distill:DemonstrationSamples"}},
}

#: The recipe file of the built-in ``opd`` algorithm: the teacher scores the student's own sequence.
OPD_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.core.reports:TeacherContextReport",
    "config": {"job_parameters": {"objective": "opd"}},
    "pipeline": {"samples": {"module": "reef.samples.distill:StudentSequenceSamples"}},
}

#: The recipe file of the built-in ``opsd`` algorithm: a failed attempt's teacher reads the report's hint, and a
#: solved attempt's teacher reads the student's own sequence.
OPSD_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.core.reports:TeacherContextReport",
    "config": {"job_parameters": {"objective": "opsd"}},
    "pipeline": {"samples": {"module": "reef.samples.distill:HintSamples"}},
}

#: The recipe file of the built-in ``sdpo`` algorithm: a sampling grid, with a correct sibling's reply as each
#: teacher's demonstration.
SDPO_MOUNT: Mapping[str, Any] = {
    "implementation": WEIGHT_TRAINING_RECIPE,
    "report": "reef.core.reports:GridRolloutReport",
    "config": {"job_parameters": {"objective": "sdpo"}},
    "pipeline": {
        "samples": {"module": "reef.samples.grid:GridSamples"},
        "jobs": {"module": "reef.train.jobs.grid:SiblingDemonstrationJobData"},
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
