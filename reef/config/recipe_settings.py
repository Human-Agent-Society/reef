"""The typed settings of a recipe file (``RecipeSettings``) and the public arguments derived from them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from reef.core.config import ConfigArgument, config_arguments, config_metadata, config_option


@dataclass(frozen=True)
class RecipeSettings:
    """The settings of one recipe object: the sections of a recipe file, which a scenario mounts
    (``reef.config.parsing.mounted_recipe_settings``).

    Values: ``recipe`` is ``recipe`` or a ``package.module:ClassName``; ``algorithm_options`` maps option names to
    values; ``activation_settings`` and ``pipeline_settings`` are the ``activation`` and ``pipeline`` sections, or
    None; ``report_setting`` is a ``package.module:ClassName`` or None; ``recipe_config`` holds the recipe's own keys
    of the resolved ``reef`` section (``recipe.config`` and the recipe's config sections), which the recipe class
    reads (``reef.config.training.training_recipe_config``), so their defaults live with the recipe.
    Purpose: ``reef.deploy.server.startup_recipes.recipe_of`` builds the ``Recipe`` of these settings with the deployment's
    ``ServiceSettings``, such as its model path.
    """

    recipe: str = config_option(
        "recipe",
        public_path=("recipe", "implementation"),
        help=(
            "The recipe class of a recipe file: recipe, which only records, or a package.module:ClassName. A "
            "scenario that mounts no recipe runs recipe."
        ),
    )
    algorithm_options: Mapping[str, Any] = field(
        default_factory=dict,
        metadata=config_metadata(
            (
                "Options of the recipe's algorithm, by name. The recipe puts them in the parameters of each job "
                "that trains its algorithm, as algorithm_options. On Slime, each option is the flag "
                "<algorithm>-<name> of the job's algorithm. Other backends refuse a job with algorithm "
                "options."
            ),
            public_path=("recipe", "algorithm"),
        ),
    )
    #: The rule that activates the artifacts that training makes, for any recipe.
    activation_settings: Mapping[str, Any] | None = field(
        default=None,
        metadata=config_metadata(
            (
                "Activation rule of new artifacts as a JSON/YAML object: module (always, never, evaluated"
                " or a package.module:ClassName) and config (review_kinds for always, min_mean_score for "
                "evaluated). A recipe file without it activates each new artifact at once, unless the evaluation "
                "class of a weight recipe decides otherwise."
            ),
            path=("activation",),
        ),
    )
    #: The classes that replace a weight-training recipe's own samples class and jobs class: ``samples`` and ``jobs``.
    pipeline_settings: Mapping[str, Any] | None = field(
        default=None,
        metadata=config_metadata(
            (
                "The recipe's samples class and jobs class as a JSON/YAML object: samples and jobs, each with an "
                "optional module, a package.module:ClassName. Without module, the class is the recipe's own. A file "
                "sets their config in recipe.samples and recipe.jobs."
            ),
            path=("pipeline",),
        ),
    )
    #: The report type that replaces the recipe's own ``report``: a ``package.module:ClassName``.
    report_setting: str | None = field(
        default=None,
        metadata=config_metadata(
            (
                "The report type of the recipe, a package.module:ClassName of a Report class. Omitted is the "
                "recipe's own report type. A composite recipe sets it on each component."
            ),
            path=("report",),
            public_path=("recipe", "report"),
        ),
    )
    recipe_config: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.recipe, str) or not self.recipe.strip():
            raise ValueError("recipe.implementation must be recipe or a package.module:ClassName")


@lru_cache(maxsize=1)
def recipe_config_arguments() -> tuple[ConfigArgument, ...]:
    """The settings of a recipe file, which derive their types and defaults from ``RecipeSettings``; its
    ``recipe_config`` is no setting of its own."""
    return config_arguments(RecipeSettings)


__all__ = [
    "RecipeSettings",
    "recipe_config_arguments",
]
