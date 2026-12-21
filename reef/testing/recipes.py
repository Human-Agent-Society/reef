"""A recipe file loaded for a test, as control loads the recipe that a scenario mounts."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from reef.config.settings import ServiceSettings
from reef.control.recipe.base import Recipe
from reef.deploy.scenario_cli import recipe_object
from reef.deploy.server.startup_recipes import DeploymentRecipes


def mounted_recipe(
    recipe_path: str | Path, settings: ServiceSettings, environ: Mapping[str, str] | None = None
) -> Recipe:
    """The recipe of the recipe file at ``recipe_path`` on the deployment of ``settings``.

    The file is read as ``reef scenario mount`` reads it, and the recipe is loaded as control loads a mounted recipe:
    its ``recipe.config``, ``pipeline`` and ``activation`` sections apply, with the model path and the other values
    of ``settings`` (``DeploymentRecipes``). ``environ`` is the environment that the recipe's settings read; None is the environment of the
    process. Nothing is started: no training backend, no engine and no store.

    Purpose: a test of a deployment checks that its recipe file loads on the Reef that it installs. It reads the
    class of the result, its stages (``Recipe.stages``) and its activation rule (``Recipe.activation_rule``).
    ``ValueError``: the file is no recipe file, or the recipe does not load.
    """
    recipes = DeploymentRecipes(settings, os.environ if environ is None else environ)
    return recipes.load(recipe_object(Path(recipe_path)))
