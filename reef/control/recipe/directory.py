"""A recipe that is a directory in the format ``reef.recipe/1`` (RFC #2370), as a scenario mounts it.

A scenario mounts such a recipe as ``{"schema": "reef.recipe/1", "source": "<sha256>", "config": {...}}``: a recipe
source (``reef.control.recipe.sources``) that holds the directory, and the keys of ``recipe.yml``'s ``config`` that
the mount replaces. ``load_directory_recipe`` reads the directory's manifest from the source and checks it against
the deployment. Control imports nothing from the directory: its scripts run in sandboxes, one round at a time.

The scenario's trainers only record traffic while it runs such a recipe; the round loop runs its scripts and reads
the manifest (``DirectoryRecipe.manifest``).
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from reef.control.recipe.base import Recipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.sources import (
    RecipeSourceError,
    RecipeSourceNotFoundError,
    RecipeSources,
    check_source_digest,
    unpack_source,
)
from reef.core.recipe_rounds.manifest import RECIPE_SCHEMA, RecipeManifest, RecipeManifestError, read_recipe_manifest
from reef.core.values import deep_merge
from reef.protocol.base import object_copy
from reef.storage.scenario.store import DIRECTORY_RECIPE_KEYS


@dataclass(frozen=True, kw_only=True)
class DirectoryRecipe(Recipe):
    """The recipe of a scenario that mounts a recipe directory.

    Values: ``source`` is the SHA-256 of the recipe source that holds the directory. ``manifest`` is the directory's
    checked ``recipe.yml``, with the mount's ``config`` merged into its ``config``. Like ``Recipe``, it makes no samples,
    so no job starts from the trainers.
    Purpose: ``load_directory_recipe`` makes it at a mount and at each load of the scenario; the round loop reads it.
    """

    name: str = "directory"
    source: str
    manifest: RecipeManifest


def is_directory_recipe(recipe: Mapping[str, Any]) -> bool:
    """Whether the ``recipe`` setting of a scenario mounts a recipe directory: it has the key ``schema``."""
    return "schema" in recipe


def load_directory_recipe(
    recipe: Mapping[str, Any],
    sources: RecipeSources | None,
    components: frozenset[str],
    builtin_objectives: frozenset[str] | None,
) -> DirectoryRecipe:
    """The recipe that the ``recipe`` setting mounts, read from ``sources`` and checked.

    The setting has ``schema`` (``reef.recipe/1``), ``source`` (a recipe source's digest) and optionally ``config``
    (an object merged into the manifest's ``config``, key by key). The checks: the deployment keeps the source; the
    source unpacks and holds a valid ``recipe.yml`` at its top (``read_recipe_manifest``); ``components`` holds the
    manifest's ``target``; and each objective of ``permissions.objectives`` is in ``builtin_objectives``, when the
    training backend lists its built-ins (None: it checks each job's objective itself). Raise ``RecipeConfigError``
    for a failed check.
    """
    unknown = sorted(set(recipe) - set(DIRECTORY_RECIPE_KEYS))
    if unknown:
        raise RecipeConfigError(f"a recipe directory mount takes {sorted(DIRECTORY_RECIPE_KEYS)}, not {unknown}")
    if recipe.get("schema") != RECIPE_SCHEMA:
        raise RecipeConfigError(f"a recipe directory mount has schema {RECIPE_SCHEMA!r}")
    overrides = recipe.get("config", {})
    if not isinstance(overrides, Mapping):
        raise RecipeConfigError("the config of a recipe directory mount is an object")
    try:
        digest = check_source_digest(recipe.get("source"))
    except RecipeSourceError as exc:
        raise RecipeConfigError(str(exc)) from exc
    if sources is None:
        raise RecipeConfigError(
            "this deployment keeps no recipe sources: its recipe host (reef.recipe_host) sets them"
        )
    try:
        data = sources.get(digest)
    except RecipeSourceNotFoundError as exc:
        raise RecipeConfigError(
            f"control keeps no recipe source {digest}: PUT /reef/recipe-sources/{digest} before the mount"
        ) from exc
    with tempfile.TemporaryDirectory(prefix="reef-recipe-") as directory:
        try:
            unpack_source(data, Path(directory))
            manifest = read_recipe_manifest(Path(directory))
        except (RecipeSourceError, RecipeManifestError) as exc:
            raise RecipeConfigError(f"recipe source {digest}: {exc}") from exc
    if manifest.target not in components:
        raise RecipeConfigError(
            f"the recipe trains the {manifest.target} component, which the deployment does not declare: it declares "
            f"{sorted(components)}"
        )
    if builtin_objectives is not None:
        missing = sorted(set(manifest.permissions.objectives) - builtin_objectives)
        if missing:
            raise RecipeConfigError(
                f"permissions.objectives names {missing}, which the training backend does not have: it has "
                f"{sorted(builtin_objectives)}"
            )
    try:
        config = object_copy(deep_merge(manifest.config, overrides))
    except ValueError as exc:
        raise RecipeConfigError("the config of a recipe directory mount is a JSON object") from exc
    return DirectoryRecipe(source=digest, manifest=replace(manifest, config=config))
