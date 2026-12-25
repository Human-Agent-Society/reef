"""A recipe directory in the format ``reef.recipe/1`` (RFC #2370), read from the recipe source that holds it.

A scenario runs such a recipe: ``POST /reef/scenarios/{scenario}/recipe-runs`` names a recipe source
(``reef.control.recipe.sources``) that holds the directory, with ``recipe.yml`` at its top, and keys of the
manifest's ``config`` that the run replaces. ``read_recipe_directory`` reads and checks the manifest when a run
starts. Control imports nothing from the directory: its scripts run in sandboxes, one round at a time.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.sources import (
    RecipeSourceError,
    RecipeSourceNotFoundError,
    RecipeSources,
    check_source_digest,
    unpack_source,
)
from reef.core.recipe_rounds.manifest import NO_TARGET, RecipeManifest, RecipeManifestError, read_recipe_manifest
from reef.core.recipe_rounds.report_schema import read_report_schema
from reef.core.values import deep_merge
from reef.protocol.base import JsonValue, object_copy


@dataclass(frozen=True)
class RecipeDirectory:
    """A recipe directory that passed every check of the start of a run (``read_recipe_directory``).

    Values: ``manifest`` is its manifest with the run's config merged in. ``report_schema`` is the content of the file
    that the manifest's ``report`` names (``read_report_schema``), or None when it names none.
    """

    manifest: RecipeManifest
    report_schema: dict[str, JsonValue] | None


def check_isolated(directory: Path, manifest: RecipeManifest) -> None:
    """Raise ``RecipeConfigError`` when the recipe in ``directory`` cannot run where each round has a sandbox of its own
    (``reef.execution.sandbox.round_machine.MachineTrials``): such a round gets no secrets, and has one environment."""
    reason = None
    if manifest.src.secrets:
        reason = f"gets no secrets, and src.secrets names {sorted(manifest.src.secrets)}"
    elif (directory / "environment" / "docker-compose.yaml").exists():
        reason = "builds environment/Dockerfile only: remove environment/docker-compose.yaml"
    if reason is not None:
        raise RecipeConfigError(f"sandbox.recipe-rounds runs each round in a sandbox of its own, which {reason}")


def read_recipe_directory(
    source: object,
    config: object,
    sources: RecipeSources,
    components: Mapping[str, frozenset[str] | None],
    *,
    isolated: bool = False,
) -> RecipeDirectory:
    """The checked recipe directory in the recipe source ``source``, with ``config`` merged into its manifest's config.

    ``source`` is a recipe source's digest, and ``config`` an object merged into the manifest's ``config``, key by
    key. The checks: the deployment keeps the source in ``sources``; the source unpacks and holds a valid
    ``recipe.yml`` at its top (``read_recipe_manifest``) and a report schema that Reef can check
    (``read_report_schema``); the manifest's ``config`` has each top-level key of ``config``
    (``check_config_keys``); ``components``, the components that the deployment declares, holds the manifest's
    ``target``, or the recipe changes none (``NO_TARGET``); and each objective of ``permissions.objectives`` is a
    built-in name of the backend that trains the target: ``components`` maps each component to its backend's names
    (``TrainingBackendFacts.builtin_algorithms``), or to None for a backend that checks each job's objective itself.
    With ``isolated``, each round runs in a sandbox of its own, and the recipe can run there (``check_isolated``). Raise ``RecipeConfigError`` for a failed check.
    """
    if not isinstance(config, Mapping):
        raise RecipeConfigError("the config of a recipe run is an object")
    try:
        digest = check_source_digest(source)
    except RecipeSourceError as exc:
        raise RecipeConfigError(str(exc)) from exc
    try:
        data = sources.get(digest)
    except RecipeSourceNotFoundError as exc:
        raise RecipeConfigError(
            f"control keeps no recipe source {digest}: PUT /reef/recipe-sources/{digest} before the run"
        ) from exc
    with tempfile.TemporaryDirectory(prefix="reef-recipe-") as directory:
        try:
            unpack_source(data, Path(directory))
            manifest = read_recipe_manifest(Path(directory))
            report_schema = read_report_schema(Path(directory), manifest)
            if isolated:
                check_isolated(Path(directory), manifest)
        except (RecipeSourceError, RecipeManifestError) as exc:
            raise RecipeConfigError(f"recipe source {digest}: {exc}") from exc
    check_config_keys(manifest, config)
    # A recipe that changes no component runs on every deployment.
    if manifest.target != NO_TARGET and manifest.target not in components:
        raise RecipeConfigError(
            f"the recipe trains the {manifest.target} component, which the deployment does not declare: it declares "
            f"{sorted(components)}"
        )
    builtin_objectives = components.get(manifest.target)
    if builtin_objectives is not None:
        missing = sorted(set(manifest.permissions.objectives) - builtin_objectives)
        if missing:
            raise RecipeConfigError(
                f"permissions.objectives names {missing}, which the {manifest.target} backend does not have: it "
                f"has {sorted(builtin_objectives)}"
            )
    try:
        merged: dict[str, JsonValue] = object_copy(deep_merge(manifest.config, config))
    except ValueError as exc:
        raise RecipeConfigError("the config of a recipe run is a JSON object") from exc
    return RecipeDirectory(replace(manifest, config=merged), report_schema)


def check_config_keys(manifest: RecipeManifest, config: Mapping[str, object]) -> None:
    """Raise ``RecipeConfigError`` when a top-level key of ``config``, the config of one run, is no key of the
    manifest's ``config``. The recipe's scripts would not read it. The keys of a nested object are not checked, because
    another component may own them, such as the training backend those of ``job_parameters``."""
    unknown = sorted(set(config) - set(manifest.config))
    if not unknown:
        return
    keys = "key" if len(unknown) == 1 else "keys"
    raise RecipeConfigError(
        f"the recipe takes no config {keys} {', '.join(map(repr, unknown))}; it takes "
        f"{', '.join(sorted(manifest.config)) or 'none'}"
    )
