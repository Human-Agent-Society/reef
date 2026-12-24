"""``reef scenario mount``: mount a recipe file on a scenario of a running Reef.

A deployment file holds no recipe (RFC #1861) and no scenario's model (RFC #1972); a scenario mounts its recipe and
names its model. The command reads a recipe file (``read_recipe_file``), which holds the ``recipe`` section and,
optionally, the sections beside it (``RECIPE_FILE_SECTIONS``), as one recipe object, and the ``model`` that the scenario
serves. It sends both to ``POST /reef/scenarios``, which creates the scenario when it does not exist and mounts the
recipe on it (``reef.control.api.routes.scenarios``). Only the service token mounts a recipe. A new scenario serves the
model, and an existing scenario must serve it already; ``--model`` names it in place of the file.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.config.loading import load_config
from reef.core.errors import DeployConfigError
from reef.deploy.recipe_cli import ReefServer, server_options
from reef.storage.scenario.store import RECIPE_FILE_SECTIONS


@dataclass(frozen=True)
class RecipeFile:
    """What a recipe file gives a scenario.

    Values: ``recipe`` holds the keys of the file's ``recipe`` section and any other sections
    (``RECIPE_FILE_SECTIONS``) under their names. ``model`` is None, or the non-empty model of the file's ``model`` key:
    the model that the scenario serves, such as a provider's model name or a Hugging Face repository.

    Purpose: ``read_recipe_file`` makes it; ``reef scenario mount`` sends both to ``POST /reef/scenarios``.
    """

    recipe: dict[str, Any]
    model: str | None = None

    def __post_init__(self) -> None:
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise DeployConfigError("a recipe file's model is a non-empty string")


def read_recipe_file(path: Path) -> RecipeFile:
    """The recipe object and the model of the recipe file ``path``. ``${VAR}`` references expand from the
    environment.

    Raise ``DeployConfigError`` for a file without a ``recipe`` section, for one with another section than
    ``recipe``, ``RECIPE_FILE_SECTIONS`` and ``model``, for a ``model`` that is no non-empty string, and for a recipe
    directory or its manifest, with the command that runs it.
    """
    if path.is_dir():
        if (path / "recipe.yaml").is_file() and not (path / "recipe.yml").is_file():
            raise DeployConfigError(f"{path} is a directory: give the recipe file, {path / 'recipe.yaml'}")
        raise DeployConfigError(f"{path} is a directory, and a recipe file is needed. {run_hint(path)}")
    loaded = load_config(path)
    if "schema" in loaded:
        raise DeployConfigError(f"{path} is the manifest of a recipe directory. {run_hint(path.parent)}")
    sections = set(loaded) - {"recipe", "model", *RECIPE_FILE_SECTIONS}
    if sections:
        raise DeployConfigError(
            f"recipe file {path} holds {', '.join(sorted(sections))}: a recipe file holds recipe, "
            f"{', '.join(RECIPE_FILE_SECTIONS)} and model"
        )
    recipe = loaded.get("recipe")
    if not isinstance(recipe, Mapping):
        raise DeployConfigError(f"recipe file {path} needs a recipe section")
    mounted = dict(recipe)
    for section in RECIPE_FILE_SECTIONS:
        if section in mounted:
            raise DeployConfigError(f"{section} belongs beside recipe in the recipe file")
        if section in loaded:
            if not isinstance(loaded[section], Mapping):
                raise DeployConfigError(f"{section} must be an object")
            mounted[section] = loaded[section]
    model = loaded.get("model")
    if model is not None and not isinstance(model, str):
        raise DeployConfigError(f"recipe file {path}: model is a non-empty string")
    return RecipeFile(mounted, None if model is None else model.strip())


def run_hint(directory: Path) -> str:
    """The command that takes the recipe directory ``directory``."""
    return f"To run a recipe directory, run: reef recipe run SCENARIO {directory}"


def recipe_object(path: Path) -> dict[str, Any]:
    """The recipe object of the recipe file ``path`` (``RecipeFile.recipe``), without its model."""
    return read_recipe_file(path).recipe


def mount(
    url: str,
    token: str | None,
    scenario: str,
    recipe: Mapping[str, Any],
    timeout_s: float = 120.0,
    *,
    model: str | None = None,
) -> dict:
    """Mount ``recipe`` on ``scenario`` of the Reef at ``url``, creating the scenario when it does not exist, and
    return Reef's answer. ``model`` is None, or the model that a new scenario serves. Raise ``DeployConfigError``
    with Reef's refusal."""
    request_body: dict[str, Any] = {"name": scenario, "recipe": dict(recipe)}
    if model is not None:
        request_body["model"] = model
    return ReefServer(url, token, timeout_s).send("POST", "/reef/scenarios", request_body)


def main(argv: Sequence[str]) -> None:
    """Run ``reef scenario mount SCENARIO RECIPE_FILE``. Raise ``DeployConfigError`` for an unusable file or a
    refused recipe."""
    parser = argparse.ArgumentParser(prog="reef scenario", description="Manage the scenarios of a running Reef.")
    commands = parser.add_subparsers(dest="command", required=True)
    mounting = commands.add_parser(
        "mount", parents=[server_options()], help="Mount a recipe file on a scenario, creating the scenario."
    )
    mounting.add_argument("scenario", help="The scenario's name.")
    mounting.add_argument(
        "recipe_file",
        type=Path,
        help=f"A YAML file with recipe and optional {', '.join(RECIPE_FILE_SECTIONS)} and model.",
    )
    mounting.add_argument(
        "--model",
        default=None,
        help=(
            "The model that a new scenario serves, such as a provider's model, in place of the recipe file's model "
            "(default: the recipe file's)."
        ),
    )
    arguments = parser.parse_args(list(argv))
    recipe_file = read_recipe_file(arguments.recipe_file)
    answer = mount(
        arguments.url,
        arguments.token,
        arguments.scenario,
        recipe_file.recipe,
        model=recipe_file.model if arguments.model is None else arguments.model,
    )
    print(json.dumps({"scenario": answer.get("scenario"), "recipe": answer.get("recipe")}, indent=2))


__all__ = ["RecipeFile", "main", "mount", "read_recipe_file", "recipe_object"]
