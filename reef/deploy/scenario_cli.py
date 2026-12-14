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
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.config.loading import load_config
from reef.core.errors import DeployConfigError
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
    ``recipe``, ``RECIPE_FILE_SECTIONS`` and ``model``, and for a ``model`` that is no non-empty string.
    """
    loaded = load_config(path)
    if "run-policy" in loaded:
        if "run_policy" in loaded:
            raise DeployConfigError("duplicate config section: run_policy")
        loaded["run_policy"] = loaded.pop("run-policy")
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
    body = json.dumps(request_body).encode()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"{url.rstrip('/')}/reef/scenarios", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raise DeployConfigError(
            f"Reef refused the recipe ({exc.code}): {exc.read().decode(errors='replace')}"
        ) from exc
    except urllib.error.URLError as exc:
        raise DeployConfigError(f"cannot reach Reef at {url}: {exc.reason}") from exc


def main(argv: Sequence[str]) -> None:
    """Run ``reef scenario mount SCENARIO RECIPE_FILE``. Raise ``DeployConfigError`` for an unusable file or a
    refused recipe."""
    parser = argparse.ArgumentParser(prog="reef scenario", description="Manage the scenarios of a running Reef.")
    commands = parser.add_subparsers(dest="command", required=True)
    mounting = commands.add_parser("mount", help="Mount a recipe file on a scenario, creating the scenario.")
    mounting.add_argument("scenario", help="The scenario's name.")
    mounting.add_argument(
        "recipe_file",
        type=Path,
        help=f"A YAML file with recipe and optional {', '.join(RECIPE_FILE_SECTIONS)} and model.",
    )
    mounting.add_argument("--url", default="http://127.0.0.1:8900", help="The Reef server (default: %(default)s).")
    mounting.add_argument(
        "--token", default=os.environ.get("REEF_TOKEN"), help="The service token (default: $REEF_TOKEN)."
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


__all__ = ["RECIPE_FILE_SECTIONS", "RecipeFile", "main", "mount", "read_recipe_file", "recipe_object"]
