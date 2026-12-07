"""``reef scenario mount``: mount a recipe file on a scenario of a running Reef.

A deployment file holds no recipe (RFC #1861); a scenario mounts its recipe. The command reads a recipe file, which
holds the ``recipe`` section and, optionally, the ``activation`` and ``pipeline`` sections, as one recipe object
(``recipe_object``). It sends the object to ``POST /reef/scenarios``, which creates the scenario when it does not
exist and mounts the recipe on it (``reef.api.routes.scenarios``). Only the service token mounts a recipe. With
``--model``, a new scenario serves that model, and an existing scenario must serve it already.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from reef.config.loading import load_config
from reef.core.errors import DeployConfigError

#: The sections of a recipe file besides ``recipe``, each of which goes into the recipe object under its name.
RECIPE_FILE_SECTIONS = ("activation", "pipeline")


def recipe_object(path: Path) -> dict[str, Any]:
    """The recipe object of the recipe file ``path``: the keys of its ``recipe`` section, and its ``activation`` and
    ``pipeline`` sections under their names. ``${VAR}`` references expand from the environment.

    Raise ``DeployConfigError`` for a file without a ``recipe`` section, and for one with another section.
    """
    loaded = load_config(path)
    sections = set(loaded) - {"recipe", *RECIPE_FILE_SECTIONS}
    if sections:
        raise DeployConfigError(
            f"recipe file {path} holds {', '.join(sorted(sections))}: a recipe file holds recipe, activation and "
            "pipeline; the deployment file holds the rest"
        )
    recipe = loaded.get("recipe")
    if not isinstance(recipe, Mapping):
        raise DeployConfigError(f"recipe file {path} needs a recipe section")
    mounted = dict(recipe)
    for section in RECIPE_FILE_SECTIONS:
        if loaded.get(section) is not None:
            mounted[section] = loaded[section]
    return mounted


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
    mounting.add_argument("recipe_file", type=Path, help="A YAML file with recipe and optional activation, pipeline.")
    mounting.add_argument("--url", default="http://127.0.0.1:8900", help="The Reef server (default: %(default)s).")
    mounting.add_argument(
        "--token", default=os.environ.get("REEF_TOKEN"), help="The service token (default: $REEF_TOKEN)."
    )
    mounting.add_argument(
        "--model",
        default=None,
        help="The model that a new scenario serves, such as a provider's model (default: the deployment's model).",
    )
    arguments = parser.parse_args(list(argv))
    answer = mount(
        arguments.url,
        arguments.token,
        arguments.scenario,
        recipe_object(arguments.recipe_file),
        model=arguments.model,
    )
    print(json.dumps({"scenario": answer.get("scenario"), "recipe": answer.get("recipe")}, indent=2))


__all__ = ["RECIPE_FILE_SECTIONS", "main", "mount", "recipe_object"]
