"""``reef recipe``: run a recipe directory on a scenario of a running Reef, read its runs, and stop one (RFC #2370).

``reef recipe run SCENARIO DIRECTORY`` checks the directory's ``recipe.yml`` (``read_recipe_directory_manifest``),
packs the directory as a ``tar.gz`` (``pack_recipe_directory``), puts it at ``PUT /reef/recipe-sources/{sha256}``,
and sends ``POST /reef/scenarios`` with ``recipe_run``: one request that creates the scenario when it does not exist,
with ``--model`` as its model, and starts a run. A run that Reef refuses creates no scenario. ``reef recipe status``
reads the runs, and ``reef recipe stop`` stops one. Each request takes the service token. The Reef server must
keep recipe sources (``reef.recipe-sources``) and run the rounds (``reef.recipe-api-url`` and an evaluation service
with Harbor).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from reef.core.errors import DeployConfigError
from reef.core.recipe_rounds.manifest import RecipeManifestError, read_recipe_manifest
from reef.core.recipe_rounds.report_schema import read_report_schema

#: Names that a packed recipe directory leaves out, at any depth: caches and version control.
SKIPPED_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".DS_Store"})


def pack_recipe_directory(directory: Path) -> bytes:
    """The ``tar.gz`` of the files of ``directory``, the recipe directory, with paths relative to it.

    The archive holds the regular files and directories in sorted order, each with the mode of its owner's bits
    and no owner or time, and it leaves out ``SKIPPED_NAMES``. So the same files give the same bytes, and the same
    source digest, on every machine. ``DeployConfigError`` for a symbolic link, which a recipe source refuses.
    """
    buffer = io.BytesIO()
    # gzip's own header holds a time: mtime=0 keeps the bytes the same.
    with (
        gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(directory)
            if SKIPPED_NAMES & set(relative.parts):
                continue
            if path.is_symlink():
                raise DeployConfigError(f"{path} is a symbolic link: a recipe directory holds files only")
            info = tarfile.TarInfo(relative.as_posix())
            info.mode = path.stat().st_mode & 0o755
            info.mtime = 0
            if path.is_dir():
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            else:
                data = path.read_bytes()
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def read_recipe_directory_manifest(directory: Path) -> None:
    """Check that ``directory`` is a recipe directory whose ``recipe.yml`` Reef accepts; ``DeployConfigError`` with
    the reason otherwise. Reef checks it again against the deployment when the run starts."""
    if not (directory / "recipe.yml").is_file():
        raise DeployConfigError(f"{directory} holds no recipe.yml: it is no recipe directory")
    try:
        read_report_schema(directory, read_recipe_manifest(directory))
    except RecipeManifestError as exc:
        raise DeployConfigError(f"{directory / 'recipe.yml'}: {exc}") from exc


class ReefServer:
    """The HTTP API of a running Reef, called with the service token.

    Values: ``url`` is the server's base URL; ``token`` the service token, or None for a server without one;
    ``timeout_s`` the seconds of one request. Purpose: the ``reef recipe`` commands call it.
    """

    def __init__(self, url: str, token: str | None, timeout_s: float = 120.0) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s

    def call(self, method: str, path: str, body: bytes | None = None, content_type: str = "application/json") -> Any:
        """The JSON answer of ``method path``; ``DeployConfigError`` with Reef's refusal or when Reef is not reached."""
        headers = {} if body is None else {"Content-Type": content_type}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(f"{self.url}{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                answer = response.read()
        except urllib.error.HTTPError as exc:
            raise DeployConfigError(
                f"Reef refused {method} {path} ({exc.code}): {exc.read().decode(errors='replace')}"
            ) from exc
        except urllib.error.URLError as exc:
            raise DeployConfigError(f"cannot reach Reef at {self.url}: {exc.reason}") from exc
        return json.loads(answer) if answer else {}

    def send(self, method: str, path: str, value: object) -> Any:
        """``call`` with the JSON of ``value`` as the body."""
        return self.call(method, path, json.dumps(value).encode())


def run_recipe(
    server: ReefServer,
    scenario: str,
    directory: Path,
    *,
    model: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Start a run of the recipe directory ``directory`` on ``scenario`` of ``server`` (module docstring), and return
    the run as Reef answers it."""
    read_recipe_directory_manifest(directory)
    data = pack_recipe_directory(directory)
    digest = hashlib.sha256(data).hexdigest()
    server.call("PUT", f"/reef/recipe-sources/{digest}", data, "application/gzip")
    recipe_run: dict[str, Any] = {"source": digest}
    if config:
        recipe_run["config"] = config
    creation: dict[str, Any] = {"name": scenario, "recipe_run": recipe_run}
    if model is not None:
        creation["model"] = model
    return server.send("POST", "/reef/scenarios", creation)["recipe_run"]


def read_config(value: str) -> dict[str, Any]:
    """The JSON object of ``value``, or of the file that ``@PATH`` names; ``DeployConfigError`` for anything else."""
    try:
        config = json.loads(Path(value[1:]).read_text(encoding="utf-8") if value.startswith("@") else value)
    except (OSError, ValueError) as exc:
        raise DeployConfigError(f"--config is a JSON object or @PATH of a JSON file: {exc}") from exc
    if not isinstance(config, dict):
        raise DeployConfigError("--config is a JSON object or @PATH of a JSON file")
    return config


def quote(value: str) -> str:
    """``value`` as one path segment."""
    return urllib.parse.quote(value, safe="")


def main(argv: Sequence[str]) -> None:
    """Run ``reef recipe run|status|stop``. Raise ``DeployConfigError`` for an unusable directory or a refusal."""
    parser = argparse.ArgumentParser(prog="reef recipe", description="Run recipe directories on a running Reef.")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--url", default="http://127.0.0.1:8900", help="The Reef server (default: %(default)s).")
    shared.add_argument(
        "--token", default=os.environ.get("REEF_TOKEN"), help="The service token (default: $REEF_TOKEN)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run", parents=[shared], help="Start a run of a recipe directory on a scenario.")
    running.add_argument("scenario", help="The scenario's name; a new one is created.")
    running.add_argument("directory", type=Path, help="The recipe directory, which holds recipe.yml.")
    running.add_argument("--model", default=None, help="The model that a new scenario serves.")
    running.add_argument(
        "--config",
        default=None,
        help="A JSON object merged into the config of recipe.yml, or @PATH of a JSON file that holds one.",
    )
    status = commands.add_parser("status", parents=[shared], help="Read the runs of a scenario, or one run.")
    status.add_argument("scenario")
    status.add_argument("run_id", nargs="?", default=None)
    stopping = commands.add_parser("stop", parents=[shared], help="Stop the running run of a scenario.")
    stopping.add_argument("scenario")
    stopping.add_argument("run_id")
    arguments = parser.parse_args(list(argv))
    server = ReefServer(arguments.url, arguments.token)
    runs = f"/reef/scenarios/{quote(arguments.scenario)}/recipe-runs"
    if arguments.command == "run":
        config = None if arguments.config is None else read_config(arguments.config)
        answer = run_recipe(server, arguments.scenario, arguments.directory, model=arguments.model, config=config)
    elif arguments.command == "status":
        answer = server.call("GET", runs if arguments.run_id is None else f"{runs}/{quote(arguments.run_id)}")
    else:
        answer = server.call("POST", f"{runs}/{quote(arguments.run_id)}/stop")
    print(json.dumps(answer, indent=2))


__all__ = [
    "ReefServer",
    "main",
    "pack_recipe_directory",
    "read_config",
    "read_recipe_directory_manifest",
    "run_recipe",
]
