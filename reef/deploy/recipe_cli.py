"""``reef recipe``: run a recipe directory on a scenario of a running Reef, read its runs, and stop one (RFC #2370).

``reef recipe run SCENARIO DIRECTORY`` checks the directory's ``recipe.yml`` (``read_recipe_directory_manifest``),
packs the directory as a ``tar.gz`` (``pack_recipe_directory``), puts it at ``PUT /reef/recipe-sources/{sha256}``,
and sends ``POST /reef/scenarios`` with ``recipe_run``: one request that creates the scenario when it does not exist,
with ``--model`` as its model, and starts a run. A run that Reef refuses creates no scenario. ``reef recipe status``
reads the runs, ``reef recipe output`` prints what the scripts of a round printed, and ``reef recipe stop`` stops a run.
The address of Reef is ``--url`` or ``REEF_URL``, and each request takes the service token, ``--token`` or
``REEF_TOKEN`` (``server_options``). The Reef server must keep recipe sources (``reef.recipe-sources``) and run the
rounds (``reef.recipe-api-url`` and an evaluation service with Harbor).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import io
import json
import os
import re
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from reef.config.loading import load_config
from reef.core.errors import DeployConfigError
from reef.core.recipe_rounds.manifest import RecipeManifestError, read_recipe_manifest
from reef.core.recipe_rounds.report_schema import read_report_schema

#: The Reef server that a command calls without ``--url`` and ``REEF_URL``.
DEFAULT_URL = "http://127.0.0.1:8900"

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
        raise DeployConfigError(no_recipe_directory(directory))
    try:
        read_report_schema(directory, read_recipe_manifest(directory))
    except RecipeManifestError as exc:
        raise DeployConfigError(f"{directory / 'recipe.yml'}: {exc}") from exc


def no_recipe_directory(path: Path) -> str:
    """Why ``path``, which holds no ``recipe.yml``, is no recipe directory."""
    if not path.exists():
        return f"{path} does not exist: give the recipe directory, which holds recipe.yml"
    if path.is_file():
        if path.suffix in (".yml", ".yaml") and is_recipe_manifest(path):
            return f"{path} is the manifest of a recipe directory: give the directory, {path.parent}"
        return f"{path} is a file: give the recipe directory, which holds recipe.yml"
    other = path / "recipe.yaml"
    if other.is_file() and is_recipe_manifest(other):
        return f"{path} holds no recipe.yml: rename {other} to recipe.yml"
    return f"{path} holds no recipe.yml: it is no recipe directory"


def is_recipe_manifest(path: Path) -> bool:
    """Whether the YAML file ``path`` has the key ``schema``, as the manifest of a recipe directory has.
    ``DeployConfigError`` for a file that is no YAML object."""
    return "schema" in load_config(path, interpolate_env=False)


class ReefServer:
    """The HTTP API of a running Reef, called with the service token.

    Values: ``url`` is the server's base URL, which starts with ``http://`` or ``https://``; ``token`` the service
    token, or None for a server without one; ``timeout_s`` the seconds of one request. ``DeployConfigError`` for
    another ``url``, and for a ``token`` that no HTTP header can hold. Purpose: the ``reef recipe``
    commands call it.
    """

    def __init__(self, url: str, token: str | None, timeout_s: float = 120.0) -> None:
        try:
            parts = urllib.parse.urlsplit(url)
            # Reading the port checks it.
            usable = parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0
        except ValueError:
            usable = False
        if not usable:
            raise DeployConfigError(
                f"the address of Reef is {url!r}: set --url or REEF_URL to an http or https URL, such as {DEFAULT_URL}"
            )
        if token and not (token.isascii() and token.isprintable()):
            # The error of the HTTP library would print the token.
            raise DeployConfigError(
                "the service token holds a line break or another character that an HTTP header cannot hold: correct "
                "--token or REEF_TOKEN"
            )
        self.url = url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s

    def call(self, method: str, path: str, body: bytes | None = None, content_type: str = "application/json") -> Any:
        """The JSON answer of ``method path``; ``DeployConfigError`` with Reef's refusal, or when Reef is not reached
        or gives no whole answer in time."""
        headers = {} if body is None else {"Content-Type": content_type}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(f"{self.url}{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                answer = response.read()
        except urllib.error.HTTPError as exc:
            hint = "" if self.token or exc.code != 401 else ". Set REEF_TOKEN or --token to the service token"
            raise DeployConfigError(f"Reef refused {method} {path} ({exc.code}): {refusal_text(exc)}{hint}") from exc
        except (OSError, http.client.HTTPException) as exc:
            # ``URLError`` is an ``OSError`` that keeps the error of the connection in ``reason``.
            cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            if isinstance(cause, TimeoutError):
                raise DeployConfigError(
                    f"Reef at {self.url} did not answer {method} {path} in {self.timeout_s:g} seconds. It may still do "
                    "what the request asks: read the state before you send it again"
                ) from exc
            raise DeployConfigError(f"cannot reach Reef at {self.url}: {cause}") from exc
        return json.loads(answer) if answer else {}

    def send(self, method: str, path: str, value: object) -> Any:
        """``call`` with the JSON of ``value`` as the body."""
        return self.call(method, path, json.dumps(value).encode())


def refusal_text(refusal: urllib.error.HTTPError) -> str:
    """``<code>: <message>`` of the JSON body of ``refusal`` (``reef.core.http.errors.error_response``), or the whole
    body of an answer in another form, such as that of a proxy before Reef."""
    body = refusal.read().decode(errors="replace")
    try:
        error = json.loads(body)["error"]
        return f"{error['code']}: {error['message']}"
    except (ValueError, LookupError, TypeError):
        return body


def run_recipe(
    server: ReefServer,
    scenario: str,
    directory: Path,
    *,
    model: str | None = None,
    config: dict[str, Any] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Start a run of the recipe directory ``directory`` on ``scenario`` of ``server`` (module docstring), and return
    the run as Reef answers it. The run ends at ``deadline``, a Unix time, at the latest."""
    read_recipe_directory_manifest(directory)
    data = pack_recipe_directory(directory)
    digest = hashlib.sha256(data).hexdigest()
    server.call("PUT", f"/reef/recipe-sources/{digest}", data, "application/gzip")
    recipe_run: dict[str, Any] = {"source": digest}
    if config:
        recipe_run["config"] = config
    if deadline is not None:
        recipe_run["deadline"] = deadline
    creation: dict[str, Any] = {"name": scenario, "recipe_run": recipe_run}
    if model is not None:
        creation["model"] = model
    return server.send("POST", "/reef/scenarios", creation)["recipe_run"]


def output_text(answer: dict[str, Any]) -> str:
    """The output of a round as text for a person: a line that names each script, then what it printed. ``answer`` is
    that of ``GET .../recipe-runs/{run_id}/rounds/{round}/output``."""
    parts = []
    for script in ("src", "tests"):
        output = answer[script]
        note = ": no output" if output is None else ": the end of a longer output" if output["truncated"] else ""
        parts.append(f"== {script}, round {answer['round']}, attempt {answer['attempt']}{note} ==\n")
        text = "" if output is None else output["text"]
        parts.append(text if not text or text.endswith("\n") else f"{text}\n")
    return "".join(parts)


def terminal_text(text: str) -> str:
    """``text`` for a terminal: a carriage return, such as that of a progress bar, begins a line, and every other
    control character but a tab and a newline becomes its escape, such as ``\\x1b``. So a script cannot move the cursor
    or clear the screen of the person who reads its output."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", lambda control: f"\\x{ord(control[0]):02x}", lines)


def read_config(value: str) -> dict[str, Any]:
    """The JSON object of ``value``, or of the file that ``@PATH`` names; ``DeployConfigError`` for anything else."""
    try:
        config = json.loads(Path(value[1:]).read_text(encoding="utf-8") if value.startswith("@") else value)
    except (OSError, ValueError) as exc:
        raise DeployConfigError(f"--config is a JSON object or @PATH of a JSON file: {exc}") from exc
    if not isinstance(config, dict):
        raise DeployConfigError("--config is a JSON object or @PATH of a JSON file")
    return config


def read_deadline(value: str) -> float:
    """The Unix time of ``value``, an ISO 8601 time with a time zone; ``DeployConfigError`` for anything else."""
    try:
        deadline = datetime.fromisoformat(value)
    except ValueError as exc:
        raise DeployConfigError(f"--deadline is an ISO 8601 time with a time zone: {exc}") from exc
    if deadline.utcoffset() is None:
        raise DeployConfigError("--deadline is an ISO 8601 time with a time zone, such as 2027-01-31T00:00:00Z")
    return deadline.timestamp()


def quote(value: str) -> str:
    """``value`` as one path segment."""
    return urllib.parse.quote(value, safe="")


def server_options() -> argparse.ArgumentParser:
    """The options ``--url`` and ``--token`` of each command that calls a running Reef, as a parent parser. An option
    that is not given takes its value from ``REEF_URL`` or ``REEF_TOKEN``."""
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument(
        "--url",
        default=os.environ.get("REEF_URL") or DEFAULT_URL,
        help=f"The Reef server (default: $REEF_URL, else {DEFAULT_URL}).",
    )
    options.add_argument(
        "--token", default=os.environ.get("REEF_TOKEN"), help="The service token (default: $REEF_TOKEN)."
    )
    return options


def main(argv: Sequence[str]) -> None:
    """Run ``reef recipe run|status|output|stop``. Raise ``DeployConfigError`` for an unusable directory or a
    refusal."""
    parser = argparse.ArgumentParser(prog="reef recipe", description="Run recipe directories on a running Reef.")
    shared = server_options()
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
    running.add_argument(
        "--deadline",
        default=None,
        help="An ISO 8601 time with a time zone. The run ends then, or at the deadline of recipe.yml if that is earlier.",
    )
    status = commands.add_parser(
        "status",
        parents=[shared],
        help="Print the runs of a scenario, or one run with its rounds.",
        description="Print the runs of a scenario, or one run with its newest rounds, as JSON.",
    )
    status.add_argument("scenario", help="The scenario's name.")
    status.add_argument(
        "run_id",
        nargs="?",
        default=None,
        help="The run to print with its rounds (default: all runs, without rounds).",
    )
    output = commands.add_parser(
        "output",
        parents=[shared],
        help="Print what the scripts of a round printed.",
        description="Print the end of what src and the tests of one attempt of a round printed, as text.",
    )
    output.add_argument("scenario", help="The scenario's name.")
    output.add_argument("run_id", help="The run of the round: a run_id that reef recipe status prints.")
    output.add_argument("round", type=int, help="The round, from 0.")
    output.add_argument(
        "--attempt", type=int, default=None, help="The attempt, from 1 (default: the newest one with an output)."
    )
    stopping = commands.add_parser(
        "stop",
        parents=[shared],
        help="Stop a run of a scenario.",
        description="Stop a run and cancel its current round. A training job or an evaluation that it started goes on.",
    )
    stopping.add_argument("scenario", help="The scenario's name.")
    stopping.add_argument("run_id", help="The run to stop: a run_id that reef recipe status prints.")
    arguments = parser.parse_args(list(argv))
    server = ReefServer(arguments.url, arguments.token)
    runs = f"/reef/scenarios/{quote(arguments.scenario)}/recipe-runs"
    if arguments.command == "run":
        config = None if arguments.config is None else read_config(arguments.config)
        deadline = None if arguments.deadline is None else read_deadline(arguments.deadline)
        answer = run_recipe(
            server, arguments.scenario, arguments.directory, model=arguments.model, config=config, deadline=deadline
        )
    elif arguments.command == "status":
        answer = server.call("GET", runs if arguments.run_id is None else f"{runs}/{quote(arguments.run_id)}")
    elif arguments.command == "output":
        query = "" if arguments.attempt is None else f"?attempt={arguments.attempt}"
        path = f"{runs}/{quote(arguments.run_id)}/rounds/{arguments.round}/output{query}"
        text = output_text(server.call("GET", path))
        print(terminal_text(text) if sys.stdout.isatty() else text, end="")
        return
    else:
        answer = server.call("POST", f"{runs}/{quote(arguments.run_id)}/stop")
    print(json.dumps(answer, indent=2))


__all__ = [
    "ReefServer",
    "main",
    "pack_recipe_directory",
    "read_config",
    "read_deadline",
    "read_recipe_directory_manifest",
    "run_recipe",
]
