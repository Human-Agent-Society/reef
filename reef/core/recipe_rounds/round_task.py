"""The Harbor task of one round of a recipe (RFC #2370).

Each round, control writes one Harbor task from the recipe directory and runs it: the ``src`` script is the
task's solution, which Harbor's oracle agent runs, and the ``tests`` script is its verifier, which Harbor runs in a
separate container. ``write_round_task`` writes that task. The round's context goes into each script's directory as
``round.json``: ``RoundContext`` with the history that the script may see.

The tokens and secrets of a round are not written. ``task.toml`` names them as ``${VARIABLE}`` values, and Harbor
reads them from the environment of the process that runs the trial (``SRC_TOKEN_VARIABLE``,
``TESTS_TOKEN_VARIABLE`` and each name of ``src.secrets``).
"""

from __future__ import annotations

import json
import math
import shlex
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal, get_args
from urllib.parse import urlsplit

import tomli_w

from reef.core.errors import ReefError
from reef.core.recipe_rounds.manifest import DOCKERFILE, RecipeBudget, RecipeManifest
from reef.protocol.base import JsonValue, object_copy

#: The variables of the trial process that hold the round's two tokens.
SRC_TOKEN_VARIABLE = "REEF_RECIPE_SRC_TOKEN"
TESTS_TOKEN_VARIABLE = "REEF_RECIPE_TESTS_TOKEN"
HARBOR_SCHEMA_VERSION = "1.4"
#: Where a round task puts the recipe's files, below Harbor's /solution and /tests.
RECIPE_FOLDER = "recipe"
CARRY_FOLDER = "carry"
RoundOutcome = Literal["served", "kept", "failed"]


class RoundTaskError(ReefError, ValueError):
    """A round task that cannot be written: its context breaks a rule, or the destination is not empty."""


@dataclass(frozen=True)
class RoundSummary:
    """What happened in one earlier round, for the context of a later round.

    Values: ``round`` is an integer from 0. ``outcome`` is ``served`` (a candidate went live), ``kept`` (none did)
    or ``failed`` (the round ended with an error). ``candidates`` holds the distinct non-empty IDs of the artifacts
    that ``src`` proposed. ``served_artifact`` is one of them when the outcome is ``served``, and None otherwise.
    ``feedback`` is the JSON object that the tests gave to later rounds, ``metrics`` maps names to finite numbers,
    and ``reason`` is the tests' explanation; the last two are empty when the round had no tests.
    Purpose: control makes one for each decided round; ``RoundContext`` holds them.
    """

    round: int
    outcome: RoundOutcome
    candidates: tuple[str, ...] = ()
    served_artifact: str | None = None
    feedback: dict[str, JsonValue] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.round, bool) or not isinstance(self.round, int) or self.round < 0:
            raise RoundTaskError("a round summary's round is an integer from 0")
        if self.outcome not in get_args(RoundOutcome):
            raise RoundTaskError(f"a round summary's outcome is one of {list(get_args(RoundOutcome))}")
        if len(set(self.candidates)) != len(self.candidates) or not all(self.candidates):
            raise RoundTaskError("a round summary's candidates are distinct artifact IDs")
        if (self.outcome == "served") != (self.served_artifact is not None):
            raise RoundTaskError("a round summary names a served artifact exactly when its outcome is served")
        if self.served_artifact is not None and self.served_artifact not in self.candidates:
            raise RoundTaskError("the served artifact of a round is one of its candidates")
        if not all(isinstance(value, float | int) and math.isfinite(value) for value in self.metrics.values()):
            raise RoundTaskError("a round summary's metrics are finite numbers")

    def document(self, *, for_tests: bool) -> dict[str, JsonValue]:
        """The summary as JSON. Without ``for_tests``, ``metrics`` and ``reason`` are left out: ``src`` sees only
        the outcome, the candidates and the feedback."""
        summary: dict[str, JsonValue] = {
            "round": self.round,
            "outcome": self.outcome,
            "candidates": list(self.candidates),
            "served_artifact": self.served_artifact,
            "feedback": object_copy(self.feedback),
        }
        if for_tests:
            summary["metrics"] = dict(sorted(self.metrics.items()))
            summary["reason"] = self.reason
        return summary


@dataclass(frozen=True)
class RoundContext:
    """The context of one round, as both scripts read it from ``round.json``.

    Values: ``round`` is an integer from 0 and ``attempt`` an integer from 1: a round that stopped with an error
    runs again as its next attempt. ``start_artifact`` is the artifact that the round starts from and
    ``serving_artifact`` the one that serves when the round starts; each is None while the runtime has none.
    ``config`` is the recipe's config with the mount's overrides. ``budget`` holds the limits;
    ``gpu_hours_used`` and ``credits_used`` are finite numbers from 0. ``history`` holds a summary of each earlier
    round that has one, in increasing order of ``round``, each below ``round``.
    Purpose: control makes it at the start of each attempt; ``write_round_task`` writes it for each script.
    """

    recipe_name: str
    recipe_version: str
    round: int
    attempt: int
    start_artifact: str | None
    serving_artifact: str | None
    config: dict[str, JsonValue]
    budget: RecipeBudget
    gpu_hours_used: float = 0.0
    credits_used: float = 0.0
    history: tuple[RoundSummary, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.round, bool) or not isinstance(self.round, int) or self.round < 0:
            raise RoundTaskError("a round is an integer from 0")
        if isinstance(self.attempt, bool) or not isinstance(self.attempt, int) or self.attempt < 1:
            raise RoundTaskError("an attempt is an integer from 1")
        for used in (self.gpu_hours_used, self.credits_used):
            if not (isinstance(used, float | int) and math.isfinite(used) and used >= 0):
                raise RoundTaskError("the budget used is a finite number from 0")
        rounds = [summary.round for summary in self.history]
        if rounds != sorted(set(rounds)) or (rounds and rounds[-1] >= self.round):
            raise RoundTaskError("the history holds earlier rounds in increasing order")

    def document(self, *, for_tests: bool) -> dict[str, JsonValue]:
        """``round.json`` of one script: every field, with the history that the script may see."""
        return {
            "recipe": {"name": self.recipe_name, "version": self.recipe_version},
            "round": self.round,
            "attempt": self.attempt,
            "start_artifact": self.start_artifact,
            "serving_artifact": self.serving_artifact,
            "config": object_copy(self.config),
            "budget": {
                "limits": self.budget.document(),
                "used": {"gpu_hours": self.gpu_hours_used, "credits": self.credits_used},
            },
            "history": [summary.document(for_tests=for_tests) for summary in self.history],
        }


@dataclass(frozen=True)
class RoundNetwork:
    """The services that a round's scripts reach.

    Values: ``recipe_api_url`` is the absolute http or https URL of the recipe API. ``model_gateway_url`` is the
    absolute http or https URL of the model gateway, or None for a deployment without one. ``restricted`` is True
    when each phase may reach only those hosts (and ``src.egress`` for ``src``); False leaves the network public, for
    a local environment such as Docker that cannot enforce Harbor's allowlist. Purpose: the round writer gives both
    URLs to the scripts and writes each phase's network policy from it.
    """

    recipe_api_url: str
    model_gateway_url: str | None = None
    restricted: bool = True

    def __post_init__(self) -> None:
        for label, url in (("recipe_api_url", self.recipe_api_url), ("model_gateway_url", self.model_gateway_url)):
            if url is not None and (urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname):
                raise RoundTaskError(f"{label} is an absolute http or https URL")

    def hosts(self) -> list[str]:
        """The hostnames of the recipe API and of the model gateway, without repeats."""
        urls = [self.recipe_api_url] + ([] if self.model_gateway_url is None else [self.model_gateway_url])
        return list(dict.fromkeys(str(urlsplit(url).hostname) for url in urls))

    def policy(self, extra_hosts: tuple[str, ...] = ()) -> dict[str, object]:
        """The Harbor network policy of one phase: an allowlist of ``hosts()`` and ``extra_hosts``, or public."""
        if not self.restricted:
            return {"network_mode": "public"}
        return {"network_mode": "allowlist", "allowed_hosts": list(dict.fromkeys(self.hosts() + list(extra_hosts)))}


@dataclass(frozen=True)
class RoundTask:
    """A Harbor task that ``write_round_task`` wrote.

    Values: ``directory`` holds ``task.toml``, ``instruction.md``, ``environment/``, ``solution/`` and ``tests/``.
    ``runs_tests`` is False for a recipe without tests: its ``tests/test.sh`` only satisfies Harbor's loader, and
    the runner turns verification off. Purpose: the round runner runs it with Harbor.
    """

    directory: Path
    runs_tests: bool


def write_round_task(
    recipe_directory: Path,
    manifest: RecipeManifest,
    context: RoundContext,
    network: RoundNetwork,
    destination: Path,
    carried: Mapping[PurePosixPath, Path] | None = None,
) -> RoundTask:
    """Write the Harbor task of one round of the recipe in ``recipe_directory`` to the new directory ``destination``.

    - ``solution/`` holds the recipe without ``tests/`` under ``recipe/``, ``round.json`` without the tests' part
      of the history, the files of ``carried`` and ``solve.sh``. ``solve.sh`` puts each carried path back in
      place, then runs ``src.entry`` from ``/solution/recipe``.
    - ``tests/`` holds the whole recipe under ``recipe/``, the full ``round.json`` and ``test.sh``, which runs
      ``tests.entry`` from ``/tests/recipe``.
    - ``task.toml`` sets each phase's timeout and environment variables, allows each phase only the hosts of
      ``network`` (and ``src.egress`` for ``src``) unless it is not restricted, runs the verifier in a separate container, and collects the
      ``carry`` paths after the round.

    ``carried`` maps each ``carry`` path that the previous round left to its copy on this machine; a path the
    manifest does not carry is refused. ``destination`` must not exist.
    """
    if destination.exists():
        raise RoundTaskError(f"the round task directory {destination} already exists")
    carried = dict(carried or {})
    unknown = sorted(str(item) for item in set(carried) - set(manifest.carry))
    if unknown:
        raise RoundTaskError(f"the carried paths {unknown} are not carry paths of the recipe")
    if (context.recipe_name, context.recipe_version) != (manifest.name, manifest.version):
        raise RoundTaskError("the round context names another recipe version than the manifest")

    solution = destination / "solution"
    tests = destination / "tests"
    shutil.copytree(recipe_directory / DOCKERFILE.parent, destination / "environment")
    shutil.copytree(recipe_directory, solution / RECIPE_FOLDER, ignore=top_level_tests_ignored(recipe_directory))
    shutil.copytree(recipe_directory, tests / RECIPE_FOLDER)
    restore = []
    for container_path in manifest.carry:
        if container_path not in carried:
            continue
        stored = PurePosixPath(CARRY_FOLDER, *container_path.parts[1:])
        copy_path(carried[container_path], solution / stored)
        source, target = shlex.quote(f"/solution/{stored}"), shlex.quote(str(container_path))
        restore.append(
            f"mkdir -p {shlex.quote(str(container_path.parent))} && rm -rf {target} && cp -a {source} {target}"
        )
    write_script(solution / "solve.sh", restore, "/solution", manifest.src.entry)
    if manifest.tests is None:
        (tests / "test.sh").write_text("#!/bin/bash\n# The recipe has no tests; the runner turns verification off.\n")
    else:
        write_script(tests / "test.sh", [], "/tests", manifest.tests.entry)
    (solution / "round.json").write_text(json.dumps(context.document(for_tests=False), indent=2) + "\n")
    (tests / "round.json").write_text(json.dumps(context.document(for_tests=True), indent=2) + "\n")
    (destination / "instruction.md").write_text(
        f"Run round {context.round} of the recipe {manifest.name} {manifest.version}.\n"
    )
    (destination / "task.toml").write_text(tomli_w.dumps(task_config(manifest, context, network)))
    return RoundTask(destination, manifest.tests is not None)


def task_config(manifest: RecipeManifest, context: RoundContext, network: RoundNetwork) -> dict[str, object]:
    """The ``task.toml`` of a round, as a TOML table."""

    def script_env(root: str, token_variable: str) -> dict[str, str]:
        env = {
            "REEF_RECIPE_API_URL": network.recipe_api_url,
            "REEF_RECIPE_TOKEN": f"${{{token_variable}}}",
            "REEF_RECIPE_DIR": f"{root}/{RECIPE_FOLDER}",
            "REEF_ROUND_FILE": f"{root}/round.json",
        }
        if network.model_gateway_url is not None:
            env["REEF_MODEL_GATEWAY_URL"] = network.model_gateway_url
        return env

    resources = {
        "cpus": manifest.environment.cpus,
        "memory_mb": manifest.environment.memory_mb,
        "storage_mb": manifest.environment.storage_mb,
    }
    environment = network.policy() | {key: value for key, value in resources.items() if value is not None}
    src_env = script_env("/solution", SRC_TOKEN_VARIABLE) | {name: f"${{{name}}}" for name in manifest.src.secrets}
    config: dict[str, object] = {
        "schema_version": HARBOR_SCHEMA_VERSION,
        "metadata": {
            "recipe": manifest.name,
            "recipe_version": manifest.version,
            "round": context.round,
            "attempt": context.attempt,
        },
        "agent": {"timeout_sec": float(manifest.src.timeout_seconds)} | network.policy(manifest.src.egress),
        "solution": {"env": src_env},
        "environment": environment,
    }
    if manifest.tests is not None:
        config["verifier"] = {
            "timeout_sec": float(manifest.tests.timeout_seconds),
            "environment_mode": "separate",
            "env": script_env("/tests", TESTS_TOKEN_VARIABLE),
        } | network.policy()
    if manifest.carry:
        config["artifacts"] = [str(item) for item in manifest.carry]
    return config


def write_script(script: Path, restore: list[str], root: str, entry: PurePosixPath) -> None:
    """Write the Harbor entry ``script``: run each ``restore`` command, then ``entry`` from ``root``/recipe."""
    recipe = shlex.quote(f"{root}/{RECIPE_FOLDER}")
    lines = ["#!/bin/bash", "set -euo pipefail", *restore, f"cd {recipe}", f"chmod +x {shlex.quote(str(entry))}"]
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("\n".join([*lines, f"exec ./{shlex.quote(str(entry))}"]) + "\n")


def top_level_tests_ignored(recipe_directory: Path) -> Callable[[str, list[str]], set[str]]:
    """A ``copytree`` filter that leaves out ``tests/`` at the top of ``recipe_directory`` and nothing else."""

    def ignored(directory: str, names: list[str]) -> set[str]:
        return {"tests"} if Path(directory) == recipe_directory else set()

    return ignored


def copy_path(source: Path, target: Path) -> None:
    """Copy the file or the directory ``source`` to ``target``, making the parent directories."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
