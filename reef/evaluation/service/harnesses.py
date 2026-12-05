"""The harness of an evaluation rollout: a Harbor agent configuration, or a harness tree (``TreeHarness``).

Control reads the harness of an evaluation once, when it accepts the evaluation (``harbor_agent``, ``TreeHarness``),
and puts it in the payload of each rollout (``reef.evaluation.service.messages.EvaluationRollout``). The rollout
worker turns a tree into the Harbor agent that runs it (``TreeHarness.agent``), with the agent's time limit from the
tree's ``env`` and the task's ``task.toml``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reef.core.evaluation import PolicyHarness
from reef.core.messages import MessageError, read_text, read_text_map
from reef.core.values import require_text
from reef.harness.adapters import get_adapter
from reef.harness.harbor.agent import tree_agent
from reef.harness.harbor.rollouts import DEFAULT_AGENT
from reef.harness.runs.model_binding import token_limits
from reef.harness.tree import HarnessTree, render_tree
from reef.storage.coordination.work_queue import JsonValue

#: The limit of a tree agent's command, in seconds. Harbor's agent timeout of each task ends the run first.
TREE_AGENT_TIMEOUT_S = 24 * 3600.0
#: The variable of a tree harness's ``env`` that caps the agent's wall-clock time, in seconds.
AGENT_TIMEOUT_ENV = "REEF_AGENT_TIMEOUT_SECONDS"
#: The variable of a tree harness's ``env`` that scales the ``[agent].timeout_sec`` of each task's ``task.toml``.
AGENT_TIMEOUT_MULTIPLIER_ENV = "REEF_AGENT_TIMEOUT_MULTIPLIER"


def harbor_agent(harness: Mapping[str, Any] | None) -> Mapping[str, object]:
    """The Harbor agent configuration that runs a request's ``harness``.

    A harness that names ``terminus-2`` alone runs Reef's default terminus-2 configuration (``DEFAULT_AGENT``),
    which points the agent at the rollout's endpoint. Any other harness is the agent's whole configuration, with
    ``{model}``, ``{base_url}`` and ``{api_key}`` where the runner fills them in, as Tinker's ``rollout.agent``.
    Raise ``ValueError`` for a request without a harness.
    """
    if harness is None:
        raise ValueError("a model artifact's evaluation needs a harness")
    if dict(harness) == {"name": DEFAULT_AGENT["name"]}:
        return DEFAULT_AGENT
    return harness


def agent_harness(agent: Mapping[str, object]) -> PolicyHarness:
    """The harness side of the policy that ``agent`` runs: the Harbor agent with no plugin. Raise ``ValueError``
    for an agent with neither a ``name`` nor an ``import_path``."""
    name = agent.get("name") or agent.get("import_path")
    if not isinstance(name, str) or not name:
        raise ValueError("a Harbor agent has a name or an import_path")
    return PolicyHarness(name)


def agent_timeout_seconds(env: Mapping[str, str]) -> float | None:
    """Return the positive finite wall-clock timeout in seconds from ``AGENT_TIMEOUT_ENV`` in ``env``, or None when
    unset. Raise ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_ENV)
    if raw is None:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}")
    return seconds


def agent_timeout_multiplier(env: Mapping[str, str]) -> float | None:
    """Return the positive finite factor from ``AGENT_TIMEOUT_MULTIPLIER_ENV`` in ``env``, or None when unset. Raise
    ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_MULTIPLIER_ENV)
    if raw is None:
        return None
    try:
        factor = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}") from exc
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}")
    return factor


def task_agent_timeout_seconds(task_directory: Path) -> float | None:
    """Return the positive finite ``[agent].timeout_sec`` parsed by Harbor from ``task_directory/task.toml``, or None
    when the file or timeout is absent."""
    task_file = task_directory / "task.toml"
    if not task_file.is_file():
        return None
    from harbor.models.task.config import TaskConfig

    timeout = TaskConfig.model_validate_toml(task_file.read_text(encoding="utf-8")).agent.timeout_sec
    if timeout is None or not math.isfinite(timeout) or timeout <= 0:
        return None
    return float(timeout)


@dataclass(frozen=True)
class TreeHarness:
    """A harness tree that a rollout runs, read from an artifact item.

    Values: ``adapter`` is the name of an adapter, ``api`` the API dialect of the model calls, and ``files`` maps
    each path of the tree to its text. ``env`` maps the name of each variable that the agent's commands get to its
    value; its token limits, when it sets them, are positive integers (``token_limits``), and
    ``REEF_AGENT_TIMEOUT_SECONDS``, when set, is a positive finite number of seconds (``agent_timeout_seconds``), and
    ``REEF_AGENT_TIMEOUT_MULTIPLIER``, when set, a positive finite factor (``agent_timeout_multiplier``).
    Purpose: control reads it once when it accepts an evaluation, so that each rollout runs the same tree; a worker
    runs it.
    """

    adapter: str
    api: str
    files: Mapping[str, str]
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_text(self.adapter, "adapter")
        require_text(self.api, "api")
        if not isinstance(self.files, Mapping):
            raise TypeError("files is a mapping of paths to text")
        if not isinstance(self.env, Mapping) or not all(
            isinstance(name, str) and name and isinstance(value, str) for name, value in self.env.items()
        ):
            raise TypeError("env maps non-empty variable names to text")
        token_limits(self.env)
        agent_timeout_seconds(self.env)
        agent_timeout_multiplier(self.env)

    def policy_harness(self) -> PolicyHarness:
        """The harness side of the policy: the adapter, with the tree rendered with no model binding."""
        return PolicyHarness(self.adapter, render_tree(HarnessTree(self.files), get_adapter(self.adapter)))

    def agent(
        self, directory: Path, *, bridge: bool = False, task_directory: Path | None = None
    ) -> Mapping[str, object]:
        """The Harbor agent configuration that runs the tree, with its files under ``directory``. ``bridge``
        bridges the task container's loopback to the rollout's capture proxy (``tree_agent``).

        The agent's time limit starts from ``[agent].timeout_sec`` in ``task_directory/task.toml``. When ``env``
        sets ``REEF_AGENT_TIMEOUT_MULTIPLIER``, the task's limit is multiplied by it; a task without a limit stays
        without one. Then, when ``env`` sets ``REEF_AGENT_TIMEOUT_SECONDS``, that cap is the limit of a task without
        one and caps any other. A limit that either variable sets goes to Harbor's ``override_timeout_sec``, the
        command timeout and the cloud sandbox lifetime."""
        tree_dir = directory / "tree"
        HarnessTree(self.files).write(tree_dir)
        cap = agent_timeout_seconds(self.env)
        multiplier = agent_timeout_multiplier(self.env)
        override_timeout: float | None = None
        if cap is not None or multiplier is not None:
            task_timeout = None if task_directory is None else task_agent_timeout_seconds(task_directory)
            if task_timeout is not None and multiplier is not None:
                task_timeout *= multiplier
            if cap is not None:
                override_timeout = cap if task_timeout is None else min(task_timeout, cap)
            elif multiplier is not None:
                override_timeout = task_timeout
        command_timeout = TREE_AGENT_TIMEOUT_S if override_timeout is None else float(math.ceil(override_timeout))
        config = tree_agent(
            get_adapter(self.adapter),
            api=self.api,
            tree_dir=tree_dir,
            files_dir=directory / "rendered",
            timeout=command_timeout,
            bridge=bridge,
            env=self.env,
        )
        if override_timeout is not None:
            return {**config, "override_timeout_sec": override_timeout}
        return config

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {"adapter": self.adapter, "api": self.api, "files": dict(self.files)}
        if self.env:
            value["env"] = dict(self.env)
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> TreeHarness:
        """The tree harness of the JSON object that ``to_json`` gave. Raise ``MessageError`` for another value."""
        try:
            # A rollout stored before a tree harness had an env has none.
            env = read_text_map(value, "env") if "env" in value else {}
            return cls(read_text(value, "adapter"), read_text(value, "api"), read_text_map(value, "files"), env)
        except (TypeError, ValueError) as error:
            raise MessageError(f"tree: {error}") from error


__all__ = [
    "AGENT_TIMEOUT_ENV",
    "AGENT_TIMEOUT_MULTIPLIER_ENV",
    "TREE_AGENT_TIMEOUT_S",
    "TreeHarness",
    "agent_harness",
    "agent_timeout_multiplier",
    "agent_timeout_seconds",
    "harbor_agent",
    "task_agent_timeout_seconds",
]
