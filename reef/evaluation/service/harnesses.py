"""The harness of an evaluation rollout: a Harbor agent configuration, or a harness tree (``TreeHarness``).

Control reads the harness of an evaluation once, when it accepts the evaluation (``harbor_agent``, ``TreeHarness``),
and puts it in the payload of each rollout (``reef.evaluation.service.messages.EvaluationRollout``). The rollout
worker turns a tree into the Harbor agent that runs it (``TreeHarness.agent``), with the agent's time limit from the
tree's ``env`` and the task's ``task.toml``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.harness.adapters import get_adapter
from reef.harness.harbor.agent import tree_agent
from reef.harness.harbor.rollouts import DEFAULT_AGENT
from reef.harness.tree import HarnessTree, render_tree
from reef.protocol.evaluation import PolicyHarness
from reef.protocol.evaluation.harnesses import (
    AGENT_TIMEOUT_ENV,
    AGENT_TIMEOUT_MULTIPLIER_ENV,
    TreeHarnessSpec,
    agent_timeout_multiplier,
    agent_timeout_seconds,
)
from reef.protocol.evaluation.queues import EvaluationRollout

#: The limit of a tree agent's command, in seconds. Harbor's agent timeout of each task ends the run first.
TREE_AGENT_TIMEOUT_S = 24 * 3600.0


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


class TreeHarness(TreeHarnessSpec):
    """Render a queued tree and run its agent with a worker's adapter and task directory."""

    @classmethod
    def from_spec(cls, tree: TreeHarnessSpec) -> TreeHarness:
        """Bind a serializable tree to the evaluation worker's rendering and launch operations."""
        return cls(tree.adapter, tree.api, tree.files, tree.env)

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


def rollout_harness(rollout: EvaluationRollout) -> PolicyHarness:
    """Render the harness side of the policy for a completed rollout."""
    if rollout.tree is not None:
        return TreeHarness.from_spec(rollout.tree).policy_harness()
    if rollout.agent is None:
        raise ValueError("a rollout must name an agent or a tree")
    return agent_harness(rollout.agent)


__all__ = [
    "AGENT_TIMEOUT_ENV",
    "AGENT_TIMEOUT_MULTIPLIER_ENV",
    "TreeHarness",
    "agent_harness",
    "agent_timeout_multiplier",
    "agent_timeout_seconds",
    "harbor_agent",
    "rollout_harness",
]
