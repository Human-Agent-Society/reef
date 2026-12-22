"""The form of Meta-Harness whose proposer is a coding agent: the folder ``agent/``, a method made of prompts."""

from __future__ import annotations

from pathlib import Path

from reef.harness.tree.tree import HarnessTree
from reef.train.harness_backend.agent.method import AgentMethod

AGENT = Path(__file__).resolve().parents[3] / "recipes" / "meta_harness" / "agent"


def test_the_agent_folder_is_the_upstream_proposer_as_a_method_made_of_prompts() -> None:
    """agent/ holds a prompt for the deployment's coding agent and no tree of its own: the search is the history."""
    method = AgentMethod.from_config({"prompts": str(AGENT), "model": "proposer"})
    assert "{history}" in method.start and method.resume is None and method.tree == HarnessTree({})
