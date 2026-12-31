"""The Reefine recipe directory: its manifest, its report schema and its health task, and the config of its method."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reef.core.plugins import PluginConfigError
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.harness.adapters import get_adapter
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod

RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "beta" / "reefine" / "recipe"
HEALTH = RECIPE / "src" / "health"


def test_the_limits_of_the_recipe_and_of_the_demo_are_those_of_their_owners() -> None:
    # The recipe's limit of a trial is the method's own default.
    assert ReefineMethod.from_config({}).trial_timeout_s == read_recipe_manifest(RECIPE).config["trial_timeout_s"]
    # The demo asks for a review of extensions alone: a part that the pi adapter must know.
    demo = json.loads((RECIPE.parent / "examples" / "configs" / "config-demo.json").read_text())
    assert set(demo["review_parts"]) <= set(get_adapter("pi").layout.parts)


def test_the_method_reads_its_own_config() -> None:
    method = ReefineMethod.from_config({"trial_timeout_s": 45})
    assert method.trial_timeout_s == 45.0
    assert (ReefineMethod.runs_agent, ReefineMethod.runs_without_agent) == (True, True)
    for config in ({"trial_timeout_s": 0}, {"agent": {}}):
        with pytest.raises(PluginConfigError):
            ReefineMethod.from_config(config)
    # The gateway is the deployment's: the method's config does not take it.
    with pytest.raises(PluginConfigError, match=r"algorithm_options\.multimodal .*set harness\.multimodal"):
        ReefineMethod.from_config({"multimodal": {"api_key": "sk-or"}})


def test_harbor_loads_the_health_task() -> None:
    for name in ("instruction.md", "task.toml", "tests/test.sh", "environment/Dockerfile"):
        assert (HEALTH / name).is_file(), name
    pytest.importorskip("harbor", reason="harbor is not installed")
    from harbor.models.task.task import Task

    assert Task.is_valid_dir(HEALTH)
    task = Task(HEALTH)
    assert "echo reef-ok" in task.instruction
    assert task.paths.test_path.is_file() and (task.paths.environment_dir / "Dockerfile").is_file()
