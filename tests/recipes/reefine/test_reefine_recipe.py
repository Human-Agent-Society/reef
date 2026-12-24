"""The Reefine recipe directory: its manifest, its report schema and its health task, and the config of its method."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from reef.core.plugins import PluginConfigError
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.recipe_rounds.report_schema import read_report_schema
from reef.harness.adapters import get_adapter
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod

RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "beta" / "reefine" / "recipe"
HEALTH = RECIPE / "src" / "health"


def test_the_manifest_names_the_scripts_and_what_they_may_do() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target) == ("reefine", "harness")
    assert manifest.permissions.objectives == ("reefine",)
    assert set(manifest.permissions.actions) == {"register_set", "register_tasks", "train", "evaluate"}
    assert not manifest.src.secrets
    assert manifest.config == {"trial_timeout_s": 300, "review_parts": "all", "first_request_age_s": 300}
    for script in ("src/run.py", "tests/run.py"):
        assert os.access(RECIPE / script, os.X_OK), script
    # The recipe's limit of a trial is the method's own default.
    assert ReefineMethod.from_config({}).trial_timeout_s == manifest.config["trial_timeout_s"]
    # The demo trusts its reports, and lets all but an extension serve by itself.
    demo = json.loads((RECIPE.parent / "examples" / "configs" / "config-demo.json").read_text())
    assert demo == {"review_parts": ["extension"]} and "extension" in get_adapter("pi").layout.parts


def test_a_report_needs_the_text_of_the_request() -> None:
    schema = read_report_schema(RECIPE, read_recipe_manifest(RECIPE))
    assert schema is not None
    assert schema["required"] == ["feedback"] and set(schema["properties"]) == {"feedback", "references"}


def test_the_method_reads_its_own_config() -> None:
    method = ReefineMethod.from_config({"trial_timeout_s": 45})
    assert method.trial_timeout_s == 45.0
    assert (ReefineMethod.runs_agent, ReefineMethod.runs_without_agent) == (True, True)
    for config in ({"trial_timeout_s": 0}, {"agent": {}}):
        with pytest.raises(PluginConfigError):
            ReefineMethod.from_config(config)
    # The gateway is the deployment's: the method's config does not take it.
    with pytest.raises(PluginConfigError, match=r"method\.config\.multimodal .*set harness\.multimodal"):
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
