"""The files of the CORAL recipe's ``examples/``: the deployment loads as ``reef serve`` loads it, its run config fits
the recipe, and ``run_coral.py`` connects the adapter to a stand-in CORAL. The tests need no GPU and no CORAL."""

from __future__ import annotations

import os
import runpy
import shutil
import sys
import types
from pathlib import Path

import pytest
import yaml

from recipes.beta.coral.examples.adapter.middleware import ReefGatewayMiddleware
from recipes.beta.coral.examples.adapter.watcher import AttemptWatcher
from reef.config.parsing import service_config_from_mapping
from tests.support.config_helpers import load_deployment

CORAL = Path(__file__).resolve().parents[3] / "recipes" / "beta" / "coral"
EXAMPLES = CORAL / "examples"


@pytest.mark.integration
def test_a_new_coral_workspace_relocates_both_recipe_storage_and_artifacts(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("REEF_CORAL_STATE_DIR", str(tmp_path))
    settings = service_config_from_mapping(load_deployment(EXAMPLES / "serve.yaml"))
    assert settings.recipe_sources is not None
    assert settings.recipe_api_url == "http://host.docker.internal:8900"
    assert settings.training_backend == "slime"
    assert settings.inference_profiles["default"]["options"]["router-host"] == "127.0.0.1"

    for root in (tmp_path / "other", tmp_path):
        monkeypatch.setenv("REEF_CORAL_STATE_DIR", str(root))
        loaded = service_config_from_mapping(load_deployment(EXAMPLES / "serve.yaml"))
        assert Path(loaded.recipe_sources["config"]["path"]) == root / "recipe-sources"
        assert Path(loaded.artifact_work_dir) == root / "artifact-work"
        assert loaded.recipe_api_url == settings.recipe_api_url
        assert Path(settings.artifact_work_dir) == tmp_path / "artifact-work"


@pytest.mark.integration
def test_the_gateway_returns_the_receipts_of_reef(tmp_path, monkeypatch) -> None:
    stand_in_coral(monkeypatch, tmp_path)
    monkeypatch.setenv("REEF_TOKEN", "client-token")
    monkeypatch.setattr(AttemptWatcher, "poll_once", lambda self: [])
    runpy.run_path(shutil.copy(EXAMPLES / "run_coral.py", tmp_path), run_name="__main__")
    gateway = yaml.safe_load((EXAMPLES / "litellm_config.yaml").read_text(encoding="utf-8"))
    assert gateway["litellm_settings"]["return_response_headers"] is True
    (model,) = gateway["model_list"]
    params = model["litellm_params"]
    assert params["api_base"] == "os.environ/REEF_API_BASE"
    assert os.environ[params["api_base"].removeprefix("os.environ/")] == "http://127.0.0.1:8900/v1"
    assert os.environ[params["api_key"].removeprefix("os.environ/")] == "client-token"


def stand_in_coral(monkeypatch, tmp_path: Path) -> list:
    """Install a stand-in CORAL for a script in the task directory ``tmp_path``; return the managers that it makes."""

    async def downstream(scope, receive, send):
        pass

    managers = []

    class StandInManager:
        """The parts of CORAL's ``AgentManager`` that the script and the adapter use."""

        def __init__(self, config, *, verbose, config_dir):
            self.config, self.config_dir, self.paths, self._gateway = config, config_dir, None, None
            self.stopped = False
            managers.append(self)

        def _start_gateway_if_enabled(self):
            self._gateway = types.SimpleNamespace(_middleware=types.SimpleNamespace(app=downstream))

        def start_all(self):
            self.paths = types.SimpleNamespace(coral_dir=tmp_path / "run" / ".coral")
            self._start_gateway_if_enabled()

        def monitor_loop(self):
            pass

        def stop_all(self):
            self.stopped = True

    def from_yaml(path):
        assert path == tmp_path / "task.yaml"
        workspace = types.SimpleNamespace(repo_path="./repo", results_dir="")
        return types.SimpleNamespace(task_dir=None, workspace=workspace, run=types.SimpleNamespace(session="tmux"))

    for name, content in {
        "coral": {},
        "coral.agent": {},
        "coral.agent.manager": {"AgentManager": StandInManager},
        "coral.config": {"CoralConfig": types.SimpleNamespace(from_yaml=from_yaml)},
    }.items():
        module = types.ModuleType(name)
        vars(module).update(content)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("REEF_API_BASE", "")
    monkeypatch.chdir(tmp_path)
    return managers


@pytest.mark.integration
def test_a_missing_token_and_a_refused_watcher_do_not_leak_agents_into_the_next_launch(
    monkeypatch, tmp_path: Path
) -> None:
    managers = stand_in_coral(monkeypatch, tmp_path)
    script = shutil.copy(EXAMPLES / "run_coral.py", tmp_path)
    # Without a token, no agent starts.
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    with pytest.raises(KeyError, match="REEF_TOKEN"):
        runpy.run_path(script, run_name="__main__")
    assert managers == []

    def refuse(self, **options):
        raise ValueError("no such run")

    monkeypatch.setenv("REEF_TOKEN", "client-token")
    with monkeypatch.context() as broken:
        broken.setattr(AttemptWatcher, "__init__", refuse)
        with pytest.raises(ValueError, match="no such run"):
            runpy.run_path(script, run_name="__main__")
    assert managers[0].stopped

    polled = []
    monkeypatch.setattr(AttemptWatcher, "poll_once", lambda self: polled.append(self) or [])
    monkeypatch.setenv("REEF_TOKEN", "client-token")
    # The reader copies the script into the task's directory.
    runpy.run_path(script, run_name="__main__")

    failed, manager = managers
    assert failed is not manager and failed.stopped
    assert manager.stopped and manager.config_dir == tmp_path
    assert manager.config.workspace.repo_path == str(tmp_path / "repo")
    assert isinstance(manager._gateway._middleware.app, ReefGatewayMiddleware)
    watcher = polled[0]
    assert (watcher.coral_dir, watcher.token) == (manager.paths.coral_dir, "client-token")
    assert watcher.scenario == manager._gateway._middleware.app.scenario == "coral-demo"


@pytest.mark.integration
def test_each_interruption_drains_its_own_watcher_after_agent_shutdown(monkeypatch, tmp_path: Path) -> None:
    managers = stand_in_coral(monkeypatch, tmp_path)
    manager_class = sys.modules["coral.agent.manager"].AgentManager
    steps = []

    def interrupt(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(manager_class, "monitor_loop", interrupt)
    # The thread ends without a report: the poll after the join has to send them.
    monkeypatch.setattr(AttemptWatcher, "run", lambda self, stop: stop.wait(timeout=30))

    monkeypatch.setattr(
        AttemptWatcher, "poll_once", lambda self: steps.append((self.token, managers[-1].stopped)) or []
    )
    script = shutil.copy(EXAMPLES / "run_coral.py", tmp_path)
    for token in ("client-token", "refreshed-token"):
        monkeypatch.setenv("REEF_TOKEN", token)
        with pytest.raises(KeyboardInterrupt):
            runpy.run_path(script, run_name="__main__")
        assert len(steps) == len(managers)
        assert steps[-1] == (token, True)
    assert len(managers) == 2 and all(manager.stopped for manager in managers)
