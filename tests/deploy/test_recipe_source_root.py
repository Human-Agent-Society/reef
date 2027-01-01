"""``reef serve`` puts the recipe cookbook on every service's import path.

A cookbook class that a deployment file names is not pip-installed; the ``recipes`` package lives above the
``serve.yaml`` of the deployment. The orchestrator resolves that directory
from the config file and exports it, so example launchers no longer hand-roll
``PYTHONPATH``.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import pytest

from reef.config.loading import recipe_source_root
from reef.deploy import orchestrator, stack
from reef.deploy.execution import process_executor_config
from reef.deploy.orchestrator import _run_orchestrator
from reef.deploy.process import ProcessWorker
from tests.support.polling import wait_until


def _checkout(tmp_path: Path, package: str = "recipes") -> tuple[Path, Path]:
    """A fake source checkout: ``<root>/pyproject.toml``, ``<root>/<package>/`` and a config three levels down."""
    root = tmp_path / "checkout"
    (root / package).mkdir(parents=True)
    (root / package / "__init__.py").write_text("")
    (root / "pyproject.toml").write_text("")
    config_path = root / package / "sao" / "examples" / "sao" / "serve.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("")
    return root, config_path


@pytest.mark.property
@pytest.mark.parametrize(
    "package, keep_init, holds_package",
    [
        ("recipes", True, True),
        # Another package is not the cookbook.
        ("other_pkg", True, False),
        # A directory without __init__.py is not the package.
        ("recipes", False, False),
    ],
)
def test_the_cookbook_resolves_to_the_nearest_ancestor_holding_its_package(
    tmp_path: Path, package: str, keep_init: bool, holds_package: bool
) -> None:
    root, config_path = _checkout(tmp_path, package=package)
    if not keep_init:
        (root / package / "__init__.py").unlink()

    for depth in range(5):
        nested = config_path.parent.joinpath(*["deeper"] * depth, "serve.yaml")
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.touch()
        assert recipe_source_root(nested) == (root if holds_package else None)


@pytest.mark.property
def test_a_recipes_package_below_the_project_root_is_not_the_cookbook(tmp_path: Path) -> None:
    # A deployment file under the test suite sees tests/recipes first; the cookbook is the checkout's.
    root, _ = _checkout(tmp_path)
    tests = root / "tests"
    (tests / "recipes").mkdir(parents=True)
    (tests / "recipes" / "__init__.py").write_text("")
    for depth in range(5):
        config_path = tests.joinpath(*["packaging"] * depth, "serve.yaml")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("")
        assert recipe_source_root(config_path) == root


@pytest.mark.integration
@pytest.mark.parametrize(
    "inherited, service_env, expected",
    [
        ("/opt/sglang/python:/root/Megatron-LM", {}, ["/opt/sglang/python", "/root/Megatron-LM", "<root>"]),
        (None, {}, ["<root>"]),
        # The service's env map still owns PYTHONPATH.
        (None, {"PYTHONPATH": "/explicit"}, ["/explicit"]),
    ],
)
def test_source_root_is_appended_to_pythonpath_once(
    tmp_path: Path, monkeypatch, inherited: str | None, service_env: dict[str, str], expected: list[str]
) -> None:
    root, config_path = _checkout(tmp_path)
    if inherited is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", inherited)
    stack = ProcessWorker({}, [{"name": "reef"}], tmp_path / "stack", 60, config_path, source_root=root)
    service = {"name": "reef", "env": service_env}

    env = stack._process_env(service)
    paths = [str(root) if path == "<root>" else path for path in expected]
    assert env["PYTHONPATH"].split(os.pathsep) == paths
    for _ in range(5):
        monkeypatch.setenv("PYTHONPATH", env["PYTHONPATH"])
        env = stack._process_env(service)
        assert env["PYTHONPATH"].split(os.pathsep) == paths
    # The actual interpreter started with this environment sees the configured priority order.
    import subprocess
    import sys

    code = "import sys; print(*sys.path[1:1+int(sys.argv[1])], sep='\\n')"
    seen = subprocess.check_output([sys.executable, "-S", "-c", code, str(len(paths))], env=env, text=True)
    assert seen.splitlines() == paths


@pytest.mark.property
def test_without_a_source_root_pythonpath_is_untouched(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    stack = ProcessWorker({}, [{"name": "reef"}], tmp_path / "stack", 60, tmp_path / "serve.yaml")

    assert "PYTHONPATH" not in stack._process_env({"name": "reef"})
    for inherited in ("/one", "/one:/two", "/with spaces/:/one"):
        monkeypatch.setenv("PYTHONPATH", inherited)
        assert stack._process_env({"name": "reef"})["PYTHONPATH"] == inherited


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["uni", "mp"])
def test_a_process_imports_the_recipe_package_beside_the_config(tmp_path: Path, monkeypatch, backend: str) -> None:
    """End to end: a service started from an example directory imports the
    cookbook package without the launcher exporting ``PYTHONPATH``."""
    root, config_path = _checkout(tmp_path)
    (root / "recipes" / "probe_method.py").write_text("from reef.core.plugins import Plugin\n")
    marker = tmp_path / "imported_from.txt"
    probe = (
        "import recipes.probe_method as m, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(m.__file__); time.sleep(120)"
    )
    config_path.write_text(f"reef:\n  run-dir: {tmp_path / 'run'}\ninference:\n  upstream-url: http://127.0.0.1:9\n")
    probe_service = {
        "name": "probe",
        "executor": backend,
        "command": [sys.executable, "-c", probe, str(marker)],
        "ready": ["test", "-s", str(marker)],
        "ready_timeout": 30,
    }
    monkeypatch.setattr(orchestrator, "validate_processes", lambda config, path: [probe_service])
    # Once the probe is ready, end the run in place of the wait for a signal, and let Reef stop the probe.
    monkeypatch.setattr(stack._Stack, "block", lambda started: None)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.chdir(config_path.parent)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert _run_orchestrator(str(config_path)) == 0

    assert Path(marker.read_text()).resolve() == (root / "recipes" / "probe_method.py").resolve()
    assert str(root) in sys.path


@pytest.mark.integration
def test_serialized_ray_worker_imports_the_cookbook_and_keeps_the_inherited_path_first(
    tmp_path: Path, monkeypatch
) -> None:
    root, config_path = _checkout(tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/root/Megatron-LM")
    (root / "recipes" / "marker.py").write_text("name='cookbook'")
    probe = (
        "import recipes.marker as marker,os,json,time;"
        "print(json.dumps([marker.name,marker.__file__,os.environ['PYTHONPATH']]),flush=True);time.sleep(30)"
    )
    work = config_path.parent / "work"
    service = {
        "name": "reef",
        "executor": "ray",
        "cwd": str(work),
        "command": [sys.executable, "-c", probe],
    }
    config = process_executor_config({}, service, tmp_path / "stack", 60, config_path, source_root=root)
    spec = pickle.loads(pickle.dumps(config.workers[0]))
    # A worker that cannot enter the requested directory must still shut down cleanly.
    failed = spec.worker_cls(*spec.args, **spec.kwargs)
    try:
        with pytest.raises(OSError, match="could not start"):
            failed.start()
        assert failed.status() == {}
    finally:
        failed.shutdown(grace=0)
    work.mkdir()
    worker = spec.worker_cls(*spec.args, **spec.kwargs)
    try:
        worker.start()
        wait_until(lambda: worker.read_log("reef")[0])
        output, _ = worker.read_log("reef")
        assert worker.status() == {"reef": None}, output
        name, module, pythonpath = json.loads(output)
        assert name == "cookbook" and Path(module).resolve() == root / "recipes" / "marker.py"
        assert pythonpath.split(os.pathsep) == ["/root/Megatron-LM", str(root)]
    finally:
        worker.shutdown(grace=0)
