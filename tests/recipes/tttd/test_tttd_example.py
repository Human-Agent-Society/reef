"""Regression tests for the TTT-Discover example runner and Harbor agent."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipes.tttd.examples.tttd.harness.run_controller import ScenarioTrainingStatus

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "recipes" / "tttd" / "examples" / "tttd"
PACKING_PROGRAM = """
def run_packing():
    centers = [[(2 * i + 1) / 12, (2 * j + 1) / 12] for i in range(6) for j in range(6)][:26]
    return centers, [{radius}] * 26, 0
"""


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


@pytest.mark.unit
def test_run_sh_downloads_the_model_with_hf(tmp_path: Path) -> None:
    example_dir = tmp_path / "example"
    bin_dir = tmp_path / "bin"
    example_dir.mkdir()
    bin_dir.mkdir()
    shutil.copy(EXAMPLE / "run.sh", example_dir / "run.sh")
    hf = bin_dir / "hf"
    hf.write_text('#!/bin/sh\necho "download reached: hf $*"\nexit 3\n', encoding="utf-8")
    hf.chmod(0o755)
    path = os.pathsep.join([str(bin_dir), str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin"])

    done = subprocess.run(
        ["bash", str(example_dir / "run.sh")],
        env={**os.environ, "PATH": path},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )

    assert done.returncode == 3
    assert "download reached: hf download Qwen/Qwen3-8B --local-dir work/model" in done.stdout


@pytest.mark.unit
def test_run_py_retries_after_a_failed_harbor_trial(tmp_path: Path) -> None:
    example_dir = tmp_path / "tttd"
    shutil.copytree(EXAMPLE, example_dir)
    script = """
import runpy
from pathlib import Path
from reef_eval.executors import HarborExecutor
from reef_eval.types import EpisodeResult

async def execute(self, spec):
    log = Path("trials.log")
    first = not log.exists()
    with log.open("a", encoding="utf-8") as handle:
        handle.write("trial\\n")
    if first:
        return EpisodeResult(rewards={}, uri="trial-1", error="the scenario serves no artifact after 14400s")
    return EpisodeResult(rewards={"reward": 2.6}, uri="trial-2")

HarborExecutor.execute = execute
runpy.run_path("run.py", run_name="__main__")
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "REEF_TOKEN": "t"}

    first = subprocess.run(
        [sys.executable, "-c", script],
        cwd=example_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    second = subprocess.run(
        [sys.executable, "-c", script],
        cwd=example_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert first.returncode != 0
    assert "Harbor trial failed: the scenario serves no artifact after 14400s" in first.stderr
    assert second.returncode == 0
    assert "2.6" in second.stdout
    assert len((example_dir / "trials.log").read_text(encoding="utf-8").splitlines()) == 2


def test_resumed_harbor_agent_reports_the_best_program_of_the_whole_search(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    monkeypatch.setenv("REEF_TOKEN", "t")
    monkeypatch.setenv("TTTD_TASK", "circle_packing_26")
    monkeypatch.setenv("TTTD_STACK", "serve.yaml")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "judge"))
    agent_module = importlib.import_module("recipes.tttd.examples.tttd.harness.harbor_agent")

    task = EXAMPLE / "harbor" / "circle_packing_26"
    reports: list[dict] = []
    state = {"stop_in_step_1": True, "step_1_radius": 1 / 24}

    class StubClient:
        def inference_with_record(self, _scenario, _path, _payload):
            if len(reports) >= 6 and state["stop_in_step_1"]:
                raise ConnectionError("the run was interrupted")
            radius = 1 / 12 if len(reports) < 6 else state["step_1_radius"]
            content = f"```python{PACKING_PROGRAM.format(radius=radius)}```"
            return {"choices": [{"message": {"content": content}}]}, "record"

        def report(self, _scenario, report):
            reports.append(report)

    class StubStatus:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def scenario_status(self, _scenario):
            jobs = len(reports) // 6
            return ScenarioTrainingStatus(jobs, None, f"artifact-{jobs}", False)

    class StubEnvironment:
        async def exec(self, command: str):
            done = subprocess.run(
                ["bash", "-c", command.replace("/workspace", str(tmp_path))],
                capture_output=True,
                text=True,
                check=False,
            )
            return SimpleNamespace(return_code=done.returncode, stderr=done.stderr)

    monkeypatch.setattr(agent_module, "SEARCH_STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(agent_module, "GROUPS_PER_STEP", 2)
    monkeypatch.setattr(agent_module, "ROLLOUTS_PER_GROUP", 3)
    monkeypatch.setattr(
        agent_module,
        "RUN_CONFIG",
        SimpleNamespace(steps=2, enable_thinking=False, max_new_tokens=100),
    )
    monkeypatch.setattr(agent_module, "ReefTrainingStatusClient", StubStatus)

    def run_trial() -> tuple[float, int]:
        judge_server = load_module("test_tttd_resume_judge", task / "environment" / "judge_server.py")
        server = ThreadingHTTPServer(("127.0.0.1", 0), judge_server.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(agent_module, "JUDGE_URL", url)
        agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
        agent._client = StubClient()
        try:
            asyncio.run(agent.run("task", StubEnvironment(), SimpleNamespace(metadata=None)))
            final = load_module("test_tttd_resume_grade", task / "tests" / "grade.py").finalize(url)
            return float(final["reward"]), len(final["submissions"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    with pytest.raises(ConnectionError, match="the run was interrupted"):
        run_trial()

    # Step 1 produces worse programs than step 0; the judge receives step 0's best once before finalizing.
    state["stop_in_step_1"] = False
    resumed_reward, resumed_submissions = run_trial()
    assert resumed_reward == pytest.approx(26 / 12)
    assert resumed_submissions == 7

    # Resuming after the final step runs zero rollouts; the judge still receives step 0's best.
    completed_reward, completed_submissions = run_trial()
    assert completed_reward == pytest.approx(26 / 12)
    assert completed_submissions == 1


def test_resumed_harbor_agent_skips_resubmitting_best_scored_in_current_trial(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("harbor")
    monkeypatch.setenv("REEF_TOKEN", "t")
    monkeypatch.setenv("TTTD_TASK", "circle_packing_26")
    monkeypatch.setenv("TTTD_STACK", "serve.yaml")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "judge"))
    agent_module = importlib.import_module("recipes.tttd.examples.tttd.harness.harbor_agent")

    task = EXAMPLE / "harbor" / "circle_packing_26"
    reports: list[dict] = []
    state = {"stop_in_step_1": True}

    class StubClient:
        def inference_with_record(self, _scenario, _path, _payload):
            if len(reports) >= 6 and state["stop_in_step_1"]:
                raise ConnectionError("the run was interrupted")
            radius = 1 / 24 if len(reports) < 6 else 1 / 12
            content = f"```python{PACKING_PROGRAM.format(radius=radius)}```"
            return {"choices": [{"message": {"content": content}}]}, "record"

        def report(self, _scenario, report):
            reports.append(report)

    class StubStatus:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def scenario_status(self, _scenario):
            jobs = len(reports) // 6
            return ScenarioTrainingStatus(jobs, None, f"artifact-{jobs}", False)

    class StubEnvironment:
        async def exec(self, command: str):
            done = subprocess.run(
                ["bash", "-c", command.replace("/workspace", str(tmp_path))],
                capture_output=True,
                text=True,
                check=False,
            )
            return SimpleNamespace(return_code=done.returncode, stderr=done.stderr)

    monkeypatch.setattr(agent_module, "SEARCH_STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(agent_module, "GROUPS_PER_STEP", 2)
    monkeypatch.setattr(agent_module, "ROLLOUTS_PER_GROUP", 3)
    monkeypatch.setattr(
        agent_module,
        "RUN_CONFIG",
        SimpleNamespace(steps=2, enable_thinking=False, max_new_tokens=100),
    )
    monkeypatch.setattr(agent_module, "ReefTrainingStatusClient", StubStatus)

    def run_trial() -> tuple[float, int]:
        judge_server = load_module("test_tttd_resume_judge_new_best", task / "environment" / "judge_server.py")
        server = ThreadingHTTPServer(("127.0.0.1", 0), judge_server.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(agent_module, "JUDGE_URL", url)
        agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
        agent._client = StubClient()
        try:
            asyncio.run(agent.run("task", StubEnvironment(), SimpleNamespace(metadata=None)))
            final = load_module("test_tttd_resume_grade_new_best", task / "tests" / "grade.py").finalize(url)
            return float(final["reward"]), len(final["submissions"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    with pytest.raises(ConnectionError, match="the run was interrupted"):
        run_trial()

    state["stop_in_step_1"] = False
    reward, submissions = run_trial()
    assert reward == pytest.approx(26 / 12)
    assert submissions == 6
