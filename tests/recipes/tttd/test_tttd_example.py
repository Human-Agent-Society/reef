"""Regression tests for the TTT-Discover example runner and Harbor agent."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import io
import logging
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipes.tttd.examples.tttd.harness.run_controller import (
    ScenarioTrainingStatus,
    TTTDRunIdentity,
    TTTDRunStateStore,
)
from recipes.tttd.examples.tttd.harness.search import PUCTArchive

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
    pytest.importorskip("reef_eval")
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


def prepare_completed_resumed_agent(monkeypatch, tmp_path: Path, caplog, *, next_step: int = 1):
    pytest.importorskip("harbor")
    monkeypatch.setenv("REEF_TOKEN", "t")
    monkeypatch.setenv("TTTD_TASK", "circle_packing_26")
    monkeypatch.setenv("TTTD_STACK", "serve.yaml")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "judge"))
    agent_module = importlib.import_module("recipes.tttd.examples.tttd.harness.harbor_agent")

    best_solution = f"```python{PACKING_PROGRAM.format(radius=1 / 12)}```"
    state_path = tmp_path / "state.json"

    class StubClient:
        def __init__(self) -> None:
            self.reports = 0

        def inference_with_record(self, _scenario, _path, _payload):
            content = f"```python{PACKING_PROGRAM.format(radius=1 / 24)}```"
            return {"choices": [{"message": {"content": content}}]}, f"record-{self.reports}"

        def report(self, _scenario, _report):
            self.reports += 1

    client = StubClient()

    class StubStatus:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def scenario_status(self, _scenario):
            jobs = next_step + client.reports // 6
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

    monkeypatch.setattr(agent_module, "SEARCH_STATE_PATH", state_path)
    monkeypatch.setattr(agent_module, "GROUPS_PER_STEP", 2)
    monkeypatch.setattr(agent_module, "ROLLOUTS_PER_GROUP", 3)
    monkeypatch.setattr(
        agent_module,
        "RUN_CONFIG",
        SimpleNamespace(steps=2, enable_thinking=False, max_new_tokens=100),
    )
    monkeypatch.setattr(agent_module, "ReefTrainingStatusClient", StubStatus)

    instruction = "task"
    identity = TTTDRunIdentity(
        scenario=agent_module.SCENARIO,
        model="Qwen/Qwen3-8B",
        recipe=agent_module.RECIPE,
        inference_path="/v1/chat/completions",
        instruction_sha256=hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
        groups_per_step=2,
        rollouts_per_group=3,
        max_new_tokens=100,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        enable_thinking=False,
        exploration=1.0,
        invalid_reward=0.0,
    )
    archive = PUCTArchive(exploration=1.0)
    seed_0 = archive.add_seed("", 0.0, 0.0)
    archive.add_seed("", 0.0, 0.0)
    archive.record_expansion(seed_0.candidate_id, [(best_solution, 26 / 12, 26 / 12, "ok")])
    TTTDRunStateStore(state_path, identity).save_committed(
        next_step=next_step,
        served_artifact_id=f"artifact-{next_step}",
        archive=archive.state_dict(),
    )
    caplog.set_level(logging.WARNING, logger="t")
    return agent_module, client, StubEnvironment(), best_solution


def test_resumed_harbor_agent_retries_transient_final_resubmission_failure(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    agent_module, client, environment, best_solution = prepare_completed_resumed_agent(monkeypatch, tmp_path, caplog)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(agent_module.asyncio, "sleep", fake_sleep)
    outcomes = iter(
        [
            urllib.error.HTTPError("http://judge/submit", 503, "unavailable", {}, io.BytesIO(b"{}")),
            urllib.error.HTTPError(
                "http://judge/submit", 429, "too soon", {}, io.BytesIO(b'{"retry_after_sec": 0.5}')
            ),
            SimpleNamespace(solution=best_solution, reward=26 / 12, value=26 / 12, metrics={}, output="ok"),
        ]
    )
    resubmissions: list[str] = []

    class FlakyScorer:
        def __init__(self, _judge_url: str) -> None:
            pass

        def __call__(self, solution: str):
            if solution == best_solution:
                resubmissions.append(solution)
                item = next(outcomes)
                if isinstance(item, Exception):
                    raise item
                return item
            return SimpleNamespace(solution=solution, reward=26 / 24, value=26 / 24, metrics={}, output="ok")

    monkeypatch.setattr(agent_module, "JudgeScorer", FlakyScorer)
    agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
    agent._client = client
    context = SimpleNamespace(metadata=None)

    asyncio.run(agent.run("task", environment, context))

    assert len(resubmissions) == 3
    assert sleeps == [1.0, 0.5]
    assert context.metadata["reef"]["start_step"] == 1
    assert context.metadata["reef"]["next_step"] == 2
    assert len(context.metadata["reef"]["agent_record_ids"]) == 6


def test_resumed_harbor_agent_preserves_judge_result_when_final_resubmission_is_rejected(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    agent_module, client, environment, best_solution = prepare_completed_resumed_agent(monkeypatch, tmp_path, caplog)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(agent_module.asyncio, "sleep", fake_sleep)
    resubmissions: list[str] = []

    class RejectingBestScorer:
        def __init__(self, _judge_url: str) -> None:
            pass

        def __call__(self, solution: str):
            if solution == best_solution:
                resubmissions.append(solution)
                raise ValueError("scoring failed: TimeoutExpired")
            return SimpleNamespace(solution=solution, reward=26 / 24, value=26 / 24, metrics={}, output="ok")

    monkeypatch.setattr(agent_module, "JudgeScorer", RejectingBestScorer)
    agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
    agent._client = client
    context = SimpleNamespace(metadata=None)

    asyncio.run(agent.run("task", environment, context))

    assert len(resubmissions) == agent_module.FINAL_RESUBMIT_ATTEMPTS
    assert sleeps == [1.0, 2.0]
    assert "scoring failed: TimeoutExpired" in caplog.text
    assert "preserving existing judge result" in caplog.text
    assert context.metadata["reef"]["start_step"] == 1
    assert context.metadata["reef"]["next_step"] == 2
    assert len(context.metadata["reef"]["agent_record_ids"]) == 6


def test_resumed_harbor_agent_raises_when_final_step_resubmission_is_rejected(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    agent_module, client, environment, best_solution = prepare_completed_resumed_agent(
        monkeypatch, tmp_path, caplog, next_step=2
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(agent_module.asyncio, "sleep", fake_sleep)
    resubmissions: list[str] = []

    class RejectingBestScorer:
        def __init__(self, _judge_url: str) -> None:
            pass

        def __call__(self, solution: str):
            resubmissions.append(solution)
            raise ValueError("scoring failed: TimeoutExpired")

    monkeypatch.setattr(agent_module, "JudgeScorer", RejectingBestScorer)
    agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
    agent._client = client
    context = SimpleNamespace(metadata=None)

    with pytest.raises(ValueError, match="scoring failed: TimeoutExpired"):
        asyncio.run(agent.run("task", environment, context))

    assert len(resubmissions) == agent_module.FINAL_RESUBMIT_ATTEMPTS
    assert sleeps == [1.0, 2.0]
    assert resubmissions == [best_solution] * agent_module.FINAL_RESUBMIT_ATTEMPTS
    assert client.reports == 0


def test_resumed_harbor_agent_retries_transient_value_error_on_final_resubmission(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    agent_module, client, environment, best_solution = prepare_completed_resumed_agent(
        monkeypatch, tmp_path, caplog, next_step=2
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(agent_module.asyncio, "sleep", fake_sleep)
    resubmissions: list[str] = []
    outcomes = iter(
        [
            ValueError("scoring failed: TimeoutExpired"),
            SimpleNamespace(solution=best_solution, reward=26 / 12, value=26 / 12, metrics={}, output="ok"),
        ]
    )

    class FlakyRejectionScorer:
        def __init__(self, _judge_url: str) -> None:
            pass

        def __call__(self, solution: str):
            resubmissions.append(solution)
            item = next(outcomes)
            if isinstance(item, Exception):
                raise item
            return item

    monkeypatch.setattr(agent_module, "JudgeScorer", FlakyRejectionScorer)
    agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
    agent._client = client
    context = SimpleNamespace(metadata=None)

    asyncio.run(agent.run("task", environment, context))

    assert resubmissions == [best_solution, best_solution]
    assert sleeps == [1.0]
    assert "scoring failed: TimeoutExpired" in caplog.text
    assert context.metadata["reef"]["start_step"] == 2
    assert context.metadata["reef"]["next_step"] == 2
    assert context.metadata["reef"]["agent_record_ids"] == []
    assert client.reports == 0


def test_resumed_harbor_agent_bounds_retryable_final_resubmission_failures(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    agent_module, client, environment, best_solution = prepare_completed_resumed_agent(monkeypatch, tmp_path, caplog)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(agent_module.asyncio, "sleep", fake_sleep)
    resubmissions: list[str] = []

    class UnavailableScorer:
        def __init__(self, _judge_url: str) -> None:
            pass

        def __call__(self, solution: str):
            if solution == best_solution:
                resubmissions.append(solution)
                raise urllib.error.URLError("connection refused")
            return SimpleNamespace(solution=solution, reward=26 / 24, value=26 / 24, metrics={}, output="ok")

    monkeypatch.setattr(agent_module, "JudgeScorer", UnavailableScorer)
    agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
    agent._client = client
    context = SimpleNamespace(metadata=None)

    with pytest.raises(urllib.error.URLError, match="connection refused"):
        asyncio.run(agent.run("task", environment, context))

    assert len(resubmissions) == agent_module.FINAL_RESUBMIT_ATTEMPTS
    assert sleeps == [1.0, 2.0]


def test_resumed_harbor_agent_does_not_retry_non_retryable_final_http_error(
    monkeypatch, tmp_path: Path, caplog
) -> None:
    agent_module, client, environment, best_solution = prepare_completed_resumed_agent(monkeypatch, tmp_path, caplog)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(agent_module.asyncio, "sleep", fake_sleep)
    resubmissions: list[str] = []

    class LimitReachedScorer:
        def __init__(self, _judge_url: str) -> None:
            pass

        def __call__(self, solution: str):
            if solution == best_solution:
                resubmissions.append(solution)
                raise urllib.error.HTTPError(
                    "http://judge/submit", 429, "limit", {}, io.BytesIO(b'{"error": "submission limit reached"}')
                )
            return SimpleNamespace(solution=solution, reward=26 / 24, value=26 / 24, metrics={}, output="ok")

    monkeypatch.setattr(agent_module, "JudgeScorer", LimitReachedScorer)
    agent = agent_module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
    agent._client = client
    context = SimpleNamespace(metadata=None)

    with pytest.raises(urllib.error.HTTPError):
        asyncio.run(agent.run("task", environment, context))

    assert len(resubmissions) == 1
    assert sleeps == []
