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


@pytest.mark.integration
def test_the_selected_task_sets_the_context_before_downloading_and_invalid_tasks_never_download(
    tmp_path: Path,
) -> None:
    example_dir = tmp_path / "example"
    bin_dir = tmp_path / "bin"
    example_dir.mkdir()
    bin_dir.mkdir()
    shutil.copy(EXAMPLE / "run.sh", example_dir / "run.sh")
    hf = bin_dir / "hf"
    hf.write_text(
        '#!/bin/sh\necho "download reached: hf $*"; echo "$TTTD_SEQ_LENGTH,$TTTD_MAX_TOKENS_PER_GPU,$TTTD_LOG_PROBS_CHUNK_SIZE"\nexit 3\n',
        encoding="utf-8",
    )
    hf.chmod(0o755)
    path = os.pathsep.join([str(bin_dir), str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin"])

    for name, expected in (
        ("bad", ""),
        ("erdos_min_overlap", "30000,30000,1024"),
        ("circle_packing_26", "32768,16384,512"),
        ("circle_packing_32", "32768,16384,512"),
    ):
        done = subprocess.run(
            ["bash", str(example_dir / "run.sh")],
            env={**os.environ, "PATH": path, "TTTD_TASK": name},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        if expected:
            assert done.returncode == 3
            assert done.stdout.count("download reached: hf download Qwen/Qwen3-8B --local-dir work/model") == 1
            assert expected in done.stdout
        else:
            assert done.returncode == 1 and "unknown TTTD_TASK" in done.stdout
            assert "download reached" not in done.stdout


@pytest.mark.integration
def test_the_runner_retries_failed_trials_and_reuses_the_first_success(tmp_path: Path) -> None:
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
    count=len(log.read_text().splitlines()) if log.exists() else 0
    with log.open("a", encoding="utf-8") as handle:
        handle.write("trial\\n")
    if count==0:
        return EpisodeResult(rewards={}, uri="trial-1", error="the scenario serves no artifact after 14400s")
    if count==1:
        return EpisodeResult(rewards={},uri="trial-2",error="worker stopped")
    return EpisodeResult(rewards={"reward": 2.6}, uri="trial-3")

HarborExecutor.execute = execute
runpy.run_path("run.py", run_name="__main__")
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "REEF_TOKEN": "t"}

    for attempt, expected in enumerate(
        (
            "Harbor trial failed: the scenario serves no artifact after 14400s",
            "Harbor trial failed: worker stopped",
            "2.6",
            "2.6",
        ),
        1,
    ):
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=example_dir, env=env, capture_output=True, text=True, timeout=30
        )
        assert (result.returncode == 0) == (attempt >= 3)
        assert expected in (result.stdout if attempt >= 3 else result.stderr)
        assert (example_dir / "trials.log").read_text().splitlines() == ["trial"] * min(3, attempt)


@pytest.mark.integration
@pytest.mark.parametrize("best_step", [0, 1], ids=["archived-best", "new-best"])
def test_resumed_harbor_agent_submits_the_best_program_exactly_when_missing(
    monkeypatch, tmp_path: Path, best_step: int
) -> None:
    pytest.importorskip("harbor")
    monkeypatch.setenv("REEF_TOKEN", "t")
    monkeypatch.setenv("TTTD_TASK", "circle_packing_26")
    monkeypatch.setenv("TTTD_STACK", "serve.yaml")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "judge"))
    agent_module = importlib.import_module("recipes.tttd.examples.tttd.harness.harbor_agent")

    task = EXAMPLE / "harbor" / "circle_packing_26"
    reports: list[dict] = []
    interrupted = True

    class StubClient:
        def inference_with_record(self, _scenario, _path, _payload):
            if len(reports) >= 6 and interrupted:
                raise ConnectionError("the run was interrupted")
            radius = 1 / 12 if len(reports) // 6 == best_step else 1 / 24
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

    assert len(reports) == 6
    interrupted = False
    resumed_reward, resumed_submissions = run_trial()
    assert resumed_reward == pytest.approx(26 / 12)
    # Six new rollouts, plus the archived best only when the fresh judge has never seen it.
    assert resumed_submissions == (7 if best_step == 0 else 6)
    assert len(reports) == 12

    completed_reward, completed_submissions = run_trial()
    assert completed_reward == pytest.approx(resumed_reward)
    assert completed_submissions == 1
    assert len(reports) == 12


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


def judge_error(code: int, body: bytes = b"{}") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://judge/submit", code, "unavailable", {}, io.BytesIO(body))


def rejection() -> ValueError:
    return ValueError("scoring failed: TimeoutExpired")


@pytest.mark.parametrize(
    ("next_step", "failures", "delays", "error"),
    [
        pytest.param(
            1, [judge_error(503), judge_error(429, b'{"retry_after_sec": 0.5}')], [1.0, 0.5], None, id="retry-after"
        ),
        pytest.param(2, [rejection()], [1.0], None, id="transient-rejection"),
        pytest.param(1, [rejection() for _ in range(3)], [1.0, 2.0], None, id="keep-current-judge-result"),
        pytest.param(2, [rejection() for _ in range(3)], [1.0, 2.0], ValueError, id="no-current-judge-result"),
        pytest.param(
            1,
            [urllib.error.URLError("connection refused") for _ in range(3)],
            [1.0, 2.0],
            urllib.error.URLError,
            id="offline",
        ),
        pytest.param(
            1,
            [judge_error(429, b'{"error": "submission limit reached"}')],
            [],
            urllib.error.HTTPError,
            id="submission-limit",
        ),
    ],
)
def test_resuming_retries_only_the_archived_best_and_never_replays_reports(
    monkeypatch, tmp_path, caplog, next_step, failures, delays, error
):
    module, client, environment, best = prepare_completed_resumed_agent(
        monkeypatch, tmp_path, caplog, next_step=next_step
    )
    sleeps, submissions = [], []

    async def sleep(delay: float) -> None:
        sleeps.append(delay)

    def score(solution: str):
        if next_step == 2:
            assert solution == best
        if solution == best:
            submissions.append(solution)
            if len(submissions) <= len(failures):
                raise failures[len(submissions) - 1]
        reward = 26 / 12 if solution == best else 26 / 24
        return SimpleNamespace(solution=solution, reward=reward, value=reward, metrics={}, output="ok")

    monkeypatch.setattr(module.asyncio, "sleep", sleep)
    monkeypatch.setattr(module, "JudgeScorer", lambda _url: score)
    agent = module.HarborAgent(logs_dir=tmp_path, model_name="Qwen/Qwen3-8B", logger=logging.getLogger("t"))
    agent._client = client
    context = SimpleNamespace(metadata=None)
    reports = 6 if next_step == 1 else 0
    if error is not None:
        with pytest.raises(error) as caught:
            asyncio.run(agent.run("task", environment, context))
        assert caught.value is failures[-1]
    else:
        asyncio.run(agent.run("task", environment, context))
        metadata = context.metadata["reef"]
        assert (metadata["start_step"], metadata["next_step"]) == (next_step, 2)
        assert len(metadata["agent_record_ids"]) == reports
        if isinstance(failures[0], ValueError):
            assert "scoring failed: TimeoutExpired" in caplog.text
            assert ("preserving existing judge result" in caplog.text) == (next_step == 1)
    assert client.reports == reports
    assert sleeps == delays
    assert submissions == [best] * (len(delays) + 1)
