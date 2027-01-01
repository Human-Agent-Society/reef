"""Task contracts and real HTTP feedback boundaries for the four discovery examples."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import runpy
import subprocess
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml

from recipes.tttd.examples.guidance_ttt.harness.agent import prepare_library
from recipes.tttd.examples.guidance_ttt.harness.bootstrap import prepare_seed
from recipes.tttd.examples.guidance_ttt.harness.config import EXAMPLE_DIR, TASKS, RunConfig
from recipes.tttd.examples.guidance_ttt.harness.scorer import JudgeScorer, JudgeUnavailableError


def test_paper_programs_match_manifest_and_reported_results():
    solution_dir = EXAMPLE_DIR / "solutions"
    manifest = json.loads((solution_dir / "manifest.json").read_text())
    paper = json.loads((EXAMPLE_DIR / "results/paper/results.json").read_text())
    paper_results = {record["task"]: record for record in paper["results"]}
    assert set(manifest["solutions"]) == set(paper_results) == set(TASKS)
    for task, record in manifest["solutions"].items():
        source = (solution_dir / record["file"]).read_bytes()
        assert source
        assert record["reported_result"] == paper_results[task]["result"]
        assert record["direction"] == paper_results[task]["direction"]
        if record["file"].endswith(".py"):
            ast.parse(source)
        if "evaluation" in record:
            assert record["evaluation"]["repeats"] > 0


def test_fixed_program_loader_reads_listed_file(tmp_path):
    spec = importlib.util.spec_from_file_location("evaluate_paper_solution", EXAMPLE_DIR / "evaluate_solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "manifest.json").write_text(json.dumps({"solutions": {"example": {"file": "solution.py"}}}))
    with pytest.raises(FileNotFoundError):
        module.load_solution("example", tmp_path)
    (tmp_path / "solution.py").write_text("program contents", encoding="utf-8")
    assert module.load_solution("example", tmp_path) == "program contents"


@pytest.mark.parametrize("task", TASKS)
def test_fixed_program_evaluation_cli(task, judge_endpoint):
    url, replies, submissions = judge_endpoint
    replies["result"].update(score=1.5, scoreUnbounded=1000)
    result = subprocess.run(
        [sys.executable, str(EXAMPLE_DIR / "evaluate_solution.py"), task, "--judge-url", url, "--repeats", "2"],
        capture_output=True,
        text=True,
        check=True,
    )
    records = [json.loads(line) for line in result.stdout.splitlines()]
    assert [record["repeat"] for record in records] == [1, 2]
    assert all(record["result"]["score"] == 1.5 for record in records)
    assert all(record["result"]["artifacts"]["score_unbounded"] == 1000 for record in records)
    contract = json.loads((EXAMPLE_DIR / "harbor" / task / "contract.json").read_text())
    assert all(f'\r\n\r\n{contract["judge_problem_id"]}\r\n' in submission for submission in submissions)
    manifest = json.loads((EXAMPLE_DIR / "solutions/manifest.json").read_text())
    source = (EXAMPLE_DIR / "solutions" / manifest["solutions"][task]["file"]).read_text()
    assert len(submissions) == 2
    assert all(source in submission for submission in submissions)


@pytest.mark.parametrize(
    ("response", "exit_status"),
    [
        ({"status": "done", "score": 0, "scoreUnbounded": 0, "valid": False}, 1),
        ({"status": "environment_error", "message": "evaluator unavailable"}, 2),
    ],
)
def test_fixed_program_cli_distinguishes_invalid_from_infrastructure(judge_endpoint, response, exit_status):
    url, replies, submissions = judge_endpoint
    replies["result"] = response
    result = subprocess.run(
        [sys.executable, str(EXAMPLE_DIR / "evaluate_solution.py"), "lasso_path", "--judge-url", url],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == exit_status
    assert len(submissions) == 1
    if exit_status == 2:
        assert not result.stdout
        assert "Judge infrastructure error" in result.stderr
    else:
        assert json.loads(result.stdout)["result"]["valid"] is False


@pytest.fixture
def judge_endpoint():
    responses = {"result": {"status": "done", "score": 1, "scoreUnbounded": 1, "valid": True}}
    submissions = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            submissions.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"sid":"sample"}')

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(responses["result"]).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", responses, submissions
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("task", TASKS)
def test_each_task_loads_and_verifies_a_bootstrap(task, monkeypatch, tmp_path, judge_endpoint):
    url, replies, submissions = judge_endpoint
    monkeypatch.setenv("GUIDANCE_TASK", task)
    config = replace(RunConfig.load(), state_dir=tmp_path, judge_url=url)
    contract = config.contract()
    suffix = ".cpp" if contract.solution_language == "cpp" else ".py"
    seed = tmp_path / f"bootstrap{suffix}"
    seed.write_text("int main() {}" if suffix == ".cpp" else 'CPP_CODE = "example"')
    seed.with_suffix(".md").write_text("An initial candidate summary.")
    monkeypatch.setenv("GUIDANCE_SEED", str(seed))
    replies["result"].update(score=1.5, scoreUnbounded=1000)
    scorer = JudgeScorer(url, problem_id=contract.judge_problem_id, language=contract.solution_language)
    verified = prepare_seed(config, scorer)
    library = prepare_library(
        seed_path=verified,
        run_path=tmp_path / "run.json",
        groups_per_step=2,
        rollouts_per_group=4,
        score_direction=contract.score_direction,
    )
    snapshot = library.snapshot()
    entry = next(iter(snapshot["entries"].values()))
    assert entry["verifier_reward"] == 1.5
    assert entry["verifier_raw_score"] == 1000
    assert len(snapshot["nodes"]) == 2
    assert library.score_direction == contract.score_direction
    assert f"\r\n\r\n{contract.judge_problem_id}\r\n" in submissions[0]
    assert f'filename="solution{suffix}"' in submissions[0]
    assert config.task_dir.joinpath("tests/grade.py").is_file()


def test_trimul_ranks_lower_raw_latency_first(monkeypatch, tmp_path, judge_endpoint):
    from recipes.tttd.examples.guidance_ttt.harness.state import LibraryEntry

    url, replies = judge_endpoint[:2]
    monkeypatch.setenv("GUIDANCE_TASK", "trimul")
    config = replace(RunConfig.load(), state_dir=tmp_path)
    (tmp_path / "bootstrap.py").write_text("def custom_kernel(data): return data")
    (tmp_path / "bootstrap.md").write_text("The initial kernel.")
    replies["result"].update(score=1.0, scoreUnbounded=1500.0)
    scorer = JudgeScorer(url, problem_id="trimul", language="python")
    seed = prepare_seed(config, scorer)
    library = prepare_library(
        seed_path=seed, run_path=tmp_path / "run.json", groups_per_step=1, rollouts_per_group=2, score_direction="min"
    )
    parent = library.acquire_group("1:0", visible_timestep_exclusive=1, require_solution=True)
    for index, latency in enumerate((1200.0, 1800.0)):
        library.submit_child(
            "1:0",
            LibraryEntry(
                id=f"child-{index}",
                parent_id=parent.id,
                problem_id="trimul",
                timestep=1,
                guidance="improve",
                execution_thinking="",
                solution=f"kernel {index}",
                verifier_reward=1500 / latency,
                verifier_raw_score=latency,
                verifier_status="valid",
                verifier_message="accepted",
                summary="kernel",
                reusable_idea="kernel",
                failure_mode=None,
            ),
        )
    snapshot = library.snapshot()
    assert snapshot["nodes"][snapshot["best_node_id"]]["raw_score"] == 1200


def test_ahc_partial_reward_is_not_a_valid_archive_candidate(judge_endpoint):
    url, replies = judge_endpoint[:2]
    replies["result"].update(score=1.2, scoreUnbounded=3600000, valid=False, trainingRewardOnInvalid=True)
    result = JudgeScorer(url, problem_id="ahc058")("int main() {}")
    assert result.reward == 1.2
    assert result.raw_score == 3600000
    assert result.valid is False
    assert result.status == "invalid"


@pytest.mark.parametrize(
    "change",
    [
        {"score": float("nan")},
        {"scoreUnbounded": float("inf")},
        {"score": -1},
        {"valid": "false"},
        {"status": "environment_error"},
        {"failureDomain": "infrastructure"},
    ],
)
def test_judge_contract_errors_stop_the_step(judge_endpoint, change):
    url, replies = judge_endpoint[:2]
    replies["result"].update(change)
    with pytest.raises(JudgeUnavailableError):
        JudgeScorer(url)("int main() {}")


def test_rejected_bootstrap_never_creates_an_archive(judge_endpoint, monkeypatch, tmp_path):
    url, replies = judge_endpoint[:2]
    monkeypatch.setenv("GUIDANCE_TASK", "polyomino_packing")
    replies["result"].update(valid=False, status="error", message="wrong answer")
    with pytest.raises(RuntimeError, match="bootstrap failed"):
        prepare_seed(replace(RunConfig.load(), state_dir=tmp_path), JudgeScorer(url))
    assert not (tmp_path / "verified-bootstrap-library.json").exists()


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [(None, ""), ([], ""), (["${EMPTY_TOKEN}", "${TEST_TOKEN:?}", "backup"], "expanded")],
)
def test_launcher_resolves_service_references_and_credentials(tmp_path, monkeypatch, capsys, tokens, expected):
    config = yaml.safe_load((EXAMPLE_DIR / "serve.yaml").read_text())
    config["reef"]["port"] = "${training.ready_timeout}"
    if tokens is None:
        config["reef"].pop("tokens")
    else:
        config["reef"]["tokens"] = tokens
    path = tmp_path / "serve.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.delenv("EMPTY_TOKEN", raising=False)
    monkeypatch.setenv("TEST_TOKEN", " expanded ")
    monkeypatch.setenv("REEF_INFERENCE_HOST", "127.0.0.1")
    script = str(EXAMPLE_DIR / "service_connection.py")
    monkeypatch.setattr(sys, "argv", [script, str(path)])
    runpy.run_path(script, run_name="__main__")
    assert capsys.readouterr().out == f"http://127.0.0.1:3600\0{expected}\0"


def test_launcher_sets_the_required_inference_host_before_checking_the_port(tmp_path, monkeypatch):
    # run.sh calls python3: here the interpreter of the tests, also when its environment is not active.
    for name, command in (("hostname", "echo 127.0.0.1"), ("python3", f'exec "{sys.executable}" "$@"')):
        (tmp_path / name).write_text(f"#!/bin/sh\n{command}\n")
        (tmp_path / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.delenv("REEF_INFERENCE_HOST", raising=False)
    config = yaml.safe_load((EXAMPLE_DIR / "serve.yaml").read_text())
    config["reef"].update(port=0, tokens=["${REEF_INFERENCE_HOST:?}"])
    path = tmp_path / "serve.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("GUIDANCE_CONFIG", str(path))
    monkeypatch.setenv("GUIDANCE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("GUIDANCE_RECIPE_CONFIG", str(tmp_path / "unused.json"))
    result = subprocess.run(["bash", EXAMPLE_DIR / "run.sh"], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0
    assert "set a fixed reef.port" in result.stderr


def test_configuration_rejects_grid_mismatch_before_startup(tmp_path, monkeypatch):
    config = json.loads((EXAMPLE_DIR / "config.json").read_text())
    config["job_parameters"]["options"]["global-batch-size"] = 999
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("GUIDANCE_RECIPE_CONFIG", str(path))
    with pytest.raises(ValueError, match="global-batch-size"):
        RunConfig.load()


def test_task_and_executor_selection_reject_unknown_values(monkeypatch):
    monkeypatch.setenv("GUIDANCE_TASK", "../../other")
    with pytest.raises(ValueError, match="GUIDANCE_TASK"):
        RunConfig.load()
    monkeypatch.setenv("GUIDANCE_TASK", "lasso_path")
    monkeypatch.setenv("GUIDANCE_EXECUTOR", "unknown")
    with pytest.raises(ValueError, match="GUIDANCE_EXECUTOR"):
        RunConfig.load()


@pytest.mark.parametrize("task", TASKS)
def test_final_verifier_rejects_partial_or_nonfinite_results(task, monkeypatch):
    path = EXAMPLE_DIR / "harbor" / task / "tests/grade.py"
    spec = importlib.util.spec_from_file_location(f"grade_{task}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SOLUTION_PATH", path)  # A readable candidate, never executed here.
    monkeypatch.setattr(module, "submit", lambda *args: "sample")
    for result in [{"status": "done", "score": 5, "valid": False}, {"status": "done", "score": math.nan}]:
        monkeypatch.setattr(module, "poll", lambda *args, result=result: result)
        assert module.grade()["reward"] == 0


def test_constant_reward_step_can_commit_without_a_parameter_change():
    from recipes.tttd.examples.guidance_ttt.harness.run_controller import (
        TrainingJobOutcome,
        TrainingPosition,
        require_step_success,
    )

    def outcome(**metrics) -> TrainingJobOutcome:
        return TrainingJobOutcome(
            job_id="job-1",
            rollout_id=0,
            checkpoint_metrics={
                "train/grad_norm": 0.0,
                "train/global_batch_size": 2,
                "train/lora_trainable_parameters": 1024,
                "train/lora_base_trainable_parameters": 0,
                "train/lora_b_nonzero": 0,
                "train/lora_b_l1": 0,
                **metrics,
            },
            artifact_id="artifact-1",
            position=TrainingPosition(3, 1, None, "artifact-1"),
        )

    args = {"expected_rollouts": 4, "actual_rollouts": 4, "retained_trajectories": 2, "lora_rank": 32}
    assert require_step_success(**args, outcome=outcome(), allow_zero_signal=True) == 0.0
    with pytest.raises(RuntimeError, match="grad norm"):
        require_step_success(**args, outcome=outcome())
    with pytest.raises(RuntimeError, match="base parameters"):
        require_step_success(
            **args, outcome=outcome(**{"train/lora_base_trainable_parameters": 1}), allow_zero_signal=True
        )


def test_resume_rejects_a_changed_task_or_executor(tmp_path, monkeypatch):
    monkeypatch.setenv("GUIDANCE_TASK", "polyomino_packing")
    config = replace(RunConfig.load(), state_dir=tmp_path)
    config.validate_state()
    config.validate_state()
    with pytest.raises(ValueError, match="new GUIDANCE_STATE_DIR"):
        replace(config, task="ahc058").validate_state()
    with pytest.raises(ValueError, match="new GUIDANCE_STATE_DIR"):
        replace(config, backend=replace(config.backend, model="another-model")).validate_state()


def test_trimul_evaluator_maps_latency_and_rejects_the_wrong_suite():
    from recipes.tttd.examples.guidance_ttt.judges.trimul_server import score_report

    report = {"all_correct": True, "score_us": 1200, "test_count": 18, "benchmark_count": 7, "benchmarks": []}
    result = score_report({"report": report})
    assert result["score"] == 1.25
    assert result["score_unbounded"] == 1200
    report["benchmark_count"] = 6
    with pytest.raises(ValueError, match="seven benchmarks"):
        score_report({"report": report})
    report["all_correct"] = False
    assert score_report({"report": report})["valid"] is False


def test_official_trimul_timing_parser_uses_microseconds():
    from recipes.tttd.examples.guidance_ttt.judges.trimul_runner import benchmark_records, geometric_mean_runtime_us

    records = benchmark_records({"benchmark-count": "2", "benchmark.0.mean": "1000", "benchmark.1.mean": "4000"})
    assert geometric_mean_runtime_us(records) == 2
    with pytest.raises(ValueError, match="invalid"):
        benchmark_records({"benchmark-count": "1", "benchmark.0.mean": "-1"})


def test_trimul_modal_container_import_does_not_require_deployer_files(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    image = MagicMock()
    image.pip_install.return_value = image
    app = MagicMock()
    app.function.return_value = lambda function: function
    modal = SimpleNamespace(
        is_local=lambda: False,
        App=lambda name: app,
        Image=SimpleNamespace(debian_slim=lambda **kwargs: image),
    )
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setenv("GUIDANCE_DISCOVER_ROOT", str(tmp_path / "absent-on-worker"))
    module = runpy.run_path(str(EXAMPLE_DIR / "judges/trimul_modal.py"))
    assert callable(module["evaluate"])
    image.add_local_dir.assert_not_called()
    image.add_local_file.assert_not_called()


def test_executor_rejection_is_infrastructure_and_preserves_output_budget(monkeypatch):
    import io
    import urllib.error
    import urllib.request

    from recipes.tttd.examples.guidance_ttt.harness.execution import (
        ExecutionBackend,
        ExecutorUnavailableError,
        OpenAICompatibleExecutionClient,
    )
    from recipes.tttd.examples.guidance_ttt.harness.state import LLMRequest

    requests = []

    def reject(request, *, timeout):
        requests.append(json.loads(request.data))
        raise urllib.error.HTTPError(request.full_url, 402, "budget exceeded", {}, io.BytesIO(b"budget exceeded"))

    monkeypatch.setattr(urllib.request, "urlopen", reject)
    client = OpenAICompatibleExecutionClient(ExecutionBackend("test", "test", "http://executor.invalid/v1"))
    with pytest.raises(ExecutorUnavailableError, match="HTTP 402"):
        client.complete(LLMRequest(system="system", user="task", model="test", temperature=1, max_tokens=16384))
    assert len(requests) == 1
    assert requests[0]["max_tokens"] == 16384


def test_executor_output_budget_configuration(monkeypatch):
    monkeypatch.setenv("GUIDANCE_EXECUTOR_MAX_TOKENS", "16384")
    assert RunConfig.load().backend.max_tokens == 16384
    monkeypatch.setenv("GUIDANCE_EXECUTOR_MAX_TOKENS", "0")
    with pytest.raises(ValueError, match="max_tokens"):
        RunConfig.load()


def start_protocol_judge(judge, *, max_workers: int = 1) -> str:
    import contextlib
    import socket
    import time
    import urllib.request

    from recipes.tttd.examples.guidance_ttt.judges.protocol import serve

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    thread = threading.Thread(
        target=serve, args=(judge,), kwargs={"port": port, "max_workers": max_workers}, daemon=True
    )
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        with contextlib.suppress(OSError):
            urllib.request.urlopen(f"{url}/health", timeout=1).close()
            return url
        time.sleep(0.02)
    raise RuntimeError("protocol judge server did not start")


def test_judge_queue_wait_does_not_exhaust_candidate_timeout(monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from recipes.tttd.examples.guidance_ttt.judges.protocol import Judge

    first_started = threading.Event()
    candidate_budget = 2.0
    from recipes.tttd.examples.guidance_ttt.harness import scorer as scorer_module

    fast_ready = threading.Event()
    caller = threading.local()
    queued = set()
    lock = threading.Lock()
    poll = scorer_module._get_json
    monkeypatch.setenv("no_proxy", "*")

    def observe_queue(url, *, timeout_s):
        result = poll(url, timeout_s=timeout_s)
        if getattr(caller, "fast", False) and result.get("status") == "queued":
            with lock:
                queued.add(url)
                if len(queued) == 3:
                    fast_ready.set()
        return result

    monkeypatch.setattr(scorer_module, "_get_json", observe_queue)

    class SlowThenFastJudge(Judge):
        def __call__(self, pid: str, language: str, code: str) -> dict:
            if "slow" in code:
                first_started.set()
                # Occupy the only worker past each waiting candidate's execution budget.
                assert fast_ready.wait(timeout=20)
                time.sleep(candidate_budget + 0.5)
                return {"valid": False, "score": 0.0, "message": "candidate timed out"}
            time.sleep(0.08)
            return {"valid": True, "score": 1.5, "message": "ok"}

    url = start_protocol_judge(SlowThenFastJudge(), max_workers=1)
    blocker = JudgeScorer(url, problem_id="trimul", language="python", timeout_s=30, poll_interval_s=0.1)
    scorer = JudgeScorer(url, problem_id="trimul", language="python", timeout_s=candidate_budget, poll_interval_s=0.1)

    def _submit_fast(index: int):
        caller.fast = True
        started = time.monotonic()
        result = scorer(f"# fast {index}\nx = 1\n")
        assert time.monotonic() - started > candidate_budget
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        slow_future = pool.submit(blocker, "# slow\nx = 1\n")
        assert first_started.wait(timeout=30)
        fast_futures = [pool.submit(_submit_fast, index) for index in range(3)]
        slow_result = slow_future.result(timeout=30)
        fast_results = [future.result(timeout=30) for future in fast_futures]

    assert (slow_result.valid, slow_result.reward, slow_result.status) == (False, 0.0, "invalid")
    assert [(result.valid, result.reward) for result in fast_results] == [(True, 1.5)] * 3


def test_judge_stalled_queue_times_out_and_keeps_running_budget(monkeypatch):
    import urllib.error

    from recipes.tttd.examples.guidance_ttt.harness import scorer as scorer_module

    with pytest.raises(ValueError, match="queue timeout"):
        JudgeScorer("http://judge.invalid", timeout_s=5.0, queue_timeout_s=0.0)
    with pytest.raises(ValueError, match="queue timeout"):
        JudgeScorer("http://judge.invalid", timeout_s=5.0, queue_timeout_s=float("inf"))

    now = [0.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(scorer_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(scorer_module.time, "sleep", fake_sleep)
    monkeypatch.setattr(scorer_module, "_submit", lambda *args, **kwargs: "sid-1")

    # Infinite queued responses must fail at queue_timeout_s rather than extending forever.
    now[0] = 0.0
    monkeypatch.setattr(scorer_module, "_get_json", lambda *args, **kwargs: {"status": "queued"})
    stalled = JudgeScorer("http://judge.invalid", timeout_s=5.0, queue_timeout_s=12.0, poll_interval_s=2.0)
    with pytest.raises(JudgeUnavailableError, match="queue wait timed out after 12s"):
        stalled("int main() {}")
    assert now[0] == 12.0

    # A queued submission followed by transient poll errors still stops at queue_timeout_s
    # instead of waiting until the extended evaluation deadline (8 + 5 = 13s).
    now[0] = 0.0

    def queued_then_unreachable(*args, **kwargs):
        if now[0] <= 8.0:
            return {"status": "queued"}
        raise urllib.error.URLError("temporary network drop")

    monkeypatch.setattr(scorer_module, "_get_json", queued_then_unreachable)
    with pytest.raises(JudgeUnavailableError, match="queue wait timed out after 12s"):
        stalled("int main() {}")
    assert now[0] == 12.0

    # Healthy queue wait does not shorten the candidate's running evaluation budget,
    # even when the running candidate finishes after queue_timeout_s.
    now[0] = 0.0

    def queued_then_running_then_done(*args, **kwargs):
        if now[0] < 10.0:
            return {"status": "queued"}
        if now[0] < 13.0:
            return {"status": "running"}
        return {"status": "done", "score": 2.0, "scoreUnbounded": 2.0, "valid": True}

    monkeypatch.setattr(scorer_module, "_get_json", queued_then_running_then_done)
    healthy = JudgeScorer("http://judge.invalid", timeout_s=5.0, queue_timeout_s=12.0, poll_interval_s=1.0)
    result = healthy("int main() {}")
    assert (result.valid, result.reward) == (True, 2.0)
    assert now[0] == 13.0


def test_judge_protocol_reports_queued_and_running_and_times_out_running():
    import time
    import urllib.request

    from recipes.tttd.examples.guidance_ttt.harness.scorer import _submit
    from recipes.tttd.examples.guidance_ttt.judges.protocol import Judge

    started = threading.Event()
    release = threading.Event()

    class BlockingJudge(Judge):
        def __call__(self, pid: str, language: str, code: str) -> dict:
            started.set()
            release.wait(timeout=5)
            return {"valid": True, "score": 1.0}

    url = start_protocol_judge(BlockingJudge(), max_workers=1)
    try:
        first_sid = _submit(url, problem_id="trimul", language="python", code="# first", timeout_s=5)
        assert started.wait(timeout=5)
        with urllib.request.urlopen(f"{url}/result/{first_sid}", timeout=5) as response:
            assert json.loads(response.read())["status"] == "running"
        second_sid = _submit(url, problem_id="trimul", language="python", code="# second", timeout_s=5)
        with urllib.request.urlopen(f"{url}/result/{second_sid}", timeout=5) as response:
            assert json.loads(response.read())["status"] == "queued"

        # A running candidate that never finishes still raises JudgeUnavailableError.
        running_url = start_protocol_judge(BlockingJudge(), max_workers=1)
        impatient = JudgeScorer(
            running_url, problem_id="trimul", language="python", timeout_s=0.15, poll_interval_s=0.02
        )
        started_at = time.monotonic()
        with pytest.raises(JudgeUnavailableError, match="evaluation timed out"):
            impatient("# hangs")
        assert time.monotonic() - started_at < 2.0
    finally:
        release.set()


def test_judge_protocol_preserves_non_ascii_utf8_programs():
    import contextlib
    import io

    from recipes.tttd.examples.guidance_ttt.judges.protocol import Judge, parse_submission

    received: list[str] = []

    class CapturingJudge(Judge):
        def __call__(self, pid: str, language: str, code: str) -> dict:
            received.append(code)
            if pid == "trimul":
                return {"valid": True, "score": 1.0}
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(code, "candidate", "exec"), {})
            return {"valid": True, "score": 1.0, "message": output.getvalue().strip()}

    url = start_protocol_judge(CapturingJudge(), max_workers=1)
    programs = [
        ("# λ is the penalty, α ≤ 1\nprint(0.5)\n", "0.5"),
        ("label = 'α → β'\nprint(len(label))\n", "5"),
        ("λ_max = 0.5\nprint(λ_max)\n", "0.5"),
    ]
    for code, expected in programs:
        result = JudgeScorer(url, language="python", poll_interval_s=0.02)(code)
        assert result.valid is True
        assert result.message == expected
        assert received[-1] == code

    released = (EXAMPLE_DIR / "solutions" / "trimul_qwen3_14b.py").read_text(encoding="utf-8").strip()
    result = JudgeScorer(url, problem_id="trimul", language="python", poll_interval_s=0.02)(released)
    assert result.valid is True
    assert received[-1] == released

    boundary = "test-boundary"
    bad_body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="code"; filename="solution.py"\r\n'
            "Content-Type: text/x-python\r\n\r\n"
        ).encode()
        + b"\xff\xfe"
        + f"\r\n--{boundary}--\r\n".encode()
    )
    with pytest.raises(UnicodeDecodeError):
        parse_submission(f"multipart/form-data; boundary={boundary}", bad_body)


@pytest.mark.parametrize(
    ("task", "initial_env", "expected_url"),
    [
        ("polyomino_packing", None, "http://host.docker.internal:8081"),
        ("polyomino_packing", "", "http://host.docker.internal:8081"),
        ("polyomino_packing", "http://custom-judge:9999", "http://custom-judge:9999"),
        ("lasso_path", None, "http://host.docker.internal:8082"),
        ("ahc058", None, "http://host.docker.internal:8082"),
        ("trimul", None, "http://host.docker.internal:8082"),
    ],
)
def test_run_py_sets_documented_judge_container_default_and_clears_compose_vars(
    tmp_path, task: str, initial_env: str | None, expected_url: str
):
    import os

    pytest.importorskip("reef_eval")
    compose = (EXAMPLE_DIR / "harbor" / task / "environment" / "docker-compose.yaml").read_text()
    assert "FRONTIERCS_JUDGE_URL" not in compose
    assert "FRONTIERCS_PROBLEM_ID" not in compose

    stub = """
import json, os, runpy
from pathlib import Path
from types import SimpleNamespace
import reef_eval
from reef_eval.executors import _unset_compose_vars

class _StubLab:
    def __init__(self, path):
        self.store = SimpleNamespace(delete_prefix=lambda _key: None)
    async def run(self, task_dir, agent):
        unset = _unset_compose_vars(Path(task_dir))
        print(json.dumps({"url": os.environ.get("GUIDANCE_JUDGE_CONTAINER_URL"), "unset": unset}))
        return SimpleNamespace(key="k", tags={}, rewards={"reward": 1.0}, uri="u")

reef_eval.Lab = _StubLab
runpy.run_path("run.py", run_name="__main__")
"""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GUIDANCE_JUDGE_CONTAINER_URL", "FRONTIERCS_JUDGE_URL", "FRONTIERCS_PROBLEM_ID"}
    }
    if initial_env is not None:
        env["GUIDANCE_JUDGE_CONTAINER_URL"] = initial_env
    env.update(
        GUIDANCE_TASK=task,
        GUIDANCE_STATE_DIR=str(tmp_path / "state"),
        PYTHONPATH=str(EXAMPLE_DIR),
    )
    done = subprocess.run([sys.executable, "-c", stub], cwd=EXAMPLE_DIR, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    reported = json.loads(done.stdout.splitlines()[0])
    assert reported == {"url": expected_url, "unset": []}


@pytest.mark.parametrize(
    ("dotenv_contents", "initial_env", "expected_url"),
    [
        ("GUIDANCE_JUDGE_CONTAINER_URL=http://from-dotenv:9999\n", None, "http://from-dotenv:9999"),
        ("export GUIDANCE_JUDGE_CONTAINER_URL=http://from-dotenv:9999\n", None, "http://from-dotenv:9999"),
        (
            'export GUIDANCE_JUDGE_CONTAINER_URL="http://from-dotenv:9999/v1#frag" # comment\n',
            None,
            "http://from-dotenv:9999/v1#frag",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL='http://from-dotenv:9999' # comment\n",
            None,
            "http://from-dotenv:9999",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://from-dotenv:9999 # comment\n",
            None,
            "http://from-dotenv:9999",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://from-dotenv:9999#frag\n",
            None,
            "http://from-dotenv:9999#frag",
        ),
        (
            'GUIDANCE_JUDGE_CONTAINER_URL="http://from-dotenv:9999/\\"q\\""\n',
            None,
            'http://from-dotenv:9999/"q"',
        ),
        (
            "export GUIDANCE_JUDGE_CONTAINER_URL=http://from-dotenv:9999\n",
            "",
            "http://from-dotenv:9999",
        ),
        ('GUIDANCE_JUDGE_CONTAINER_URL="" # empty\n', None, "http://host.docker.internal:8082"),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://old:1\nGUIDANCE_JUDGE_CONTAINER_URL=\n",
            None,
            "http://host.docker.internal:8082",
        ),
        (
            "# GUIDANCE_JUDGE_CONTAINER_URL=http://from-dotenv:9999\n",
            None,
            "http://host.docker.internal:8082",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://from-dotenv:9999\n",
            "http://from-shell:7777",
            "http://from-shell:7777",
        ),
    ],
)
def test_run_py_preserves_judge_container_url_from_dotenv(
    tmp_path, dotenv_contents: str, initial_env: str | None, expected_url: str
):
    import os

    example_root = tmp_path / "example"
    env_dir = example_root / "harbor" / "lasso_path" / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / ".env").write_text(dotenv_contents, encoding="utf-8")

    stub = """
import json, os, runpy, sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import harness.config as config_module

fake_task_dir = Path(os.environ["FAKE_TASK_DIR"])
config_module.RunConfig.task_dir = property(lambda self: fake_task_dir)

class _StubLab:
    def __init__(self, path):
        self.store = SimpleNamespace(delete_prefix=lambda _key: None)
    async def run(self, task_dir, agent):
        print(json.dumps({"url": os.environ.get("GUIDANCE_JUDGE_CONTAINER_URL")}))
        return SimpleNamespace(key="k", tags={}, rewards={"reward": 1.0}, uri="u")

reef_eval = ModuleType("reef_eval")
reef_eval.Lab = _StubLab
sys.modules["reef_eval"] = reef_eval
runpy.run_path("run.py", run_name="__main__")
"""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GUIDANCE_JUDGE_CONTAINER_URL", "FRONTIERCS_JUDGE_URL", "FRONTIERCS_PROBLEM_ID"}
    }
    if initial_env is not None:
        env["GUIDANCE_JUDGE_CONTAINER_URL"] = initial_env
    env.update(
        GUIDANCE_TASK="lasso_path",
        GUIDANCE_STATE_DIR=str(tmp_path / "state"),
        FAKE_TASK_DIR=str(example_root / "harbor" / "lasso_path"),
        PYTHONPATH=str(EXAMPLE_DIR),
    )
    done = subprocess.run([sys.executable, "-c", stub], cwd=EXAMPLE_DIR, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[0]) == {"url": expected_url}


@pytest.mark.parametrize(
    ("dotenv_contents", "extra_env", "expected_url"),
    [
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${JUDGE_PORT}\n",
            {},
            "http://custom:9999",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:$JUDGE_PORT\n",
            {},
            "http://custom:9999",
        ),
        (
            'export JUDGE_PORT=9999\nBASE="http://custom:$JUDGE_PORT"\nGUIDANCE_JUDGE_CONTAINER_URL="${BASE}/v1"\n',
            {},
            "http://custom:9999/v1",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL='http://custom:$JUDGE_PORT/${JUDGE_PORT}/$$'\n",
            {},
            "http://custom:$JUDGE_PORT/${JUDGE_PORT}/$$",
        ),
        (
            "RAW='http://custom:${JUDGE_PORT}'\nJUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=${RAW}\n",
            {},
            "http://custom:${JUDGE_PORT}",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${JUDGE_PORT}/$$JUDGE_PORT\n",
            {},
            "http://custom:9999/$JUDGE_PORT",
        ),
        (
            'JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL="http://custom:${JUDGE_PORT}/$${JUDGE_PORT}/$$$${JUDGE_PORT}"\n',
            {},
            "http://custom:9999/${JUDGE_PORT}/$${JUDGE_PORT}",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://custom:${MISSING:-9001}\n",
            {},
            "http://custom:9001",
        ),
        (
            "EMPTY=\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${EMPTY:-9002}\n",
            {},
            "http://custom:9002",
        ),
        (
            "SET=9003\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${SET:-9002}\n",
            {},
            "http://custom:9003",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://custom:${MISSING-9004}\n",
            {},
            "http://custom:9004",
        ),
        (
            "EMPTY=\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${EMPTY-9005}/end\n",
            {},
            "http://custom:/end",
        ),
        (
            "SET=9006\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${SET-9005}\n",
            {},
            "http://custom:9006",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://custom${MISSING:+:9007}/end\n",
            {},
            "http://custom/end",
        ),
        (
            "EMPTY=\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom${EMPTY:+:9008}/end\n",
            {},
            "http://custom/end",
        ),
        (
            "SET=1\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom${SET:+:9009}/end\n",
            {},
            "http://custom:9009/end",
        ),
        (
            "GUIDANCE_JUDGE_CONTAINER_URL=http://custom${MISSING+:9010}/end\n",
            {},
            "http://custom/end",
        ),
        (
            "EMPTY=\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom${EMPTY+:9011}/end\n",
            {},
            "http://custom:9011/end",
        ),
        (
            "SET=1\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom${SET+:9012}/end\n",
            {},
            "http://custom:9012/end",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=${MISSING:-http://custom:${JUDGE_PORT}}\n",
            {},
            "http://custom:9999",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${JUDGE_PORT}\n",
            {"JUDGE_PORT": "7777"},
            "http://custom:7777",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${JUDGE_PORT:-8082}\n",
            {"JUDGE_PORT": ""},
            "http://custom:8082",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom:${JUDGE_PORT-8082}/end\n",
            {"JUDGE_PORT": ""},
            "http://custom:/end",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom${JUDGE_PORT:+:8082}/end\n",
            {"JUDGE_PORT": ""},
            "http://custom/end",
        ),
        (
            "JUDGE_PORT=9999\nGUIDANCE_JUDGE_CONTAINER_URL=http://custom${JUDGE_PORT+:8082}/end\n",
            {"JUDGE_PORT": ""},
            "http://custom:8082/end",
        ),
    ],
)
def test_run_py_expands_dotenv_references_with_compose_precedence(
    tmp_path, dotenv_contents: str, extra_env: dict[str, str], expected_url: str
):
    import os

    example_root = tmp_path / "example"
    env_dir = example_root / "harbor" / "lasso_path" / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / ".env").write_text(dotenv_contents, encoding="utf-8")

    stub = """
import json, os, runpy, sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import harness.config as config_module

fake_task_dir = Path(os.environ["FAKE_TASK_DIR"])
config_module.RunConfig.task_dir = property(lambda self: fake_task_dir)

class _StubLab:
    def __init__(self, path):
        self.store = SimpleNamespace(delete_prefix=lambda _key: None)
    async def run(self, task_dir, agent):
        print(json.dumps({"url": os.environ.get("GUIDANCE_JUDGE_CONTAINER_URL")}))
        return SimpleNamespace(key="k", tags={}, rewards={"reward": 1.0}, uri="u")

reef_eval = ModuleType("reef_eval")
reef_eval.Lab = _StubLab
sys.modules["reef_eval"] = reef_eval
runpy.run_path("run.py", run_name="__main__")
"""
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "GUIDANCE_JUDGE_CONTAINER_URL",
            "FRONTIERCS_JUDGE_URL",
            "FRONTIERCS_PROBLEM_ID",
            "JUDGE_PORT",
            "MISSING",
            "EMPTY",
            "SET",
            "RAW",
            "BASE",
        }
    }
    env.update(extra_env)
    env.update(
        GUIDANCE_TASK="lasso_path",
        GUIDANCE_STATE_DIR=str(tmp_path / "state"),
        FAKE_TASK_DIR=str(example_root / "harbor" / "lasso_path"),
        PYTHONPATH=str(EXAMPLE_DIR),
    )
    done = subprocess.run([sys.executable, "-c", stub], cwd=EXAMPLE_DIR, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[0]) == {"url": expected_url}


@pytest.mark.parametrize("initial_env", [None, ""])
def test_run_py_export_dotenv_passes_real_unset_compose_vars(tmp_path, initial_env: str | None):
    import os

    pytest.importorskip("reef_eval")
    example_root = tmp_path / "example"
    env_dir = example_root / "harbor" / "lasso_path" / "environment"
    env_dir.mkdir(parents=True)
    compose = (EXAMPLE_DIR / "harbor" / "lasso_path" / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    (env_dir / "docker-compose.yaml").write_text(compose, encoding="utf-8")
    (env_dir / ".env").write_text(
        'export GUIDANCE_JUDGE_CONTAINER_URL="http://from-dotenv:9999" # custom\n', encoding="utf-8"
    )

    stub = """
import json, os, runpy
from pathlib import Path
from types import SimpleNamespace
import reef_eval
from reef_eval.executors import _unset_compose_vars
import harness.config as config_module

fake_task_dir = Path(os.environ["FAKE_TASK_DIR"])
config_module.RunConfig.task_dir = property(lambda self: fake_task_dir)

class _StubLab:
    def __init__(self, path):
        self.store = SimpleNamespace(delete_prefix=lambda _key: None)
    async def run(self, task_dir, agent):
        unset = _unset_compose_vars(Path(task_dir))
        print(json.dumps({"url": os.environ.get("GUIDANCE_JUDGE_CONTAINER_URL"), "unset": unset}))
        return SimpleNamespace(key="k", tags={}, rewards={"reward": 1.0}, uri="u")

before = _unset_compose_vars(fake_task_dir)
reef_eval.Lab = _StubLab
runpy.run_path("run.py", run_name="__main__")
print(json.dumps({"before": before}))
"""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GUIDANCE_JUDGE_CONTAINER_URL", "FRONTIERCS_JUDGE_URL", "FRONTIERCS_PROBLEM_ID"}
    }
    if initial_env is not None:
        env["GUIDANCE_JUDGE_CONTAINER_URL"] = initial_env
    env.update(
        GUIDANCE_TASK="lasso_path",
        GUIDANCE_STATE_DIR=str(tmp_path / "state"),
        FAKE_TASK_DIR=str(example_root / "harbor" / "lasso_path"),
        PYTHONPATH=str(EXAMPLE_DIR),
    )
    done = subprocess.run([sys.executable, "-c", stub], cwd=EXAMPLE_DIR, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    reported = json.loads(lines[0])
    assert reported == {"url": "http://from-dotenv:9999", "unset": []}
    before = json.loads(lines[-1])["before"]
    if initial_env is None:
        assert before == ["GUIDANCE_JUDGE_CONTAINER_URL"]
    else:
        assert before == []


def test_run_py_retries_failed_or_rewardless_trial_and_keeps_success(tmp_path):
    import os

    pytest.importorskip("reef_eval")
    stub = """
import os, runpy
from pathlib import Path
from reef_eval.executors import HarborExecutor
from reef_eval.types import EpisodeResult

log = Path(os.environ["TRIAL_LOG"])

async def execute(self, spec):
    attempt = len(log.read_text().splitlines()) + 1 if log.exists() else 1
    with log.open("a") as handle:
        handle.write(f"attempt-{attempt}\\n")
    if attempt == 1:
        return EpisodeResult(rewards={}, uri="trial-1", error="transient failure")
    if attempt == 2:
        return EpisodeResult(rewards={}, uri="trial-2")
    return EpisodeResult(rewards={"reward": 2.6}, uri="trial-3")

HarborExecutor.execute = execute
runpy.run_path("run.py", run_name="__main__")
"""
    trial_log = tmp_path / "trials.log"
    env = {
        **os.environ,
        "GUIDANCE_TASK": "lasso_path",
        "GUIDANCE_STATE_DIR": str(tmp_path / "state"),
        "TRIAL_LOG": str(trial_log),
        "PYTHONPATH": str(EXAMPLE_DIR),
    }

    def run_once() -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-c", stub], cwd=EXAMPLE_DIR, env=env, capture_output=True, text=True)

    first = run_once()
    assert first.returncode != 0
    assert "Harbor trial failed: transient failure" in first.stderr

    second = run_once()
    assert second.returncode != 0
    assert "Harbor trial returned no rewards: trial-2" in second.stderr

    third = run_once()
    assert third.returncode == 0, third.stderr
    assert "rollout reward: {'reward': 2.6}" in third.stdout

    fourth = run_once()
    assert fourth.returncode == 0, fourth.stderr
    assert "rollout reward: {'reward': 2.6}" in fourth.stdout
    assert len(trial_log.read_text().splitlines()) == 3
