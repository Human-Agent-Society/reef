"""The skill-stream example: the stages' shared rules (training order, the two scorers), the config of the recipe's run,
and a stage against a Reef app with a stub trainer that runs the recipe's rounds."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import itertools
import json
import logging
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.parsing import service_config_from_mapping
from reef.core.http.auth import ClientCredential, client_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.values import deep_merge
from tests.support.config_helpers import load_deployment
from tests.support.example_entrypoints import install_harbor_protocol
from tests.support.records import inference
from tests.support.round_scripts import REPLY, TOKEN, ServedReef
from tests.support.running_rounds import RunningRounds
from tests.support.stale_samples import trained_calls

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "recipes" / "sdft" / "examples" / "skill_stream"
RECIPE = REPO_ROOT / "recipes" / "sdft" / "recipe"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def skills():
    """``skills.py`` as the stage container runs it; both stage tasks ship the same file."""
    tooluse = EXAMPLE / "harbor" / "tooluse" / "environment" / "skills.py"
    science = EXAMPLE / "harbor" / "science" / "environment" / "skills.py"
    assert tooluse.read_bytes() == science.read_bytes()
    return _load("skills", tooluse)


def test_wave_schedule_covers_each_epoch_once_and_drops_only_the_tail(skills) -> None:
    schedule = skills.wave_schedule(2674, 2, 32, 42)

    assert len(schedule) == 167
    assert all(len(step) == 32 for step in schedule)
    flat = [index for step in schedule for index in step]
    # Steps run across the epoch boundary; the first 2674 prompts are one shuffle of the epoch.
    assert sorted(flat[:2674]) == list(range(2674))
    assert len(set(flat[2674:])) == 167 * 32 - 2674
    # The order is fixed by the seed and differs between epochs and seeds.
    assert schedule == skills.wave_schedule(2674, 2, 32, 42)
    assert flat[:32] != flat[2674 : 2674 + 32]
    assert skills.wave_schedule(2674, 2, 32, 7) != schedule
    # Tool Use: 4046 prompts, 252 steps at 32 per step over two epochs (28 prompts dropped).
    assert len(skills.wave_schedule(4046, 2, 32, 42)) == 252


def test_science_answer_rule_follows_the_reference_scorer(skills) -> None:
    text = "<reasoning>\nsome steps\n</reasoning>\n<answer>\nB\n</answer>"
    assert skills.extract_answer(text) == "B"
    # The last tag wins, and text without a tag is scored as is.
    assert skills.extract_answer("<answer>A</answer> ... <answer> C </answer>") == "C"
    assert skills.extract_answer("D") == "D"
    assert skills.is_correct("science", text, "B")
    assert not skills.is_correct("science", text, "A")


def test_tooluse_rule_follows_the_reference_scorer(skills) -> None:
    gold = [{"Action": "getWeather", "Action_Input": '{"city": "Boston", "unit": "F"}'}]
    response = (
        "Thought: I need the weather.\nAction: getWeather\n"
        'Action Input: {"city": "Boston"}\nObservation: ...\nAction Input: {"unit": "F"}'
    )
    assert skills.tool_call(response) == ({"getWeather": 1}, {"city": "Boston", "unit": "F"})
    assert skills.is_correct("tooluse", response, gold)
    # The action multiset and the merged inputs must both match; a malformed
    # JSON block is skipped rather than failing the whole response.
    assert not skills.is_correct("tooluse", response + "\nAction: getWeather", gold)
    assert not skills.is_correct("tooluse", 'Action: getWeather\nAction Input: {"city": "Boston"}', gold)
    assert skills.is_correct("tooluse", response + "\nAction Input: {not json}", gold)


def test_training_examples_and_evaluation_windows_follow_the_reference(skills) -> None:
    assert skills.TASKS == ("tooluse", "science")
    assert skills.EVAL_MAX_TOKENS == {"tooluse": 1024, "science": 2048}
    with pytest.raises(ValueError, match="unknown task"):
        skills.load_split("medical", "train")


@pytest.fixture
def stream(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """``run.py`` with its state in ``tmp_path``. reef-eval, which only a run needs, is a stand-in."""
    reef_eval = ModuleType("reef_eval")
    reef_eval.Lab = object
    monkeypatch.setitem(sys.modules, "reef_eval", reef_eval)
    for name in ("SDFT_STEPS", "SDFT_EPOCHS", "CUDA_VISIBLE_DEVICES", "REEF_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("DOCKER_BRIDGE", raising=False)
    monkeypatch.setenv("RUN_DIR", str(tmp_path))
    return _load("skill_stream_run", EXAMPLE / "run.py")


@pytest.mark.integration
def test_every_stage_uses_its_own_step_count_and_keeps_the_shared_optimizer_batch(
    stream, skills, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert [stream.stage_steps(task) for task in stream.STAGES] == [252, 167]
    config = deep_merge(read_recipe_manifest(RECIPE).config, stream.run_config(167))

    # The stage's runner, which has no config.json in its container, fills one job with each step.
    monkeypatch.setenv("JUDGE_URL", "http://judge")
    for task in stream.STAGES:
        stage = _load("skill_stream_stage", EXAMPLE / "harbor" / task / "environment" / "stage.py")
        assert config["job_samples"] == stage.PROMPTS_PER_STEP
    options = config["job_parameters"]["options"]
    # One job is one optimizer step on the reports of a step, over which the learning rate decays.
    assert options["global-batch-size"] == options["rollout-batch-size"] == stage.PROMPTS_PER_STEP
    assert options["lr-decay-iters"] == 167
    # On-policy: a report of a version that no longer serves does not train.
    assert config["max_artifact_lag"] == 0
    # Megatron needs a decay that is longer than the warmup, also for a smoke run.
    assert stream.run_config(2)["job_parameters"]["options"]["lr-decay-iters"] == 11

    for task in stream.STAGES:
        steps = stream.stage_steps(task)
        settings = deep_merge(read_recipe_manifest(RECIPE).config, stream.run_config(steps))
        args = settings["job_parameters"]["options"]
        assert args["lr-decay-iters"] == steps
        assert args["global-batch-size"] == args["rollout-batch-size"] == settings["job_samples"]
        assert settings["max_artifact_lag"] == 0
    assert options["lr-decay-iters"] == 167


@pytest.mark.property
def test_stage_ignores_incomplete_exports_and_resumes_at_the_highest_numeric_step(stream, tmp_path: Path) -> None:
    exports = tmp_path / "checkpoints" / "reef-scenarios" / "skill-stream-sdft-tooluse-0123456789ab" / "hf"
    (exports / "10.tmp").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="did not train"):
        stream.latest_export(tmp_path)
    latest = 0
    for step in (9, 10, 1, 99, 100, 89, 999, 1000, 11):
        pending = exports / f"{step}.tmp"
        pending.mkdir(exist_ok=True)
        if latest:
            assert stream.latest_export(tmp_path) == exports / str(latest)
        pending.rename(exports / str(step))
        latest = max(step, latest)
        assert stream.latest_export(tmp_path) == exports / str(latest)


@pytest.mark.integration
def test_each_stage_restarts_once_after_stop_and_reads_its_own_config_after_switching(
    stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = []
    states: list[str] = []

    def run(command, **_):
        commands.append(command)
        # Reef refuses the status of a scenario that it does not have.
        listed = json.dumps({"runs": [{"run_id": "r", "state": state} for state in states]})
        return SimpleNamespace(returncode=0 if states else 1, stdout=listed if states else "")

    monkeypatch.setattr(subprocess, "run", run)
    stream.run_recipe("s", "s-sdft-tooluse", "/models/m", 252)
    assert commands[-1][:7] == ["docker", "exec", "reef-sdft-skills-s", "reef", "recipe", "run", "s-sdft-tooluse"]
    assert commands[-1][7:10] == ["/workspace/Reef/recipes/sdft/recipe", "--model", "/models/m"]
    assert json.loads(commands[-1][commands[-1].index("--config") + 1]) == stream.run_config(252)

    states.append("running")
    stream.run_recipe("s", "s-sdft-tooluse", "/models/m", 252)
    assert commands[-1][4:6] == ["recipe", "status"]
    states[0] = "stopped"
    stream.run_recipe("s", "s-sdft-tooluse", "/models/m", 252)
    assert commands[-1][4:6] == ["recipe", "run"]

    assert commands[1] == commands[-1]
    states.clear()
    stream.run_recipe("s", "s-sdft-science", "/models/another", 167)
    command = commands[-1]
    assert command[6:10] == ["s-sdft-science", "/workspace/Reef/recipes/sdft/recipe", "--model", "/models/another"]
    assert json.loads(command[command.index("--config") + 1]) == stream.run_config(167)
    assert sum(c[4:6] == ["recipe", "run"] for c in commands) == 3


@pytest.mark.integration
def test_bridge_and_port_updates_reach_only_the_next_stack_and_service(
    stream, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("REEF_PORT", "29000")
    environment = stream.stack_environment("s")
    assert environment["SDFT_RECIPE_API_URL"] == "http://172.17.0.1:29000"
    service = yaml.safe_load((EXAMPLE / "docker-compose.yaml").read_text())["services"]["reef"]
    # The stack controls the host's Docker, so its port is open on Docker's bridge only.
    assert service["ports"] == ["${DOCKER_BRIDGE}:${REEF_HOST_PORT}:28902"]
    assert environment["DOCKER_BRIDGE"] == "172.17.0.1"
    # The host's Docker reads the files of a round at the path that Reef names.
    assert "${RUN_DIR}:${RUN_DIR}" in service["volumes"]
    assert "/var/run/docker.sock:/var/run/docker.sock" in service["volumes"]

    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("SDFT_STAGE_DIR", str(tmp_path))
    monkeypatch.setenv("SDFT_RECIPE_API_URL", environment["SDFT_RECIPE_API_URL"])
    settings = service_config_from_mapping(load_deployment(EXAMPLE / "serve.yaml"))
    assert settings.recipe_sources is not None
    assert settings.recipe_api_url == "http://172.17.0.1:29000"
    assert Path(settings.artifact_work_dir).is_relative_to(tmp_path)

    for host, port in (("172.18.0.1", 29001), ("172.19.0.1", 29002)):
        monkeypatch.setenv("DOCKER_BRIDGE", host)
        monkeypatch.setenv("REEF_PORT", str(port))
        env = stream.stack_environment("s")
        expected = f"http://{host}:{port}"
        assert env["SDFT_RECIPE_API_URL"] == expected
        monkeypatch.setenv("SDFT_RECIPE_API_URL", expected)
        rebound = service_config_from_mapping(load_deployment(EXAMPLE / "serve.yaml"))
        assert rebound.recipe_api_url == expected
        assert settings.recipe_api_url == "http://172.17.0.1:29000"


@pytest.mark.integration
def test_a_stage_trains_one_job_for_each_step_and_ends_with_the_last_version_served(
    skills, reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_URL", "http://judge")
    stage = _load("skill_stream_stage", EXAMPLE / "harbor" / "tooluse" / "environment" / "stage.py")
    monkeypatch.setattr(skills, "SERVICE_URL", f"http://127.0.0.1:{reef.served.port}")
    # The stage holds a client token, which opens every route that it calls.
    monkeypatch.setattr(skills, "TOKEN", client_token_for(TOKEN, ClientCredential("s", int(time.time()) + 600)))
    monkeypatch.setattr(skills, "SCENARIO", "s")
    monkeypatch.setattr(skills, "time", SimpleNamespace(time=time.time, sleep=lambda _: time.sleep(0.05)))
    for name, value in (("EPOCHS", 1), ("PROMPTS_PER_STEP", 2), ("EVAL_EVERY", 0), ("TRAIN_TIMEOUT_S", 60)):
        monkeypatch.setattr(stage, name, value)
    examples = [([{"role": "user", "content": f"Question {index}?"}], f"Answer {index}") for index in range(7)]
    monkeypatch.setattr(skills, "training_examples", lambda _: examples)
    judged, asked = [], []

    def serving() -> str:
        return reef.dispatcher.lifecycle.registry.require("s").serving_artifact_id()

    def ask_all(client, prompts, **_):
        """The answers of the version that serves."""
        outputs = []
        for messages in prompts:
            name = f"i{len(asked)}"
            called = inference(name, scenario="s", messages=messages, response=REPLY)
            reef.dispatcher.records.accept_record(replace(called, artifact_id=serving()))
            asked.append(name)
            outputs.append(("It is 4.", name, 4))
        return outputs

    monkeypatch.setattr(skills, "ask_all", ask_all)
    monkeypatch.setattr(stage, "submit", lambda step: judged.append((step, serving())))
    with RunningRounds(tmp_path, reef, "sdft", {"job_samples": 2}):
        stage.main()

    # Seven prompts are three steps of two. Each step is one job on the step's two reports.
    assert [trained_calls(job) for job in reef.batches] == [["i0", "i1"], ["i2", "i3"], ["i4", "i5"]]
    # The judge scores the start and, after the last step, the version of the last job.
    rows = reef.dispatcher.lifecycle.registry.require("s").artifact_catalog.artifacts()
    assert [step for step, _ in judged] == [0, 3]
    assert len(rows) == 4
    assert judged[-1][1] == next(row["artifact_id"] for row in rows if row["active"]) == rows[0]["artifact_id"]


@pytest.mark.integration
def test_artifact_wait_retries_only_until_the_new_version_serves(skills, exercise_artifact_wait) -> None:
    exercise_artifact_wait(skills)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The package ``harness`` of the example under the name ``_skill_stream_harness``, loaded anew for each test."""
    install_harbor_protocol(monkeypatch)
    package = EXAMPLE / "harness"
    spec = importlib.util.spec_from_file_location(
        "_skill_stream_harness", package / "__init__.py", submodule_search_locations=[str(package)]
    )
    monkeypatch.setitem(sys.modules, "_skill_stream_harness", importlib.util.module_from_spec(spec))
    yield
    for name in [name for name in sys.modules if name.startswith("_skill_stream_harness.")]:
        del sys.modules[name]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("state", "training", "message", "stages"),
    [
        ("stopped", None, "no recipe run trains", 0),
        ("silent", None, "the stage did not start", 0),
        ("running", {"state": "failed", "error": "the disk is full"}, "training failed: the disk is full", 1),
    ],
)
def test_a_failed_step_cancels_only_the_active_stage_and_allows_a_new_one(
    harness, monkeypatch: pytest.MonkeyPatch, state: str, training: dict | None, message: str, stages: int
) -> None:
    """The client token does not open the routes of recipe runs, so the harness on the host reads them."""
    for name, value in {
        "REEF_SCENARIO": "s",
        "REEF_TOKEN": "service-token",
        "SDFT_RECIPE_API_URL": "http://127.0.0.1:1",
    }.items():
        monkeypatch.setenv(name, value)
    trial = importlib.import_module("_skill_stream_harness.agent").HarborAgent()
    trial.logger = logging.getLogger("test")
    assert "service-token" not in trial.stage_environment.values()
    runs = "/reef/scenarios/s/recipe-runs"
    # The job of round 3 failed before this start of the stage: that alone does not end it.
    old = {"round": 3, "training": {"state": "failed", "error": "an old failure"}}
    rounds = iter([[old], [old, {"round": 4, "training": training}]])
    # The first reads fail for now. The stage starts after one that succeeds, so the failure of round 4 is a new one.
    busy = iter([True, True])

    def get(path: str) -> dict:
        if state == "silent" or next(busy, False):
            raise TimeoutError
        return {"runs": [{"run_id": "r", "state": state}]} if path == runs else {"rounds": next(rounds)}

    recipe_run = importlib.import_module("_skill_stream_harness.recipe_run")
    monkeypatch.setattr(recipe_run, "WATCH_INTERVAL_S", 0.001)
    monkeypatch.setattr(recipe_run, "FIRST_READ_INTERVAL_S", 0.001)
    if state == "silent":
        monkeypatch.setattr(recipe_run, "FIRST_READ_TIMEOUT_S", 0.05)
    trial.reef = SimpleNamespace(get=get)
    ended = []

    async def endless_stage(command: str, env: dict[str, str], timeout_sec: int) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            ended.append(command)

    with pytest.raises(RuntimeError, match=message):
        asyncio.run(trial.run("", SimpleNamespace(exec=endless_stage), None))
    assert len(ended) == stages

    completed = []

    async def finish(command, env, timeout_sec):
        completed.append(command)
        assert "service-token" not in env.values()
        return SimpleNamespace(return_code=0)

    def healthy(path):
        return {"runs": [{"run_id": "r", "state": "running"}]} if path == runs else {"rounds": [old]}

    trial.reef = SimpleNamespace(get=healthy)
    asyncio.run(trial.run("", SimpleNamespace(exec=finish), None))
    assert len(completed) == 1
    assert len(ended) == stages


@pytest.mark.integration
def test_the_task_s_containers_get_the_client_token_and_not_the_service_token(
    stream, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import redirect_stdout
    from io import StringIO

    from reef.cli import main as cli_main

    monkeypatch.setenv("REEF_TOKEN", TOKEN)
    monkeypatch.setattr(time, "time", lambda: 1000.0)

    def run(command, **_):
        assert command[:4] == ["docker", "exec", f"{stream.CONTAINER}-s", "reef"]
        with redirect_stdout(StringIO()) as output:
            cli_main(command[4:])
        return SimpleNamespace(stdout=output.getvalue())

    monkeypatch.setattr(subprocess, "run", run)
    for task in stream.STAGES:
        scenario = f"s-sdft-{task}"
        assert stream.client_token("s", scenario) == client_token_for(
            TOKEN, ClientCredential(scenario, 1000 + 7 * 86400)
        )
        text = (EXAMPLE / "harbor" / task / "environment" / "docker-compose.yaml").read_text()
        tokens = [service["environment"]["REEF_TOKEN"] for service in yaml.safe_load(text)["services"].values()]
        assert tokens == ["${REEF_CLIENT_TOKEN}"] * 2
        assert "${REEF_TOKEN" not in text


@pytest.mark.property
def test_skill_stream_environment_scripts_match_between_tasks() -> None:
    roots = [
        task / "environment"
        for task in sorted((EXAMPLE / "harbor").iterdir())
        if task.is_dir() and (task / "task.toml").exists()
    ]
    assert {path.parent.name for path in roots} >= {"tooluse", "science"}
    for filename in ("skills.py", "judge_server.py", "stage.py"):
        sources = {(root / filename).read_bytes() for root in roots}
        assert len(sources) == 1, filename
        compile(sources.pop(), filename, "exec")


@pytest.mark.property
def test_each_transient_prefix_backs_off_and_a_permanent_error_stops_the_sequence(
    skills, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef_client import ReefClientError

    sleeps: list[float] = []
    monkeypatch.setattr(skills, "time", SimpleNamespace(time=time.time, sleep=sleeps.append))
    monkeypatch.setattr(skills, "ASK_RETRY_BASE_S", 0.5)
    ok = ({"choices": [{"message": {"content": "<answer>B</answer>"}}], "usage": {"completion_tokens": 5}}, "r1")
    responses: list[object] = [
        ReefClientError(503, "starting"),
        ConnectionResetError("reset"),
        ReefClientError(502, "bad gateway"),
        ok,
    ]

    class StubClient:
        def __init__(self, items: list[object]) -> None:
            self.items = list(items)
            self.calls = 0

        def inference_with_record(self, scenario, path, payload):
            self.calls += 1
            item = self.items.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

    for count in range(4):
        for final in (ok, ReefClientError(400, "bad request")):
            sleeps.clear()
            client = StubClient([*responses[:count], final, ok])

            def ask(client=client):
                return skills.ask(client, [{"role": "user", "content": "q"}], temperature=0.0, max_tokens=16)

            if final == ok:
                assert ask() == ("<answer>B</answer>", "r1", 5)
            else:
                with pytest.raises(ReefClientError, match="400"):
                    ask()
            assert client.calls == count + 1
            assert sleeps == [0.5, 1.0, 2.0][:count]
            assert ask() == ("<answer>B</answer>", "r1", 5)
            assert sleeps == [0.5, 1.0, 2.0][:count]

    # Exhausting retries re-raises the final transient error.
    sleeps.clear()
    down = StubClient([ReefClientError(503, "down")] * skills.ASK_ATTEMPTS)
    with pytest.raises(ReefClientError, match="503"):
        skills.ask(down, [{"role": "user", "content": "q"}], temperature=0.0, max_tokens=16)
    assert down.calls == skills.ASK_ATTEMPTS and sleeps == [0.5, 1.0, 2.0]


@pytest.mark.integration
@pytest.mark.parametrize("task", ["science", "tooluse"])
def test_both_judges_deduplicate_lost_replies_recover_from_outages_and_close_on_finalization(
    skills, task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from reef_client import ReefClientError

    env_dir = EXAMPLE / "harbor" / task / "environment"
    grade_path = EXAMPLE / "harbor" / task / "tests" / "grade.py"
    monkeypatch.setenv("JUDGE_DIR", str(env_dir))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / f"judge-data-{task}"))
    monkeypatch.setenv("JUDGE_URL", "http://placeholder")
    judge_module = _load(f"_skill_stream_judge_dedup_{task}", env_dir / "judge_server.py")
    monkeypatch.setitem(sys.modules, f"_skill_stream_judge_dedup_{task}", judge_module)
    stage_module = _load(f"_skill_stream_stage_dedup_{task}", env_dir / "stage.py")
    monkeypatch.setitem(sys.modules, f"_skill_stream_stage_dedup_{task}", stage_module)
    grade_module = _load(f"_skill_stream_grade_dedup_{task}", grade_path)
    monkeypatch.setitem(sys.modules, f"_skill_stream_grade_dedup_{task}", grade_module)
    monkeypatch.setattr(stage_module, "SUBMIT_RETRY_S", 0.0)
    judge_module.judge.max_submissions = 1
    judge_module.judge.min_interval_sec = 60.0

    agent_server = ThreadingHTTPServer(("127.0.0.1", 0), judge_module.Handler)
    agent_server.is_verifier = False
    verifier_server = ThreadingHTTPServer(("127.0.0.1", 0), judge_module.Handler)
    verifier_server.is_verifier = True
    threading.Thread(target=agent_server.serve_forever, daemon=True).start()
    threading.Thread(target=verifier_server.serve_forever, daemon=True).start()
    try:
        agent_url = f"http://127.0.0.1:{agent_server.server_address[1]}"
        verifier_url = f"http://127.0.0.1:{verifier_server.server_address[1]}"
        monkeypatch.setattr(stage_module, "JUDGE_URL", agent_url)
        monkeypatch.setenv("VERIFIER_JUDGE_URL", verifier_url)

        score_calls: list[int] = []
        outcomes: list[object] = [
            {"reward": 0.75, "reason": "step 0 ok", "data": {"step": 0, "science": 0.75, "tooluse": 0.75}},
            ReefClientError(503, "engine down"),
            {"reward": 1.0, "reason": "step 1 ok", "data": {"step": 1, "science": 1.0, "tooluse": 1.0}},
        ]

        def score(path: Path) -> dict:
            score_calls.append(json.loads(path.read_text())["step"])
            item = outcomes.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        monkeypatch.setattr(judge_module.judge, "score", score)
        real_urlopen = urllib.request.urlopen
        dropped = [False]

        def drop_first_response(request, timeout=3600):
            if not dropped[0]:
                dropped[0] = True
                with real_urlopen(request, timeout=timeout) as response:
                    response.read()
                raise http.client.RemoteDisconnected("connection dropped after scoring")
            return real_urlopen(request, timeout=timeout)

        # Simulate the first /submit scoring and logging, then losing the response; the retry gets the cached answer
        # even though max_submissions=1 and min_interval_sec=60.0 would reject a fresh submission.
        monkeypatch.setattr(stage_module.urllib.request, "urlopen", drop_first_response)
        first = stage_module.submit(0)
        assert first == {"n": 0, "score": 0.75, "reason": "step 0 ok", "best": 0.75, "remaining": 0}
        assert score_calls == [0]
        assert len(judge_module.judge.log) == 1

        # A 503 failure is never cached, so retrying step 1 calls score() again and succeeds.
        monkeypatch.setattr(stage_module.urllib.request, "urlopen", real_urlopen)
        judge_module.judge.max_submissions = 2
        judge_module.judge.min_interval_sec = 0.0
        second = stage_module.submit(1)
        assert second == {"n": 1, "score": 1.0, "reason": "step 1 ok", "best": 1.0, "remaining": 0}
        assert score_calls == [0, 1, 1]
        assert [entry["score"] for entry in judge_module.judge.log] == [0.75, 1.0]

        judge_module.judge.max_submissions = 4
        attempts = stage_module.SUBMIT_ATTEMPTS
        outcomes.extend([ReefClientError(503, "still down")] * attempts)
        with pytest.raises(urllib.error.HTTPError) as down:
            stage_module.submit(2)
        assert down.value.code == 503
        down.value.close()
        assert score_calls == [0, 1, 1] + [2] * attempts
        assert [entry["score"] for entry in judge_module.judge.log] == [0.75, 1.0]

        outcomes.append({"reward": 0.5, "reason": "step 2 ok", "data": {"step": 2, "science": 0.5, "tooluse": 0.5}})
        recovered = stage_module.submit(2)
        assert recovered["score"] == 0.5 and recovered["best"] == 1.0
        assert recovered["remaining"] == 1
        assert stage_module.submit(2) == recovered
        assert score_calls == [0, 1, 1] + [2] * (attempts + 1)

        first_grade = grade_module.finalize(agent_url)
        assert first_grade["reward"] == recovered["score"]
        assert grade_module.finalize(agent_url) == first_grade
        with pytest.raises(urllib.error.HTTPError) as finalized_exc:
            stage_module.submit(0)
        assert finalized_exc.value.code == 429
        finalized_exc.value.close()
        with pytest.raises(urllib.error.HTTPError) as new:
            stage_module.submit(3)
        assert new.value.code == 429
        new.value.close()
    finally:
        agent_server.shutdown()
        agent_server.server_close()
        verifier_server.shutdown()
        verifier_server.server_close()


@pytest.mark.property
def test_no_read_starts_after_the_deadline_even_when_retries_cross_it(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_run = importlib.import_module("_skill_stream_harness.recipe_run")
    clock = [0.0]
    tries = []

    async def sleep(seconds: float) -> None:
        assert 0 < seconds <= recipe_run.FIRST_READ_INTERVAL_S
        clock[0] += seconds

    def failed_jobs(client, scenario: str) -> None:
        tries.append(clock[0])
        clock[0] += duration

    monkeypatch.setattr(recipe_run, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(recipe_run, "failed_jobs", failed_jobs)
    monkeypatch.setattr(recipe_run.asyncio, "sleep", sleep)

    limit = recipe_run.FIRST_READ_TIMEOUT_S
    for duration in (0.125, 1, 7, limit - 1, limit, limit + 1):
        clock[0] = 0.0
        tries.clear()
        with pytest.raises(RuntimeError, match="the stage did not start"):
            asyncio.run(recipe_run.jobs_failed_before(None, "math"))
        assert tries[0] == 0
        assert tries[-1] <= limit <= clock[0]
        assert all(
            b - a == min(recipe_run.FIRST_READ_INTERVAL_S + duration, limit - a) for a, b in itertools.pairwise(tries)
        )


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(first=st.integers(0, 2048), elapsed=st.integers(0, 2048), interval=st.integers(0, 2048))
@example(first=600, elapsed=0, interval=0)
@example(first=200, elapsed=100, interval=200)
def test_skill_stream_admission_uses_monotonic_time_before_log_rounding(first, elapsed, interval):
    # Binary fractions keep the comparison exact even at the admission boundary.
    tick = 2**-20
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as changes:
        changes.setenv("DATA_DIR", folder)
        changes.setenv("JUDGE_DIR", folder)
        name = "_skill_stream_clock"
        changes.setitem(sys.modules, name, None)
        server = _load(name, EXAMPLE / "harbor" / "science" / "environment" / "judge_server.py")
        clock = iter([first * tick, (first + elapsed) * tick, (first + interval) * tick])
        server.time = SimpleNamespace(monotonic=lambda: next(clock))
        judge = server.judge
        judge.t0 = 0
        judge.min_interval_sec = interval * tick
        judge.score = lambda _: {"reward": 1}
        assert judge.submit(b"first")[0] == 200
        assert judge.log[0]["t"] == round(first * tick, 3)
        assert judge.submit(b"second")[0] == (200 if elapsed >= interval else 429)
        # Refusals must not move the next deadline, and retries must never consume another slot.
        if elapsed < interval:
            assert judge.status()["used"] == 1
            assert judge.submit(b"second")[0] == 200
        assert judge.submit(b"second")[0] == 200
        assert judge.status()["used"] == 2
        assert judge.log[1]["t"] == round((first + max(elapsed, interval)) * tick, 3)
