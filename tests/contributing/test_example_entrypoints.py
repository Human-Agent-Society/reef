"""Executable host-side contracts for the shipped reef-eval/Harbor examples."""

from __future__ import annotations

import asyncio
import io
import json
import runpy
import sys
import time
import tomllib
import urllib.request
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from packaging.requirements import Requirement
from tests.support.example_entrypoints import EXAMPLE_DIRS, ROOT, load_harness

REEF_EVAL_EXAMPLE_DIRS = (
    *EXAMPLE_DIRS.values(),
    ROOT / "recipes" / "openclawrl" / "examples" / "openclawrl",
    ROOT / "recipes" / "sdpo" / "examples" / "sciknoweval",
    # The terminus adapter, whose runner calls reef-eval beside Reef.
    ROOT / "recipes" / "meta_harness" / "examples" / "terminus",
)


@pytest.mark.acceptance
@pytest.mark.parametrize("example_dir", REEF_EVAL_EXAMPLE_DIRS, ids=lambda path: path.name)
def test_reef_eval_examples_declare_their_runtime_dependency(example_dir: Path) -> None:
    project = tomllib.loads((example_dir / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["requires-python"] == ">=3.12"
    # Some run.sh files make an ephemeral uv environment for the driver with the "harbor" extra of reef-eval. The
    # other examples install beside Reef, where that extra replaces Reef's Harbor version with the version it pins.
    launcher = example_dir / "run.sh"
    ephemeral = launcher.is_file() and "reef-eval[harbor]" in launcher.read_text(encoding="utf-8")
    requirements = {found.name: found for found in map(Requirement, project["dependencies"])}
    assert requirements["reef-eval"].extras == ({"harbor"} if ephemeral else set())
    if not ephemeral:
        # The harness imports Harbor and must accept the version selected by Reef's lockfile.
        packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
        harbor_version = next(package["version"] for package in packages if package["name"] == "harbor")
        assert requirements["harbor"].specifier.contains(harbor_version), str(requirements["harbor"])


@pytest.mark.acceptance
@pytest.mark.parametrize(
    ("example", "recipe", "task_name", "expected_tasks", "expected_tags", "expected_lab", "expected_model"),
    [
        # Every example names its model as a literal now, so each row pins its own.
        ("basic", "basic", None, ("harbor",), (None,), "work/lab", "gpt-4o"),
        (
            "sao",
            "sao",
            None,
            ("harbor/imo-4", "harbor/imo-8", "harbor/imo-12"),
            ({"position": 0}, {"position": 1}, {"position": 2}),
            "work/lab",
            "reef",
        ),
        (
            "guidance_ttt",
            "tttd",
            None,
            ("harbor/polyomino_packing",),
            (None,),
            "work/polyomino_packing/lab",
            "Qwen/Qwen3-8B",
        ),
        *[
            (
                "guidance_ttt",
                "tttd",
                task,
                (f"harbor/{task}",),
                (None,),
                f"work/{task}/lab",
                "Qwen/Qwen3-8B",
            )
            for task in ("lasso_path", "ahc058", "trimul")
        ],
        (
            "tttd",
            "tttd",
            "erdos_min_overlap",
            ("harbor/erdos_min_overlap",),
            (None,),
            "work/erdos_min_overlap/lab",
            "Qwen/Qwen3-8B",
        ),
        (
            "tttd",
            "tttd",
            "circle_packing_26",
            ("harbor/circle_packing_26",),
            (None,),
            "work/circle_packing_26/lab",
            "Qwen/Qwen3-8B",
        ),
        (
            "tttd",
            "tttd",
            "circle_packing_32",
            ("harbor/circle_packing_32",),
            (None,),
            "work/circle_packing_32/lab",
            "Qwen/Qwen3-8B",
        ),
    ],
)
def test_reef_eval_entrypoint_dispatches_the_documented_workload(
    monkeypatch,
    capsys,
    tmp_path,
    example,
    recipe,
    task_name,
    expected_tasks,
    expected_tags,
    expected_lab,
    expected_model,
) -> None:
    calls = []
    # Of the six rollouts of a SAO task, one reached its token limit and does not train.
    trained = 5
    metadata = {"reef": {"agent_record_ids": ["r"] * 6, "trained_rollouts": trained}}
    (tmp_path / "result.json").write_text(json.dumps({"agent_result": {"metadata": metadata}}))

    class Lab:
        def __init__(self, path):
            self.path = Path(path)

        async def run(self, task, agent, tags=None):
            calls.append((self.path, Path(task), agent, tags))
            return SimpleNamespace(rewards={"reward": 1.0}, tags={}, uri=tmp_path.as_uri())

    reef_eval = ModuleType("reef_eval")
    reef_eval.Lab = Lab
    monkeypatch.setitem(sys.modules, "reef_eval", reef_eval)
    for key, value in {
        "REEF_SERVICE_URL": "http://127.0.0.1:8900",
        "REEF_SCENARIO": f"{example}-host-test",
        "REEF_RECIPE": recipe,
        "REEF_TOKEN": "reef-local",
        "REEF_MODEL": "reef-test-model",
        "REEF_TIMEOUT_S": "30",
        "SAO_ROLLOUTS": "2",
        "SAO_MAX_TOKENS": "32",
        "JUDGE_URL": "http://127.0.0.1:8082",
    }.items():
        monkeypatch.setenv(key, value)

    if example == "guidance_ttt":
        for name in ("GUIDANCE_CONFIG", "GUIDANCE_STATE_DIR", "GUIDANCE_MODEL"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("GUIDANCE_TASK", task_name or "polyomino_packing")
    elif task_name is not None:
        monkeypatch.setenv("TTTD_TASK", task_name)

    if example == "sao":
        # The entrypoint waits for training after each mocked rollout; keep that
        # query local too, regardless of what is listening on the example port.
        def _training_steps(request, timeout):
            _, route = request.full_url.split("/reef/scenarios/sao-smoke/")
            served = len(calls) * trained
            answers = {
                "artifacts": {
                    "artifacts": [
                        {
                            "artifact_id": f"a{step}",
                            "operation": "training" if step else "creation",
                            "active": step == served,
                            "activated": True,
                        }
                        for step in range(served, -1, -1)
                    ]
                },
                "inference/status": {"state": "ready", "artifact_id": f"a{served}"},
                "recipe-runs": {"runs": [{"run_id": "r1", "state": "running", "reason": None}]},
                "recipe-runs/r1": {"rounds": []},
            }
            return io.BytesIO(json.dumps(answers[route]).encode())

        monkeypatch.setenv("REEF_TOKEN", "test-token")
        monkeypatch.setattr(urllib.request, "urlopen", _training_steps)
        # The entrypoint polls every 10 seconds: a sleep moves the clock and does not wait.
        now = [time.time()]
        monkeypatch.setattr(time, "time", lambda: now[0])
        monkeypatch.setattr(time, "sleep", lambda seconds: now.append(now.pop() + seconds))

    # Match a fresh script process while restoring other examples' modules
    # after this run. Adding the script directory alone leaves cached imports.
    monkeypatch.syspath_prepend(str(EXAMPLE_DIRS[example]))
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "harness" or name.startswith("harness."):
                sys.modules.pop(name)
        runpy.run_path(str(EXAMPLE_DIRS[example] / "run.py"), run_name="__main__")

    example_root = EXAMPLE_DIRS[example]
    assert [str(task.relative_to(example_root)) for _, task, _, _ in calls] == list(expected_tasks)
    assert [tags for _, _, _, tags in calls] == list(expected_tags)
    assert all(agent == {"name": "harness:HarborAgent", "model_name": expected_model} for _, _, agent, _ in calls)
    assert all(lab == example_root / expected_lab for lab, _, _, _ in calls)
    out = capsys.readouterr().out
    assert "reward" in out
    if example == "sao":
        assert [line for line in out.splitlines() if "steps served" in line] == [
            f"    trained: {count}/{count} steps served" for count in (5, 10, 15)
        ]


@pytest.mark.acceptance
def test_tttd_entrypoint_rejects_an_unknown_task(monkeypatch) -> None:
    reef_eval = ModuleType("reef_eval")
    reef_eval.Lab = object
    monkeypatch.setitem(sys.modules, "reef_eval", reef_eval)
    monkeypatch.setenv("TTTD_TASK", "not-a-task")

    with pytest.raises(SystemExit, match=r"unknown TTTD_TASK.*circle_packing_32"):
        runpy.run_path(str(EXAMPLE_DIRS["tttd"] / "run.py"))


@pytest.mark.acceptance
@pytest.mark.parametrize("example", ["basic", "sao", "tttd"])
def test_entrypoint_fails_when_harbor_reports_an_error(monkeypatch, example) -> None:
    deleted: list[str] = []

    class Lab:
        def __init__(self, _path):
            self.store = SimpleNamespace(delete_prefix=deleted.append)

        async def run(self, _task, _agent, tags=None):
            return SimpleNamespace(
                key="trial:1", rewards={}, tags={"error": "environment failed"}, uri="file:///failed-trial"
            )

    reef_eval = ModuleType("reef_eval")
    reef_eval.Lab = Lab
    monkeypatch.setitem(sys.modules, "reef_eval", reef_eval)
    # The SAO example reads the training's progress before its first trial.
    training_state = ModuleType("training_state")
    training_state.TrainingProgress = lambda *_, **__: None
    monkeypatch.setitem(sys.modules, "training_state", training_state)

    with pytest.raises(RuntimeError, match="Harbor trial failed: environment failed"):
        runpy.run_path(str(EXAMPLE_DIRS[example] / "run.py"), run_name="__main__")

    if example == "tttd":
        assert deleted == ["trial:1"]


class _Environment:
    def __init__(self) -> None:
        self.commands = []

    async def exec(self, command):
        self.commands.append(command)
        return SimpleNamespace(return_code=0, stdout="", stderr="")


@pytest.mark.acceptance
def test_basic_harness_runs_inference_and_preserves_its_receipt(monkeypatch) -> None:
    agent_module, _ = load_harness(monkeypatch, "basic")

    async def call_inline(function, *args):
        return function(*args)

    monkeypatch.setattr(agent_module.asyncio, "to_thread", call_inline)
    agent = object.__new__(agent_module.HarborAgent)
    agent._ask_reef = lambda _instruction: (
        {
            "choices": [{"message": {"content": "42"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        },
        "receipt-basic",
    )
    environment = _Environment()
    context = SimpleNamespace(metadata=None, n_input_tokens=0, n_output_tokens=0)

    asyncio.run(agent.run("answer the task", environment, context))

    assert environment.commands and "42" in environment.commands[0]
    assert context.metadata["reef"] == {"agent_record_ids": ["receipt-basic"]}
    assert (context.n_input_tokens, context.n_output_tokens) == (3, 1)


@pytest.mark.acceptance
@pytest.mark.parametrize(
    ("states", "failure"),
    [(["pending", "starting", "ready"], None), (["starting", "failed"], "inference did not start: no GPU is free")],
    ids=["ready", "failed"],
)
def test_basic_harness_waits_for_inference_after_it_creates_the_scenario(monkeypatch, states, failure) -> None:
    agent_module, _ = load_harness(monkeypatch, "basic")

    async def call_inline(function, *args):
        return function(*args)

    async def skip_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(agent_module.asyncio, "to_thread", call_inline)
    monkeypatch.setattr(agent_module.asyncio, "sleep", skip_sleep)
    requests: list[tuple[str, str]] = []

    class Client:
        """Stateless client used by this test to observe the basic harness's startup sequence.

        Both methods append their method and path to requests. After one POST, each GET returns the next
        parametrized state and an error only for failed. An extra GET raises IndexError.
        """

        def post(self, path: str, scenario: str, payload: dict[str, str]) -> None:
            requests.append(("POST", path))
            # The deployment files name no model: the harness names its own.
            assert payload == {"name": "basic-arithmetic", "model": "gpt-4o"}

        def get(self, path: str) -> dict[str, str | None]:
            requests.append(("GET", path))
            state = states[len(requests) - 2]
            return {"state": state, "error": "no GPU is free" if state == "failed" else None}

    agent = object.__new__(agent_module.HarborAgent)
    agent._client = Client()
    agent.model_name = "gpt-4o"

    if failure is None:
        asyncio.run(agent.setup(_Environment()))
    else:
        with pytest.raises(RuntimeError, match=failure):
            asyncio.run(agent.setup(_Environment()))

    status_path = "/reef/scenarios/basic-arithmetic/inference/status"
    assert requests == [("POST", "/reef/scenarios"), *[("GET", status_path)] * len(states)]


@pytest.mark.acceptance
def test_sao_harness_scores_and_reports_every_rollout(monkeypatch) -> None:
    agent_module, _ = load_harness(monkeypatch, "sao")
    monkeypatch.setattr(agent_module, "ROLLOUTS", 2)

    async def call_inline(function, *args):
        return function(*args)

    monkeypatch.setattr(agent_module.asyncio, "to_thread", call_inline)

    class Client:
        def __init__(self):
            self.reports = []

        def report(self, scenario, payload, *, recipe=None):
            self.reports.append((scenario, payload, recipe))

    responses = iter(
        [
            ({"choices": [{"message": {"content": r"\boxed{2^{u-2}}"}}]}, "receipt-correct"),
            (
                {
                    "choices": [{"message": {"content": r"\boxed{0}"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 2},
                },
                "receipt-wrong",
            ),
        ]
    )
    agent = object.__new__(agent_module.HarborAgent)
    agent._rollouts = 2
    agent._client = Client()
    agent._scenario = "sao-host-test"
    agent._recipe = "sao"
    agent._ask_reef = lambda _instruction: next(responses)
    environment = _Environment()
    context = SimpleNamespace(metadata=None, n_input_tokens=0, n_output_tokens=0)

    asyncio.run(agent.run(r"Let $u \ge 2$ be the problem prefix", environment, context))

    assert [report[1]["score"] for report in agent._client.reports] == [1.0, 0.0]
    assert [report[1]["references"] for report in agent._client.reports] == [
        ["receipt-correct"],
        ["receipt-wrong"],
    ]
    assert context.metadata["reef"]["agent_record_ids"] == ["receipt-correct", "receipt-wrong"]
    # The second reply reached its token limit: the recipe does not train it, and run.py does not wait for it.
    assert context.metadata["reef"]["trained_rollouts"] == 1
    assert (context.n_input_tokens, context.n_output_tokens) == (9, 2)


@pytest.mark.acceptance
def test_sao_harness_accepts_each_bundled_symbolic_gold_answer(monkeypatch) -> None:
    agent_module, _ = load_harness(monkeypatch, "sao")

    for gold in agent_module.GOLD_ANSWERS.values():
        assert agent_module.answers_equal(gold, gold.strip("$"))


@pytest.mark.acceptance
@pytest.mark.parametrize("example", ["basic", "sao"])
def test_harbor_result_posts_verifier_reward_to_its_exact_receipts(monkeypatch, example) -> None:
    _, report_module = load_harness(monkeypatch, example)

    class Client:
        def __init__(self):
            self.call = None

        def report(self, scenario, payload, *, recipe=None):
            self.call = (scenario, payload, recipe)
            return {"accepted": True}

    result = {
        "id": "trial-7",
        "task_name": "smoke",
        "agent_result": {"metadata": {"reef": {"agent_record_ids": ["receipt-7"]}}},
        "verifier_result": {"rewards": {"reward": 0.75}},
    }
    client = Client()

    assert report_module.post_report(result, client=client, scenario="example-host-test") == {"accepted": True}
    scenario, payload, recipe = client.call
    assert (scenario, recipe) == ("example-host-test", None)
    assert payload["score"] == 0.75
    assert payload["references"] == ["receipt-7"]


# Fixes: 6e163f497
@settings(max_examples=16, deadline=None)
@given(
    st.sampled_from(["basic", "sao"]),
    st.lists(st.integers(0, 10000), unique=True, min_size=1, max_size=6),
    st.floats(min_value=0, max_value=1, allow_nan=False),
)
def test_every_example_reports_the_trial_reward_with_all_its_receipts(example, ids, reward):
    with pytest.MonkeyPatch.context() as mp:
        _, report = load_harness(mp, example)
        receipts = [f"receipt-{i}" for i in ids]
        result = {
            "id": "trial",
            "task_name": "smoke",
            "agent_result": {"metadata": {"reef": {"agent_record_ids": list(receipts)}}},
            "verifier_result": {"rewards": {"reward": reward}},
        }
        sent = []
        client = SimpleNamespace(report=lambda scenario, payload, **kw: sent.append((scenario, payload)))
        report.post_report(result, client=client, scenario="example")
        ((scenario, payload),) = sent
        assert scenario == "example"
        assert payload["score"] == reward
        assert payload["references"] == receipts
