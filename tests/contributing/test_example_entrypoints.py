"""Executable host-side contracts for the shipped reef-eval/Harbor examples."""

from __future__ import annotations

import asyncio
import io
import json
import runpy
import shlex
import sys
import time
import urllib.request
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import example as regression
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.support.example_entrypoints import EXAMPLE_DIRS, load_harness


@pytest.mark.integration
@pytest.mark.parametrize(
    ("example", "task_name"),
    [
        ("basic", None),
        ("sao", None),
        *(("guidance_ttt", task) for task in ("polyomino_packing", "lasso_path", "ahc058", "trimul")),
        *(("tttd", task) for task in ("erdos_min_overlap", "circle_packing_26", "circle_packing_32")),
    ],
)
def test_each_workload_retries_a_failed_trial_with_its_own_task_model_and_lab(
    monkeypatch, capsys, tmp_path, example, task_name
):
    recipe = "tttd" if example == "guidance_ttt" else example
    if task_name:
        expected_tasks = [f"harbor/{task_name}"]
        expected_model = "Qwen/Qwen3-8B"
        expected_lab = f"work/{task_name}/lab"
    elif example == "sao":
        expected_tasks = ["harbor/imo-4", "harbor/imo-8", "harbor/imo-12"]
        expected_model = "reef"
        expected_lab = "work/lab"
    else:
        expected_tasks = ["harbor"]
        expected_model = "gpt-4o"
        expected_lab = "work/lab"
    expected_tags = [{"position": i} if example == "sao" else None for i in range(len(expected_tasks))]
    deleted = []
    fail = True
    calls = []
    # Of the six rollouts of a SAO task, one reached its token limit and does not train.
    trained = 5
    metadata = {"reef": {"agent_record_ids": ["r"] * 6, "trained_rollouts": trained}}
    (tmp_path / "result.json").write_text(json.dumps({"agent_result": {"metadata": metadata}}))

    class Lab:
        def __init__(self, path):
            self.path = Path(path)
            self.store = SimpleNamespace(delete_prefix=deleted.append)

        async def run(self, task, agent, tags=None):
            calls.append((self.path, Path(task), agent, tags))
            if fail:
                return SimpleNamespace(
                    key="trial:1", rewards={}, tags={"error": "environment failed"}, uri="file:///failed-trial"
                )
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
        monkeypatch.setenv("GUIDANCE_TASK", task_name)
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
        script = str(EXAMPLE_DIRS[example] / "run.py")
        with pytest.raises(RuntimeError, match="Harbor trial failed: environment failed"):
            runpy.run_path(script, run_name="__main__")
        assert len(calls) == 1
        first = calls.pop()
        assert deleted == (["trial:1"] if task_name else [])
        capsys.readouterr()
        fail = False
        runpy.run_path(script, run_name="__main__")
        assert calls[0] == first
        assert deleted == (["trial:1"] if task_name else [])

    example_root = EXAMPLE_DIRS[example]
    assert [str(task.relative_to(example_root)) for _, task, _, _ in calls] == expected_tasks
    assert [tags for _, _, _, tags in calls] == expected_tags
    assert all(agent == {"name": "harness:HarborAgent", "model_name": expected_model} for _, _, agent, _ in calls)
    assert all(lab == example_root / expected_lab for lab, _, _, _ in calls)
    out = capsys.readouterr().out
    assert "reward" in out
    if example == "sao":
        assert [line for line in out.splitlines() if "steps served" in line] == [
            f"    trained: {count}/{count} steps served" for count in (5, 10, 15)
        ]


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.from_regex(r"unknown-[a-z0-9_-]{1,24}", fullmatch=True))
@regression("not-a-task")
@regression("")
def test_invalid_tttd_tasks_fail_before_constructing_a_lab_and_list_every_valid_option(task):
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "reef_eval", SimpleNamespace(Lab=lambda *_: pytest.fail("invalid task started")))
        mp.setenv("TTTD_TASK", task)
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(EXAMPLE_DIRS["tttd"] / "run.py"))
        assert (
            str(error.value)
            == f"unknown TTTD_TASK {task!r}; choose erdos_min_overlap, circle_packing_26, circle_packing_32"
        )


class _Environment:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def exec(self, command):
        self.commands.append(command)
        return SimpleNamespace(return_code=0, stdout="", stderr="")


@pytest.mark.property
@settings(deadline=None, max_examples=14)
@given(
    st.lists(st.sampled_from(["pending", "starting"]), max_size=6),
    st.text("abc' 92é\n", max_size=30),
    st.integers(1, 2000),
    st.integers(1, 1000),
)
@regression(["pending", "starting"], "42", 3, 1)
@regression(["starting"], "42", 3, 1)
def test_basic_harness_recovers_from_startup_failure_and_reports_the_receipt_of_the_written_answer(
    waiting, answer, prompt, completion
):
    with pytest.MonkeyPatch.context() as mp:
        module, report = load_harness(mp, "basic")
        requests = []

        async def skip_sleep(seconds: float) -> None:
            pass

        mp.setattr(module.asyncio, "sleep", skip_sleep)
        states = iter([*waiting, "failed", *waiting, "ready"])
        scenario = "basic-arithmetic"

        class Client:
            def post(self, path, name, payload):
                assert name == scenario
                assert payload == {"name": scenario, "model": "gpt-4o"}
                requests.append(("POST", path))

            def get(self, path):
                requests.append(("GET", path))
                state = next(states)
                return {"state": state, "error": "no GPU is free" if state == "failed" else None}

            def report(self, name, payload):
                assert name == scenario
                return payload

        agent = object.__new__(module.HarborAgent)
        agent._client = Client()
        agent.model_name = "gpt-4o"
        environment = _Environment()
        startup = [
            ("POST", "/reef/scenarios"),
            *[("GET", f"/reef/scenarios/{scenario}/inference/status")] * (len(waiting) + 1),
        ]
        with pytest.raises(RuntimeError, match="inference did not start: no GPU is free"):
            asyncio.run(agent.setup(environment))
        assert requests == startup and not environment.commands
        asyncio.run(agent.setup(environment))
        assert requests == startup * 2
        agent._ask_reef = lambda _: (
            {
                "choices": [{"message": {"content": answer}}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
            },
            "receipt-basic",
        )
        context = SimpleNamespace(metadata={"prior": "kept"}, n_input_tokens=0, n_output_tokens=0)
        asyncio.run(agent.run("answer the task", environment, context))
        assert [shlex.split(command) for command in environment.commands] == [
            ["printf", "%s", answer, ">", "/workspace/answer.txt"]
        ]
        assert context.metadata == {"prior": "kept", "reef": {"agent_record_ids": ["receipt-basic"]}}
        assert (context.n_input_tokens, context.n_output_tokens) == (prompt, completion)
        payload = report.post_report(
            {
                "id": "trial",
                "task_name": "smoke",
                "agent_result": {"metadata": context.metadata},
                "verifier_result": {"rewards": {"reward": 0.75}},
            },
            client=agent._client,
            scenario=scenario,
        )
        assert payload["references"] == ["receipt-basic"] and payload["score"] == 0.75


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(
    st.lists(
        st.tuples(st.booleans(), st.sampled_from([None, "stop", "length", "error", "abort", "content_filter"])),
        min_size=1,
        max_size=5,
    )
)
@regression([(True, None), (False, "length")])
def test_every_sao_task_scores_each_receipt_but_waits_only_for_trainable_rollouts(outcomes):
    with pytest.MonkeyPatch.context() as mp:
        module, _ = load_harness(mp, "sao")
        mp.setattr(module, "ROLLOUTS", len(outcomes))
        answers = {
            r"Let $u \ge 2$": r"$2^{u-2}$",
            "Let $x_0, x_1": r"$-\frac{2023}{2024^2}$",
            "For a real number $T$": r"$\frac{1}{2}$",
        }
        assert answers == module.GOLD_ANSWERS
        for instruction, gold in answers.items():
            assert module.answers_equal(gold, gold.strip("$"))
            reports = []
            agent = object.__new__(module.HarborAgent)
            agent._client = SimpleNamespace(
                report=lambda scenario, payload, reports=reports: reports.append((scenario, payload))
            )
            replies = []
            expected = []
            for i, (correct, finish) in enumerate(outcomes):
                answer = gold.strip("$") if correct else "0"
                choice = {"message": {"content": r"\boxed{" + answer + "}"}}
                if finish is not None:
                    choice["finish_reason"] = finish
                receipt = f"receipt-{i}"
                replies.append(
                    ({"choices": [choice], "usage": {"prompt_tokens": 8 + i, "completion_tokens": i + 1}}, receipt)
                )
                expected.append(("sao-smoke", {"score": float(correct), "references": [receipt]}))
            remaining = iter(replies)
            agent._ask_reef = lambda _, remaining=remaining: next(remaining)
            context = SimpleNamespace(metadata=None, n_input_tokens=0, n_output_tokens=0)
            environment = _Environment()
            asyncio.run(agent.run(instruction + " is the problem prefix", environment, context))
            assert reports == expected
            assert context.metadata["reef"] == {
                "agent_record_ids": [receipt for _, receipt in replies],
                "trained_rollouts": sum(finish in (None, "stop") for _, finish in outcomes),
            }
            assert (context.n_input_tokens, context.n_output_tokens) == (7 + len(outcomes), len(outcomes))
            assert shlex.split(environment.commands[0])[2] == replies[-1][0]["choices"][0]["message"]["content"]


# Fixes: 6e163f497
@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(
    st.lists(st.integers(0, 10000), unique=True, min_size=1, max_size=6),
    st.floats(min_value=0, max_value=1, allow_nan=False),
)
@regression([7], 0.75)
def test_verifier_report_retries_keep_a_stable_trial_id_and_all_receipts_across_both_harnesses(ids, reward):
    receipts = [f"receipt-{i}" for i in ids]
    for name in ("basic", "sao"):
        with pytest.MonkeyPatch.context() as mp:
            _, report = load_harness(mp, name)
            sent = []

            def submit(scenario, payload, *, recipe=None, sent=sent):
                assert (scenario, recipe) == ("example-host-test", None)
                sent.append(payload)
                return {"accepted": True}

            for trial in ("trial-7", "trial-7", "trial-8"):
                result = {
                    "id": trial,
                    "task_name": "smoke",
                    "agent_result": {"metadata": {"reef": {"agent_record_ids": list(receipts)}}},
                    "verifier_result": {"rewards": {"reward": reward}},
                }
                assert report.post_report(
                    result, client=SimpleNamespace(report=submit), scenario="example-host-test"
                ) == {"accepted": True}
                assert sent[-1]["score"] == reward
                assert sent[-1]["references"] == receipts
                assert sent[-1]["metadata"]["harbor"] == {"trial_id": trial, "task_name": "smoke"}
            first, retry, other = sent
            assert first == retry
            assert first["agent_record_id"] != other["agent_record_id"]
