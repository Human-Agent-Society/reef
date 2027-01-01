"""The evaluations of a recipe round (RFC #2370 §5): each script starts its own and reads them, and ``src`` reaches no
held-out task and no evaluation of the tests."""

from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from harbor.agents.terminus_2 import Terminus2
from harbor.llms.base import ContextLengthExceededError
from harbor.models.agent.context import AgentContext
from harbor.utils.import_path import import_class

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations import artifact_evaluations
from reef.control.evaluations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations import recipe_evaluations
from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.models import NEVER, RoundResume
from reef.control.recipe.rounds.store import ScenarioRounds, scenario_recipe_rounds, scenario_recipe_runs
from reef.control.scenario.live_objects import LiveObjects
from reef.core.errors import CONTEXT_LENGTH_EXCEEDED, UpstreamStatusError
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.http.records import RECIPE_CALL_PREFIX
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE
from reef.core.work.inference import ScenarioModel
from reef.evaluation.activation import EvaluatedActivation
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.evaluations import EvaluationRecipeCall
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactHandler,
    ArtifactRuntime,
    JudgingLab,
    LoadingRuntime,
    ModelCallingLab,
    created,
    evaluating_server,
    imported_weights,
)
from tests.support.harbor_tasks import packed
from tests.support.polling import async_wait_for_value, wait_until
from tests.support.runtime_stubs import StubTrainingComponent, live_objects, served_weights_live
from tests.support.serving import wait_for_serving
from tests.support.trajectory_uploads import dispatcher_for

ROUND = "/reef/scenarios/s/rounds/v1"
AGENT = {"harness": {"name": "terminus-2"}}


class Round:
    """The open round of a new recipe run of the scenario ``s``, which has the eval tasks ``held`` and ``other``."""

    def __init__(
        self,
        client: TestClient,
        dispatcher: Dispatcher,
        evaluations: ArtifactEvaluations,
        artifact_id: str,
        root: Path,
    ) -> None:
        self.client, self.dispatcher, self.evaluations = client, dispatcher, evaluations
        self.artifact_id, self.root, self.number = artifact_id, root, 0
        self.start(("register_tasks", "evaluate"))

    def start(self, actions: tuple[str, ...]) -> None:
        with self.dispatcher.lifecycle.access.locked("s") as current:
            runs = scenario_recipe_runs(current)
            running = runs.running()
            if running is not None:
                runs.end(running, "stopped", "the test starts another run")
            self.run_id = runs.start("0" * 64, "weights", {}, actions=actions).run_id
            self.number = 0
            self.rounds.open(0, 1, None, None)

    @property
    def rounds(self) -> ScenarioRounds:
        with self.dispatcher.lifecycle.access.locked("s") as current:
            return scenario_recipe_rounds(current, self.run_id)

    def next_round(self) -> None:
        with self.dispatcher.lifecycle.access.locked("s"):
            self.rounds.advance(self.rounds.current(), "decided")
            self.number += 1
            self.rounds.open(self.number, 1, None, None)

    async def call(self, method: str, path: str, phase: str = "src", status: int = 200, **request: Any) -> Any:
        credential = RoundCredential("s", self.run_id, self.number, 1, phase, int(time.time()) + 600)  # type: ignore[arg-type]
        headers = {"Authorization": f"Bearer {round_token_for(TOKEN, credential)}"}
        response = await self.client.request(method, ROUND + path, headers=headers, **request)
        assert response.status == status, await response.text()
        return await response.json() if status == 200 else await response.text()

    async def evaluate(self, key: str, phase: str = "src", status: int = 200, **fields: Any) -> Any:
        body = {"key": key, "artifact_id": self.artifact_id, **AGENT, **fields}
        answer = await self.call("POST", "/evaluations", phase, status, json=body)
        return answer["evaluation_id"] if status == 200 else answer

    async def tasks(self, key: str, *names: str) -> tuple[str, dict[str, str]]:
        """The benchmark and the item IDs of new tasks that ``src`` registers."""
        archive = packed(self.root / key, *names)
        made = await self.call("POST", "/tasks", json={"key": key, "archive": archive})
        return made["set"], made["tasks"]

    async def mark(self, item_id: str, *benchmarks: str) -> None:
        """Put the task ``item_id`` in ``benchmarks`` and in no other one, as a client does."""
        patch = {"ids": [item_id], "patch": {"benchmarks": list(benchmarks)}}
        answer = await self.client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)
        assert answer.status == 200, await answer.text()

    async def ended(self, key: str, phase: str = "src", **query: Any) -> dict[str, Any]:
        async def read() -> dict[str, Any] | None:
            answer = await self.call("GET", f"/evaluations/{key}", phase, params=query)
            return None if answer["state"] in ("queued", "running") else answer

        return await async_wait_for_value(read, message="the evaluation did not end")

    def finish_rollout(self, score: float | None, error: str | None = None) -> None:
        """Take the next rollout as a worker would, and finish it."""
        queue = self.dispatcher.coordination.work_queue
        item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
        assert item is not None
        result = {"score": RolloutScore(score).to_json(), "rewards": {"reward": score, "format": 1.0}, "error": error}
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {**result, "rewards": None} if score is None else result)


def with_round(
    tmp_path: Path,
    check: Callable[[Round], Awaitable[None]],
    *,
    lab: TaskLab | None = None,
    runtime: ArtifactRuntime | None = None,
    live: LiveObjects | None = None,
) -> None:
    dispatcher = dispatcher_for(tmp_path, live=live or served_weights_live(runtime or ArtifactRuntime()))
    dispatcher.lifecycle.round_loop.stop()

    async def run() -> None:
        if lab is None:
            evaluations = assemble_evaluations(dispatcher)
            server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        else:
            server, evaluations = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path / "eval", "held", "other")
            await check(Round(client, dispatcher, evaluations, artifact_id, tmp_path))

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


class AnyTaskLab(JudgingLab):
    """A ``JudgingLab`` that gives each task the reward 1, and keeps each agent that ran."""

    def __init__(self, trials: Path) -> None:
        super().__init__({}, trials)
        self.agents: list[dict[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides):
        self.agents.append(dict(agent))
        self.rewards = {**self.rewards, task_path.name: 1.0}
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.integration
def test_a_script_reads_the_rewards_and_texts_of_its_evaluation_and_src_nothing_of_the_tests(tmp_path: Path) -> None:
    async def check(opened: Round) -> None:
        activated: list[str | None] = []
        opened.evaluations.results.activations.activate = lambda scenario, request: activated.append(
            request.artifact_id
        )
        with opened.dispatcher.lifecycle.access.locked("s") as scenario:
            scenario.set_activation_rule(EvaluatedActivation(0.5))
        benchmark, tasks = await opened.tasks("made", "a", "b")
        started = await opened.evaluate("e", benchmark=benchmark, rollouts_per_task=2)
        read = await opened.ended("e")
        assert (read["evaluation_id"], read["state"], read["error"], read["mean_score"]) == (
            started,
            "finished",
            None,
            1.0,
        )
        assert sorted(task["task"] for task in read["tasks"]) == sorted(tasks.values()) and read["next"] is None
        # The evaluated artifact is the model.
        assert (read["model"], read["model_artifact_id"]) == (None, opened.artifact_id)
        scored = {
            "state": "scored",
            "score": 1.0,
            "error": None,
            "rewards": {"reward": 1.0, "rule": 1.0, "judge": 0.5},
        }
        assert read["tasks"][1]["rollouts"] == [{"repeat": 0, **scored}, {"repeat": 1, **scored}]
        page = await opened.call("GET", "/evaluations/e", params={"limit": 1})
        assert (page["tasks"], page["next"]) == (read["tasks"][:1], 1)
        page = await opened.call("GET", "/evaluations/e", params={"after": 1, "limit": 1})
        assert (page["tasks"], page["next"]) == (read["tasks"][1:], None)

        left = await opened.call("GET", "/evaluations/e/rollouts/1/0")
        assert left == {
            "task": read["tasks"][1]["task"],
            "task_index": 1,
            "repeat": 0,
            **scored,
            "reply": "ls",
            "verifier_calls": [{"label": "judge:quality", "reply": "4"}, {"label": None, "reply": None}],
        }
        await opened.call("GET", "/evaluations/e/rollouts/1/2", status=404)
        for query in ({"script": "judge"}, {"limit": 101}, {"after": -1}):
            await opened.call("GET", "/evaluations/e", status=400, params=query)

        # The tests evaluate the eval split under a key of their own, and read both.
        held = await opened.evaluate("e", "tests")
        assert held != started
        assert [task["task"] for task in (await opened.ended("e", "tests"))["tasks"]] == ["held", "other"]
        assert (await opened.ended("e", "tests", script="src"))["evaluation_id"] == started
        await opened.evaluate("only-tests", "tests", task_names=["held"])
        await opened.ended("only-tests", "tests")
        # The rule would activate the artifact: a round decides alone.
        assert activated == []

        # The next round's src finds its own evaluation, and reaches nothing of the tests'.
        opened.next_round()
        assert (await opened.ended("e"))["evaluation_id"] == started
        await opened.call("GET", "/evaluations/only-tests", status=404)
        for path in ("only-tests", "unknown", "e/rollouts/0/0"):
            refused = await opened.call("GET", f"/evaluations/{path}", status=403, params={"script": "tests"})
            assert "round_forbidden" in refused
        assert (await opened.call("GET", "/records"))["records"] == []
        for record_id in (f"{held}:0:0:1:0", f"s/{held}:0:0:1:0"):
            assert opened.dispatcher.data.store.read("s", f"s/{held}:0:0:1:0") is not None
            await opened.call("GET", f"/records/{record_id.replace('/', '%2F')}", status=404)

    with_round(tmp_path, check, lab=AnyTaskLab(tmp_path / "trials"))


class FullContextHandler(ArtifactHandler):
    """Refuses a call whose prompt fills the context, as an engine does, and answers each other one. ``payloads`` holds
    every call."""

    def __init__(self) -> None:
        super().__init__()
        self.payloads: list[dict[str, Any]] = []

    async def inference(self, artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        if payload["messages"][-1]["content"] == "a prompt that fills the context":
            raise UpstreamStatusError(f"{CONTEXT_LENGTH_EXCEEDED} 9 prompt tokens fill it", status=400)
        return await super().inference(artifact, path, payload)


class TerminusLab(TaskLab):
    """Runs the Harbor agent of each configuration. As in Harbor, the verifier gives a reward only when the agent's run
    ended without an error."""

    def __init__(self, logs: Path) -> None:
        self.logs = logs

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        agent_class = import_class(agent["import_path"]) if "import_path" in agent else Terminus2
        made = agent_class(logs_dir=self.logs, model_name=agent["model_name"], **agent["kwargs"])
        try:
            await made.run("solve it", None, AgentContext())
        except ContextLengthExceededError:
            return RolloutRow(rewards={}, error="ContextLengthExceededError")
        return RolloutRow(rewards={"reward": 0.5})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


@pytest.mark.integration
def test_a_run_with_a_full_context_is_scored_only_when_the_script_asks_for_it(tmp_path: Path, monkeypatch) -> None:
    runtime = ArtifactRuntime()
    runtime.handler = handler = FullContextHandler()

    async def two_calls(self, instruction, environment, context) -> None:
        for prompt in (instruction, "a prompt that fills the context"):
            await self._llm.call(prompt)

    monkeypatch.setattr(Terminus2, "run", two_calls)

    async def check(opened: Round) -> None:
        benchmark, _ = await opened.tasks("made", "a")
        options = {"enable_summarize": False, "enable_thinking": False, "max_reply_tokens": 256}
        for key, more, state, score in (
            ("plain", {}, "failed", None),
            ("ended", {"score_full_context": True}, "scored", 0.5),
        ):
            harness = {"name": "terminus-2", "kwargs": {**options, **more}}
            await opened.evaluate(key, benchmark=benchmark, harness=harness)
            [task] = (await opened.ended(key))["tasks"]
            assert (task["rollouts"][0]["state"], task["rollouts"][0]["score"]) == (state, score), task
        # The body of each call says both, whatever the deployment sets.
        assert {(payload["max_tokens"], str(payload["chat_template_kwargs"])) for payload in handler.payloads} == {
            (256, "{'enable_thinking': False}")
        }

    with_round(tmp_path, check, lab=TerminusLab(tmp_path / "logs"), runtime=runtime)


@pytest.mark.integration
def test_a_script_evaluates_the_served_model_with_the_options_of_the_agent(tmp_path: Path) -> None:
    # The runtime serves no artifact on request: the calls go to the model that the scenario serves.
    runtime, lab = ArtifactRuntime(any_artifact=False), AnyTaskLab(tmp_path / "trials")

    async def check(opened: Round) -> None:
        benchmark, _ = await opened.tasks("made", "a")
        await asyncio.to_thread(wait_for_serving, opened.dispatcher, "s")
        options = {"max_turns": 8, "temperature": 0.5, "enable_summarize": False}
        fields: dict[str, Any] = {
            "artifact_id": None,
            "model": "active",
            "harness": {"name": "terminus-2", "kwargs": options},
            "benchmark": benchmark,
        }

        def with_options(value: object) -> dict[str, Any]:
            return {**fields, "harness": {"name": "terminus-2", "kwargs": value}}

        for name, value in (
            # Each of these names a class to import, a file, a variable of the environment, or another model.
            ("llm_backend", "os:system"),
            ("parser_name", "os:system"),
            ("model_info", {}),
            ("trajectory_config", {}),
            ("session_id", "../x"),
            ("api_base", "http://elsewhere"),
            ("llm_kwargs", {"api_key": "${REEF_TOKEN}"}),
            ("llm_call_kwargs", {"extra_body": {"model": "x"}}),
            ("env", {"KEY": "${REEF_TOKEN}"}),
            # Harbor's other name for max_turns is not in the list.
            ("episodes", 5),
        ):
            refused = await opened.evaluate("e", status=400, **with_options({name: value}))
            assert "score_full_context, temperature alone" in refused
        for wrong in (
            None,
            [],
            "max_turns",
            {"max_turns": 0},
            {"max_turns": 1001},
            {"max_turns": "${REEF_TOKEN}"},
            {"temperature": "{api_key}"},
            {"temperature": 2.5},
            {"enable_summarize": 1},
        ):
            await opened.evaluate("e", status=400, **with_options(wrong))
        for harness in (
            {"name": "oracle", "kwargs": {}},
            {"name": "terminus-2", "kwargs": options, "env": {"KEY": "x"}},
            {"name": "terminus-2", "model_name": "other"},
            {"name": ["terminus-2"]},
            "terminus-2",
        ):
            refused = await opened.evaluate("e", status=400, **{**fields, "harness": harness})
            assert "with one of the names" in refused
        for wrong_model in ({"model": "other"}, {"model": None}, {"harness": {"name": "oracle"}}):
            await opened.evaluate("e", status=400, **{**fields, **wrong_model})
        # No refusal used the key.
        started = await opened.evaluate("e", **fields)
        assert "action_conflict" in await opened.evaluate("e", status=409, **with_options({"max_turns": 9}))
        read = await opened.ended("e")
        assert (read["evaluation_id"], read["mean_score"]) == (started, 1.0)
        assert (await opened.call("GET", "/evaluations/e/rollouts/0/0"))["reply"] == "ls"
        [agent] = lab.agents
        assert {name: agent["kwargs"][name] for name in options} == options
        assert agent["kwargs"]["api_base"].startswith("http://127.0.0.1:") and agent["name"] == "terminus-2"
        assert runtime.handler.artifact_ids == [opened.artifact_id] and runtime.served == []
        # The tests evaluate it on the held-out tasks.
        await opened.evaluate("e", "tests", **{**fields, "benchmark": None})
        assert [task["task"] for task in (await opened.ended("e", "tests"))["tasks"]] == ["held", "other"]

    with_round(tmp_path, check, lab=lab, runtime=runtime)


class ConversingLab(ModelCallingLab):
    """An agent that sends the requests ``sent``, each ``(messages, tools)``, in order, for each task with reward 1."""

    def __init__(self, *sent: tuple[list[dict[str, Any]], list[dict[str, Any]] | None]) -> None:
        super().__init__({})
        self.sent = sent

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        for messages, tools in self.sent:
            body = {"model": "m", "messages": messages, **({} if tools is None else {"tools": tools})}
            request = urllib.request.Request(
                f"{agent['kwargs']['api_base']}/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            await asyncio.to_thread(lambda asked=request: urllib.request.urlopen(asked, timeout=10).read())
        return RolloutRow(rewards={"reward": 1.0})


TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]


@pytest.mark.integration
def test_a_script_reads_the_newest_messages_of_the_agent_when_it_asks(tmp_path: Path, monkeypatch) -> None:
    ls = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    first = [{"role": "user", "content": [{"type": "text", "text": "Fix the test."}]}]
    turns = [
        {"role": "assistant", "content": None, "tool_calls": [ls]},
        {"role": "tool", "tool_call_id": "c1", "content": "x" * 9000 + "end"},
    ]
    title = [{"role": "system", "content": "You are a title generator."}, *first]
    lab = ConversingLab((first, TOOLS), ([*first, *turns], TOOLS), (title, None))

    async def check(opened: Round) -> None:
        benchmark, _ = await opened.tasks("made", "a")
        started = await opened.evaluate("e", benchmark=benchmark)
        await opened.ended("e")
        path = "/evaluations/e/rollouts/0/0"
        plain = await opened.call("GET", path)
        assert "messages" not in plain and "messages_left_out" not in plain
        # The reply to the title call is no reply of the agent.
        asked = {"params": {"messages": "true"}}
        read = await opened.call("GET", path, **asked)
        assert {name: read[name] for name in plain} == plain
        question, call, result, reply = read["messages"]
        assert (question["role"], question["content"], read["messages_left_out"]) == ("user", "Fix the test.", 0)
        assert call["tool_calls"][0]["function"] == {"name": "bash", "arguments": {"command": "ls"}}
        assert result["content"] == "x" * (recipe_evaluations.MAX_MESSAGE_TEXT_CHARACTERS - 3) + "end"
        assert (reply["role"], reply["content"]) == ("assistant", "ls")

        # The newest messages that fit, without a gap.
        size = sum(len(json.dumps(message)) + 2 for message in (result, reply))
        monkeypatch.setattr(recipe_evaluations, "MAX_MESSAGES_CHARACTERS", size)
        cut = await opened.call("GET", path, **asked)
        assert (cut["messages"], cut["messages_left_out"]) == ([result, reply], 2)
        monkeypatch.setattr(recipe_evaluations, "MAX_MESSAGES_CHARACTERS", 10)
        cut = await opened.call("GET", path, **asked)
        assert (cut["messages"], cut["messages_left_out"]) == ([], 4)
        monkeypatch.undo()

        # The calls of a rollout can go one by one: the newest one that is left answers.
        data = opened.dispatcher.data.store
        read_item, gone = data.read, {f"s/{started}:0:0:1:1"}
        monkeypatch.setattr(data, "read", lambda owner, item: None if item in gone else read_item(owner, item))
        older = await opened.call("GET", path, **asked)
        assert (older["messages"], older["reply"]) == ([question, reply], "ls")
        gone.add(f"s/{started}:0:0:1:0")
        assert (await opened.call("GET", path, **asked))["messages"] is None
        monkeypatch.undo()

        # The tests read the messages of src, and src none of the tests'.
        from_tests = await opened.call("GET", path, "tests", params={"messages": "true", "script": "src"})
        assert from_tests["messages"] == read["messages"]
        await opened.evaluate("t", "tests")
        await opened.ended("t", "tests")
        opened.next_round()
        for query, status in (({"messages": "true", "script": "tests"}, 403), ({"messages": "true"}, 404)):
            await opened.call("GET", "/evaluations/t/rollouts/0/0", status=status, params=query)
        await opened.call("GET", path, status=400, params={"messages": "yes"})
        assert (await opened.call("GET", path, **asked))["messages"] == read["messages"]

    with_round(tmp_path, check, lab=lab)


@pytest.mark.property
def test_the_messages_of_an_answer_stay_within_their_limit() -> None:
    limit = recipe_evaluations.MAX_MESSAGE_TEXT_CHARACTERS
    for size in (0, 1, limit - 1, limit, limit + 1, 2 * limit):
        text = "x" * size + "end"
        [message] = recipe_evaluations.newest_messages([{"role": "tool", "content": text}])
        assert message["content"] == text[-limit:]
    # A character outside ASCII takes up to twelve characters of the answer.
    wide = [{"role": "tool", "content": "\U0001f600" * 20_000}] * 100
    newest = recipe_evaluations.newest_messages(wide)
    assert 0 < len(newest) < 100 and len(json.dumps(newest)) <= recipe_evaluations.MAX_MESSAGES_CHARACTERS
    call = {
        "id": "c",
        "function": {"name": "write", "arguments": {"path": "a", "edits": [{"text": "b" * 50_000 + "end"}]}},
    }
    asked = {"role": "assistant", "content": None, "reasoning_content": "r" * 50_000, "tool_calls": [call]}
    [short] = recipe_evaluations.newest_messages([asked])
    arguments = short["tool_calls"][0]["function"]["arguments"]
    assert arguments == {"path": "a", "edits": [{"text": "b" * (limit - 3) + "end"}]}
    assert len(short["reasoning_content"]) == limit
    # An argument that no cut makes small leaves the message and the older ones out.
    call["function"]["arguments"]["many"] = list(range(100_000))
    assert recipe_evaluations.newest_messages([asked, *wide[:1]]) == recipe_evaluations.newest_messages(wide[:1])
    assert len(asked["reasoning_content"]) == 50_000


@pytest.mark.property
def test_a_script_reads_no_part_of_a_key_that_the_cut_opens() -> None:
    # The last characters alone would start inside the key.
    key = "-----BEGIN PRIVATE " + "KEY-----\n" + "A1b/" * 16 + "\n-----END PRIVATE KEY-----"
    text = f"The key: {key} and " + "x" * 50
    redacted = "The key: [redacted credential] and " + "x" * 50
    for length in range(1, len(text) + 1):
        assert recipe_evaluations.shown_end(text, length) == redacted[-length:]
    arguments = {"[redacted credential] (2)": 0, key: {"text": key}, "sk-" + "a" * 20: 1}
    call = {"id": "c", "function": {"name": "write", "arguments": arguments}}
    [shown] = recipe_evaluations.newest_messages([{"role": "assistant", "content": key, "tool_calls": [call]}])
    assert shown["content"] == "[redacted credential]"
    assert shown["tool_calls"][0]["function"]["arguments"] == {
        "[redacted credential] (2)": 0,
        "[redacted credential]": {"text": "[redacted credential]"},
        "[redacted credential] (3)": 1,
    }


@pytest.mark.integration
def test_a_script_waits_with_its_key_until_the_active_version_serves(tmp_path: Path) -> None:
    runtime = LoadingRuntime()
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)

    async def check(opened: Round) -> None:
        benchmark, _ = await opened.tasks("made", "a")
        await asyncio.to_thread(wait_for_serving, opened.dispatcher, "s")
        fields = {**AGENT, "artifact_id": None, "model": "active", "benchmark": benchmark}
        early = await opened.evaluate("early", **fields)
        trained = imported_weights(opened.dispatcher, tmp_path / "trained", "w2")
        runtime.loads.clear()
        await asyncio.to_thread(opened.dispatcher.serving.activate, "s", trained, "weights")
        assert "model_not_ready" in await opened.evaluate("e", status=409, **fields)
        assert opened.rounds.filed_evaluation("src", "e") is None
        # A key whose evaluation runs finds it, whatever serves now.
        assert await opened.evaluate("early", **fields) == early
        runtime.loads.set()
        read = opened.dispatcher.coordination.served_models.read
        await asyncio.to_thread(wait_until, lambda: read(ScenarioModel("s")).artifact_id == trained)
        await opened.evaluate("e", **fields)
        assert "action_conflict" in await opened.evaluate("e", status=409, **{**fields, "rollouts_per_task": 2})

        # Each answer names the version that its evaluation runs on, whatever serves now.
        async def model_of(key: str) -> tuple[str | None, str | None]:
            read = await opened.call("GET", f"/evaluations/{key}", params={"limit": 1})
            return read["model"], read["model_artifact_id"]

        assert await model_of("early") == ("base", opened.artifact_id)
        assert await model_of("e") == ("base", trained)
        await opened.evaluate("checks", benchmark=benchmark, artifact_id=None, harness={"name": "oracle"})
        assert await model_of("checks") == (None, None)

    try:
        with_round(tmp_path, check, live=live)
    finally:
        runtime.loads.set()


@pytest.mark.integration
def test_src_evaluates_only_benchmarks_whose_tasks_it_reaches(tmp_path: Path) -> None:
    async def check(opened: Round) -> None:
        mixed, tasks = await opened.tasks("mixed", "a")
        await opened.mark("held", mixed, "exam")
        own, _ = await opened.tasks("own", "b")

        for fields in ({}, {"task_names": ["held"]}, {"collection": "c"}, {"benchmark": own, "collection": "c"}):
            assert "src evaluates a benchmark" in await opened.evaluate("k", status=400, **fields)
        for fields in (
            {"benchmark": "exam"},
            {"benchmark": mixed},
            # Naming only the task that src reaches does not open the benchmark.
            {"benchmark": mixed, "task_names": list(tasks.values())},
            {"benchmark": "unknown"},
        ):
            # The refusal names the benchmark alone, and none of its tasks.
            refused = await opened.evaluate("k", status=404, **fields)
            assert fields["benchmark"] in refused and "held" not in refused
            assert "reaches no benchmark" in refused
        await opened.evaluate("k", status=400, benchmark=own, task_names=["held"])
        for wrong in (False, 0, "", {}):
            assert "task_names" in await opened.evaluate("k", status=400, benchmark=own, task_names=wrong)

        # A script chooses none of what the evaluation service would import, read or serve.
        for fields in (
            {"harness": {"name": "terminus-2", "env": {"KEY": "${REEF_TOKEN}"}}},
            {"harness": {"import_path": "os:system"}},
            {"harness": {"item": "other/artifact"}},
            {"serving_config": {"temperature": 0}},
            {"sandbox": "docker"},
            {"start_id": "x"},
            {"rollouts_per_task": 65},
        ):
            await opened.evaluate("k", status=400, benchmark=own, **fields)
        # No refusal used the key.
        await opened.evaluate("k", benchmark=own)
        # The tests reach the held-out tasks, and no benchmark that the scenario does not use.
        await opened.evaluate("k", "tests", benchmark="exam")
        assert "task_names" in await opened.evaluate("k3", "tests", status=400, task_names=False)
        await opened.evaluate("k2", "tests", status=404, benchmark="unknown")

        opened.start(("register_tasks",))
        for phase in ("src", "tests"):
            assert "round_forbidden" in await opened.evaluate("k", phase, status=403, benchmark=own)

    with_round(tmp_path, check)


@pytest.mark.integration
def test_a_key_keeps_its_evaluation_and_a_read_outlives_the_rollouts(tmp_path: Path, monkeypatch) -> None:
    async def check(opened: Round) -> None:
        benchmark, tasks = await opened.tasks("made", "a", "b")
        fields = {"benchmark": benchmark, "max_concurrent_rollouts": 2}
        # Control stops between the start and the note of the evaluation, and the benchmark gets a task that src does
        # not reach. The repeat finds the same evaluation, of the tasks that the benchmark had.
        write = ScenarioRounds.write_filed_evaluation

        def write_before_the_start(rounds, script, key, filed) -> None:
            if filed.evaluation_id is not None:
                raise OSError("the store is gone")
            write(rounds, script, key, filed)

        with monkeypatch.context() as patch:
            patch.setattr(ScenarioRounds, "write_filed_evaluation", write_before_the_start)
            await opened.evaluate("e", status=500, **fields)
        assert "repeat it first" in await opened.call("POST", "/resume", status=400, json={"done": "e"})
        with opened.dispatcher.lifecycle.access.locked("s") as scenario:
            (interrupted,) = scenario.store.evaluations.newest()
        await opened.mark("held", benchmark)
        await opened.evaluate("other", status=404, **fields)
        assert "action_conflict" in await opened.evaluate("e", status=409, **{**fields, "rollouts_per_task": 2})
        assert await opened.evaluate("e", **fields) == interrupted.evaluation_id
        assert sorted(interrupted.request.task_names) == sorted(tasks.values())
        await opened.mark("held")
        assert "action_conflict" in await opened.evaluate("e", status=409, **{**fields, "rollouts_per_task": 2})

        waiting = await opened.call("GET", "/evaluations/e")
        assert (waiting["state"], waiting["mean_score"]) == ("running", None)
        assert [task["rollouts"][0]["state"] for task in waiting["tasks"]] == ["waiting", "waiting"]
        opened.finish_rollout(0.5)
        opened.finish_rollout(None, "the sandbox was lost")
        read = await opened.ended("e")
        by_score = [task["rollouts"][0] for task in read["tasks"]]
        assert by_score[0] == {
            "repeat": 0,
            "state": "scored",
            "score": 0.5,
            "rewards": {"reward": 0.5, "format": 1.0},
            "error": None,
        }
        assert by_score[1] == {
            "repeat": 0,
            "state": "failed",
            "score": None,
            "rewards": None,
            "error": "the sandbox was lost",
        }

        # The benchmark and the queue items go: the key still answers, and the scores stay.
        for task in tasks.values():
            await opened.mark(task)
        opened.dispatcher.coordination.work_queue.maintenance.delete_final(finished_before=time.time() + 1)
        assert opened.dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == ()
        assert await opened.evaluate("e", **fields) == interrupted.evaluation_id
        kept = await opened.call("GET", "/evaluations/e")
        states = [task["rollouts"][0] for task in kept["tasks"]]
        assert [(row["state"], row["score"], row["rewards"]) for row in states] == [
            ("scored", 0.5, None),
            ("failed", None, None),
        ]
        assert (await opened.call("GET", "/evaluations/e/rollouts/0/0"))["reply"] is None

    with_round(tmp_path, check)


@pytest.mark.integration
def test_the_next_round_waits_for_an_evaluation_and_a_stopped_run_leaves_it_running(tmp_path: Path) -> None:
    async def check(opened: Round) -> None:
        dispatcher = opened.dispatcher
        loop = RoundLoop(dispatcher.lifecycle.registry, dispatcher.coordination.work_queue, None, dispatcher.serving)

        def resumes() -> bool:
            with dispatcher.lifecycle.access.locked("s") as current:
                resume = opened.rounds.current().resume
                assert RoundResume.from_document(resume.document()) == resume
                return loop.resumes(current, opened.rounds, resume)

        benchmark, _ = await opened.tasks("made", "a")
        await opened.evaluate("e", benchmark=benchmark)
        assert "no train or evaluate action" in await opened.call("POST", "/resume", status=400, json={"done": "x"})
        record = await opened.call("POST", "/resume", json={"done": "e"})
        # The answers leave out the time that the store keeps for an older release.
        assert record["resume"] == {"evaluation": "e", "script": "src"}
        assert (await opened.call("GET", "/round"))["resume"] == record["resume"]
        run_route = f"/reef/scenarios/s/recipe-runs/{opened.run_id}"
        run = await (await opened.client.get(run_route, headers=AUTH)).json()
        assert [each["resume"] for each in run["rounds"]] == [record["resume"]]
        stored = opened.rounds.current().resume.document()
        assert stored == {"evaluation": "e", "script": "src", "at": NEVER}
        assert not resumes()
        opened.finish_rollout(1.0)
        await opened.ended("e")
        assert resumes()
        # The key is one of src: the tests started no evaluation with it.
        await opened.call("POST", "/resume", "tests", status=400, json={"done": "e"})
        await opened.evaluate("e", "tests", task_names=["held"])
        await opened.call("POST", "/resume", "tests", json={"done": "e"})
        assert not resumes()

        evaluation_id = (await opened.call("GET", "/evaluations/e", "tests"))["evaluation_id"]
        opened.start(("evaluate",))
        with dispatcher.lifecycle.access.locked("s") as scenario:
            assert scenario.store.evaluations.read(evaluation_id).state == "running"
        # Another run has keys of its own.
        await opened.call("GET", "/evaluations/e", status=404)

    with_round(tmp_path, check)


@pytest.mark.integration
def test_a_request_that_started_nothing_leaves_its_key_free(tmp_path: Path, monkeypatch) -> None:
    async def check(opened: Round) -> None:
        benchmark, tasks = await opened.tasks("made", "a", "b")
        second = max(tasks.values())
        # Reef refuses the start after it chose the tasks: the key takes another request, and checks the tasks again.
        await opened.evaluate("e", status=404, benchmark=benchmark, artifact_id="missing")
        assert opened.rounds.filed_evaluation("src", "e") is None
        await opened.mark("held", benchmark)
        await opened.evaluate("e", status=404, benchmark=benchmark)
        await opened.mark("held")
        await opened.evaluate("e", benchmark=benchmark, task_names=[second])
        waiting = await opened.call("GET", "/evaluations/e")
        assert [task["task"] for task in waiting["tasks"]] == [second]

    with_round(tmp_path, check)


@pytest.mark.integration
def test_a_client_cannot_take_the_start_id_of_a_round(tmp_path: Path, monkeypatch) -> None:
    async def check(opened: Round) -> None:
        benchmark, tasks = await opened.tasks("made", "a")
        call = EvaluationRecipeCall.of_round("weights", opened.run_id, "src", "e")
        fields = {"artifact_id": opened.artifact_id, **AGENT, "benchmark": benchmark, "task_names": [*tasks.values()]}
        client = await opened.client.post(
            "/reef/scenarios/s/evaluations",
            headers=AUTH,
            json={**fields, "start_id": RECIPE_CALL_PREFIX + call.call_id},
        )
        assert client.status == 400 and "recipes use these IDs" in await client.text()
        await opened.evaluate("e", benchmark=benchmark)

        # A release before the check took such an ID: its client still finds its evaluation, and the round does not.
        call = EvaluationRecipeCall.of_round("weights", opened.run_id, "src", "old")
        body = {**fields, "start_id": RECIPE_CALL_PREFIX + call.call_id}
        with monkeypatch.context() as patch:
            patch.setattr(artifact_evaluations, "RECIPE_CALL_PREFIX", "none:")
            started = await opened.client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
        again = await opened.client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
        assert started.status == again.status == 202
        assert (await started.json())["evaluation_id"] == (await again.json())["evaluation_id"]
        assert "another caller" in await opened.evaluate("old", status=409, benchmark=benchmark)
        await opened.evaluate("old", status=409, benchmark=benchmark, rollouts_per_task=2)
        assert opened.rounds.filed_evaluation("src", "old") is None

    with_round(tmp_path, check)
