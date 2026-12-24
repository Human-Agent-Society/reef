"""Harbor rollouts as the generate step of Slime's own loop, with fakes of Slime's ``Sample`` and of the engines.

These tests need no Ray, torch or Slime. ``test_slime_task_jobs`` checks the driver, and the end of this module checks
the fields against Slime's real ``Sample`` and ``BatchBuilder`` where Slime is installed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import json
import math
import os
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from harbor.agents.terminus_2 import Terminus2
from harbor.utils.import_path import import_class

from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE
from reef.execution.sandbox.process import SandboxCapacityError
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.harbor.terminus import ContextEndedTerminus2
from reef.protocol.samples.generator import TaskRollout
from reef.storage.durable_files import write_json
from reef.train.slime_backend import rollouts as slime_rollouts
from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.engine_chat import EngineChat, TrialEngineChat
from reef.train.slime_backend.rollout_state import (
    TASK_ROLLOUTS_FILE,
    PartialRolloutRecord,
    RolloutCursorState,
    SampleFields,
    TaskJobSource,
    TaskPrompts,
    TaskRolloutResult,
    apply_fields,
    check_rollout_can_train,
    check_rollout_failure_rate,
    read_task_rollout_results,
    read_task_rollout_results_since,
    remove_unfinished_rollout_row,
    removed_fields,
    task_job_metrics,
)
from reef.train.slime_backend.rollouts import (
    GENERATE_FUNCTION_PATH,
    HarborRolloutSession,
    check_task_job_options,
    generate_task_rollout,
    rollout_context_tokens,
    training_rollout_failure_cause,
)
from reef.train.task_rollouts import NO_VERIFIER_REWARD_ERROR, HarborSettings, TooManyRolloutsFailedError

DISTRIBUTION = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}


class Chat(EngineChat):
    """An engine chat whose template renders ``len(messages)`` prompt tokens per message, with a fixed answer."""

    def __init__(
        self,
        answer: tuple[int, Any],
        *,
        topk_logprobs: int = 0,
        max_response_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ):
        super().__init__(
            "http://router:3000",
            model_path="/models/m",
            timeout_s=10.0,
            runtime_load_id="slime:job",
            distribution=DISTRIBUTION,
            max_response_tokens=max_response_tokens,
            max_context_tokens=max_context_tokens,
            topk_logprobs=topk_logprobs,
        )
        self.reply = answer
        self.bodies: list[Any] = []

    def render(self, messages, template_kwargs):
        # A later call's prompt extends the earlier prompt and response: 1, 2, 3, 7, 8, then 9 for the new message.
        return [1, 2, 3] if len(messages) == 1 else [1, 2, 3, 7, 8, 9]

    def generate(self, body):
        self.bodies.append(body)
        return self.reply


GENERATED = {
    "text": "done",
    "meta_info": {
        "output_token_logprobs": [[-0.1, 7, None], [-0.2, 8, None]],
        "finish_reason": {"type": "stop"},
        "weight_version": "3",
    },
}
LIMITED = {**GENERATED, "meta_info": {**GENERATED["meta_info"], "finish_reason": {"type": "length"}}}
CHAT = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "temperature": 0.7, "seed": 3}
ROLES = {"system": 1, "user": 2, "assistant": 3}


class CharacterTokenizer:
    """A chat template of one token per character, for ``EngineChat.render``.

    Each message is its role's token (``ROLES``) and the code point of each character. A generation prompt adds the
    assistant's token, and with ``enable_thinking`` False an empty think block of two tokens (4, 4) after it. A
    prefill (``continue_final_message``) adds nothing after its last message.
    """

    def apply_chat_template(
        self, messages, *, tokenize, return_dict, add_generation_prompt, continue_final_message, enable_thinking=True
    ) -> list[int]:
        tokens = [token for message in messages for token in (ROLES[message["role"]], *map(ord, message["content"]))]
        if add_generation_prompt:
            tokens += [ROLES["assistant"]] if enable_thinking else [ROLES["assistant"], 4, 4]
        return tokens


class CharacterChat(EngineChat):
    """An engine chat over ``CharacterTokenizer`` whose engines answer ``reply``, cut to the call's response limit.

    A cut reply finishes with ``length``, a whole one with ``stop``. ``bodies`` keeps each request that reached the
    engines, in order.
    """

    def __init__(self, reply: str, *, max_context_tokens: int | None) -> None:
        super().__init__(
            "http://router:3000",
            model_path="/models/m",
            timeout_s=10.0,
            runtime_load_id="slime:job",
            distribution=DISTRIBUTION,
            max_context_tokens=max_context_tokens,
        )
        self.tokenizer = CharacterTokenizer()
        self.reply = reply
        self.bodies: list[dict[str, Any]] = []

    def generate(self, body):
        self.bodies.append(body)
        text = self.reply[: body["sampling_params"]["max_new_tokens"]]
        pairs = [[-0.1, ord(character), None] for character in text]
        finish = "stop" if text == self.reply else "length"
        return 200, {"text": text, "meta_info": {"output_token_logprobs": pairs, "finish_reason": {"type": finish}}}


def post(agent: dict[str, Any], messages: list[dict[str, str]], **options: Any) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{agent['kwargs']['api_base']}/chat/completions",
        data=json.dumps({"model": "m", "messages": messages, "temperature": 0.7, **options}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


class AgentLab(TaskLab):
    """A Harbor lab fixture with a finite numeric verifier score, including zero, or None for no score.

    The model call count is a nonnegative integer. The run and build errors are strings, empty on success.
    A run with an error returns that message and empty rewards before calling the model.
    Otherwise it makes the configured number of calls and returns the score under ``reward``, or empty rewards
    when the score is None. An environment build records the task name and returns its configured error text.
    """

    def __init__(self, *, reward: float | None = 1.0, error: str = "", turns: int = 1, build_error: str = "") -> None:
        if reward is not None and (
            isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward)
        ):
            raise ValueError("the verifier reward must be a finite number or None")
        if type(turns) is not int or turns < 0:
            raise ValueError("the number of model calls must be a nonnegative integer")
        if not isinstance(error, str) or not isinstance(build_error, str):
            raise TypeError("the run and build errors must be strings")
        self.reward = reward
        self.error = error
        self.turns = turns
        self.build_error = build_error
        self.builds: list[str] = []
        self.runs = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.runs += 1
        if self.error:
            return RolloutRow(rewards={}, error=self.error)
        messages = [{"role": "user", "content": "first"}]
        for _ in range(self.turns):
            answer = post(agent, messages)
            messages += [answer["choices"][0]["message"], {"role": "user", "content": "next"}]
        return RolloutRow(rewards={"reward": self.reward} if self.reward is not None else {})

    async def build_environment(self, task_path, *, overrides) -> str:
        self.builds.append(task_path.name)
        return self.build_error


def source_of(tmp_path: Path, **harbor: Any) -> TaskJobSource:
    task = tmp_path / "tasks" / "add"
    task.mkdir(parents=True, exist_ok=True)
    (task / "task.toml").write_text('version = "1.0"\n')
    directory = tmp_path / "job"
    directory.mkdir(exist_ok=True)
    return TaskJobSource("job", "token", (("add", str(task)),), HarborSettings(**harbor), str(directory), 10.0, 0)


def run_one(session: HarborRolloutSession, source: TaskJobSource, group_index: int = 0) -> SampleFields:
    ((name, path),) = source.tasks
    return asyncio.run(session.run(name, Path(path), group_index))


@pytest.fixture
def sessions():
    """Makes sessions over ``Chat``, and closes them."""
    made: list[HarborRolloutSession] = []

    def make(source: TaskJobSource, lab: TaskLab, *, answer=(200, GENERATED), top_k: int = 0) -> HarborRolloutSession:
        chat = Chat(answer, topk_logprobs=top_k)
        session = HarborRolloutSession(source, chat=chat, model="/models/m", top_k=top_k, lab=lab)
        made.append(session)
        return session

    yield make
    for session in made:
        session.close()


class FakeSample:
    """The fields of Slime's ``Sample`` that a generate function reads and writes."""

    class Status(Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"

    def __init__(self, *, index: int = 5, group_index: int = 2, metadata: dict[str, Any] | None = None) -> None:
        self.index = index
        self.group_index = group_index
        self.metadata = metadata or {}
        self.status = FakeSample.Status.PENDING
        self.rollout_topk_token_ids = None
        self.rollout_topk_log_probs = None
        self.remove_sample = False


@pytest.mark.unit
def test_one_call_becomes_one_sample_with_the_verifiers_reward(tmp_path, sessions) -> None:
    source = source_of(tmp_path)
    fields = run_one(sessions(source, AgentLab(reward=0.5)), source)
    sample = FakeSample()
    apply_fields(sample, fields)
    assert sample.tokens == [1, 2, 3, 7, 8]
    assert (sample.response_length, sample.loss_mask, sample.rollout_log_probs) == (2, [1, 1], [-0.1, -0.2])
    assert (sample.reward, sample.status, sample.remove_sample) == (0.5, FakeSample.Status.COMPLETED, False)
    assert (sample.weight_versions, sample.response, sample.group_index) == (["3"], "done", 2)
    assert read_task_rollout_results(Path(source.job_directory)) == (
        TaskRolloutResult("token", "add", 0, 0.5, True, ""),
    )


@pytest.mark.unit
def test_several_calls_become_one_sample_whose_later_prompt_tokens_are_masked(tmp_path, sessions) -> None:
    source = source_of(tmp_path)
    fields = run_one(sessions(source, AgentLab(turns=2)), source)
    # The first prompt is the prompt. The second call's new prompt token, 9, is a response token with mask 0.
    assert fields.tokens == (1, 2, 3, 7, 8, 9, 7, 8)
    assert fields.response_length == 5
    assert fields.loss_mask == (1, 1, 0, 1, 1)
    assert fields.rollout_log_probs == (-0.1, -0.2, 0.0, -0.1, -0.2)
    assert fields.weight_versions == ("3", "3")


@pytest.mark.unit
def test_a_last_call_at_its_token_limit_truncates_the_sample(tmp_path, sessions) -> None:
    source = source_of(tmp_path)
    assert run_one(sessions(source, AgentLab(), answer=(200, LIMITED)), source).status == "truncated"


@pytest.mark.unit
def test_score_centering_gets_a_head_per_response_token_with_a_uniform_head_where_masked(tmp_path, sessions) -> None:
    heads = [[[-0.1, 7, None], [-2.5, 9, None]], [[-0.2, 8, None], [-1.9, 7, None]]]
    answer = {"text": "done", "meta_info": {**GENERATED["meta_info"], "output_top_logprobs": heads}}
    source = source_of(tmp_path)
    fields = run_one(sessions(source, AgentLab(turns=2), answer=(200, answer), top_k=2), source)
    assert fields.topk_token_ids == ((7, 9), (8, 7), (0, 1), (7, 9), (8, 7))
    assert fields.topk_log_probs[2] == pytest.approx((-0.6931471, -0.6931471))
    assert fields.topk_log_probs[0] == (-0.1, -2.5)
    # A removed sample has a head too: Slime validates the heads of every sample.
    removed = removed_fields("failed", 2)
    assert removed.topk_token_ids == ((0, 1),) and len(removed.topk_log_probs) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("lab", "answer", "reward", "error"),
    [
        (AgentLab(reward=None), (200, GENERATED), None, "no finite primary reward"),
        (AgentLab(error="the sandbox did not start"), (200, GENERATED), None, "the sandbox did not start"),
        # The verifier scored the rollout, but the agent made no call: the sample cannot train, and the reward reports.
        (AgentLab(reward=1.0, turns=0), (200, GENERATED), 1.0, "no model call"),
        (
            AgentLab(reward=0.0),
            (200, {**GENERATED, "meta_info": {**GENERATED["meta_info"], "finish_reason": {"type": "abort"}}}),
            None,
            "abort",
        ),
        # An agent that gives up when the engines fail.
        (AgentLab(), (500, "no engine"), None, "HTTPError 500"),
    ],
)
def test_a_failed_rollout_is_a_removed_sample_outside_its_prompt_group(
    tmp_path, sessions, lab, answer, reward, error
) -> None:
    source = source_of(tmp_path)
    fields = run_one(sessions(source, lab, answer=answer), source)
    sample = FakeSample(index=5, group_index=2)
    apply_fields(sample, fields)
    assert sample.remove_sample and sample.status == FakeSample.Status.ABORTED
    assert (sample.tokens, sample.response_length, sample.loss_mask, sample.reward) == ([0, 0], 1, [0], 0.0)
    # Slime keys a group's mean and deviation by group_index: this index of its own leaves the group's statistics.
    assert sample.group_index == -6
    assert error in sample.metadata["abort_reason"]
    (result,) = read_task_rollout_results(Path(source.job_directory))
    assert (result.reward, result.assembled) == (reward, False)


@pytest.mark.parametrize(("settings", "rewards"), [({}, []), ({"verifier_timeout_reward": 0.0}, [0.0])])
def test_a_verifier_timeout_reports_only_an_explicit_score(tmp_path, sessions, settings, rewards) -> None:
    trial = tmp_path / "trial"
    trial.mkdir()
    (trial / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "VerifierTimeoutError"}}))

    class TimedOutLab(AgentLab):
        """Call the model and return the trial whose verifier timed out."""

        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            post(agent, [{"role": "user", "content": "first"}])
            return RolloutRow(rewards={}, error="verifier timed out", trial_uri=trial.as_uri())

    source = source_of(tmp_path, **settings)
    fields = run_one(sessions(source, TimedOutLab()), source)
    (result,) = read_task_rollout_results(Path(source.job_directory))
    assert fields.remove_sample == (not rewards)
    assert task_job_metrics([result.task], [result])["rollout_rewards"][result.task] == rewards


class RaisingLab(AgentLab):
    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        raise RuntimeError("the Modal client failed")


@pytest.mark.unit
def test_a_rollout_that_raises_stops_only_itself(tmp_path, sessions) -> None:
    source = source_of(tmp_path)
    fields = run_one(sessions(source, RaisingLab()), source)
    assert fields.remove_sample and "the Modal client failed" in fields.error


@pytest.mark.unit
def test_read_task_rollout_results_since_reads_only_appended_lines(tmp_path) -> None:
    from reef.train.slime_backend.rollout_state import TASK_ROLLOUTS_FILE

    results, offset = read_task_rollout_results_since(tmp_path, 0)
    assert results == () and offset == 0

    path = tmp_path / TASK_ROLLOUTS_FILE
    first = TaskRolloutResult("t", "task-0", 0, 1.0, True, "")
    second = TaskRolloutResult("t", "task-1", 0, 0.0, False, "boom")
    third = TaskRolloutResult("t", "task-2", 1, 0.5, True, "")
    path.write_text(
        json.dumps(first.__dict__) + "\n" + json.dumps(second.__dict__) + "\n",
        encoding="utf-8",
    )
    batch_one, offset = read_task_rollout_results_since(tmp_path, offset)
    assert batch_one == (first, second)

    empty, offset_again = read_task_rollout_results_since(tmp_path, offset)
    assert empty == () and offset_again == offset

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(third.__dict__) + "\n")
    batch_two, offset_end = read_task_rollout_results_since(tmp_path, offset)
    assert batch_two == (third,)
    assert offset_end == path.stat().st_size
    assert batch_one + batch_two == read_task_rollout_results(tmp_path)


class ForkLab(AgentLab):
    """The second call's prompt rewrites the first prompt, so the calls are no one linear rollout."""

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        post(agent, [{"role": "user", "content": "first"}])
        post(agent, [{"role": "system", "content": "s"}, {"role": "user", "content": "other"}])
        return RolloutRow(rewards={"reward": 1.0})


class ForkChat(Chat):
    def render(self, messages, template_kwargs):
        return [1, 2, 3] if len(messages) == 1 else [40, 41, 42]


@pytest.mark.unit
def test_calls_that_do_not_assemble_are_a_removed_sample(tmp_path) -> None:
    source = source_of(tmp_path, scaffold_tolerance=0)
    session = HarborRolloutSession(source, chat=ForkChat((200, GENERATED)), model="/models/m", top_k=0, lab=ForkLab())
    try:
        fields = run_one(session, source)
    finally:
        session.close()
    assert fields.remove_sample and "do not assemble" in fields.error
    (result,) = read_task_rollout_results(Path(source.job_directory))
    assert (result.reward, result.assembled) == (1.0, False)


class TerminusLab(AgentLab):
    """An agent like Slime's training agent, Terminus 2 without summarization, with the verifier's ``reward``.

    It sends the task, then each reply and a next message: ``shorter`` after a cut reply (Terminus 2 asks for a
    shorter answer then), else ``next``. When the chat refuses a prompt that fills the context, its run ends and the
    verifier scores it. Another refusal fails the run, and a run whose context does not fill in ``turns`` calls ends
    without a score.
    """

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.runs += 1
        messages = [{"role": "user", "content": "task"}]
        for _ in range(self.turns):
            try:
                choice = post(agent, messages)["choices"][0]
            except urllib.error.HTTPError as error:
                if error.code != 400 or "context_length_exceeded" not in error.read().decode():
                    raise
                return RolloutRow(rewards={"reward": self.reward})
            note = "shorter" if choice["finish_reason"] == "length" else "next"
            messages += [choice["message"], {"role": "user", "content": note}]
        return RolloutRow(rewards={}, error="the context never filled")


def run_with_character_chat(tmp_path: Path, chat: CharacterChat, reward: float) -> SampleFields:
    """One rollout of ``TerminusLab`` with the verifier's ``reward``, whose calls ``chat`` answers."""
    source = source_of(tmp_path)
    lab = TerminusLab(reward=reward, turns=10)
    session = HarborRolloutSession(source, chat=chat, model="/models/m", top_k=0, lab=lab)
    try:
        return run_one(session, source)
    finally:
        session.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reply", "context", "reply_limits", "trained"),
    [
        # Prompts of 6, 14 and 22 tokens leave 24, 16 and 8 for "ok"; the fourth, of 30 tokens, fills the context.
        ("ok", 30, [24, 16, 8], 6),
        # The second reply is cut to the 6 tokens left, and the agent sends it back with a request to answer shorter.
        # That prompt is longer than the context, so the resend ends the rollout instead of making another call.
        ("abcdefgh", 26, [20, 6], 14),
    ],
)
def test_a_full_context_ends_the_rollout_with_its_scored_calls_as_a_truncated_sample(
    tmp_path, reply, context, reply_limits, trained
) -> None:
    chat = CharacterChat(reply, max_context_tokens=context)
    fields = run_with_character_chat(tmp_path, chat, 0.75)
    # Each call's reply fits the context with its prompt, and the prompt that fills it reaches no engine.
    assert [body["sampling_params"]["max_new_tokens"] for body in chat.bodies] == reply_limits
    assert all(len(body["input_ids"]) + body["sampling_params"]["max_new_tokens"] == context for body in chat.bodies)
    # The sample is the linear history of the answered calls: the engines' tokens train, the agent's notes do not.
    assert not fields.remove_sample and (fields.reward, fields.status) == (0.75, "truncated")
    assert fields.tokens[:6] == (ROLES["user"], *map(ord, "task"), ROLES["assistant"])
    assert len(fields.tokens) <= context and sum(fields.loss_mask) == trained
    assert set(zip(fields.loss_mask, fields.rollout_log_probs, strict=True)) == {(1, -0.1), (0, 0.0)}
    (result,) = read_task_rollout_results(tmp_path / "job")
    assert result == TaskRolloutResult("token", "add", 0, 0.75, True, "")


@pytest.mark.unit
def test_a_first_prompt_that_fills_the_context_trains_no_token(tmp_path) -> None:
    chat = CharacterChat("ok", max_context_tokens=6)
    fields = run_with_character_chat(tmp_path, chat, 1.0)
    assert chat.bodies == []
    assert fields.remove_sample and not any(fields.loss_mask) and "context_length_exceeded" in fields.error
    # The verifier's score is reported, but no call was answered, so nothing trains.
    (result,) = read_task_rollout_results(tmp_path / "job")
    assert (result.reward, result.assembled) == (1.0, False)


class AgentRecordingLab(AgentLab):
    """An ``AgentLab`` that keeps the bound Harbor agent config of each rollout in ``agents``."""

    def __init__(self) -> None:
        super().__init__()
        self.agents: list[Mapping[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.agents.append(agent)
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.unit
def test_a_job_without_an_agent_runs_terminus_2_that_ends_at_a_full_context_and_a_named_agent_runs_as_named(
    tmp_path, sessions
) -> None:
    default, named = AgentRecordingLab(), AgentRecordingLab()
    default_source = source_of(tmp_path / "default")
    run_one(sessions(default_source, default), default_source)
    agent = {"name": "pi", "model_name": "openai/{model}", "kwargs": {"api_base": "{base_url}/v1"}}
    named_source = source_of(tmp_path / "named", agent=agent)
    run_one(sessions(named_source, named), named_source)
    assert len(default.agents) == len(named.agents) == 1
    default_agent = default.agents[0]
    named_agent = named.agents[0]
    # Without summarization, a full context raises Harbor's context error, which the agent's run turns into its end.
    assert "name" not in default_agent and default_agent["kwargs"]["enable_summarize"] is False
    assert default_agent["model_name"] == "openai//models/m"
    # The class is the harness's own, so training imports no part of the task generator.
    agent_class = import_class(default_agent["import_path"])
    assert agent_class is ContextEndedTerminus2 and issubclass(agent_class, Terminus2)
    # A named agent keeps its own configuration, and with it its own handling of a full context.
    assert named_agent["name"] == "pi" and named_agent["kwargs"].keys() == {"api_base"}


class BlockingLab(AgentLab):
    """An agent that blocks its event loop until ``release``, and records how many rollouts ran at once."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()
        self.two_running = threading.Event()
        self.three_running = threading.Event()
        self.release = threading.Event()
        self.running = 0
        self.most = 0
        self.all_released = True

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
            if self.running == 2:
                self.two_running.set()
            elif self.running == 3:
                self.three_running.set()
        released = self.release.wait(5)
        with self.lock:
            self.all_released = self.all_released and released
            self.running -= 1
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.unit
def test_a_blocking_agent_leaves_slimes_loop_free_and_concurrency_bounds_the_rollouts(tmp_path, sessions) -> None:
    source = source_of(tmp_path, concurrency=2)
    lab = BlockingLab()
    session = sessions(source, lab)
    ((name, path),) = source.tasks

    async def scenario() -> None:
        rollouts = [asyncio.create_task(session.run(name, Path(path), index)) for index in range(5)]
        # The loop goes on while two agents block, and it alone releases them.
        assert await asyncio.to_thread(lab.two_running.wait, 5)
        # Without a bound, a third rollout starts while the first two block.
        assert not await asyncio.to_thread(lab.three_running.wait, 0.2)
        lab.release.set()
        await asyncio.gather(*rollouts)

    asyncio.run(scenario())
    # A wait that ended by itself would hide a loop that the agents blocked.
    assert lab.all_released
    assert lab.most == 2 and lab.runs == 5


class HangingLab(AgentLab):
    """A rollout that waits until it is cancelled, and then needs time to clean up."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.cleaned = threading.Event()

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            self.cleaned.set()
        return RolloutRow(rewards={"reward": 1.0})


@pytest.mark.unit
def test_cancelling_a_rollout_cancels_its_own_loop_and_waits_for_its_cleanup(tmp_path, sessions) -> None:
    source = source_of(tmp_path)
    lab = HangingLab()
    session = sessions(source, lab)
    ((name, path),) = source.tasks

    async def scenario() -> None:
        running = asyncio.create_task(session.run(name, Path(path), 0))
        assert await asyncio.to_thread(lab.started.wait, 5)
        # Slime's abort cancels the task of a request-abortable generate function.
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(scenario())
    assert lab.cleaned.is_set()
    # An aborted rollout is no result: Slime drops its group.
    assert read_task_rollout_results(Path(source.job_directory)) == ()


@pytest.mark.unit
def test_slime_cancels_this_generate_function_on_abort() -> None:
    assert generate_task_rollout.abort_mode == "request"
    assert GENERATE_FUNCTION_PATH.rpartition(".") == (slime_rollouts.__name__, ".", "generate_task_rollout")


@pytest.mark.unit
def test_a_remote_environment_builds_once_for_the_tasks_rollouts(tmp_path, sessions) -> None:
    source = source_of(tmp_path, sandbox="modal", concurrency=2)
    lab = AgentLab()
    session = sessions(source, lab)
    ((name, path),) = source.tasks

    async def scenario() -> None:
        await asyncio.gather(*(session.run(name, Path(path), index) for index in range(3)))

    asyncio.run(scenario())
    assert lab.builds == ["add"] and lab.runs == 3


@pytest.mark.unit
def test_a_failed_build_removes_the_tasks_samples_after_a_second_try(tmp_path, sessions) -> None:
    source = source_of(tmp_path, sandbox="e2b")
    lab = AgentLab(build_error="no template")
    session = sessions(source, lab)
    ((name, path),) = source.tasks

    async def scenario() -> None:
        async def group(index: int) -> list[SampleFields]:
            return await asyncio.gather(*(session.run(name, Path(path), index) for _ in range(2)))

        failed = await group(0)
        assert all(fields.remove_sample and "did not start: no template" in fields.error for fields in failed)
        assert lab.builds == ["add", "add"] and lab.runs == 0
        lab.build_error = ""
        assert all(fields.remove_sample for fields in await group(0))
        assert not any(fields.remove_sample for fields in await group(1))
        assert not any(fields.remove_sample for fields in await group(2))

    asyncio.run(scenario())
    assert lab.builds == ["add", "add", "add"] and lab.runs == 4


@pytest.mark.unit
def test_a_later_group_rebuilds_after_a_cancelled_build(tmp_path, sessions) -> None:
    source = source_of(tmp_path, sandbox="e2b")
    lab = AgentLab()
    session = sessions(source, lab)
    ((name, path),) = source.tasks

    async def scenario() -> SampleFields:
        cancelled = asyncio.get_running_loop().create_future()
        cancelled.cancel()
        session.builds[Path(path)] = (0, cancelled)
        return await session.run(name, Path(path), 1)

    fields = asyncio.run(scenario())
    assert not fields.remove_sample
    assert lab.builds == ["add"] and lab.runs == 1


class EnvironmentLab(AgentLab):
    """An ``AgentLab`` that keeps the Harbor environment config of each rollout in ``environments``."""

    def __init__(self) -> None:
        super().__init__()
        self.environments: list[dict[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.environments.append(overrides["environment"])
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.unit
@pytest.mark.parametrize("listed", [True, False])
def test_rollouts_of_a_task_with_prepared_images_start_with_no_build_first(
    tmp_path, sessions, monkeypatch, listed
) -> None:
    source = source_of(tmp_path, sandbox="e2b", concurrency=2)
    ((name, path),) = source.tasks
    image = {
        "directory": "environment",
        "source_image": None,
        "image": "registry.example/tasks/add@sha256:" + "b" * 64,
        "template_id": None,
        "start": None,
        "ready": None,
    }
    images_file = tmp_path / "task-images.json"
    images_file.write_text(json.dumps({path if listed else str(tmp_path / "other" / "add"): [image]}))
    monkeypatch.setenv("REEF_TASK_IMAGES", str(images_file))
    lab = EnvironmentLab()
    session = sessions(source, lab)

    async def scenario() -> list[SampleFields]:
        return list(await asyncio.gather(*(session.run(name, Path(path), index) for index in range(3))))

    results = asyncio.run(scenario())
    # The image is ready to start: the rollouts of the task, also three at once, make no extra start before theirs.
    assert lab.builds == []
    if listed:
        assert lab.runs == 3 and not any(fields.remove_sample for fields in results)
        assert [environment["kwargs"]["prepared_images"] for environment in lab.environments] == [[image]] * 3
    else:
        # A task that the deployment's file does not list runs no rollout.
        assert lab.runs == 0 and all("list no task at" in fields.error for fields in results)


class Args(SimpleNamespace):
    """Build the Slime options that task admission reads.

    The defaults describe a valid task job. ``global_batch_size`` counts trials per optimizer step.
    A valid size is a positive integer that divides ``rollout_batch_size * n_samples_per_prompt``.
    ``overrides`` replaces defaults without validation so rejection tests can construct invalid options.
    """

    def __init__(self, **overrides: Any) -> None:
        values = {
            "loss_family": "slime",
            "advantage_estimator": "grpo",
            "rewards_normalization": True,
            "n_samples_per_prompt": 2,
            "rollout_batch_size": 4,
            "global_batch_size": 4,
            "over_sampling_batch_size": 4,
            "group_rm": False,
            "reward_key": None,
            "custom_generate_function_path": None,
            "data_source_path": "reef.train.slime_backend.dataset_source.ReefDatasetSource",
            "rollout_function_path": "slime.rollout.sglang_rollout.generate_rollout",
            "partial_rollout": False,
            "dynamic_sampling_filter_path": None,
            "rollout_top_p": 1.0,
            "use_rollout_routing_replay": False,
            "use_score_centering": False,
            "score_centering_top_k": 2,
        }
        super().__init__(**{**values, **overrides})


@pytest.mark.unit
def test_the_options_of_a_task_job_that_work_pass() -> None:
    check_task_job_options(Args())
    check_task_job_options(Args(over_sampling_batch_size=None, data_source_path=None))
    # Without a group baseline, one rollout per task can train.
    check_task_job_options(Args(n_samples_per_prompt=1, advantage_estimator="ppo"))
    check_task_job_options(Args(n_samples_per_prompt=1, rewards_normalization=False))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"loss_family": "sft"}, "'slime' loss family"),
        ({"group_rm": True}, "--group-rm"),
        ({"reward_key": "score"}, "--reward-key"),
        ({"custom_generate_function_path": "my.generate"}, "--custom-generate-function-path"),
        ({"data_source_path": "my.Source"}, "--data-source-path"),
        ({"rollout_function_path": "my.rollout"}, "--rollout-function-path"),
        ({"partial_rollout": True}, "--partial-rollout"),
        ({"over_sampling_batch_size": 8}, "--over-sampling-batch-size"),
        ({"dynamic_sampling_filter_path": "my.filter"}, "--dynamic-sampling-filter-path"),
        ({"rollout_top_p": 0.9}, "--rollout-top-p"),
        ({"use_rollout_routing_replay": True}, "--use-rollout-routing-replay"),
        ({"n_samples_per_prompt": 1}, "--n-samples-per-prompt of at least 2"),
    ],
)
def test_an_option_that_cannot_work_is_refused(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_task_job_options(Args(**overrides))


def result(group_index: int, *, assembled: bool = True) -> TaskRolloutResult:
    return TaskRolloutResult("t", "add", group_index, 1.0, assembled, "" if assembled else "failed")


@pytest.mark.unit
def test_a_rollout_trains_only_when_a_group_has_enough_samples() -> None:
    check_rollout_can_train([result(0), result(0), result(1, assembled=False)], group_size=2)
    check_rollout_can_train([result(0)], group_size=1)
    for results in ([result(0), result(1)], [result(0, assembled=False)], []):
        with pytest.raises(RuntimeError, match="no prompt group has 2 samples"):
            check_rollout_can_train(results, group_size=2)


@pytest.mark.unit
def test_the_jobs_metrics_report_each_tasks_rewards_and_the_removed_rollouts() -> None:
    results = [
        TaskRolloutResult("t", "add", 0, 1.0, True, ""),
        TaskRolloutResult("t", "add", 0, 0.5, False, "no assembly"),
        TaskRolloutResult("t", "add", 0, None, False, "no sandbox"),
        TaskRolloutResult("t", "sort", 1, None, False, "quota", "provider_credit"),
        TaskRolloutResult("t", "sort", 1, None, False, "timeout", "verifier_failed"),
        TaskRolloutResult("t", "sort", 1, None, False, "no quota", "provider_credit"),
    ]
    metrics = task_job_metrics(["add", "sort"], results)
    assert metrics == {
        "rollout_rewards": {"add": [1.0, 0.5], "sort": []},
        "rollout_samples": 1,
        "removed_rollouts": 5,
        "failed_rollouts": 4,
        "failed_by_cause": {"harness_error": 1, "provider_credit": 2, "verifier_failed": 1},
        "scored_share": 2 / 6,
    }
    assert list(metrics["failed_by_cause"]) == ["harness_error", "provider_credit", "verifier_failed"]
    # A job whose rollouts did not end has no share and no causes.
    empty = task_job_metrics(["add"], [])
    assert empty["scored_share"] is None and empty["failed_by_cause"] == {}


@pytest.mark.unit
def test_the_rollout_reader_skips_only_a_last_row_without_its_newline(tmp_path: Path) -> None:
    """A driver that ended during a write leaves such a row. Any other row must be a rollout."""
    row = {"token": "t", "task": "add", "group_index": 0, "reward": 1.0, "assembled": True, "error": ""}
    path = tmp_path / TASK_ROLLOUTS_FILE
    path.write_text(json.dumps(row) + '\n{"token": "t", "ta')
    (result,) = read_task_rollout_results(tmp_path)
    assert result.task == "add"
    for damaged in ('{"token": "t", "ta\n', "null\n"):
        path.write_text(json.dumps(row) + "\n" + damaged)
        with pytest.raises(ValueError):
            read_task_rollout_results(tmp_path)


@pytest.mark.unit
def test_the_repair_does_not_write_a_file_whose_last_row_is_complete(tmp_path: Path) -> None:
    """The session of an earlier Reef appends without the lock, so a truncation could remove its new row."""
    path = tmp_path / TASK_ROLLOUTS_FILE
    path.write_text('{"task": "a"}\n', encoding="utf-8")
    os.utime(path, ns=(1, 1))

    remove_unfinished_rollout_row(tmp_path)

    assert path.stat().st_mtime_ns == 1


def test_the_repair_of_a_torn_row_keeps_a_row_that_a_surviving_session_appends(tmp_path: Path) -> None:
    """The rollout manager can outlive a driver and still append rows while the next driver repairs the file."""
    row = {"token": "t", "task": "add", "group_index": 0, "reward": 1.0, "assembled": True, "error": ""}
    path = tmp_path / TASK_ROLLOUTS_FILE
    path.write_text(json.dumps(row) + "\n")
    with path.open("a", encoding="utf-8") as writer:
        # The lock that ``append_rollout_row`` takes for each row.
        fcntl.flock(writer, fcntl.LOCK_EX)
        repair = threading.Thread(target=remove_unfinished_rollout_row, args=(tmp_path,))
        repair.start()
        repair.join(timeout=0.2)
        assert repair.is_alive()
        writer.write(json.dumps({**row, "group_index": 1}) + "\n")
    repair.join(timeout=10)
    assert [result.group_index for result in read_task_rollout_results(tmp_path)] == [0, 1]


@pytest.mark.unit
def test_read_task_rollout_results_accepts_lines_without_cause(tmp_path: Path) -> None:
    legacy_line = {
        "token": "t",
        "task": "add",
        "group_index": 0,
        "reward": None,
        "assembled": False,
        "error": "legacy failure",
    }
    modern_line = {**legacy_line, "error": "no credit", "cause": "provider_credit"}
    # A later Reef can name a cause that this one does not know: it reads as the other failures.
    later_line = {**legacy_line, "error": "a later cause", "cause": "a_cause_of_a_later_reef"}
    (tmp_path / TASK_ROLLOUTS_FILE).write_text(
        "".join(json.dumps(line) + "\n" for line in (legacy_line, modern_line, later_line)),
        encoding="utf-8",
    )
    assert read_task_rollout_results(tmp_path) == (
        TaskRolloutResult("t", "add", 0, None, False, "legacy failure", None),
        TaskRolloutResult("t", "add", 0, None, False, "no credit", "provider_credit"),
        TaskRolloutResult("t", "add", 0, None, False, "a later cause", OTHER_FAILURE_CAUSE),
    )
    for malformed in ("", 123, ["x"], {"k": "v"}):
        (tmp_path / TASK_ROLLOUTS_FILE).write_text(
            json.dumps({**later_line, "cause": malformed}) + "\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="cause must be one of"):
            read_task_rollout_results(tmp_path)


@pytest.mark.unit
def test_check_rollout_failure_rate_raises_with_non_training_metrics() -> None:
    results = [
        TaskRolloutResult("t", "add", 0, 1.0, True, ""),
        TaskRolloutResult("t", "add", 0, None, False, "no credit", "provider_credit"),
        TaskRolloutResult("t", "sort", 1, None, False, "verifier timeout", "verifier_failed"),
    ]
    check_rollout_failure_rate(results, max_failed_fraction=None, task_names=["add", "sort"])
    check_rollout_failure_rate([], max_failed_fraction=0.1, task_names=["add", "sort"])
    check_rollout_failure_rate(results, max_failed_fraction=2 / 3, task_names=["add", "sort"])
    with pytest.raises(TooManyRolloutsFailedError, match="2 of 3") as caught:
        check_rollout_failure_rate(results, max_failed_fraction=0.5, task_names=["add", "sort"])
    metrics = caught.value.metrics
    assert metrics == {
        "rollout_rewards": {"add": [1.0], "sort": []},
        "removed_rollouts": 2,
        "failed_rollouts": 2,
        "failed_by_cause": {"provider_credit": 1, "verifier_failed": 1},
        "scored_share": 1 / 3,
    }
    assert not (metrics.keys() & TooManyRolloutsFailedError.TRAINING_METRICS)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("result_fields", "message"),
    [
        (("t", "add", 0, None, True, ""), "has a reward"),
        (("t", "add", 0, 1.0, True, "failed"), "has a reward"),
        (("t", "add", 0, 1.0, True, "", "verifier_failed"), "no failure cause"),
        (("t", "add", 0, 1.0, False, ""), "needs its error"),
        (("t", "add", 0, None, False, "boom", "unknown_cause"), "cause must be one of"),
    ],
)
def test_a_result_that_contradicts_itself_is_refused(result_fields: tuple[Any, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TaskRolloutResult(*result_fields)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "expected_cause"),
    [
        (402, "provider_credit"),
        (401, "provider_access"),
        (403, "provider_access"),
        (429, "provider_throttled"),
        (500, "provider_unavailable"),
    ],
)
def test_session_records_failure_cause_for_provider_http_errors(
    tmp_path: Path, sessions, status: int, expected_cause: str
) -> None:
    class CatchingHttpLab(AgentLab):
        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            try:
                post(agent, [{"role": "user", "content": "first"}])
            except urllib.error.HTTPError as error:
                return RolloutRow(rewards={}, error=f"HTTP {error.code}")
            return RolloutRow(rewards={"reward": 1.0})

    source = source_of(tmp_path)
    run_one(sessions(source, CatchingHttpLab(), answer=(status, "error")), source)
    (recorded,) = read_task_rollout_results(Path(source.job_directory))
    assert recorded.reward is None and recorded.cause == expected_cause


@pytest.mark.unit
def test_session_records_failure_cause_for_verifier_and_sandbox_failures(tmp_path: Path, sessions) -> None:
    source = source_of(tmp_path)
    run_one(sessions(source, AgentLab(reward=None)), source)
    (no_reward,) = read_task_rollout_results(Path(source.job_directory))
    assert no_reward.reward is None and no_reward.cause == "verifier_failed"

    scored_unreadable_source = source_of(tmp_path / "scored")
    run_one(sessions(scored_unreadable_source, AgentLab(reward=1.0, turns=0)), scored_unreadable_source)
    (scored_unreadable,) = read_task_rollout_results(Path(scored_unreadable_source.job_directory))
    assert scored_unreadable.reward == 1.0 and not scored_unreadable.assembled and scored_unreadable.cause is None

    class CapacityLab(AgentLab):
        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            raise SandboxCapacityError("no capacity")

    capacity_source = source_of(tmp_path / "capacity")
    run_one(sessions(capacity_source, CapacityLab()), capacity_source)
    (capacity_result,) = read_task_rollout_results(Path(capacity_source.job_directory))
    assert capacity_result.reward is None and capacity_result.cause == "sandbox_capacity"

    sandbox_trial = tmp_path / "sandbox-trial"
    sandbox_trial.mkdir()
    (sandbox_trial / "result.json").write_text(
        json.dumps({"exception_info": {"exception_type": "SandboxBuildFailedError"}})
    )

    class BuildErrorLab(AgentLab):
        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            return RolloutRow(rewards={}, error="build failed", trial_uri=sandbox_trial.as_uri())

    build_source = source_of(tmp_path / "build")
    run_one(sessions(build_source, BuildErrorLab()), build_source)
    (build_result,) = read_task_rollout_results(Path(build_source.job_directory))
    assert build_result.reward is None and build_result.cause == "sandbox_start_failed"

    class RaisingCapacityBuildLab(AgentLab):
        async def build_environment(self, task_path, *, overrides) -> str:
            raise SandboxCapacityError("no build capacity")

    build_capacity_source = source_of(tmp_path / "build-capacity", sandbox="modal")
    build_capacity_session = sessions(build_capacity_source, RaisingCapacityBuildLab())
    run_one(build_capacity_session, build_capacity_source)
    (build_capacity_result,) = read_task_rollout_results(Path(build_capacity_source.job_directory))
    assert build_capacity_result.reward is None and build_capacity_result.cause == "sandbox_capacity"

    raw_line = json.loads((Path(build_capacity_source.job_directory) / TASK_ROLLOUTS_FILE).read_text().splitlines()[0])
    assert raw_line["cause"] == "sandbox_capacity"
    scored_line = json.loads(
        (Path(scored_unreadable_source.job_directory) / TASK_ROLLOUTS_FILE).read_text().splitlines()[0]
    )
    assert "cause" not in scored_line


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["malformed_json", "missing_key", "invalid_exception_shape", "os_error"])
def test_training_rollout_failure_cause_ignores_unreadable_or_malformed_result_json(
    tmp_path: Path, monkeypatch, failure: str
) -> None:
    trial = tmp_path / "trial"
    trial.mkdir()
    if failure == "malformed_json":
        (trial / "result.json").write_text("{not json", encoding="utf-8")
    elif failure == "missing_key":
        (trial / "result.json").write_text("{}", encoding="utf-8")
    elif failure == "invalid_exception_shape":
        (trial / "result.json").write_text('{"exception_info": []}', encoding="utf-8")
    else:

        def raise_os_error(trial_uri: str | None) -> str | None:
            raise PermissionError(f"{trial_uri} unreadable")

        monkeypatch.setattr(slime_rollouts, "trial_exception_type", raise_os_error)

    def rollout(error: str) -> TaskRollout:
        return TaskRollout(
            task_path=tmp_path / "task",
            name="add",
            rollout_id="r0",
            reward=None,
            rewards={},
            error=error,
            receipts=(),
            failed_calls=0,
            report_agent_record_ids=(),
            trial_uri=trial.as_uri(),
        )

    assert training_rollout_failure_cause(rollout(NO_VERIFIER_REWARD_ERROR)) == "verifier_failed"
    assert training_rollout_failure_cause(rollout("trial crashed")) == OTHER_FAILURE_CAUSE


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"response_length": 0, "loss_mask": (), "rollout_log_probs": ()}, "at least one response token"),
        ({"tokens": (7, 8)}, "at least one response token"),
        ({"loss_mask": (1,)}, "one mask entry"),
        ({"rollout_log_probs": (-0.1,)}, "one mask entry"),
        ({"status": "pending"}, "terminal statuses"),
        ({"remove_sample": True}, "if and only if"),
        ({"status": "aborted", "remove_sample": True}, "no trained token"),
        ({"topk_token_ids": ((1,), (2,))}, "both sampler heads"),
    ],
)
def test_sample_fields_that_slime_could_not_train_are_refused(overrides: dict[str, Any], message: str) -> None:
    fields: dict[str, Any] = {
        "tokens": (1, 7, 8),
        "response_length": 2,
        "loss_mask": (1, 1),
        "rollout_log_probs": (-0.1, -0.2),
        "reward": 1.0,
        "status": "completed",
        "remove_sample": False,
    }
    with pytest.raises(ValueError, match=message):
        SampleFields(**{**fields, **overrides})


@pytest.mark.unit
def test_the_job_record_reads_back(tmp_path) -> None:
    source = source_of(
        tmp_path,
        sandbox="modal",
        concurrency=3,
        agent={"name": "pi"},
        verifier_timeout_reward=None,
        max_failed_fraction=0.5,
    )
    recorded = source.to_record()
    assert recorded["harbor"]["max_failed_fraction"] == 0.5
    assert TaskJobSource.from_record(json.loads(json.dumps(recorded))) == source
    unset_source = source_of(tmp_path / "unset", sandbox="modal", concurrency=3)
    unset_record = unset_source.to_record()
    assert "max_failed_fraction" not in unset_record["harbor"]
    assert TaskJobSource.from_record(unset_record).harbor.max_failed_fraction is None
    with pytest.raises(ValueError, match="distinct names"):
        TaskJobSource("j", "t", (("a", "/a"), ("a", "/b")), HarborSettings(), "/job", 1.0, 0)
    with pytest.raises(ValueError, match="absolute"):
        TaskJobSource("j", "t", (("a", "a"),), HarborSettings(), "/job", 1.0, 0)


@pytest.mark.unit
@pytest.mark.parametrize("deadline", [None, 30.0])
def test_a_job_record_with_the_step_deadline_of_an_earlier_reef_reads_back(tmp_path, caplog, deadline) -> None:
    source = source_of(tmp_path, sandbox="modal")
    record = source.to_record()
    assert "step_deadline_seconds" not in record["harbor"]
    record["harbor"]["step_deadline_seconds"] = deadline
    # Slime never applied the deadline, so the running job goes on without it; a deadline that was set gives a warning.
    assert TaskJobSource.from_record(json.loads(json.dumps(record))) == source
    assert ("does not apply harbor.step_deadline_seconds" in caplog.text) == (deadline is not None)


@pytest.mark.unit
def test_task_prompts_shuffle_by_seed_and_epoch_only() -> None:
    prompts = TaskPrompts(list("abcdefgh"), seed=7)
    assert prompts.samples == list("abcdefgh") and len(prompts) == 8
    prompts.shuffle(3)
    third = list(prompts.samples)
    prompts.shuffle(0)
    other = TaskPrompts(list("abcdefgh"), seed=7)
    other.shuffle(3)
    # A resumed job shuffles to its epoch directly and sees the same order.
    assert other.samples == third and prompts.samples != third
    assert sorted(third) == list("abcdefgh")
    with pytest.raises(ValueError, match="at least one prompt"):
        TaskPrompts([], seed=7)


@pytest.mark.unit
def test_partial_rollout_record_and_cursor_state_round_trip_and_validation() -> None:
    record = PartialRolloutRecord(prompt_id="e0-c1", dataset_cursor=1, epoch=0, attempt=2, completed_turns=3)
    restored_record = PartialRolloutRecord.from_record(json.loads(json.dumps(record.to_record())))
    assert restored_record == record

    for bad_kwargs in (
        {"prompt_id": "  ", "dataset_cursor": 0, "epoch": 0},
        {"prompt_id": "p", "dataset_cursor": -1, "epoch": 0},
        {"prompt_id": "p", "dataset_cursor": True, "epoch": 0},
        {"prompt_id": "p", "dataset_cursor": 0, "epoch": -1},
        {"prompt_id": "p", "dataset_cursor": 0, "epoch": 0, "status": "unknown"},
    ):
        with pytest.raises(ValueError):
            PartialRolloutRecord(**bad_kwargs)  # type: ignore[arg-type]

    state = RolloutCursorState()
    with pytest.raises(ValueError, match="does not match position"):
        state.begin("e0-c1", dataset_cursor=0, epoch=0)
    with pytest.raises(ValueError, match="must start at cursor"):
        state.begin("e0-c1", dataset_cursor=1, epoch=0)
    state.begin("e0-c0", dataset_cursor=0, epoch=0)
    assert state.dataset_cursor == 1
    with pytest.raises(ValueError, match="already in progress"):
        state.begin("e0-c0", dataset_cursor=0, epoch=0)
    state.advance_turns("e0-c0", 2)
    with pytest.raises(ValueError, match="cannot decrease"):
        state.advance_turns("e0-c0", 1)

    round_tripped = RolloutCursorState.from_record(json.loads(json.dumps(state.to_record())))
    assert round_tripped.dataset_cursor == 1
    assert round_tripped.epoch == 0
    assert round_tripped.pending["e0-c0"].completed_turns == 2

    with pytest.raises(ValueError, match="does not match position"):
        RolloutCursorState.from_record(
            {
                "dataset_cursor": 2,
                "epoch": 0,
                "pending": [{"prompt_id": "e0-c0", "dataset_cursor": 1, "epoch": 0}],
            }
        )
    with pytest.raises(ValueError, match="must precede cursor"):
        RolloutCursorState.from_record(
            {
                "dataset_cursor": 1,
                "epoch": 0,
                "pending": [{"prompt_id": "e0-c1", "dataset_cursor": 1, "epoch": 0}],
            }
        )

    finished = round_tripped.finish("e0-c0", status="completed")
    assert finished is not None and finished.status == "completed"
    # Finishing again is idempotent.
    assert round_tripped.finish("e0-c0", status="aborted") is None


@pytest.mark.unit
def test_rollout_cursor_state_resumes_partials_before_advancing_and_rolls_epochs() -> None:
    prompts = TaskPrompts(list("abc"), seed=11)
    state = RolloutCursorState()

    batch1, resumed1 = state.next_batch(prompts, batch_size=2)
    assert resumed1 is False
    assert [prompt_id for prompt_id, _ in batch1] == ["e0-c0", "e0-c1"]
    assert (state.epoch, state.dataset_cursor) == (0, 2)

    # Complete the first prompt, leave the second incomplete, then serialize and resume.
    state.finish("e0-c0", status="completed")
    state.advance_turns("e0-c1", 4)
    resumed_state = RolloutCursorState.from_record(json.loads(json.dumps(state.to_record())))

    # Next batch re-emits e0-c1 first, then pulls e0-c2 without drifting or dropping prompts.
    prompts_copy = TaskPrompts(list("abc"), seed=11)
    batch2, resumed2 = resumed_state.next_batch(prompts_copy, batch_size=2)
    assert resumed2 is True
    assert batch2[0] == batch1[1]
    assert batch2[1][0] == "e0-c2"
    assert (resumed_state.epoch, resumed_state.dataset_cursor) == (0, 3)

    # Finish remaining epoch-0 items and verify deterministic epoch-1 rollover.
    resumed_state.finish("e0-c1", status="completed")
    resumed_state.finish("e0-c2", status="aborted")
    batch3, resumed3 = resumed_state.next_batch(prompts_copy, batch_size=2)
    assert resumed3 is False
    assert [prompt_id for prompt_id, _ in batch3] == ["e1-c0", "e1-c1"]
    expected = TaskPrompts(list("abc"), seed=11)
    expected.shuffle(1)
    assert [prompt for _, prompt in batch3] == expected.samples[:2]


@pytest.mark.unit
def test_the_generate_function_runs_the_recorded_jobs_session_and_refuses_an_older_driver(
    tmp_path, monkeypatch
) -> None:
    source = source_of(tmp_path, concurrency=2)
    override_task = tmp_path / "tasks" / "override"
    override_task.mkdir()
    (override_task / "task.toml").write_text('version = "1.0"\n')
    source = dataclasses.replace(source, tasks=(*source.tasks, ("override", str(override_task))))
    write_json(tmp_path / "save" / DATASET_FILE, source.to_record())
    made = []
    requests = []
    concurrent = threading.Barrier(2)

    class OptionLab(TaskLab):
        """Call the trial endpoint once with agent options and return reward 0.25.

        Wait for both trials. A successful local build returns an empty error.
        """

        async def build_environment(self, task_path, *, overrides) -> str:
            return ""

        async def run(self, task_path, agent, *, key, tags, overrides):
            concurrent.wait(timeout=5)
            options = {"chat_template_kwargs": {"enable_thinking": True}} if task_path == override_task else {}
            post(agent, [{"role": "user", "content": "hi"}], stop=["agent"], seed=99, max_tokens=8, **options)
            return RolloutRow(rewards={"reward": 0.25})

    class Session(HarborRolloutSession):
        def __init__(self, source, *, chat, model, top_k):
            made.append(chat)
            chat.tokenizer = SimpleNamespace(
                apply_chat_template=lambda messages, *, enable_thinking=True, **options: [1, 2, int(enable_thinking)]
            )

            def record(body):
                requests.append(body)
                return 200, GENERATED

            monkeypatch.setattr(chat, "generate", record)
            super().__init__(source, chat=chat, model=model, top_k=top_k, lab=OptionLab())

    monkeypatch.setattr(slime_rollouts, "HarborRolloutSession", Session)
    monkeypatch.setattr(slime_rollouts, "SESSIONS", {})
    args = SimpleNamespace(
        save_hf=str(tmp_path / "save" / "hf" / "{rollout_id}"),
        hf_checkpoint="/models/m",
        sglang_router_ip="10.0.0.1",
        sglang_router_port=3000,
        rollout_temperature=0.9,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_max_response_len=64,
        rollout_max_context_len=None,
        sglang_context_length=6,
        apply_chat_template_kwargs={"enable_thinking": False},
        use_score_centering=False,
        score_centering_top_k=2,
    )

    async def generate():
        trials = [
            generate_task_rollout(
                args,
                FakeSample(index=index, metadata={"task": name, "path": path, "token": "token"}),
                {"sampling_seed": index, "stop": [name], "stop_token_ids": [index], "max_new_tokens": 4},
            )
            for index, (name, path) in enumerate(source.tasks)
        ]
        return await asyncio.gather(*trials)

    samples = asyncio.run(generate())
    assert all(sample.reward == 0.25 and sample.status == FakeSample.Status.COMPLETED for sample in samples)
    assert made[0].router_url == "http://10.0.0.1:3000"
    assert sorted(requests, key=lambda request: request["sampling_params"]["sampling_seed"]) == [
        {
            "input_ids": [1, 2, index],
            "return_logprob": True,
            "sampling_params": {
                "temperature": 0.9,
                "top_p": 1.0,
                "top_k": -1,
                "sampling_seed": index,
                "stop": [name],
                "stop_token_ids": [index],
                # The engines' context of 6 tokens, with no job limit, leaves 3 after the 3-token prompt: fewer than
                # the trial's 4.
                "max_new_tokens": 3,
            },
        }
        for index, (name, _) in enumerate(source.tasks)
    ]
    name, path = source.tasks[0]

    stale = FakeSample(metadata={"task": name, "path": path, "token": "older-driver"})
    asyncio.run(generate_task_rollout(args, stale, {}))
    assert stale.remove_sample and "newer driver" in stale.metadata["abort_reason"]
    assert len(made) == 1
    for session in slime_rollouts.SESSIONS.values():
        session.close()


@pytest.mark.unit
@pytest.mark.parametrize("limit", ["4", 0, -1, True])
def test_a_trial_rejects_an_invalid_response_token_limit(limit) -> None:
    with pytest.raises(ValueError, match="max_new_tokens must be a positive integer or None"):
        TrialEngineChat(Chat((200, GENERATED)), {"max_new_tokens": limit})


@pytest.mark.unit
def test_the_engine_chat_answers_with_the_capture_of_the_engines_tokens() -> None:
    chat = Chat((200, LIMITED))
    status, body = chat.answer("/v1/chat/completions", CHAT)
    assert status == 200
    # The agent asked for temperature 0.7, but the trainer reads Slime's rollout distribution.
    assert chat.bodies == [
        {
            "input_ids": [1, 2, 3],
            "sampling_params": {"max_new_tokens": 2, "sampling_seed": 3, **DISTRIBUTION},
            "return_logprob": True,
        }
    ]
    assert body["choices"][0] == {
        "index": 0,
        "message": {"role": "assistant", "content": "done"},
        "finish_reason": "length",
    }
    training = body["training"]
    assert (training["tokens"], training["loss_mask"], training["rollout_log_probs"]) == (
        [1, 2, 3, 7, 8],
        [1, 1],
        [-0.1, -0.2],
    )
    assert (training["prompt_length"], training["runtime_load_id"], training["weight_version"]) == (
        3,
        "slime:job",
        "3",
    )


class EndTokenChat(Chat):
    """An engine and a template with the end-of-turn token 9, whose text is ``<end>``.

    The template puts it after each message. The engine's reply is the tokens of ``ok`` and 9, and its text holds
    ``<end>`` only without ``skip_special_tokens``, which is true by default, as in SGLang.
    """

    def render(self, messages: list[dict[str, str]], template_kwargs: Mapping[str, Any]) -> list[int]:
        texts = [message["content"] + "<end>" for message in messages]
        return [9 if piece == "<end>" else ord(piece) for piece in re.findall("<end>|.", "".join(texts))]

    def generate(self, body: Mapping[str, Any]) -> tuple[int, Any]:
        self.bodies.append(body)
        text = "ok" if body["sampling_params"].get("skip_special_tokens", True) else "ok<end>"
        log_probs = [[-0.1, token, None] for token in (ord("o"), ord("k"), 9)]
        return 200, {"text": text, "meta_info": {"output_token_logprobs": log_probs, "finish_reason": "stop"}}


@pytest.mark.unit
def test_the_next_prompt_repeats_a_reply_with_one_end_of_turn_token() -> None:
    # Slime's own sampling options of a rollout.
    chat = EndTokenChat((200, None))
    trial = TrialEngineChat(chat, {"skip_special_tokens": False, "no_stop_trim": True})
    messages = [{"role": "user", "content": "hi"}]
    _, first = trial.answer("/v1/chat/completions", {"messages": messages})
    reply = first["choices"][0]["message"]
    assert reply == {"role": "assistant", "content": "ok"}
    trial.answer("/v1/chat/completions", {"messages": [*messages, reply, {"role": "user", "content": "go"}]})
    trained = first["training"]["tokens"]
    assert trained[-3:] == [ord("o"), ord("k"), 9]
    assert chat.bodies[1]["input_ids"] == [*trained, ord("g"), ord("o"), 9]


@pytest.mark.unit
def test_a_trial_keeps_the_stop_list_it_received() -> None:
    chat = Chat((200, GENERATED))
    stops = ["end"]
    trial = TrialEngineChat(chat, {"stop": stops})
    stops.append("short")
    assert trial.answer("/v1/chat/completions", CHAT)[0] == 200
    assert chat.bodies[0]["sampling_params"]["stop"] == ["end"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("messages", "options", "prompt_length"),
    [
        # 1 role token, 7 characters and the generation prompt's token: 9 tokens leave 1 of the 10.
        ([{"role": "user", "content": "abcdefg"}], {}, 9),
        ([{"role": "user", "content": "abcdefgh"}], {}, 10),
        # A prefill continues the assistant's message, with no generation prompt after it.
        ([{"role": "user", "content": "abcd"}, {"role": "assistant", "content": "efg"}], {}, 9),
        # The template options count: an empty think block takes 2 tokens.
        ([{"role": "user", "content": "abcdef"}], {"chat_template_kwargs": {"enable_thinking": False}}, 10),
    ],
)
def test_the_rollout_context_bounds_the_rendered_prompt_and_its_reply(messages, options, prompt_length) -> None:
    chat = CharacterChat("ok", max_context_tokens=10)
    status, body = chat.answer("/v1/chat/completions", {"messages": messages, **options})
    if prompt_length >= 10:
        # The prompt fills the context: the engines never get it, and the agent reads an OpenAI context overflow.
        assert chat.bodies == [] and status == 400
        assert (body["error"]["type"], body["error"]["code"]) == ("invalid_request_error", "context_length_exceeded")
        assert body["error"]["message"].startswith("context_length_exceeded: the prompt exceeds this model's maximum")
        assert f"{prompt_length} prompt tokens fill the rollout context of 10 tokens" in body["error"]["message"]
    else:
        assert len(chat.bodies) == 1
        sent = chat.bodies[0]
        assert (len(sent["input_ids"]), sent["sampling_params"]["max_new_tokens"]) == (prompt_length, 1)
        assert status == 200 and body["choices"][0]["finish_reason"] == "length"
        assert body["usage"]["total_tokens"] == len(body["training"]["tokens"]) == 10


@pytest.mark.unit
@pytest.mark.parametrize(
    ("job_context", "engine_context", "expected"),
    [
        (None, None, None),
        (8192, None, 8192),
        # The engines' configured context applies when the job sets none, and the smaller of both otherwise.
        (None, 32768, 32768),
        (8192, 32768, 8192),
        (65536, 32768, 32768),
    ],
)
def test_the_rollout_context_is_the_smaller_of_the_job_and_engine_contexts_that_are_set(
    job_context, engine_context, expected
) -> None:
    args = SimpleNamespace(rollout_max_context_len=job_context, sglang_context_length=engine_context)
    assert rollout_context_tokens(args) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("agent_limit", "job_limit", "trial_limit", "context_limit", "expected"),
    [
        # The 3-token prompt leaves 6 tokens of the context of 9; the smallest limit applies.
        (None, None, None, 9, 6),
        (3, None, None, 9, 3),
        (None, 2, None, 9, 2),
        # The job cap bounds a call whose agent asks for more.
        (2, 1, None, None, 1),
        (None, None, 4, 9, 4),
        (8, 7, 9, 9, 6),
        (5, 4, 3, 9, 3),
        # Without a context limit, a trial limit above the default of 1024 is the reply limit of a call
        # without an agent limit.
        (None, None, 2048, None, 2048),
        (512, None, 2048, None, 512),
        (4096, None, 2048, None, 2048),
    ],
)
def test_the_smallest_of_the_agent_job_trial_and_context_limits_bounds_the_reply(
    agent_limit, job_limit, trial_limit, context_limit, expected
) -> None:
    chat = Chat((200, GENERATED), max_response_tokens=job_limit, max_context_tokens=context_limit)
    trial = TrialEngineChat(chat, {} if trial_limit is None else {"max_new_tokens": trial_limit})
    request = {"messages": CHAT["messages"], **({} if agent_limit is None else {"max_tokens": agent_limit})}
    assert trial.answer("/v1/chat/completions", request)[0] == 200
    assert chat.bodies[0]["sampling_params"]["max_new_tokens"] == expected


@pytest.mark.unit
def test_a_refused_prompt_leaves_a_shorter_one_free_and_the_trial_records_the_last_call_only() -> None:
    # An agent that shortens its history after the refusal sends a prompt that fits, and its rollout goes on.
    chat = CharacterChat("ok", max_context_tokens=10)
    trial = TrialEngineChat(chat, {})
    assert not trial.context_refused
    status, _ = trial.answer("/v1/chat/completions", {"messages": [{"role": "user", "content": "abcdefgh"}]})
    assert (status, chat.bodies, trial.context_refused) == (400, [], True)
    status, body = trial.answer("/v1/chat/completions", {"messages": [{"role": "user", "content": "abcdefg"}]})
    assert (status, len(chat.bodies), trial.context_refused) == (200, 1, False)
    assert body["training"]["tokens"] == [ROLES["user"], *map(ord, "abcdefg"), ROLES["assistant"], ord("o")]
    # Another refusal is no context overflow.
    status, _ = trial.answer("/v1/chat/completions", {"messages": [{"role": "tool", "content": "x"}]})
    assert (status, trial.context_refused) == (400, False)


#: SGLang's refusal of a prompt longer than its own context, as the engines of a pilot job answered it.
ENGINE_INPUT_TOO_LONG = "The input (32803 tokens) is longer than the model's context length (32768 tokens)."


@pytest.mark.unit
@pytest.mark.parametrize(
    ("answer", "is_context"),
    [
        # SGLang's two refusals of a prompt for its own context, which can be smaller than the job's.
        ((400, json.dumps({"error": {"message": ENGINE_INPUT_TOO_LONG}})), True),
        ((400, "Requested token count exceeds the model's maximum context length of 32768 tokens."), True),
        # Other refusals and failures keep their status and their own message.
        ((400, "sampling_params.top_k must be -1 or positive"), False),
        ((503, ENGINE_INPUT_TOO_LONG), False),
    ],
)
def test_an_engines_own_context_refusal_is_a_context_overflow_and_other_errors_keep_their_status(
    answer, is_context
) -> None:
    chat = Chat(answer, max_context_tokens=65536)
    trial = TrialEngineChat(chat, {})
    status, body = trial.answer("/v1/chat/completions", CHAT)
    message = body["error"]["message"]
    assert len(chat.bodies) == 1 and status == answer[0] and trial.context_refused == is_context
    assert (body["error"].get("code") == "context_length_exceeded") == is_context
    assert message.startswith("context_length_exceeded") == is_context
    assert message.endswith(answer[1])


HEADS = [[[-0.1, 7, None], [-2.5, 9, None]], [[-0.2, 8, None], [-1.9, 7, None]]]


@pytest.mark.unit
def test_the_engine_chat_records_the_engines_heads() -> None:
    answer = {"text": "done", "meta_info": {**GENERATED["meta_info"], "output_top_logprobs": HEADS}}
    chat = Chat((200, answer), topk_logprobs=2)
    status, body = chat.answer("/v1/chat/completions", CHAT)
    assert status == 200
    assert chat.bodies[0]["top_logprobs_num"] == 2
    assert (body["training"]["topk_indices"], body["training"]["topk_log_probs"]) == (
        [[7, 9], [8, 7]],
        [[-0.1, -2.5], [-0.2, -1.9]],
    )
    for heads in (None, HEADS[:1], [HEADS[0], HEADS[1][:1]], [HEADS[0], [[float("inf"), 8, None], HEADS[1][1]]]):
        meta = {**GENERATED["meta_info"], "output_top_logprobs": heads}
        status, _ = Chat((200, {"text": "done", "meta_info": meta}), topk_logprobs=2).answer(
            "/v1/chat/completions", CHAT
        )
        assert status == 502
    # Without score centering the engines record no head.
    status, body = Chat((200, GENERATED)).answer("/v1/chat/completions", CHAT)
    assert status == 200 and "topk_indices" not in body["training"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "payload", "answer", "status"),
    [
        ("/v1/messages", CHAT, (200, GENERATED), 404),
        ("/v1/chat/completions", ["not", "an", "object"], (200, GENERATED), 400),
        ("/v1/chat/completions", {**CHAT, "tools": [{"type": "function"}]}, (200, GENERATED), 400),
        ("/v1/chat/completions", {**CHAT, "n": 2}, (200, GENERATED), 400),
        ("/v1/chat/completions", {**CHAT, "max_tokens": 0}, (200, GENERATED), 400),
        # An engine refusal keeps its status, so an agent can shrink a request that overflows the context.
        ("/v1/chat/completions", CHAT, (400, "the prompt is too long"), 400),
        ("/v1/chat/completions", CHAT, (200, {"text": "done", "meta_info": {}}), 502),
        (
            "/v1/chat/completions",
            CHAT,
            (200, {"text": "x", "meta_info": {"output_token_logprobs": [[float("nan"), 7, None]]}}),
            502,
        ),
    ],
)
def test_the_engine_chat_answers_each_call_with_its_status(path, payload, answer, status) -> None:
    assert Chat(answer).answer(path, payload)[0] == status


def slime_builder() -> Any:
    """Slime's real ``BatchBuilder``, or a skip where the Slime runtime is missing."""
    batch_builder = pytest.importorskip("slime.data.batch_builder", reason="requires the Slime runtime")
    args = SimpleNamespace(
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=True,
        reward_key=None,
        n_samples_per_prompt=3,
        rollout_batch_size=1,
    )
    return batch_builder.BatchBuilder(args)


def slime_samples(fields: list[SampleFields]) -> list[Any]:
    types = pytest.importorskip("slime.utils.types", reason="requires the Slime runtime")
    samples = []
    for index, value in enumerate(fields):
        sample = types.Sample(group_index=0, index=index, metadata={"task": "add"})
        apply_fields(sample, value)
        samples.append(sample)
    return samples


def assembled(reward: float) -> SampleFields:
    return SampleFields((1, 2, 7, 3, 8), 3, (1, 0, 1), (-0.1, 0.0, -0.2), reward, "completed", False)


@pytest.mark.unit
def test_slime_centers_the_rollouts_that_ran_without_the_removed_sample() -> None:
    builder = slime_builder()
    samples = slime_samples([assembled(1.0), assembled(0.0), removed_fields("failed", 0)])
    train_data = builder.convert(samples)
    # The group's mean is 0.5 over the two rollouts that ran; the removed sample's reward 0 would make it 1/3.
    assert train_data["rewards"][0] == pytest.approx(-train_data["rewards"][1])
    assert train_data["rewards"][2] == 0.0
    assert train_data["loss_masks"] == [[1, 0, 1], [1, 0, 1], [0]]
    assert train_data["rollout_mask_sums"] == [2, 2, 0]
    assert train_data["rollout_log_probs"][0] == [-0.1, 0.0, -0.2]
    assert train_data["response_lengths"] == [3, 3, 1]


@pytest.mark.unit
def test_slime_gives_a_lone_rollout_of_a_group_no_advantage() -> None:
    builder = slime_builder()
    samples = slime_samples([assembled(1.0), removed_fields("a", 0), removed_fields("b", 0)])
    assert builder.convert(samples)["rewards"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("statuses", "expected_rewards"),
    [
        ((200, 200), [0.0]),
        ((200, 401), []),
        ((200, 402, 200), []),
        ((200, 403), []),
        ((403, 200), [0.0]),
        ((200, 429), []),
        ((429, 200), [0.0]),
        ((200, 503), []),
        ((503, 200), [0.0]),
    ],
)
def test_training_rewards_exclude_provider_refusals_and_terminal_service_failures(
    tmp_path: Path, statuses: tuple[int, ...], expected_rewards: list[float]
) -> None:
    class RetryingLab(AgentLab):
        """Attempt each call even after an HTTP error and return a verifier score of zero."""

        async def run(self, task_path: Path, agent, *, key: str, tags, overrides) -> RolloutRow:
            messages = [{"role": "user", "content": "first"}]
            for status in statuses:
                try:
                    answer = post(agent, messages)
                except urllib.error.HTTPError as exc:
                    assert exc.code == status
                else:
                    messages.extend([answer["choices"][0]["message"], {"role": "user", "content": "next"}])
            return RolloutRow(rewards={"reward": 0.0})

    class RetryingChat(Chat):
        """Return each configured HTTP status in call order."""

        def generate(self, body: Mapping[str, object]):
            reply = super().generate(body)
            status = statuses[len(self.bodies) - 1]
            return reply if status == 200 else (status, "unavailable")

    source = source_of(tmp_path)
    chat = RetryingChat((200, GENERATED))
    session = HarborRolloutSession(source, chat=chat, model="m", top_k=0, lab=RetryingLab())
    try:
        fields = run_one(session, source)
    finally:
        session.close()
    (result,) = read_task_rollout_results(Path(source.job_directory))
    assert fields.remove_sample == (not expected_rewards)
    assert task_job_metrics([result.task], [result])["rollout_rewards"][result.task] == expected_rewards


def build_on_own_loops(locks: dict, rollouts: int) -> tuple[list[BaseException], int]:
    """Rollouts of one task on loops of their own threads, each holding Harbor's build lock of the task's image as
    ``DockerEnvironment.start`` does. Returns the errors and the most holders at one time."""
    errors: list[BaseException] = []
    holders, most, guard = 0, 0, threading.Lock()

    async def build() -> None:
        nonlocal holders, most
        async with locks.setdefault("traffic-generated-tasks-fail-x", asyncio.Lock()):
            with guard:
                holders += 1
                most = max(most, holders)
            await asyncio.sleep(0.02)
            with guard:
                holders -= 1

    def rollout() -> None:
        try:
            asyncio.run(build())
        except RuntimeError as error:
            errors.append(error)

    threads = [threading.Thread(target=rollout) for _ in range(rollouts)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors, most


def test_rollouts_on_their_own_loops_share_harbors_image_build_lock(monkeypatch) -> None:
    from harbor.environments.docker.docker import DockerEnvironment

    # Harbor's own ``asyncio.Lock`` raises "is bound to a different event loop" for a waiter of a second loop, or
    # leaves it waiting for good; a session's locks hold one build at a time, and every rollout builds.
    monkeypatch.setattr(DockerEnvironment, "_image_build_locks", {})
    slime_rollouts.use_loop_free_build_locks()
    assert isinstance(DockerEnvironment._image_build_locks, slime_rollouts.LoopFreeLocks)
    errors, most = build_on_own_loops(DockerEnvironment._image_build_locks, 8)
    assert errors == [] and most == 1


def log_on_own_loops(threads: int, rollouts: int, calls: int) -> tuple[list[object], list[tuple[int, int, int]]]:
    """Rollouts on loops of their own, ``rollouts`` one after another on each of ``threads`` threads, as
    ``on_own_loop`` runs them. Each model call queues a success callback on litellm's process worker, as litellm does
    after each completion. Returns the errors that the loops report and the callbacks that ran."""
    from litellm.litellm_core_utils import logging_worker

    errors: list[object] = []
    ran: list[tuple[int, int, int]] = []
    guard = threading.Lock()

    async def success_callback(call: tuple[int, int, int]) -> None:
        await asyncio.sleep(0)
        with guard:
            ran.append(call)

    async def rollout(thread: int, index: int) -> None:
        asyncio.get_running_loop().set_exception_handler(
            lambda _, context: errors.append(context.get("exception") or context["message"])
        )
        for call in range(calls):
            await asyncio.sleep(0.001)
            logging_worker.GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                success_callback((thread, index, call))
            )
        # The rollout ends as soon as its last model call returns: its callback is still queued.

    def run(thread: int) -> None:
        for index in range(rollouts):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(rollout(thread, index))
            finally:
                # As ``on_own_loop`` does.
                slime_rollouts.end_rollout_loop(loop)

    workers = [threading.Thread(target=run, args=(thread,)) for thread in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    return errors, ran


def test_rollouts_on_their_own_loops_share_litellms_logging_worker(monkeypatch) -> None:
    from litellm.litellm_core_utils import logging_worker

    # litellm's one worker of the process moves its queue to the loop of each caller: concurrent loops took it from
    # each other and logged "is bound to a different event loop", "cannot reuse already awaited coroutine" and "Task
    # was destroyed but it is pending!". With a worker for each thread, each callback runs once and no loop errs, also
    # the callback of a rollout's last call, which is still queued when the rollout ends.
    monkeypatch.setattr(logging_worker, "GLOBAL_LOGGING_WORKER", logging_worker.GLOBAL_LOGGING_WORKER)
    slime_rollouts.use_thread_logging_workers()
    slime_rollouts.use_thread_logging_workers()
    assert isinstance(logging_worker.GLOBAL_LOGGING_WORKER, slime_rollouts.ThreadLoggingWorker)
    errors, ran = log_on_own_loops(threads=8, rollouts=10, calls=3)
    assert errors == []
    assert sorted(ran) == [(thread, index, call) for thread in range(8) for index in range(10) for call in range(3)]


def test_a_session_gives_stdout_its_own_write_back_from_wandbs_capture(monkeypatch) -> None:
    import io
    import sys

    from reef.observability.wandb import release_console_writes

    console_capture = pytest.importorskip("wandb.sdk.lib.console_capture")

    stream = io.StringIO()
    original = stream.write
    console_capture._patch(stream, {})
    assert stream.write.__code__.co_name == "write_with_callbacks"
    monkeypatch.setattr(sys, "stdout", stream)
    release_console_writes()
    assert stream.write == original
    stream.write("plain\n")
    assert stream.getvalue() == "plain\n"


def test_the_thread_logging_worker_gives_litellms_discard_callback_to_the_worker_of_its_thread(monkeypatch) -> None:
    from litellm.litellm_core_utils import logging_worker

    # litellm passes ``on_discard`` with each success callback (from 1.115.0); a worker that dropped it raised
    # TypeError at each logged model call.
    queued: list[tuple[object, object]] = []
    monkeypatch.setattr(
        logging_worker.LoggingWorker,
        "ensure_initialized_and_enqueue",
        lambda self, coroutine, on_discard=None: queued.append((coroutine, on_discard)),
    )

    async def success_callback() -> None:
        return None

    def released() -> None:
        return None

    coroutine = success_callback()
    slime_rollouts.ThreadLoggingWorker().ensure_initialized_and_enqueue(coroutine, on_discard=released)
    coroutine.close()
    assert queued == [(coroutine, released)]
