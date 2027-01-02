"""Harbor rollouts as the generate step of Slime's own loop, with fakes of Slime's ``Sample`` and of the engines.

These tests need no Ray, torch or Slime. ``test_slime_task_jobs`` checks the driver, and the end of this module checks
the fields against Slime's real ``Sample`` and ``BatchBuilder`` where Slime is installed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping
from contextlib import closing
from enum import Enum
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from harbor.agents.terminus_2 import Terminus2
from harbor.environments.docker.docker import DockerEnvironment
from harbor.utils.import_path import import_class
from hypothesis import example, given, settings
from hypothesis import strategies as st
from litellm.litellm_core_utils import logging_worker
from litellm.litellm_core_utils.logging_worker import LoggingWorker

from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE
from reef.execution.sandbox.process import SandboxCapacityError
from reef.harness.harbor.event_loops import LoopFreeLocks, ThreadLoggingWorker
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.harbor.terminus import ContextEndedTerminus2
from reef.storage.durable_files import write_json
from reef.train.slime_backend import rollouts as slime_rollouts
from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.engine_chat import EngineChat, TrialEngineChat
from reef.train.slime_backend.objectives.native import SLIME_SYNC_ROLLOUT_PATH, TASK_ASYNC_ROLLOUT_PATH
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import (
    TASK_ROLLOUTS_FILE,
    PartialRolloutRecord,
    RolloutCursorState,
    RolloutFields,
    SampleFields,
    SlimeSample,
    TaskJobSource,
    TaskPrompts,
    TaskRolloutResult,
    append_rollout_row,
    apply_fields,
    apply_rollout,
    check_rollout_can_train,
    check_rollout_failure_rate,
    read_task_rollout_results_since,
    remove_unfinished_rollout_row,
    removed_fields,
    task_job_metrics,
)
from reef.train.slime_backend.rollouts import (
    GENERATE_FUNCTION_PATH,
    HarborRolloutSession,
    action_discount,
    check_task_job_options,
    generate_task_rollout,
    rollout_context_tokens,
)
from reef.train.task_rollouts import NO_VERIFIER_REWARD_ERROR, HarborSettings, TooManyRolloutsFailedError
from tests.support.cancellation import cancel_twice
from tests.support.slime_rollouts import read_task_rollout_results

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

    def generate(self, body, *, routing_key=None):
        self.bodies.append(body)
        return self.reply


GENERATED: dict[str, Any] = {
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

    def generate(self, body, *, routing_key=None):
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
    with urllib.request.urlopen(request, timeout=60) as response:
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
    """The one row of a rollout of the source's task."""
    (row,) = run_rows(session, source, group_index).rows
    return row


def run_rows(session: HarborRolloutSession, source: TaskJobSource, group_index: int = 0) -> RolloutFields:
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


class FakeSample(SlimeSample):
    """A Slime sample as the data source makes it, before its rollout."""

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
        self.rollout_topk_token_ids: list[list[int]] | None = None
        self.rollout_topk_log_probs: list[list[float]] | None = None
        self.remove_sample = False


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 5), st.booleans(), st.booleans(), st.sampled_from([-1.0, 0.0, 0.5, 1.0]))
@example(1, False, False, 0.5)
@example(1, True, False, 1.0)
@example(2, False, False, 1.0)
@example(2, False, True, 1.0)
def test_each_turn_trains_only_engine_tokens_and_carries_matching_heads_through_the_session(
    turns, limited, center, reward
) -> None:
    class HistoryChat(Chat):
        def render(self, messages, template_kwargs):
            return [1, 2, 3] + [7, 8, 9] * (len(messages) // 2)

    answer = LIMITED if limited else GENERATED
    top_k = 2 if center else 0
    if center:
        answer = {**answer, "meta_info": {**answer["meta_info"], "output_top_logprobs": HEADS}}
    chat = HistoryChat((200, answer), topk_logprobs=top_k)
    with TemporaryDirectory() as directory:
        source = source_of(Path(directory))
        lab = AgentLab(turns=turns, reward=reward)
        with closing(HarborRolloutSession(source, chat=chat, model="/models/m", top_k=top_k, lab=lab)) as session:
            sample = FakeSample()
            apply_fields(sample, run_one(session, source, 2))
        assert read_task_rollout_results(Path(source.job_directory)) == (
            TaskRolloutResult("token", "add", 2, reward, True, ""),
        )
    assert len(chat.bodies) == turns
    assert sample.tokens == [1, 2, 3] + [7, 8, 9] * (turns - 1) + [7, 8]
    assert sample.response_length == 3 * turns - 1
    assert sample.loss_mask == ([1, 1, 0] * turns)[:-1]
    assert sample.rollout_log_probs == ([-0.1, -0.2, 0.0] * turns)[:-1]
    assert sample.status == (FakeSample.Status.TRUNCATED if limited else FakeSample.Status.COMPLETED)
    assert not sample.remove_sample and (sample.reward, sample.response, sample.group_index) == (reward, "done", 2)
    assert sample.weight_versions == ["3"] * turns
    if center:
        assert sample.rollout_topk_token_ids == ([[7, 9], [8, 7], [0, 1]] * turns)[:-1]
        expected = [[-0.1, -2.5], [-0.2, -1.9], [-math.log(2)] * 2]
        assert sample.rollout_topk_log_probs is not None
        for i, row in enumerate(sample.rollout_topk_log_probs):
            assert row == pytest.approx(expected[i % 3])
    else:
        assert sample.rollout_topk_token_ids is sample.rollout_topk_log_probs is None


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


class ForkLab(AgentLab):
    """The second call's prompt rewrites the first prompt, so the calls train as two rows."""

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        post(agent, [{"role": "user", "content": "first"}])
        post(agent, [{"role": "system", "content": "s"}, {"role": "user", "content": "other"}])
        return RolloutRow(rewards={"reward": 1.0})


class ForkChat(Chat):
    def render(self, messages, template_kwargs):
        return [1, 2, 3] if len(messages) == 1 else [40, 41, 42]


@pytest.mark.integration
def test_a_mixed_group_isolates_every_failure_and_preserves_only_verifier_scores(tmp_path) -> None:
    class CapacityLab(AgentLab):
        async def run(self, *args, **kwargs):
            raise SandboxCapacityError("no capacity")

    class CatchingHttpLab(AgentLab):
        async def run(self, *args, **kwargs):
            try:
                return await super().run(*args, **kwargs)
            except urllib.error.HTTPError as error:
                return RolloutRow(rewards={}, error=f"HTTP {error.code}")

    class ScriptedLab(AgentLab):
        current: AgentLab

        async def run(self, *args, **kwargs):
            return await self.current.run(*args, **kwargs)

    source = source_of(tmp_path, scaffold_tolerance=0)
    abort = {**GENERATED, "meta_info": {**GENERATED["meta_info"], "finish_reason": {"type": "abort"}}}
    lab = ScriptedLab()
    chat = ForkChat((200, GENERATED))
    failures = [
        (AgentLab(reward=None), (200, GENERATED), None, "no finite primary reward", "verifier_failed"),
        (
            AgentLab(error="the sandbox did not start"),
            (200, GENERATED),
            None,
            "the sandbox did not start",
            OTHER_FAILURE_CAUSE,
        ),
        (AgentLab(turns=0), (200, GENERATED), 1.0, "no model call", None),
        (RaisingLab(), (200, GENERATED), None, "the Modal client failed", OTHER_FAILURE_CAUSE),
        (CapacityLab(), (200, GENERATED), None, "no capacity", "sandbox_capacity"),
        (AgentLab(reward=0.0), (200, abort), None, "abort", "provider_unavailable"),
        (AgentLab(), (500, "no engine"), None, "HTTPError 500", OTHER_FAILURE_CAUSE),
    ]
    for status, provider_cause in [
        (402, "provider_credit"),
        (401, "provider_access"),
        (403, "provider_access"),
        (429, "provider_throttled"),
        (500, "provider_unavailable"),
    ]:
        failures.append((CatchingHttpLab(), (status, "error"), None, f"HTTP {status}", provider_cause))

    with closing(HarborRolloutSession(source, chat=chat, model="/models/m", top_k=0, lab=lab)) as session:
        for index, (behavior, answer, reward, error, cause) in enumerate(failures, start=5):
            lab.current, chat.reply = behavior, answer
            sample = FakeSample(index=index, group_index=2, metadata={"task": "add"})
            apply_fields(sample, run_one(session, source, 2))
            assert sample.remove_sample and sample.status == FakeSample.Status.ABORTED
            assert (sample.tokens, sample.response_length, sample.loss_mask, sample.reward) == ([0, 0], 1, [0], 0.0)
            # Slime normalizes scores per group, so every removed sample must be alone.
            assert sample.group_index == -1 - index and sample.metadata["task"] == "add"
            assert error in sample.metadata["abort_reason"]
            row = read_task_rollout_results(tmp_path / "job")[-1]
            assert row == TaskRolloutResult("token", "add", 2, reward, False, sample.metadata["abort_reason"], cause)
        lab.current, chat.reply = AgentLab(reward=0.0), (200, GENERATED)
        good = run_one(session, source, 2)
        assert good.reward == 0.0 and not good.remove_sample
    rows = read_task_rollout_results(tmp_path / "job")
    assert len(rows) == len(failures) + 1
    assert rows[-1] == TaskRolloutResult("token", "add", 2, 0.0, True, "")
    assert task_job_metrics(["add"], rows) == {
        "rollout_rewards": {"add": [1.0, 0.0]},
        "rollout_samples": 1,
        "rollout_rows": 1,
        "multi_row_rollouts": 0,
        "removed_rollouts": 12,
        "failed_rollouts": 11,
        "scored_share": 2 / 13,
        "failed_by_cause": {
            OTHER_FAILURE_CAUSE: 3,
            "provider_access": 2,
            "provider_credit": 1,
            "provider_throttled": 1,
            "provider_unavailable": 2,
            "sandbox_capacity": 1,
            "verifier_failed": 1,
        },
    }
    raw = [json.loads(line) for line in (tmp_path / "job" / TASK_ROLLOUTS_FILE).read_text().splitlines()]
    assert all(("cause" in line) == (line["reward"] is None) for line in raw)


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
                assert self.reward is not None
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


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.text(alphabet="abcdefghΩ", min_size=1, max_size=14), st.integers(4, 52))
@example("ok", 30)
@example("abcdefgh", 26)
@example("ok", 6)
def test_context_exhaustion_preserves_exactly_the_answered_prefix_and_the_verifier_score(reply, context) -> None:
    chat = CharacterChat(reply, max_context_tokens=context)
    with TemporaryDirectory() as directory:
        score = 1.0 if context <= 6 else 0.75
        fields = run_with_character_chat(Path(directory), chat, score)
        (record,) = read_task_rollout_results(Path(directory) / "job")
    assert (record.reward, record.assembled) == (score, context > 6)
    if context <= 6:
        assert chat.bodies == []
        assert fields.remove_sample and not any(fields.loss_mask) and "context_length_exceeded" in fields.error
        return
    assert record == TaskRolloutResult("token", "add", 0, score, True, "")
    assert not fields.remove_sample and (fields.reward, fields.status) == (score, "truncated")
    prompt = [ROLES["user"], *map(ord, "task"), ROLES["assistant"]]
    note = [ROLES["user"], *map(ord, "next"), ROLES["assistant"]]
    reply_ids = list(map(ord, reply))
    # Each complete exchange adds the answer and a note. A cut reply always fills the remaining space.
    turns = 1 + (context - len(prompt) - 1) // (len(reply_ids) + len(note))
    assert len(chat.bodies) == turns
    for turn, body in enumerate(chat.bodies):
        history = prompt + (reply_ids + note) * turn
        assert body["input_ids"] == history
        assert body["sampling_params"]["max_new_tokens"] == context - len(history)
    assert list(fields.tokens) == (prompt + (reply_ids + note) * (turns - 1) + reply_ids)[:context]
    mask = [1] * len(reply_ids)
    assert list(fields.loss_mask) == ((mask + [0] * len(note)) * (turns - 1) + mask)[: context - len(prompt)]
    assert fields.rollout_log_probs == tuple(-0.1 * trained for trained in fields.loss_mask)


class AgentRecordingLab(AgentLab):
    """An ``AgentLab`` that keeps the bound Harbor agent config of each rollout in ``agents``."""

    def __init__(self) -> None:
        super().__init__()
        self.agents: list[Mapping[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.agents.append(agent)
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.integration
def test_default_and_named_agents_keep_each_others_options_out_of_concurrent_rollouts(tmp_path, sessions) -> None:
    named: dict[str, Any] = {"name": "pi", "model_name": "openai/{model}", "kwargs": {"api_base": "{base_url}/v1"}}
    sources = [source_of(tmp_path / name, agent=agent) for name, agent in [("default", None), ("named", named)]]
    labs = [AgentRecordingLab(), AgentRecordingLab()]
    pair = [sessions(source, lab) for source, lab in zip(sources, labs, strict=True)]

    async def run_both():
        return await asyncio.gather(
            *(
                session.run("add", Path(source.tasks[0][1]), index)
                for index in range(2)
                for session, source in zip(pair, sources, strict=True)
            )
        )

    assert all(not fields.is_removed and fields.rows[0].reward == 1.0 for fields in asyncio.run(run_both()))
    for lab in labs:
        assert len(lab.agents) == 2
        assert all(agent["model_name"] == "openai//models/m" for agent in lab.agents)
    for agent in labs[0].agents:
        assert "name" not in agent and agent["kwargs"]["enable_summarize"] is False
        cls = import_class(agent["import_path"])
        assert cls is ContextEndedTerminus2 and issubclass(cls, Terminus2)
    for agent in labs[1].agents:
        assert agent["name"] == "pi" and agent["kwargs"].keys() == {"api_base"}
    assert named["kwargs"]["api_base"] == "{base_url}/v1"


class BlockingLab(AgentLab):
    """An agent that blocks its event loop until ``release``, and records how many rollouts ran at once."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()
        self.two_running = threading.Event()
        self.three_running = threading.Event()
        self.release = threading.Event()
        self.loops: list[asyncio.AbstractEventLoop] = []
        self.running = 0
        self.most = 0
        self.all_released = True

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        with self.lock:
            self.loops.append(asyncio.get_running_loop())
            self.running += 1
            self.most = max(self.most, self.running)
            if self.running == 2:
                self.two_running.set()
            elif self.running == 3:
                self.three_running.set()
        released = self.release.wait(60)
        with self.lock:
            self.all_released = self.all_released and released
            self.running -= 1
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.integration
def test_blocked_trials_share_a_remote_build_and_write_once_per_group_on_independent_loops(
    tmp_path, sessions, monkeypatch
) -> None:
    monkeypatch.setattr(DockerEnvironment, "_image_build_locks", {})
    monkeypatch.setattr(logging_worker, "GLOBAL_LOGGING_WORKER", LoggingWorker())
    source = source_of(tmp_path, concurrency=2, sandbox="modal")
    lab = BlockingLab()
    session = sessions(source, lab)
    assert isinstance(DockerEnvironment._image_build_locks, LoopFreeLocks)
    assert isinstance(logging_worker.GLOBAL_LOGGING_WORKER, ThreadLoggingWorker)
    ((name, path),) = source.tasks

    async def scenario() -> None:
        rollouts = [asyncio.create_task(session.run(name, Path(path), index)) for index in range(5)]
        # The loop goes on while two agents block, and it alone releases them.
        try:
            assert await asyncio.to_thread(lab.two_running.wait, 5)
            assert not await asyncio.to_thread(lab.three_running.wait, 0.2)
        finally:
            lab.release.set()
        samples = await asyncio.gather(*rollouts)
        assert all(not fields.is_removed and fields.rows[0].reward == 1.0 for fields in samples)

    asyncio.run(scenario())
    assert lab.all_released and lab.most == 2 and lab.runs == 5 and lab.builds == ["add"]
    assert len(set(lab.loops)) == 5 and all(loop.is_closed() for loop in lab.loops)
    rows = read_task_rollout_results(tmp_path / "job")
    assert sorted(row.group_index for row in rows if row.assembled) == list(range(5))
    assert len(rows) == 5


class HangingLab(AgentLab):
    """A rollout that waits until it is cancelled, and then cleans up until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.cleaned = threading.Event()

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.started.set()
        try:
            await asyncio.sleep(60)
        finally:
            assert await asyncio.to_thread(self.release.wait, 10)
            self.cleaned.set()
        return RolloutRow(rewards={"reward": 1.0})


@pytest.mark.integration
def test_cancelling_a_rollout_cancels_its_own_loop_and_waits_for_its_cleanup(tmp_path, sessions) -> None:
    source = source_of(tmp_path)
    assert vars(generate_task_rollout)["abort_mode"] == "request"
    assert GENERATE_FUNCTION_PATH.rpartition(".") == (slime_rollouts.__name__, ".", "generate_task_rollout")
    lab = HangingLab()
    session = sessions(source, lab)
    ((name, path),) = source.tasks

    async def scenario() -> None:
        running = asyncio.create_task(session.run(name, Path(path), 0))
        assert await asyncio.to_thread(lab.started.wait, 5)
        # Slime's abort cancels the task of a request-abortable generate function, and its loop can cancel it again.
        try:
            await cancel_twice(running)
        finally:
            lab.release.set()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(scenario())
    assert lab.cleaned.is_set()
    # An aborted rollout is no result: Slime drops its group.
    assert read_task_rollout_results(Path(source.job_directory)) == ()


@pytest.mark.integration
def test_only_new_groups_retry_shared_failed_or_cancelled_builds_and_success_is_reused(tmp_path, sessions) -> None:
    class RetryingLab(AgentLab):
        async def build_environment(self, task_path, *, overrides):
            self.builds.append(task_path.name)
            if len(self.builds) <= 2:
                return "no template"
            if len(self.builds) == 3:
                raise SandboxCapacityError("no build capacity")
            if len(self.builds) == 4:
                raise asyncio.CancelledError
            return ""

    source = source_of(tmp_path, sandbox="e2b")
    lab = RetryingLab()
    session = sessions(source, lab)
    ((name, path),) = source.tasks

    async def scenario():
        async def group(index):
            return await asyncio.gather(*(session.run(name, Path(path), index) for _ in range(2)))

        for index, error in [
            (0, "did not start: no template"),
            (0, "no template"),
            (1, "no build capacity"),
            (0, "no build capacity"),
        ]:
            assert all(fields.is_removed and error in fields.error for fields in await group(index))
        assert len(lab.builds) == 3 and lab.runs == 0
        for index in (2, 2, 1):
            with pytest.raises(asyncio.CancelledError):
                await session.run(name, Path(path), index)
        assert len(lab.builds) == 4
        for index in (3, 4):
            assert all(not fields.is_removed for fields in await group(index))

    asyncio.run(scenario())
    assert lab.builds == ["add"] * 5 and lab.runs == 4
    rows = read_task_rollout_results(tmp_path / "job")
    assert [row.cause for row in rows] == ["sandbox_start_failed"] * 4 + ["sandbox_capacity"] * 4 + [None] * 4
    assert [row.group_index for row in rows] == [0] * 4 + [1, 1, 0, 0, 3, 3, 4, 4]
    assert all(row.reward is None for row in rows[:8])


class EnvironmentLab(AgentLab):
    """An ``AgentLab`` that keeps the Harbor environment config of each rollout in ``environments``."""

    def __init__(self) -> None:
        super().__init__()
        self.environments: list[dict[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.environments.append(overrides["environment"])
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.integration
def test_only_the_exact_prepared_path_can_start_among_concurrent_tasks_with_the_same_name(
    tmp_path, sessions, monkeypatch
) -> None:
    source = source_of(tmp_path, sandbox="e2b", concurrency=2)
    ((name, path),) = source.tasks
    _, other = source_of(tmp_path / "other").tasks[0]
    image = {
        "directory": "environment",
        "source_image": None,
        "image": "registry.example/tasks/add@sha256:" + "b" * 64,
        "template_id": None,
        "start": None,
        "ready": None,
    }
    images = tmp_path / "task-images.json"
    images.write_text(json.dumps({path: [image]}))
    monkeypatch.setenv("REEF_TASK_IMAGES", str(images))
    lab = EnvironmentLab()
    session = sessions(source, lab)

    async def scenario():
        return await asyncio.gather(
            *(session.run(name, Path(task), index) for index, task in enumerate([path, other] * 3))
        )

    samples = asyncio.run(scenario())
    assert lab.builds == [] and lab.runs == 3
    assert [env["kwargs"]["prepared_images"] for env in lab.environments] == [[image]] * 3
    assert all(not fields.is_removed for fields in samples[::2])
    assert all(fields.is_removed and "list no task at" in fields.error for fields in samples[1::2])
    rows = read_task_rollout_results(tmp_path / "job")
    assert sorted((row.group_index, row.assembled) for row in rows) == [(i, i % 2 == 0) for i in range(6)]


class Args(SlimeArguments):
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
            "colocate": False,
            "offload_rollout": False,
            "dynamic_sampling_filter_path": None,
            "rollout_top_p": 1.0,
            "use_rollout_routing_replay": False,
            "log_passrate": False,
            "use_score_centering": False,
            "score_centering_top_k": 2,
        }
        super().__init__(**{**values, **overrides})


@pytest.mark.property
def test_only_a_normalized_group_baseline_needs_multiple_samples_per_task() -> None:
    check_task_job_options(Args(over_sampling_batch_size=None, data_source_path=None))
    for estimator, normalize, size in product(("grpo", "ppo"), (False, True), (1, 2, 3)):
        args = Args(n_samples_per_prompt=size, advantage_estimator=estimator, rewards_normalization=normalize)
        if estimator == "grpo" and normalize and size == 1:
            with pytest.raises(ValueError, match="--n-samples-per-prompt of at least 2"):
                check_task_job_options(args)
        else:
            check_task_job_options(args)


@pytest.mark.property
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"loss_family": "sft"}, "'slime' loss family"),
        ({"group_rm": True}, "--group-rm"),
        ({"reward_key": "score"}, "--reward-key"),
        ({"custom_generate_function_path": "my.generate"}, "--custom-generate-function-path"),
        ({"data_source_path": "my.Source"}, "--data-source-path"),
        ({"rollout_function_path": "my.rollout"}, "--rollout-function-path"),
        ({"rollout_function_path": TASK_ASYNC_ROLLOUT_PATH, "colocate": True}, "--colocate"),
        ({"rollout_function_path": TASK_ASYNC_ROLLOUT_PATH, "offload_rollout": True}, "--offload-rollout"),
        ({"rollout_function_path": TASK_ASYNC_ROLLOUT_PATH, "flush_cache_interval": 0}, "--flush-cache-interval"),
        ({"partial_rollout": True}, "--partial-rollout"),
        ({"over_sampling_batch_size": 8}, "--over-sampling-batch-size"),
        ({"dynamic_sampling_filter_path": "my.filter"}, "--dynamic-sampling-filter-path"),
        ({"rollout_top_p": 0.9}, "--rollout-top-p"),
        ({"use_rollout_routing_replay": True}, "--use-rollout-routing-replay"),
        ({"log_passrate": True}, "--log-passrate"),
        ({"use_dynamic_batch_size": False, "micro_batch_size": 1}, "set --use-dynamic-batch-size"),
    ],
)
def test_an_option_that_cannot_work_is_refused(overrides: dict[str, Any], message: str) -> None:
    # One bad option blocks both a normal group and a single-sample run without group normalization.
    overlapping = Args(rollout_function_path=TASK_ASYNC_ROLLOUT_PATH)
    for base in (Args(), Args(n_samples_per_prompt=1, rewards_normalization=False), overlapping):
        check_task_job_options(base)
        with pytest.raises(ValueError, match=message):
            check_task_job_options(Args(**{**vars(base), **overrides}))


def result(group_index: int, *, assembled: bool = True) -> TaskRolloutResult:
    return TaskRolloutResult("t", "add", group_index, 1.0, assembled, "" if assembled else "failed")


@pytest.mark.property
def test_a_rollout_trains_only_when_a_group_has_enough_samples() -> None:
    # Enumerate every combination of successes in two groups, including the empty rollout.
    for left, right, required in product(range(4), range(4), (1, 2, 3)):
        rows = [result(i) for i, n in enumerate((left, right)) for _ in range(n)]
        for batch in (rows, [result(0, assembled=False), *reversed(rows), result(1, assembled=False)]):
            if left >= required or right >= required:
                check_rollout_can_train(batch, group_size=required)
            else:
                with pytest.raises(RuntimeError, match=f"no prompt group has {required} samples"):
                    check_rollout_can_train(batch, group_size=required)


@pytest.mark.integration
@settings(max_examples=30)
@given(success=st.integers(0, 8), unassembled=st.integers(0, 8), unscored=st.integers(1, 8), reverse=st.booleans())
@example(success=1, unassembled=1, unscored=1, reverse=False)
def test_the_failure_limit_counts_unscored_rollouts_and_preserves_non_training_metrics(
    success: int, unassembled: int, unscored: int, reverse: bool
) -> None:
    cases = [
        TaskRolloutResult("t", "add", 0, 1.0, True, "", rows=3),
        TaskRolloutResult("t", "add", 0, 0.5, False, "no assembly"),
        TaskRolloutResult("t", "add", 0, None, False, "no sandbox"),
        TaskRolloutResult("t", "sort", 1, None, False, "quota", "provider_credit"),
        TaskRolloutResult("t", "sort", 1, None, False, "timeout", "verifier_failed"),
        TaskRolloutResult("t", "sort", 1, None, False, "no quota", "provider_credit"),
    ]
    tasks = ["add", "sort"]
    results = [cases[0]] * success + [cases[1]] * unassembled + cases[2:] * unscored
    rewards = [1.0] * success + [0.5] * unassembled
    if reverse:
        results.reverse()
        rewards.reverse()
    failed = 4 * unscored
    total = success + unassembled + failed
    metrics = task_job_metrics(tasks, results)
    assert metrics == {
        "rollout_rewards": {"add": rewards, "sort": []},
        "rollout_samples": success,
        "rollout_rows": 3 * success,
        "multi_row_rollouts": success,
        "removed_rollouts": unassembled + failed,
        "failed_rollouts": failed,
        "failed_by_cause": {"harness_error": unscored, "provider_credit": 2 * unscored, "verifier_failed": unscored},
        "scored_share": (success + unassembled) / total,
    }
    assert list(metrics["failed_by_cause"]) == ["harness_error", "provider_credit", "verifier_failed"]
    # A scored but unassembled rollout reports a reward even when the job stops before training.
    check_rollout_failure_rate(results, max_failed_fraction=None, task_names=tasks)
    check_rollout_failure_rate(results, max_failed_fraction=failed / total, task_names=tasks)
    with pytest.raises(TooManyRolloutsFailedError, match=f"{failed} of {total}") as caught:
        check_rollout_failure_rate(results, max_failed_fraction=math.nextafter(failed / total, 0), task_names=tasks)
    trained = {"rollout_samples", "rollout_rows", "multi_row_rollouts"}
    assert caught.value.metrics == {key: value for key, value in metrics.items() if key not in trained}
    assert not (caught.value.metrics.keys() & TooManyRolloutsFailedError.TRAINING_METRICS)

    check_rollout_failure_rate([], max_failed_fraction=0.1, task_names=tasks)
    # A job whose rollouts did not end has no share and no causes.
    empty = task_job_metrics(["add"], [])
    assert empty["scored_share"] is None and empty["failed_by_cause"] == {}


@pytest.mark.integration
def test_a_partial_rollout_row_can_be_resumed_or_repaired_at_every_byte_boundary(tmp_path: Path) -> None:
    assert read_task_rollout_results_since(tmp_path, 0) == ((), 0)
    path = tmp_path / TASK_ROLLOUTS_FILE
    first = TaskRolloutResult("t", "task-0", 0, 1.0, True, "")
    second = TaskRolloutResult("t", "task-1", 0, 0.0, False, "échec")
    third = TaskRolloutResult("t", "task-2", 1, 0.5, True, "")

    def row(result: TaskRolloutResult) -> bytes:
        return (json.dumps(dataclasses.asdict(result), ensure_ascii=False) + "\n").encode()

    # The driver can stop even inside a multibyte character. Only a newline commits the row.
    prefix, tail = row(first), row(second)
    for cut in range(len(tail)):
        path.write_bytes(prefix + tail[:cut])
        assert read_task_rollout_results(tmp_path) == (first,)
        assert read_task_rollout_results_since(tmp_path, len(prefix)) == ((), len(prefix))
        with path.open("ab") as writer:
            writer.write(tail[cut:])
        batch, offset = read_task_rollout_results_since(tmp_path, len(prefix))
        assert batch == (second,) and offset == path.stat().st_size

        # If the writer died, repair must discard precisely the unfinished bytes.
        path.write_bytes(prefix + tail[:cut])
        remove_unfinished_rollout_row(tmp_path)
        assert path.read_bytes() == prefix
        # Resume through the real append path at the last committed cursor, even after repeated repair.
        remove_unfinished_rollout_row(tmp_path)
        append_rollout_row(tmp_path, dataclasses.asdict(third))
        replacement, end = read_task_rollout_results_since(tmp_path, len(prefix))
        assert replacement == (third,) and end == path.stat().st_size
        assert read_task_rollout_results_since(tmp_path, end) == ((), end)
        assert read_task_rollout_results(tmp_path) == (first, third)

    path.write_bytes(prefix + tail)
    results, offset = read_task_rollout_results_since(tmp_path, 0)
    assert results == (first, second) and offset == path.stat().st_size
    os.utime(path, ns=(1, 1))
    remove_unfinished_rollout_row(tmp_path)
    assert path.stat().st_mtime_ns == 1
    with path.open("ab") as writer:
        writer.write(row(third))
    assert read_task_rollout_results_since(tmp_path, offset) == ((third,), path.stat().st_size)
    assert read_task_rollout_results(tmp_path) == (first, second, third)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.booleans(), st.integers(0, 4 * io.DEFAULT_BUFFER_SIZE))
@example(True, io.DEFAULT_BUFFER_SIZE - 1)
@example(True, io.DEFAULT_BUFFER_SIZE)
@example(False, io.DEFAULT_BUFFER_SIZE + 1)
@example(False, 0)
def test_repair_discards_just_the_unfinished_row_across_read_blocks(has_rows, tail_size):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / TASK_ROLLOUTS_FILE
        prefix = b"{}\n" * io.DEFAULT_BUFFER_SIZE if has_rows else b""
        path.write_bytes(prefix + b"x" * tail_size)
        remove_unfinished_rollout_row(root)
        assert path.read_bytes() == prefix


@pytest.mark.integration
def test_repair_and_reading_never_hide_a_damaged_complete_row(tmp_path: Path) -> None:
    path = tmp_path / TASK_ROLLOUTS_FILE
    for damaged in ('{"token": "t", "ta\n', "null\n"):
        for prefix in (b"", (json.dumps(dataclasses.asdict(result(0))) + "\n").encode()):
            committed = prefix + damaged.encode()
            path.write_bytes(committed + b'{"unfinished"')
            remove_unfinished_rollout_row(tmp_path)
            assert path.read_bytes() == committed
            append_rollout_row(tmp_path, dataclasses.asdict(result(1)))
            with pytest.raises(ValueError):
                read_task_rollout_results(tmp_path)
            with pytest.raises(ValueError):
                read_task_rollout_results_since(tmp_path, len(prefix))
            assert read_task_rollout_results_since(tmp_path, len(committed)) == ((result(1),), path.stat().st_size)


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
    repair.join(timeout=60)
    assert [result.group_index for result in read_task_rollout_results(tmp_path)] == [0, 1]


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(
    st.lists(st.sampled_from([None, "provider_credit", "future_cause"]), min_size=1, max_size=12), st.text(max_size=10)
)
@example([None, "provider_credit", "future_cause"], "legacy failure")
def test_mixed_version_journals_agree_on_failure_causes_at_each_resume_boundary(causes, error) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        expected = []
        offset = 0
        for index, cause in enumerate(causes):
            message = f"{index} {error}"
            row = {
                "token": "t",
                "task": "add",
                "group_index": index,
                "reward": None,
                "assembled": False,
                "error": message,
            }
            if cause is not None:
                row["cause"] = cause
            append_rollout_row(root, row)
            current = OTHER_FAILURE_CAUSE if cause == "future_cause" else cause
            expected.append(TaskRolloutResult("t", "add", index, None, False, message, current))
            records, offset = read_task_rollout_results_since(root, offset)
            assert records == (expected[-1],)
        assert read_task_rollout_results(root) == tuple(expected)
        counts = task_job_metrics(["add"], expected)["failed_by_cause"]
        assert counts.get("provider_credit", 0) == causes.count("provider_credit")
        assert counts.get(OTHER_FAILURE_CAUSE, 0) == len(causes) - causes.count("provider_credit")
        path = root / TASK_ROLLOUTS_FILE
        assert offset == path.stat().st_size
        valid = path.read_bytes()
        for malformed in ("", 123, ["x"], {"k": "v"}):
            path.write_bytes(valid)
            append_rollout_row(root, {**row, "cause": malformed})
            with pytest.raises(ValueError, match="cause must be one of"):
                read_task_rollout_results_since(root, offset)
            with pytest.raises(ValueError, match="cause must be one of"):
                read_task_rollout_results(root)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("result_fields", "message"),
    [
        (("t", "add", 0, None, True, ""), "has a reward"),
        (("t", "add", 0, 1.0, True, "failed"), "has a reward"),
        (("t", "add", 0, 1.0, True, "", "verifier_failed"), "no failure cause"),
        (("t", "add", 0, 1.0, False, ""), "needs its error"),
        (("t", "add", 0, None, False, "boom", "unknown_cause"), "cause must be one of"),
        (("t", "add", 0, 1.0, True, "", None, 0), "a positive number of rows"),
        (("t", "add", 0, 1.0, False, "failed", None, 2), "one removed row"),
    ],
)
def test_a_result_that_contradicts_itself_is_refused(tmp_path, result_fields: tuple[Any, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TaskRolloutResult(*result_fields)
    row = dict(
        zip(
            ("token", "task", "group_index", "reward", "assembled", "error", "cause", "rows"),
            result_fields,
            strict=False,
        )
    )
    append_rollout_row(tmp_path, row)
    if row.get("cause") == "unknown_cause":
        # A later worker can write an unknown cause, but its result counts as a failure on this driver.
        assert read_task_rollout_results(tmp_path) == (TaskRolloutResult(**{**row, "cause": OTHER_FAILURE_CAUSE}),)
    else:
        with pytest.raises(ValueError, match=message):
            read_task_rollout_results(tmp_path)


@pytest.mark.integration
def test_trial_corruption_falls_back_to_the_rollout_error_until_the_report_is_repaired(
    tmp_path, sessions, monkeypatch
) -> None:
    trial = tmp_path / "trial Ω"
    trial.mkdir()
    path = trial / "result.json"

    class TrialLab(AgentLab):
        async def run(self, *args, **kwargs):
            return RolloutRow(rewards={}, error=self.error, trial_uri=trial.as_uri())

    source = source_of(tmp_path)
    lab = TrialLab()
    session = sessions(source, lab)

    def check_fallback():
        for error, cause in ((NO_VERIFIER_REWARD_ERROR, "verifier_failed"), ("trial crashed", OTHER_FAILURE_CAUSE)):
            lab.error = error
            fields = run_one(session, source)
            assert fields.remove_sample and fields.error == error
            assert read_task_rollout_results(tmp_path / "job")[-1] == TaskRolloutResult(
                "token", "add", 0, None, False, error, cause
            )

    for malformed in ("{not json", "{}", '{"exception_info": []}'):
        path.write_text(malformed)
        check_fallback()
    path.write_text(json.dumps({"exception_info": {"exception_type": "SandboxBuildFailedError"}}))

    def unreadable(uri):
        raise PermissionError(uri)

    with monkeypatch.context() as patch:
        patch.setattr(slime_rollouts, "trial_exception_type", unreadable)
        check_fallback()
    for error in ("build failed", NO_VERIFIER_REWARD_ERROR):
        lab.error = error
        assert run_one(session, source).remove_sample
        assert read_task_rollout_results(tmp_path / "job")[-1] == TaskRolloutResult(
            "token", "add", 0, None, False, error, "sandbox_start_failed"
        )


@pytest.mark.integration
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
    sample = FakeSample()
    with pytest.raises(ValueError, match=message):
        apply_fields(sample, SampleFields(**{**fields, **overrides}))
    assert sample.status is FakeSample.Status.PENDING
    apply_fields(sample, SampleFields(**fields))
    assert sample.status is FakeSample.Status.COMPLETED
    assert sample.response_length == len(sample.loss_mask) == len(sample.rollout_log_probs) == 2


@pytest.mark.integration
def test_cold_job_validation_migrates_legacy_records_without_starting_harbor_workers(tmp_path) -> None:
    sources = [
        source_of(tmp_path, sandbox="modal", concurrency=3, agent={"name": "pi"}, max_failed_fraction=0.5),
        source_of(tmp_path / "unset", sandbox="modal", concurrency=3),
    ]
    records = [source.to_record() for source in sources]
    assert records[0]["harbor"]["max_failed_fraction"] == 0.5
    assert "max_failed_fraction" not in records[1]["harbor"]
    assert all("step_deadline_seconds" not in row["harbor"] for row in records)
    # The migration and second read run in a fresh interpreter, like a new driver.
    script = """
import json
import sys
import reef.train.slime_backend.jobs
from reef.train.slime_backend.rollout_state import TaskJobSource

assert "reef.harness.harbor.event_loops" not in sys.modules and "litellm" not in sys.modules
records=json.load(sys.stdin)
for record,deadline in zip(records,[30.0,None],strict=True):
    record["harbor"]["step_deadline_seconds"]=deadline
upgraded=[TaskJobSource.from_record(record).to_record() for record in records]
assert "reef.harness.harbor.event_loops" not in sys.modules and "litellm" not in sys.modules
print(json.dumps(upgraded))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(records),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stderr.count("does not apply harbor.step_deadline_seconds") == 1
    assert "30.0" in result.stderr
    upgraded = json.loads(result.stdout)
    assert upgraded == records
    assert [TaskJobSource.from_record(row) for row in upgraded] == sources
    for tasks, error in [([["a", "/a"], ["a", "/b"]], "distinct names"), ([["a", "a"]], "absolute")]:
        with pytest.raises(ValueError, match=error):
            TaskJobSource.from_record({**upgraded[0], "tasks": tasks})


@pytest.mark.property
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
    for epoch in range(8):
        prompts.shuffle(epoch)
        resumed = TaskPrompts(list("abcdefgh"), seed=7)
        resumed.shuffle(epoch)
        assert prompts.samples == resumed.samples
        assert sorted(prompts.samples) == list("abcdefgh")
    with pytest.raises(ValueError, match="at least one prompt"):
        TaskPrompts([], seed=7)


@pytest.mark.property
def test_partial_rollout_record_and_cursor_state_round_trip_and_validation() -> None:
    for epoch, cursor, turns in product(range(3), range(3), (0, 1, 3)):
        record = PartialRolloutRecord(
            prompt_id=f"e{epoch}-c{cursor}", dataset_cursor=cursor, epoch=epoch, attempt=2, completed_turns=turns
        )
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


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.integers(1, 9),
    st.integers(0, 100),
    st.booleans(),
    st.lists(st.tuples(st.integers(1, 7), st.integers(0, 127)), min_size=2, max_size=9),
)
@example(3, 11, True, [(2, 2), (2, 0), (2, 0)])
@example(2, 7, False, [(4, 13), (2, 1), (5, 0)])
def test_resumed_batches_match_a_flat_prompt_stream_with_unfinished_work_first(size, seed, shuffle, steps) -> None:
    state = RolloutCursorState()
    pending: dict[str, tuple[int, int]] = {}
    cursor = 0
    for width, unfinished in steps:
        state = RolloutCursorState.from_record(json.loads(json.dumps(state.to_record())))
        assert {key: entry.completed_turns for key, entry in state.pending.items()} == {
            key: turns for key, (_, turns) in pending.items()
        }
        batch, resumed = state.next_batch(TaskPrompts(range(size), seed), width, shuffle=shuffle)
        assert resumed == bool(pending)
        expected = [(key, value) for key, (value, _) in pending.items()][:width]
        while len(expected) < width:
            epoch, index = divmod(cursor, size)
            order = list(range(size))
            if shuffle:
                random.Random(seed + epoch).shuffle(order)
            expected.append((f"e{epoch}-c{index}", order[index]))
            cursor += 1
        assert batch == expected
        assert (state.epoch, state.dataset_cursor) == ((cursor - 1) // size, (cursor - 1) % size + 1)
        for i, (key, value) in enumerate(batch):
            if unfinished & (1 << i):
                turns = pending.get(key, (value, 0))[1] + 4
                pending[key] = (value, turns)
                state.advance_turns(key, turns)
            else:
                pending.pop(key, None)
                assert state.finish(key, status="completed" if i % 2 == 0 else "aborted") is not None


@pytest.mark.integration
def test_a_driver_handoff_replaces_the_session_and_rejects_late_rollouts_without_writing_them(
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
    routing_keys = []
    concurrent = threading.Barrier(2)

    class OptionLab(TaskLab):
        """Call the trial endpoint once with agent options and return reward 0.25.

        Wait for both trials. A successful local build returns an empty error.
        """

        async def build_environment(self, task_path, *, overrides) -> str:
            return ""

        async def run(self, task_path, agent, *, key, tags, overrides):
            concurrent.wait(timeout=60)
            options = {"chat_template_kwargs": {"enable_thinking": True}} if task_path == override_task else {}
            post(agent, [{"role": "user", "content": "hi"}], stop=["agent"], seed=99, max_tokens=8, **options)
            return RolloutRow(rewards={"reward": 0.25})

    class Session(HarborRolloutSession):
        def __init__(self, source, *, chat, model, top_k):
            made.append(chat)
            chat.tokenizer = SimpleNamespace(
                apply_chat_template=lambda messages, *, enable_thinking=True, **options: [1, 2, int(enable_thinking)]
            )

            def record(body, *, routing_key):
                routing_keys.append(routing_key)
                requests.append(body)
                return 200, GENERATED

            monkeypatch.setattr(chat, "generate", record)
            super().__init__(source, chat=chat, model=model, top_k=top_k, lab=OptionLab())

    monkeypatch.setattr(slime_rollouts, "HarborRolloutSession", Session)
    monkeypatch.setattr(slime_rollouts, "SESSIONS", {})
    args = SlimeArguments(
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
        rollout_function_path=SLIME_SYNC_ROLLOUT_PATH,
        advantage_estimator="grpo",
    )

    async def generate(token):
        trials = [
            generate_task_rollout(
                args,
                FakeSample(index=index, metadata={"task": name, "path": path, "token": token}),
                {"sampling_seed": index, "stop": [name], "stop_token_ids": [index], "max_new_tokens": 4},
            )
            for index, (name, path) in enumerate(source.tasks)
        ]
        rollouts = await asyncio.gather(*trials)
        assert all(len(samples) == 1 for samples in rollouts)
        return [sample for (sample,) in rollouts]

    try:
        samples = asyncio.run(generate(source.token))
        assert all(sample.reward == 0.25 and sample.status == FakeSample.Status.COMPLETED for sample in samples)
        assert made[0].router_url == "http://10.0.0.1:3000"
        assert all(routing_keys) and len(set(routing_keys)) == len(source.tasks)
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

        assert len(made) == 1
        previous = slime_rollouts.SESSIONS[source.token]
        replacement = dataclasses.replace(source, token="new-driver")
        write_json(tmp_path / "save" / DATASET_FILE, replacement.to_record())
        second = asyncio.run(generate(replacement.token))
        assert all(sample.reward == 0.25 and sample.status == FakeSample.Status.COMPLETED for sample in second)
        assert list(slime_rollouts.SESSIONS) == [replacement.token]
        assert previous.endpoint.server is None or previous.endpoint.server.fileno() == -1
        args.use_score_centering = True
        stale = FakeSample(metadata={"task": name, "path": path, "token": source.token})
        assert asyncio.run(generate_task_rollout(args, stale, {})) == [stale]
        assert stale.remove_sample and "newer driver" in stale.metadata["abort_reason"]
        assert stale.rollout_topk_token_ids == [[0, 1]]
        assert stale.rollout_topk_log_probs is not None
        assert len(stale.rollout_topk_log_probs) == 1 and stale.rollout_topk_log_probs[0] == pytest.approx(
            [-math.log(2)] * 2
        )
        assert len(made) == 2 and len(requests) == len(set(routing_keys)) == 4
        rows = read_task_rollout_results(tmp_path / "job")
        assert [row.token for row in rows] == [source.token] * 2 + [replacement.token] * 2
        assert all(row.assembled and row.reward == 0.25 for row in rows)
    finally:
        for session in slime_rollouts.SESSIONS.values():
            session.close()


@pytest.mark.integration
@pytest.mark.parametrize("limit", ["4", 0, -1, True])
def test_a_trial_rejects_an_invalid_response_token_limit(limit) -> None:
    chat = Chat((200, GENERATED))
    with pytest.raises(ValueError, match="max_new_tokens must be a positive integer or None"):
        TrialEngineChat(chat, {"max_new_tokens": limit})
    assert chat.bodies == []
    trial = TrialEngineChat(chat, {"max_new_tokens": 1})
    assert trial.answer("/v1/chat/completions", {"messages": CHAT["messages"]})[0] == 200
    assert chat.bodies[0]["sampling_params"]["max_new_tokens"] == 1


def test_the_engine_chat_renders_the_ids_of_one_full_encode_and_encodes_only_new_text(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, trainers

    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(["the user reads the tokens of the prompt\n" * 5], trainer)
    backend.add_tokens([AddedToken(token, normalized=False) for token in ("<|im_start|>", "<|im_end|>")])
    template = (
        "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    transformers.PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=template).save_pretrained(tmp_path)
    reference = transformers.AutoTokenizer.from_pretrained(tmp_path)
    chat = EngineChat(
        "http://router:3000",
        model_path=str(tmp_path),
        timeout_s=10.0,
        runtime_load_id="slime:job",
        distribution=DISTRIBUTION,
    )

    def full_encode(turn: list[dict[str, str]], **arguments: Any) -> list[int]:
        prefill = turn[-1]["role"] == "assistant"
        return list(
            reference.apply_chat_template(
                turn,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=not prefill,
                continue_final_message=prefill,
                **arguments,
            )
        )

    messages: list[dict[str, str]] = []
    for content in ("the user reads", "the tokens <|im_end|> of", "  the prompt\n"):
        messages.append({"role": "user", "content": content})
        assert chat.render(messages, {}) == full_encode(messages)
        # A last assistant message is continued.
        prefilled = [*messages, {"role": "assistant", "content": "the"}]
        assert chat.render(prefilled, {}) == full_encode(prefilled)
        messages.append({"role": "assistant", "content": "the reply"})
    encoder = chat.prompt_encoder
    assert encoder is not None
    kept = set(encoder.cached_ids)
    next_turn = [*messages, {"role": "user", "content": "of the prompt"}]
    assert chat.render(next_turn, {}) == full_encode(next_turn)
    assert set(encoder.cached_ids) - kept == {"user\nof the prompt"}, "the next call encodes only its new text"
    # An argument that changes the encode itself keeps the full encode.
    truncated = {"truncation": True, "max_length": 3}
    assert chat.render(messages[:1], truncated) == full_encode(messages[:1], **truncated)
    assert len(chat.render(messages[:1], truncated)) == 3


class EndTokenChat(Chat):
    """An engine and a template with the end-of-turn token 9, whose text is ``<end>``.

    The template puts it after each message. The engine's reply is the tokens of ``ok`` and 9, and its text holds
    ``<end>`` only without ``skip_special_tokens``, which is true by default, as in SGLang.
    """

    def render(self, messages: list[dict[str, str]], template_kwargs: Mapping[str, Any]) -> list[int]:
        texts = [message["content"] + "<end>" for message in messages]
        return [9 if piece == "<end>" else ord(piece) for piece in re.findall("<end>|.", "".join(texts))]

    def generate(self, body: Mapping[str, Any], *, routing_key: str | None = None) -> tuple[int, Any]:
        self.bodies.append(body)
        text = "ok" if body["sampling_params"].get("skip_special_tokens", True) else "ok<end>"
        log_probs = [[-0.1, token, None] for token in (ord("o"), ord("k"), 9)]
        return 200, {"text": text, "meta_info": {"output_token_logprobs": log_probs, "finish_reason": "stop"}}


@pytest.mark.integration
def test_the_next_prompt_repeats_a_reply_with_one_end_of_turn_token():
    chat = EndTokenChat((200, None))
    stops = ["end"]
    trial = TrialEngineChat(chat, {"skip_special_tokens": False, "no_stop_trim": True, "stop": stops})
    messages = []
    trained = []
    for turn in ("hi", "go", "again", "last"):
        stops.append(turn)
        messages.append({"role": "user", "content": turn})
        status, body = trial.answer("/v1/chat/completions", {"messages": messages})
        assert status == 200
        sent = chat.bodies[-1]
        assert sent["sampling_params"]["stop"] == ["end"]
        assert sent["input_ids"] == [*trained, *map(ord, turn), 9]
        reply = body["choices"][0]["message"]
        assert reply == {"role": "assistant", "content": "ok"}
        messages.append(reply)
        trained = body["training"]["tokens"]
        assert trained == [*sent["input_ids"], ord("o"), ord("k"), 9]


@pytest.mark.property
def test_the_rollout_context_bounds_the_rendered_prompt_and_its_reply():
    for characters, prefill, thinking in product(range(1, 12), (True, False), (True, False)):
        messages = [{"role": "user", "content": "a" * characters}]
        if prefill:
            messages.append({"role": "assistant", "content": "b"})
        options = {"chat_template_kwargs": {"enable_thinking": thinking}}
        # One token per role or character. A generation prompt adds an assistant role and
        # optionally two empty-think tokens. An assistant prefill omits that prompt.
        prompt_length = characters + 1 + (2 if prefill else (1 if thinking else 3))
        chat = CharacterChat("ok", max_context_tokens=10)
        status, body = chat.answer("/v1/chat/completions", {"messages": messages, **options})
        if prompt_length >= 10:
            assert chat.bodies == [] and status == 400
            error = body["error"]
            assert (error["type"], error["code"]) == ("invalid_request_error", "context_length_exceeded")
            assert error["message"].startswith("context_length_exceeded: the prompt exceeds this model's maximum")
            assert f"{prompt_length} prompt tokens fill the rollout context of 10 tokens" in error["message"]
            continue
        (sent,) = chat.bodies
        room = 10 - prompt_length
        assert (len(sent["input_ids"]), sent["sampling_params"]["max_new_tokens"]) == (prompt_length, room)
        assert status == 200 and body["choices"][0]["finish_reason"] == ("length" if room < 2 else "stop")
        assert body["usage"]["total_tokens"] == len(body["training"]["tokens"]) == prompt_length + min(room, 2)


@pytest.mark.property
@pytest.mark.parametrize("job_context", [None, 9, 65536])
@pytest.mark.parametrize("engine_context", [None, 10, 32768])
def test_rollout_generation_respects_every_configured_token_budget(job_context, engine_context) -> None:
    args = SlimeArguments(rollout_max_context_len=job_context, sglang_context_length=engine_context)
    context = rollout_context_tokens(args)
    # A three-token prompt consumes part of each context budget, but none of the response budgets.
    room = [limit - 3 for limit in (job_context, engine_context) if limit is not None]
    assert context == (min(room) + 3 if room else None)
    for agent, job, trial in product((None, 3, 4096), (None, 1, 8192), (None, 4, 2048)):
        chat = Chat((200, GENERATED), max_response_tokens=job, max_context_tokens=context)
        session = TrialEngineChat(chat, {} if trial is None else {"max_new_tokens": trial})
        request = {"messages": CHAT["messages"], **({} if agent is None else {"max_tokens": agent})}
        assert session.answer("/v1/chat/completions", request)[0] == 200
        # The 1024 default applies only if neither the agent nor the trial requested a length.
        limits = [limit for limit in (agent, job, trial) if limit is not None]
        if agent is None and trial is None:
            limits.append(1024)
        (sent,) = chat.bodies
        assert sent["sampling_params"]["max_new_tokens"] == min(limits + room), (agent, job, trial)


#: SGLang's refusal of a prompt longer than its own context, as the engines of a pilot job answered it.
ENGINE_INPUT_TOO_LONG = "The input (32803 tokens) is longer than the model's context length (32768 tokens)."


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.sampled_from(["full", "short", "invalid", "engine", "maximum", "sampling", "unavailable"]),
        min_size=1,
        max_size=20,
    )
)
@example(["full", "short", "invalid", "engine", "maximum", "sampling", "unavailable"])
def test_interleaved_trials_remember_only_their_own_last_context_refusal(events) -> None:
    answers = {
        "engine": (400, json.dumps({"error": {"message": ENGINE_INPUT_TOO_LONG}})),
        "maximum": (400, "Requested token count exceeds the model's maximum context length of 32768 tokens."),
        "sampling": (400, "sampling_params.top_k must be -1 or positive"),
        "unavailable": (503, ENGINE_INPUT_TOO_LONG),
    }

    class RefusingChat(CharacterChat):
        refusal: tuple[int, str] | None = None

        def generate(self, body, *, routing_key=None):
            if self.refusal is None:
                return super().generate(body, routing_key=routing_key)
            self.bodies.append(body)
            return self.refusal

    chat = RefusingChat("ok", max_context_tokens=10)
    trials = [TrialEngineChat(chat, {}) for _ in range(2)]
    expected = [False, False]
    assert all(not trial.context_refused for trial in trials)
    for i, event in enumerate(events):
        owner = (i // 3) % 2
        trial = trials[owner]
        before = len(chat.bodies)
        chat.refusal = answers.get(event)
        role = "tool" if event == "invalid" else "user"
        content = "abcdefgh" if event == "full" else "abcdefg"
        status, body = trial.answer("/v1/chat/completions", {"messages": [{"role": role, "content": content}]})
        assert len(chat.bodies) - before == int(event not in ("full", "invalid"))
        expected[owner] = event in ("full", "engine", "maximum")
        assert [current.context_refused for current in trials] == expected
        if event == "short":
            assert status == 200 and body["training"]["tokens"] == [
                ROLES["user"],
                *map(ord, content),
                ROLES["assistant"],
                ord("o"),
            ]
        else:
            assert status == (answers[event][0] if event in answers else 400)
            message = body["error"]["message"]
            assert (body["error"].get("code") == "context_length_exceeded") == expected[owner]
            assert message.startswith("context_length_exceeded") == expected[owner]
            if event in answers:
                assert message.endswith(answers[event][1])


HEADS = [[[-0.1, 7, None], [-2.5, 9, None]], [[-0.2, 8, None], [-1.9, 7, None]]]


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(st.integers(1, 8), st.integers(1, 5), st.integers(0, 65535), st.booleans())
@example(2, 2, 7, True)
@example(2, 2, 7, False)
def test_native_token_capture_rejects_corrupt_heads_and_recovers_on_the_next_call(
    length, width, first, limited
) -> None:
    ids = list(range(first, first + length))
    pairs = [[-(i + 1) / 10, token, None] for i, token in enumerate(ids)]
    heads = [
        [pair, *[[-2.5 - j, token + j + 1, None] for j in range(width - 1)]]
        for pair, token in zip(pairs, ids, strict=True)
    ]
    finish = "length" if limited else "stop"
    meta = {"output_token_logprobs": pairs, "weight_version": "3", "finish_reason": {"type": finish}}
    chat = Chat((200, {}), topk_logprobs=width)
    trial = TrialEngineChat(chat, {})
    payload = {**CHAT, "max_tokens": length}
    damaged = [*heads[:-1], [[float("inf"), ids[-1], None], *heads[-1][1:]]]
    for bad in (None, heads[:-1], [*heads[:-1], heads[-1][:-1]], damaged):
        chat.reply = (200, {"text": "done", "meta_info": {**meta, "output_top_logprobs": bad}})
        status, body = trial.answer("/v1/chat/completions", payload)
        assert status == 502 and "training" not in body
    chat.reply = (200, {"text": "done", "meta_info": {**meta, "output_top_logprobs": heads}})
    plain = Chat((200, {"text": "done", "meta_info": meta}))
    for client, request in [(trial, {"top_logprobs_num": width}), (plain, {})]:
        status, body = client.answer("/v1/chat/completions", payload)
        assert status == 200
        assert (chat if client is trial else plain).bodies[-1] == {
            "input_ids": [1, 2, 3],
            "sampling_params": {"max_new_tokens": length, "sampling_seed": 3, **DISTRIBUTION},
            "return_logprob": True,
            **request,
        }
        assert body["choices"] == [
            {"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": finish}
        ]
        capture = body["training"]
        assert capture["tokens"] == [1, 2, 3, *ids]
        assert capture["loss_mask"] == [1] * length and capture["rollout_log_probs"] == [pair[0] for pair in pairs]
        assert (
            capture["prompt_length"],
            capture["response_length"],
            capture["runtime_load_id"],
            capture["weight_version"],
        ) == (3, length, "slime:job", "3")
        if request:
            assert capture["topk_indices"] == [[entry[1] for entry in row] for row in heads]
            assert capture["topk_log_probs"] == [[entry[0] for entry in row] for row in heads]
        else:
            assert "topk_indices" not in capture and "topk_log_probs" not in capture


@pytest.mark.integration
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
    chat = Chat(answer)
    trial = TrialEngineChat(chat, {})
    actual, error = trial.answer(path, payload)
    assert actual == status and "error" in error and "training" not in error
    # Invalid client requests stop before generation. Malformed or refused replies reached the engine.
    assert len(chat.bodies) == int(answer != (200, GENERATED))
    chat.reply = (200, GENERATED)
    repaired, reply = trial.answer("/v1/chat/completions", CHAT)
    assert repaired == 200 and reply["training"]["tokens"][-2:] == [7, 8]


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
        use_dynamic_batch_size=True,
        balance_by_flops=False,
        balance_data=False,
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


@pytest.mark.integration
def test_slime_group_normalization_ignores_removed_rows_at_every_position():
    builder = slime_builder()
    for active in product((False, True), repeat=3):
        if not any(active):
            continue
        fields = [assembled(float(i)) if keep else removed_fields("failed", 0) for i, keep in enumerate(active)]
        data = builder.convert(slime_samples(fields))
        rewards = data["rewards"]
        assert sum(rewards) == pytest.approx(0.0, abs=1e-6)
        selected = [value for value, keep in zip(rewards, active, strict=True) if keep]
        assert all(x < y for x, y in pairwise(selected))
        for index, keep in enumerate(active):
            if not keep or len(selected) == 1:
                assert rewards[index] == 0.0
            assert data["loss_masks"][index] == ([1, 0, 1] if keep else [0])
            assert data["rollout_mask_sums"][index] == (2 if keep else 0)
            assert data["response_lengths"][index] == (3 if keep else 1)
            if keep:
                assert data["rollout_log_probs"][index] == [-0.1, 0.0, -0.2]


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

        def generate(self, body: Mapping[str, object], *, routing_key: str | None = None):
            reply = super().generate(body, routing_key=routing_key)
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


@pytest.mark.integration
def test_a_rewritten_history_keeps_every_call_as_rows_of_one_rollout(tmp_path) -> None:
    source = source_of(tmp_path, scaffold_tolerance=0)
    chat = ForkChat((200, LIMITED))
    with closing(HarborRolloutSession(source, chat=chat, model="/models/m", top_k=0, lab=ForkLab())) as session:
        fields = run_rows(session, source, 2)
    (result,) = read_task_rollout_results(tmp_path / "job")
    assert result == TaskRolloutResult("token", "add", 2, 1.0, True, "", rows=2)
    assert not fields.is_removed
    sample = FakeSample(metadata={"task": "add"})
    samples = apply_rollout(sample, fields)
    assert samples[0] is sample and samples[1].metadata is not sample.metadata
    assert [row.tokens for row in samples] == [[1, 2, 3, 7, 8], [40, 41, 42, 7, 8]]
    for row in samples:
        assert (row.rollout_id, row.index, row.group_index, row.reward) == (5, 5, 2, 1.0)
        assert (row.loss_mask, row.rollout_log_probs) == ([1, 1], [-0.1, -0.2])
        assert (row.weight_versions, row.status) == (["3"], FakeSample.Status.TRUNCATED)


def test_the_rows_of_one_rollout_share_a_reward_and_none_is_removed() -> None:
    for rows, message in (
        ((), "at least one sample"),
        ((assembled(1.0), assembled(0.5)), "share its reward"),
        ((assembled(0.0), removed_fields("failed", 0)), "a removed rollout has one row"),
    ):
        with pytest.raises(ValueError, match=message):
            RolloutFields(rows)


@pytest.mark.property
def test_only_slimes_own_reinforce_plus_plus_returns_discount_the_reward() -> None:
    for estimator, path in product(
        ("grpo", "reinforce_plus_plus", "reinforce_plus_plus_baseline"), (None, "my.returns")
    ):
        args = Args(advantage_estimator=estimator, custom_advantage_function_path=path, gamma=0.5)
        assert action_discount(args) == (0.5 if (estimator, path) == ("reinforce_plus_plus", None) else 1.0)


@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.tuples(st.integers(0, 4), st.integers(0, 3)), min_size=2, max_size=6), st.integers(1, 2))
@example([(1, 1), (3, 0)], 2)
@example([(0, 0), (2, 1), (1, 3)], 2)
def test_slime_counts_a_rollout_once_and_keeps_its_rows_in_one_step(rollouts, ranks) -> None:
    """Each rollout has a number of rows, 0 for a removed one, and a reward. Slime's own code flattens the group,
    computes the advantages and the loss denominators, and schedules the data-parallel ranks."""
    data_utils = pytest.importorskip("slime.observability.rollout_data_utils", reason="requires the Slime runtime")
    from slime.utils.dp_schedule import build_dp_schedule

    types = pytest.importorskip("slime.utils.types", reason="requires the Slime runtime")
    builder = slime_builder()
    group = [
        apply_rollout(
            types.Sample(group_index=0, index=index, metadata={"task": "add"}),
            RolloutFields((assembled(float(reward)),) * rows) if rows else RolloutFields.removed("failed", 0),
        )
        for index, (rows, reward) in enumerate(rollouts)
    ]
    # RolloutManager._get_rollout_data: it flattens by the shape of the first element at each level.
    data: list[Any] = [group]
    data_utils.validate_rollout_id_annotated(data)
    while data and isinstance(data[0], list):
        data = [item for items in data for item in items]
    converted = builder.convert(data)

    owners = [index for index, (rows, _) in enumerate(rollouts) for _ in range(max(rows, 1))]
    assert converted["rollout_ids"] == owners
    assert converted["rollout_mask_sums"] == [2 * rollouts[owner][0] for owner in owners]
    # The advantages equal those of a group whose rollouts have one row each.
    single = builder.convert(
        slime_samples([assembled(float(reward)) if rows else removed_fields("failed", 0) for rows, reward in rollouts])
    )
    assert converted["rewards"] == [single["rewards"][owner] for owner in owners]

    step_size = 2
    builder.args.max_tokens_per_gpu = 10
    layout = {"dp_size": ranks, "cp_size": 1, "vpp_size": 1, "microbatch_group_size_per_vp_stage": 1}
    partitions, micro_batches, counts, _ = build_dp_schedule(
        builder.args,
        layout,
        [len(tokens) for tokens in converted["tokens"]],
        global_batch_size=step_size,
        rollout_indices=owners,
    )
    steps: dict[int, set[int]] = {}
    for partition, batches in zip(partitions, micro_batches, strict=True):
        cursor = 0
        for step, count in enumerate(counts):
            for batch in batches[cursor : cursor + count]:
                for row in batch:
                    steps.setdefault(owners[partition[row]], set()).add(step)
            cursor += count
    kept = len(rollouts) // step_size * step_size
    assert steps == {owner: {owner // step_size} for owner in range(kept)}
    assert sorted(row for partition in partitions for row in partition) == [
        row for row, owner in enumerate(owners) if owner < kept
    ]
