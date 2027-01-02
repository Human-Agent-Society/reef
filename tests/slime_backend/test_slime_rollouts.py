"""Harbor rollouts as the generate step of Slime's own loop, with fakes of Slime's ``Sample`` and of the engines.

These tests need no Ray, torch or Slime. ``test_slime_task_jobs`` checks the driver, and ``test_slime_rollout_rewards``
checks the fields against Slime's real ``Sample`` and ``BatchBuilder`` where Slime is installed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import shutil
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping
from contextlib import closing
from functools import partial
from itertools import product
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
from reef.execution.sandbox import docker_leftovers
from reef.execution.sandbox.process import SandboxCapacityError
from reef.harness.harbor.event_loops import LoopFreeLocks, ThreadLoggingWorker
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.harbor.terminus import ContextEndedTerminus2
from reef.storage.durable_files import write_json
from reef.train.slime_backend import rollouts as slime_rollouts
from reef.train.slime_backend.dataset import DATASET_FILE
from reef.train.slime_backend.engine_chat import PromptReuse
from reef.train.slime_backend.generated_results import GeneratedResults
from reef.train.slime_backend.objectives.native import SLIME_SYNC_ROLLOUT_PATH, TASK_ASYNC_ROLLOUT_PATH
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import (
    TASK_ROLLOUTS_FILE,
    RolloutFields,
    SampleFields,
    TaskRolloutResult,
    append_rollout_row,
    apply_fields,
    check_rollout_can_train,
    check_rollout_failure_rate,
    task_job_metrics,
)
from reef.train.slime_backend.rollouts import (
    GENERATE_FUNCTION_PATH,
    HarborRolloutSession,
    check_task_job_options,
    check_weights_age_limit,
    generate_task_rollout,
)
from reef.train.task_rollouts import TooManyRolloutsFailedError
from tests.support.cancellation import cancel_twice
from tests.support.slime_rollout_sessions import (
    GENERATED,
    LIMITED,
    ROLES,
    AgentLab,
    Args,
    CharacterChat,
    Chat,
    FakeSample,
    ForkChat,
    post,
    result,
    run_one,
    run_rows,
    source_of,
)
from tests.support.slime_rollouts import read_task_rollout_results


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
        "reusable_prompt_tokens": 0,
        "recomputed_prompt_share": None,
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


class QuotaLab(AgentLab):
    """A lab of a provider that runs at most ``quota`` sandboxes and refuses more.

    ``started`` holds the names of the tasks in the order of their starts, refused ones too. The first ``together``
    rollouts ask the provider once all of them have started. Each accepted rollout ends once ``release`` is set.
    """

    def __init__(self, quota: int, together: int = 1) -> None:
        super().__init__()
        self.first = [threading.Barrier(together, timeout=30)] * together
        self.quota = threading.BoundedSemaphore(quota)
        self.release = threading.Event()
        self.started: list[str] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.started.append(task_path.name)
        if self.first:
            self.first.pop().wait()
        if not self.quota.acquire(blocking=False):
            raise SandboxCapacityError("no capacity")
        try:
            while not self.release.is_set():
                await asyncio.sleep(0.01)
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        finally:
            self.quota.release()


@pytest.mark.integration
def test_a_provider_that_refuses_more_loses_few_rollouts_and_the_others_wait_in_order(tmp_path, sessions) -> None:
    source = source_of(tmp_path, concurrency=4)
    ((_, path),) = source.tasks
    tasks = []
    for index in range(12):
        task = tmp_path / "tasks" / f"task-{index:02}"
        shutil.copytree(path, task)
        tasks.append(task)
    lab = QuotaLab(quota=2, together=4)
    session = sessions(source, lab)

    async def scenario() -> list[RolloutFields]:
        running = [asyncio.create_task(session.run(task.name, task, 0)) for task in tasks]
        cancelled = asyncio.create_task(session.run("cancelled", Path(path), 0))
        while session.slot_limit.limit != 2 or session.slot_limit.taken != 2:
            await asyncio.sleep(0.01)
        # The provider is full, so the session asks for no more, and a cancelled wait leaves no rollout behind.
        await asyncio.sleep(0.05)
        assert len(lab.started) == 4
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        lab.release.set()
        return await asyncio.gather(*running)

    fields = asyncio.run(scenario())
    assert sum(value.is_removed for value in fields) == 2
    assert sorted(lab.started[:4]) == [task.name for task in tasks[:4]]
    # Two run at once now, so each can overtake only the one that started with it.
    assert all(abs(int(name[-2:]) - place) <= 1 for place, name in enumerate(lab.started[4:], start=4))
    rows = read_task_rollout_results(tmp_path / "job")
    assert [row.cause for row in rows].count("sandbox_capacity") == 2 and len(rows) == len(tasks)
    assert session.slot_limit.taken == 0


@pytest.mark.integration
@pytest.mark.parametrize("builds", [False, True], ids=["rollouts", "builds"])
def test_closing_a_session_removes_what_still_waits_for_a_slot(tmp_path, sessions, monkeypatch, builds) -> None:
    source = source_of(tmp_path, concurrency=1)
    ((_, path),) = source.tasks
    lab = QuotaLab(quota=1)
    session = sessions(source, lab)

    async def scenario() -> list[RolloutFields]:
        running = asyncio.create_task(session.run("running", Path(path), 0))
        while not lab.started:
            await asyncio.sleep(0.01)
        # From here on a task needs a build first, which waits for a slot like a rollout.
        monkeypatch.setattr(session.runner, "builds_environment_first", lambda task_path: builds)
        waiting = [asyncio.create_task(session.run(f"waiting-{index}", Path(path), 0)) for index in range(3)]
        await asyncio.sleep(0.05)
        session.close()
        fields = await asyncio.wait_for(asyncio.gather(*waiting), 10)
        lab.release.set()
        await running
        return fields

    fields = asyncio.run(scenario())
    assert all(value.is_removed and "newer driver" in value.error for value in fields)
    assert len(lab.started) == 1 and lab.builds == [] and session.slot_limit.taken == 0
    assert [row.task for row in read_task_rollout_results(Path(source.job_directory))] == ["running"]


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
        # The provider refused the last build for want of capacity, so the session asks for one sandbox at a time.
        assert session.slot_limit.limit == 1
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


@pytest.mark.property
def test_an_age_limit_needs_overlapping_rollouts_and_room_for_every_prefetched_batch() -> None:
    with pytest.raises(ValueError, match="needs --rollout-function-path"):
        check_weights_age_limit(Args(), 4)
    check_weights_age_limit(Args(), None)
    for factor, limit in product(range(4), range(1, 6)):
        args = Args(rollout_function_path=TASK_ASYNC_ROLLOUT_PATH, fully_async_group_prefetch_factor=factor)
        if limit < 1 + factor:
            with pytest.raises(ValueError, match=f"max_weights_age must be at least {1 + factor}"):
                check_weights_age_limit(args, limit)
        else:
            check_weights_age_limit(args, limit)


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
        "reusable_prompt_tokens": 0,
        "recomputed_prompt_share": None,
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
def test_a_rollout_manager_removes_only_the_trials_that_it_did_not_run(tmp_path, monkeypatch) -> None:
    removed: list[list[str]] = []
    monkeypatch.setattr(docker_leftovers, "remove_leftover_trials", lambda trials: removed.append(sorted(trials)))
    monkeypatch.setattr(slime_rollouts, "OWN_JOB_DIRECTORIES", set())
    for sandbox, expected in (("modal", []), ("docker", [["add__one"]])):
        source = source_of(tmp_path, sandbox=sandbox)
        trials = Path(source.job_directory) / "rollouts" / "lab" / "trials"
        (trials / "add__one").mkdir(parents=True, exist_ok=True)
        slime_rollouts.remove_killed_trials(source)
        assert removed == expected
    # The process now runs trials of the job, which a later driver's session must leave to their own cleanup.
    (trials / "add__two").mkdir()
    slime_rollouts.remove_killed_trials(dataclasses.replace(source, token="new-driver"))
    assert removed == [["add__one"]]


HEADS = [[[-0.1, 7, None], [-2.5, 9, None]], [[-0.2, 8, None], [-1.9, 7, None]]]


def test_a_job_reports_the_share_of_repeated_prompts_that_the_engines_computed_again(tmp_path, caplog) -> None:
    source = source_of(tmp_path)
    records = [
        TaskRolloutResult("token", "add", 0, 1.0, True, "", reusable_tokens=300, recomputed_tokens=60),
        TaskRolloutResult("token", "add", 0, None, False, "stopped", reusable_tokens=100, recomputed_tokens=0),
        # Written by an earlier Reef.
        TaskRolloutResult("token", "add", 1, 1.0, True, ""),
    ]
    assert records[2].to_record().keys().isdisjoint({"reusable_tokens", "recomputed_tokens"})
    for record in records:
        append_rollout_row(tmp_path, record.to_record())
    assert read_task_rollout_results(tmp_path) == tuple(records)
    assert GeneratedResults(tmp_path, source).final_metrics()["recomputed_prompt_share"] == 0.15
    assert "sglang-enable-hierarchical-cache" not in caplog.text
    worse = TaskRolloutResult("token", "add", 1, 1.0, True, "", reusable_tokens=100, recomputed_tokens=40)
    append_rollout_row(tmp_path, worse.to_record())
    assert GeneratedResults(tmp_path, source).final_metrics()["recomputed_prompt_share"] == 0.2
    assert "20% of 500 repeated prompt tokens" in caplog.text and "sglang-enable-hierarchical-cache" in caplog.text
    with pytest.raises(ValueError, match="reusable"):
        TaskRolloutResult("token", "add", 0, 1.0, True, "", reusable_tokens=1, recomputed_tokens=2)


def test_a_rollout_keeps_what_its_engine_computed_again(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(slime_rollouts, "PromptReuse", partial(PromptReuse, block=1))
    source = source_of(tmp_path)
    chat = Chat((200, {**GENERATED, "meta_info": {**GENERATED["meta_info"], "cached_tokens": 3}}))
    with closing(
        HarborRolloutSession(source, chat=chat, model="/models/m", top_k=0, lab=AgentLab(turns=2))
    ) as session:
        run_rows(session, source)
    (row,) = read_task_rollout_results(tmp_path / "job")
    # The second prompt repeats 1, 2, 3 and 7, of which the engine still held three.
    assert (row.reusable_tokens, row.recomputed_tokens) == (4, 1)
