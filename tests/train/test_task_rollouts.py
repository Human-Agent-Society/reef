"""Which task rollouts training scores (``training_rollout``), and how each turn gets its training capture."""

from __future__ import annotations

import asyncio
import json
import math
import socket
import threading
import urllib.request
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.evaluation.policy import PolicyModel, RolloutRequest
from reef.harness.harbor.rollouts import RolloutRow, TaskLab, TaskRolloutError, TaskRolloutRunner
from reef.protocol.samples import TaskSample
from reef.protocol.samples.generator import TaskRollout
from reef.train import task_rollouts
from reef.train.task_rollouts import (
    ChatEndpoint,
    HarborSettings,
    RolloutChat,
    RolloutSettings,
    TrainingRolloutRunner,
    run_task_batches,
    training_rollout,
)


def rollout(statuses: tuple[int, ...], answered: tuple[bool, ...]) -> TaskRollout:
    """A rollout with reward 1 and no error whose calls answered ``statuses``, each ``answered`` or not."""
    return TaskRollout(
        Path("t"),
        "t",
        "r",
        1.0,
        {"reward": 1.0},
        "",
        (),
        answered.count(False),
        (),
        None,
        model_call_statuses=statuses,
        model_calls_answered=answered,
    )


@pytest.mark.parametrize(
    ("statuses", "answered", "error"),
    [
        ((200, 200), (True, True), None),
        # A stream that failed before the last call does not end the rollout.
        ((200, 200), (False, True), None),
        ((200, 200), (True, False), "the final model call ended without a complete answer"),
        ((200, 503), (True, False), "the final model call returned HTTP 503"),
    ],
)
def test_a_rollout_whose_final_call_ended_without_a_complete_answer_has_no_training_reward(
    statuses: tuple[int, ...], answered: tuple[bool, ...], error: str | None
) -> None:
    trained = training_rollout(rollout(statuses, answered))
    if error is None:
        assert (trained.reward, trained.error) == (1.0, "")
    else:
        assert (trained.reward, trained.error, trained.rewards) == (None, error, {"reward": 1.0})


def test_a_rollout_needs_one_answered_value_for_each_status_and_answers_only_on_200() -> None:
    with pytest.raises(ValueError, match="one boolean answered value"):
        rollout((200, 200), (True,))
    with pytest.raises(ValueError, match="only a call with HTTP status 200"):
        rollout((503,), (True,))


def test_a_rollout_with_an_aborted_call_has_no_training_reward() -> None:
    # The aborted call was not the final call: the agent went on, and its last call answered.
    trained = training_rollout(replace(rollout((200, 200), (False, True)), aborted_calls=1))

    assert (trained.reward, trained.error) == (None, "the model aborted a response")


def test_a_rollout_needs_a_count_of_aborted_calls_of_at_least_zero() -> None:
    with pytest.raises(ValueError, match="aborted model calls"):
        replace(rollout((), ()), aborted_calls=-1)


class NumberedChat(RolloutChat):
    """Answers each call with an ID and tokens of its own, and finishes the call ``abort`` with an engine abort. The
    calls ``hidden abort`` and ``unfinished abort`` report the engine abort only in their ``training`` capture; the
    second has no ``finish_reason`` in its choice either.

    ``answers`` keeps each whole answer by its ID, with its ``training`` capture. The call ``wait`` sets ``waiting`` and
    is answered only when ``released`` is set.
    """

    def __init__(self) -> None:
        self.answers: dict[str, dict[str, object]] = {}
        self.guard = threading.Lock()
        self.waiting, self.released = threading.Event(), threading.Event()

    def answer(self, path: str, payload: Any) -> tuple[int, Mapping[str, Any]]:
        content = payload["messages"][-1]["content"]
        if content == "wait":
            self.waiting.set()
            assert self.released.wait(timeout=60)
        with self.guard:
            number = len(self.answers)
            message = {"role": "assistant", "content": f"answer {number}"}
            finish_reason = {"abort": "abort", "unfinished abort": None}.get(content, "stop")
            training: dict[str, object] = {
                "tokens": [1, 2, 100 + number],
                "loss_mask": [1],
                "rollout_log_probs": [-0.5],
            }
            if content.endswith(" abort"):
                training["finish_reason"] = "abort"
            completion = {
                "id": f"chatcmpl-{number}",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                "training": training,
            }
            self.answers[completion["id"]] = completion
        return 200, completion


class CallingLab(TaskLab):
    """An agent that sends one call for each of ``contents``, one after another, and gets reward 1.

    With ``ending``, the trial raises it after the calls instead. ``received`` keeps the body of each answer that the
    agent got. The agent does not wait for the answer of the call ``wait``: ``late_answers`` holds the future of it.
    """

    def __init__(
        self,
        contents: tuple[str, ...],
        chat: NumberedChat,
        *,
        streams: bool = False,
        ending: BaseException | None = None,
    ) -> None:
        self.contents = contents
        self.chat = chat
        self.streams = streams
        self.ending = ending
        self.received: list[str] = []
        self.late_answers: list[Future[str]] = []
        self.threads = ThreadPoolExecutor(max_workers=4)

    def post(self, url: str, content: str) -> str:
        body = {"model": "m", "messages": [{"role": "user", "content": content}], "stream": self.streams}
        request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read().decode()

    async def run(
        self,
        task_path: Path,
        agent: Mapping[str, object],
        *,
        key: str,
        tags: Mapping[str, str],
        overrides: Mapping[str, object],
    ) -> RolloutRow:
        url = f"{agent['kwargs']['api_base']}/chat/completions"
        for content in self.contents:
            answer = self.threads.submit(self.post, url, content)
            if content == "wait":
                self.late_answers.append(answer)
                assert await asyncio.to_thread(self.chat.waiting.wait, 60)
            else:
                self.received.append(await asyncio.wrap_future(answer))
        if self.ending is not None:
            raise self.ending
        return RolloutRow(rewards={"reward": 1.0})

    async def build_environment(self, task_path: Path, *, overrides: Mapping[str, object]) -> str:
        return ""


def training_runner(tmp_path: Path, endpoint: ChatEndpoint, lab: TaskLab) -> tuple[TrainingRolloutRunner, Path]:
    """A runner on ``endpoint`` that runs two rollouts at a time, and a task directory for it."""
    task_path = tmp_path / "add"
    task_path.mkdir()
    (task_path / "task.toml").write_text('version = "1.0"\n')
    settings = HarborSettings(concurrency=2)
    return TrainingRolloutRunner(settings, endpoint, model="m", work_dir=tmp_path / "work", lab=lab), task_path


@pytest.mark.integration
def test_a_training_runner_takes_each_setting_of_its_job_and_reports_nothing(tmp_path: Path) -> None:
    agent = {"name": "own-agent"}
    settings = HarborSettings(agent, sandbox="modal", agent_host="host", concurrency=3, verifier_timeout_reward=0.5)
    chat = NumberedChat()
    with ChatEndpoint(chat) as endpoint:
        runner = TrainingRolloutRunner(
            settings, endpoint, model="m", work_dir=tmp_path, lab=CallingLab((), chat), model_adapter="a"
        )

    assert (runner.agent, runner.environment, runner.agent_host) == (agent, "modal", "host")
    assert (runner.concurrency, runner.verifier_timeout_reward) == (3, 0.5)
    assert runner.policy_model == PolicyModel("m", "a")
    assert (runner.is_reporting, runner.is_unrecorded, runner.keeps_turns) == (False, True, True)


@pytest.mark.integration
@pytest.mark.parametrize("streams", [False, True])
def test_each_turn_gets_the_capture_of_its_own_call_and_the_agent_gets_no_capture(
    tmp_path: Path, streams: bool
) -> None:
    chat = NumberedChat()
    # The agent sends its last call twice, so two answers belong to equal requests.
    lab = CallingLab(("first", "abort", "again", "again"), chat, streams=streams)
    with ChatEndpoint(chat) as endpoint:
        runner, task_path = training_runner(tmp_path, endpoint, lab)
        request = RolloutRequest(runner.harness, runner.policy_model, str(task_path))
        rollouts = runner.run_rollouts([request, request])

    assert [(len(rollout.turns), rollout.aborted_calls, rollout.error) for rollout in rollouts] == [(3, 1, "")] * 2
    turns = [turn for rollout in rollouts for turn in rollout.turns]
    # A turn is the whole answer of the chat to that call, streamed or not.
    assert [turn.response for turn in turns] == [chat.answers[turn.response["id"]] for turn in turns]
    assert len({turn.response["id"] for turn in turns}) == 6
    assert len(lab.received) == 8 and not any("training" in body or "log_probs" in body for body in lab.received)
    # No capture outlives its rollout, not even the one of an aborted call, which no turn takes.
    assert endpoint.captures.rollouts == {}


@pytest.mark.integration
@pytest.mark.parametrize("content", ["hidden abort", "unfinished abort"])
def test_an_engine_abort_that_only_the_capture_reports_counts_and_trains_nothing(tmp_path: Path, content: str) -> None:
    chat = NumberedChat()
    lab = CallingLab(("first", content, "again"), chat)
    with ChatEndpoint(chat) as endpoint:
        runner, task_path = training_runner(tmp_path, endpoint, lab)
        with runner.shared_capture_proxy():
            rollout = runner.run(task_path)

    assert rollout.aborted_calls == 1 and rollout.model_calls_answered == (True, False, True)
    assert [turn.response["id"] for turn in rollout.turns] == ["chatcmpl-0", "chatcmpl-2"]
    assert training_rollout(rollout).reward is None, "a rollout with an engine abort trains"


@pytest.mark.integration
def test_a_call_that_is_answered_after_its_rollout_ended_leaves_no_capture(tmp_path: Path) -> None:
    chat = NumberedChat()
    lab = CallingLab(("first", "wait"), chat)
    with ChatEndpoint(chat) as endpoint:
        runner, task_path = training_runner(tmp_path, endpoint, lab)
        with runner.shared_capture_proxy():
            rollout = runner.run(task_path)
            chat.released.set()
            [late_answer] = lab.late_answers
            assert "answer 1" in late_answer.result(timeout=60)

    assert [turn.response["training"]["tokens"] for turn in rollout.turns] == [[1, 2, 100]]
    assert endpoint.captures.rollouts == {}


@pytest.mark.integration
@pytest.mark.parametrize(
    "ending", [RuntimeError("the agent failed"), asyncio.CancelledError()], ids=["fails", "cancelled"]
)
def test_a_rollout_that_fails_or_is_cancelled_leaves_no_capture(tmp_path: Path, ending: BaseException) -> None:
    chat = NumberedChat()
    lab = CallingLab(("first",), chat, ending=ending)
    with ChatEndpoint(chat) as endpoint:
        runner, task_path = training_runner(tmp_path, endpoint, lab)
        with pytest.raises(type(ending)):
            asyncio.run(runner.run_async(task_path))

    assert len(lab.received) == 1
    assert endpoint.captures.rollouts == {}


@pytest.mark.integration
def test_an_answered_call_without_a_capture_fails_its_rollout(tmp_path: Path) -> None:
    chat = NumberedChat()
    with ChatEndpoint(chat) as endpoint, ChatEndpoint(chat) as other_captures:
        runner, task_path = training_runner(tmp_path, endpoint, CallingLab(("first",), chat))
        with pytest.raises(TaskRolloutError, match="chatcmpl-0 has no training capture"):
            asyncio.run(runner.run_async(task_path, inference_url=other_captures.url))

    assert endpoint.captures.rollouts == {}


@pytest.mark.integration
@pytest.mark.parametrize(
    "header_lines",
    [b"Content-Length: abc\r\n", b"Content-Length: -1\r\n"],
    ids=["non-numeric", "negative"],
)
def test_chat_endpoint_rejects_invalid_content_length_with_400(header_lines: bytes) -> None:
    class EchoChat(RolloutChat):
        """Stateless RolloutChat test double for header rejection tests.

        Has no fields or mutable state. ``answer`` ignores ``path`` and ``payload`` and always returns
        ``(200, {"ok": True})``.
        """

        def answer(self, path: str, payload):
            return 200, {"ok": True}

    with ChatEndpoint(EchoChat()) as endpoint:
        parsed = urlsplit(endpoint.url)
        with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 0), timeout=30.0) as sock:
            sock.settimeout(30.0)
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + header_lines + b"\r\n{}")
            response = b""
            while chunk := sock.recv(4096):
                response += chunk
    status_line = response.split(b"\r\n", 1)[0]
    assert b" 400 " in status_line, f"unexpected response: {response!r}"
    assert json.loads(response.split(b"\r\n\r\n", 1)[1])["error"]["message"]


@pytest.mark.property
def test_both_rollout_settings_agree_at_the_failure_fraction_boundaries() -> None:
    values = [math.nextafter(edge, direction) for edge in (0.0, 1.0) for direction in (-math.inf, math.inf)]
    values.extend(index / 32 for index in range(-1, 34))
    for fraction in [None, *values, 0, 1, math.nan, math.inf, 10**400, True, False, "0.5"]:
        for settings_cls, extra in ((HarborSettings, {}), (RolloutSettings, {"rollouts_per_task": 2})):
            if fraction is None or (isinstance(fraction, float) and 0 < fraction < 1):
                assert settings_cls(**extra, max_failed_fraction=fraction).max_failed_fraction == fraction
            else:
                with pytest.raises(ValueError, match="max_failed_fraction must be a number between 0 and 1"):
                    settings_cls(**extra, max_failed_fraction=fraction)


@pytest.mark.property
@given(
    repeats=st.integers(2, 128),
    deadline=st.none() | st.floats() | st.integers(-(2**63), 2**63) | st.booleans() | st.text(max_size=10),
)
@example(repeats=2, deadline=0)
@example(repeats=3, deadline=-1)
@example(repeats=4, deadline=math.inf)
@example(repeats=2, deadline=math.nan)
@example(repeats=3, deadline=True)
@example(repeats=4, deadline=math.nextafter(0.0, 1.0))
def test_a_step_deadline_is_a_positive_finite_number_of_seconds(repeats: int, deadline: Any) -> None:
    fields = {"rollouts_per_task": repeats, "step_deadline_seconds": deadline}
    if deadline is None or (type(deadline) in (float, int) and deadline > 0 and math.isfinite(deadline)):
        direct = RolloutSettings(rollouts_per_task=repeats, step_deadline_seconds=deadline)
        queued = task_rollouts.task_rollout_settings({"rollout": fields}, "rollout", RolloutSettings)
        assert queued == direct
        assert queued.step_deadline_seconds == deadline
        assert queued.rollouts_per_task == repeats
    else:
        with pytest.raises(ValueError, match="step_deadline_seconds"):
            RolloutSettings(rollouts_per_task=repeats, step_deadline_seconds=deadline)
        with pytest.raises(ValueError, match="step_deadline_seconds"):
            task_rollouts.task_rollout_settings({"rollout": fields}, "rollout", RolloutSettings)


@pytest.mark.integration
@pytest.mark.parametrize(("step_deadline_seconds", "tasks_run"), [(None, 3), (15.0, 2), (5.0, 1)])
def test_no_new_task_starts_after_the_step_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step_deadline_seconds: float | None, tasks_run: int
) -> None:
    clock = [0.0]
    monkeypatch.setattr(task_rollouts, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    chat = NumberedChat()
    with ChatEndpoint(chat) as endpoint:
        runner, _ = training_runner(tmp_path, endpoint, CallingLab((), chat))

        async def run_for_five_seconds(task_path: Path) -> TaskRollout:
            clock[0] += 5.0
            return replace(rollout((), ()), task_path=task_path)

        monkeypatch.setattr(runner, "run_async", run_for_five_seconds)
        tasks = [TaskSample(tmp_path / f"task-{index}") for index in range(3)]
        for task in tasks:
            task.task_path.mkdir()
            (task.task_path / "task.toml").touch()
        settings = RolloutSettings(rollouts_per_task=2, concurrency=2, step_deadline_seconds=step_deadline_seconds)
        executed, rollouts = run_task_batches(runner, tasks, settings)

    assert executed == tasks[:tasks_run]
    assert [rollout.task_path for rollout in rollouts] == [task.task_path for task in executed for _ in range(2)]


@pytest.mark.unit
def test_a_free_slot_starts_the_next_group_while_a_slow_rollout_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = NumberedChat()
    with ChatEndpoint(chat) as endpoint:
        runner, first = training_runner(tmp_path, endpoint, CallingLab((), chat))
        second = tmp_path / "next"
        second.mkdir()
        (second / "task.toml").touch()
        next_started = asyncio.Event()
        started: list[Path] = []

        async def run(task_path: Path) -> TaskRollout:
            started.append(task_path)
            if len(started) == 1:
                await asyncio.wait_for(next_started.wait(), timeout=3)
            if task_path == second:
                next_started.set()
            return replace(rollout((), ()), task_path=task_path)

        monkeypatch.setattr(runner, "run_async", run)
        tasks = [TaskSample(first), TaskSample(second)]
        settings = RolloutSettings(rollouts_per_task=3, concurrency=2, step_deadline_seconds=30)
        executed, rollouts = run_task_batches(runner, tasks, settings)
    assert executed == tasks
    assert started == [first] * 3 + [second] * 3
    assert [result.task_path for result in rollouts] == started


@pytest.mark.unit
def test_deadline_groups_share_a_template_and_do_not_build_skipped_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = NumberedChat()
    with ChatEndpoint(chat) as endpoint:
        runner, first = training_runner(tmp_path, endpoint, CallingLab((), chat))
        second = tmp_path / "skipped"
        second.mkdir()
        (second / "task.toml").touch()
        builds: list[Path] = []

        async def build(task_path: Path, slots: asyncio.Semaphore) -> str:
            async with slots:
                builds.append(task_path)
                await asyncio.sleep(0)
                return ""

        async def run(task_path: Path) -> TaskRollout:
            return replace(rollout((), ()), task_path=task_path)

        monkeypatch.setattr(runner, "run_async", run)
        monkeypatch.setattr(runner, "build_task_environment", build)
        monkeypatch.setattr(runner, "builds_environment_first", lambda path: True)
        decisions = iter([True, False])
        requests = [
            RolloutRequest(runner.harness, runner.policy_model, str(path))
            for path in (first, first, second)
            for _ in range(2)
        ]
        completed = runner.run_rollouts(requests, group_size=2, admit_next=lambda: next(decisions))
    assert builds == [first]
    assert [result.task_path for result in completed] == [first] * 4


@pytest.mark.unit
@settings(deadline=None)
@given(st.integers(2, 4), st.integers(1, 7), st.booleans())
@example(2, 1, False)
@example(2, 3, True)
def test_an_admitted_group_keeps_its_slot_through_remote_builds(group_size, deadline, prepared_second):
    built, started, checked_at = [], [], []

    async def build(path, slots):
        async with slots:
            built.append(path.name)
            await asyncio.sleep(0)
            return ""

    async def run(path):
        started.append(path.name)
        await asyncio.sleep(0)
        return replace(rollout((), ()), task_path=path)

    def admit():
        # Each rollout takes one tick. Environment builds do not advance the clock.
        checked_at.append(len(started))
        return len(started) < deadline

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        runner = TaskRolloutRunner(
            scenario="s",
            model=None,
            reef_url=None,
            is_reporting=False,
            is_unrecorded=True,
            work_dir=root / "work",
            lab=CallingLab((), NumberedChat()),
            environment="e2b",
            concurrency=1,
        )
        patch.setattr(runner, "build_task_environment", build)
        patch.setattr(runner, "builds_environment_first", lambda path: not prepared_second or path.name != "B")
        patch.setattr(runner, "run_async", run)
        requests = []
        for name in "ABC":
            path = root / name
            path.mkdir()
            (path / "task.toml").touch()
            requests.extend([RolloutRequest(runner.harness, None, str(path))] * group_size)
        completed = runner.run_rollouts(requests, group_size=group_size, admit_next=admit)

    admitted = "ABC"[: (deadline + group_size - 1) // group_size]
    assert started == [name for name in admitted for _ in range(group_size)]
    assert [result.task_path.name for result in completed] == started
    assert built == [name for name in admitted if not prepared_second or name != "B"]
    assert checked_at == [group_size * i for i in range(1, min(len(admitted), 2) + 1)]
