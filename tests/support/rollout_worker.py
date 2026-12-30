"""Shared fakes, constants, and helpers for the ``test_rollout_worker*`` test modules."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from unittest.mock import Mock

from reef_client.serve import CapturedTurn
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until

from reef.artifact.artifact import Artifact
from reef.core.errors import UpstreamLimit
from reef.core.evaluation.calls import EvaluationCall, EvaluationTrajectory
from reef.core.evaluation.policy import PolicyModel
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    template_item_id,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service import artifact_endpoint
from reef.evaluation.service.endpoints import (
    CandidateArtifacts,
    CandidateEndpoint,
    CandidateEndpoints,
    LocalCandidateEndpoints,
)
from reef.evaluation.service.harnesses import TreeHarness
from reef.evaluation.service.rollout_preparer import PreparedRollout, RolloutPreparer
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.http import HttpInferenceHandler
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


def candidate_artifacts() -> Mock:
    """A mock candidate provider whose ``hold_task`` holds nothing, as the default of ``CandidateArtifacts``."""
    artifacts = Mock(spec=CandidateArtifacts)
    artifacts.hold_task.side_effect = lambda path: nullcontext()
    return artifacts


def rollout(repeat: int = 0) -> EvaluationRollout:
    return EvaluationRollout(
        "s",
        "e1",
        "artifact-1",
        "weights",
        2,
        "add",
        repeat,
        PolicyModel("m", "a"),
        {"name": "x"},
        "docker",
        {"weights": "artifact-1"},
    )


class ServedWorker(EvaluationRolloutWorker):
    """A worker whose candidate needs no start."""

    def served_candidate(
        self, rollout: EvaluationRollout, lease_lost: threading.Event, attempt: int
    ) -> ServedArtifact | None:
        return None


class UnreachableEndpoints(CandidateEndpoints):
    """Endpoints that cannot serve the candidate; they keep each call, and refuse the call at ``refused_index``."""

    def __init__(self, refused_index: int | None = None) -> None:
        self.calls: list[EvaluationCall] = []
        self.trajectories: list[EvaluationTrajectory] = []
        self.refused_index = refused_index

    def task_directory(self, rollout: EvaluationRollout) -> Path:
        return Path("/tasks") / rollout.task_name

    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        return self.task_directory(rollout), rollout.task_digest

    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        raise ConnectionError("the candidate cannot be served")
        yield CandidateEndpoint("http://unused", None)

    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        if call.summary.index == self.refused_index:
            raise OSError("the database is gone")
        self.calls.append(call)

    def add_trajectory(self, rollout: EvaluationRollout, trajectory: EvaluationTrajectory) -> None:
        self.trajectories.append(trajectory)


class OpenEndpoints(UnreachableEndpoints):
    """Task-root endpoints for worker tests, with an address supplied by ``open``.

    Values have a ``Path`` root and the inherited call and trajectory lists, initially empty, with no refused call index.
    ``task_directory`` creates ``root / rollout.task_name``, writes an empty ``task.toml``, and returns that directory.
    File errors propagate. Call and trajectory recording follow ``UnreachableEndpoints``.
    The default ``open`` ignores its inputs and yields ``http://127.0.0.1:9`` with no token or server.
    Subclasses can supply a live address for tests whose agents make calls.
    """

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root

    def task_directory(self, rollout: EvaluationRollout) -> Path:
        task = self.root / rollout.task_name
        task.mkdir(parents=True, exist_ok=True)
        (task / "task.toml").write_text("")
        return task

    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        yield CandidateEndpoint("http://127.0.0.1:9", None)


class NoSandboxLab(TaskLab):
    """A lab whose trial writes its exception to its trial directory under ``root`` and ends with no call."""

    def __init__(self, root: Path) -> None:
        self.root = root

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        trial = self.root / key
        trial.mkdir(parents=True)
        (trial / "exception.txt").write_text("SandboxError: the image did not build")
        return RolloutRow(rewards={}, error="the sandbox did not start", trial_uri=trial.as_uri())

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


class ReadingObserver(TrialObserver):
    """Keeps each trial and the exception text in its directory; raises after it keeps them when ``failing``."""

    def __init__(self, failing: bool = False) -> None:
        self.trials: list[tuple[EvaluationTrial, str]] = []
        self.failing = failing

    def observe(self, trial: EvaluationTrial) -> None:
        assert trial.directory is not None
        self.trials.append((trial, (trial.directory / "exception.txt").read_text()))
        if self.failing:
            raise OSError("the log store is gone")


#: Whether the block of a ``RecordingPreparer`` is open in this context.
PREPARATION_OPEN: ContextVar[bool] = ContextVar("preparation_open", default=False)


class RecordedLab(TaskLab):
    """A lab that adds ``("trial", <the agent's name>, <PREPARATION_OPEN>)`` to ``events`` and runs the trial in
    ``inner``."""

    def __init__(self, inner: TaskLab, events: list[object]) -> None:
        self.inner = inner
        self.events = events

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.events.append(("trial", agent["name"], PREPARATION_OPEN.get()))
        return await self.inner.run(task_path, agent, key=key, tags=tags, overrides=overrides)

    async def build_environment(self, task_path, *, overrides) -> str:
        return await self.inner.build_environment(task_path, overrides=overrides)


class RecordedPreparation(PreparedRollout):
    """The preparation that ``RecordingPreparer`` gives. It wraps the lab in a ``RecordedLab`` on ``events``."""

    def __init__(self, rollout: EvaluationRollout, events: list[object]) -> None:
        super().__init__(rollout)
        self.events = events

    def wrap_lab(self, lab: TaskLab) -> TaskLab:
        return RecordedLab(lab, self.events)


class RecordingPreparer(RolloutPreparer):
    """A preparer that replaces the fields ``changes`` of each rollout and sets ``PREPARATION_OPEN`` in its block.

    ``events`` lists what happened, in order: ``("open", <the queued rollout>, <the attempt>)``, the trial
    (``RecordedLab``) and ``"close"``. ``close_error`` is raised as the block closes, when it is not None.
    """

    def __init__(self, changes: Mapping[str, object] | None = None, close_error: BaseException | None = None) -> None:
        self.changes = dict(changes or {})
        self.close_error = close_error
        self.events: list[object] = []

    @contextmanager
    def prepare(self, rollout: EvaluationRollout, attempt: int) -> Iterator[PreparedRollout]:
        self.events.append(("open", rollout, attempt))
        token = PREPARATION_OPEN.set(True)
        try:
            yield RecordedPreparation(replace(rollout, **self.changes), self.events)
        finally:
            PREPARATION_OPEN.reset(token)
            self.events.append("close")
            if self.close_error is not None:
                raise self.close_error


class HeldTaskEndpoints(OpenEndpoints):
    """``OpenEndpoints`` whose ``held_task_version`` records whether its block is open (``holding``)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.holding = False

    @contextmanager
    def held_task_version(self, rollout: EvaluationRollout) -> Iterator[tuple[Path, str | None]]:
        self.holding = True
        try:
            yield self.task_version(rollout)
        finally:
            self.holding = False


class HoldCheckingLab(NoSandboxLab):
    """A ``NoSandboxLab`` that records, at the end of each trial, whether ``endpoints`` hold the task directory."""

    def __init__(self, root: Path, endpoints: HeldTaskEndpoints) -> None:
        super().__init__(root)
        self.endpoints = endpoints
        self.held_at_end: list[bool] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        self.held_at_end.append(self.endpoints.holding)
        return row


class SandboxErrorLab(NoSandboxLab):
    """A lab whose trial of a task in ``tasks`` (of every task when it is None) ends as Harbor records an error of the
    class ``exception_type`` that ended the trial, with the error ``error``. A trial of another task ends as
    ``NoSandboxLab``'s, with no result file."""

    def __init__(self, root: Path, exception_type: str, error: str, tasks: frozenset[str] | None = None) -> None:
        super().__init__(root)
        self.exception_type = exception_type
        self.error = error
        self.tasks = tasks

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        if self.tasks is not None and Path(task_path).name not in self.tasks:
            return row
        result = {"exception_info": {"exception_type": self.exception_type, "exception_message": self.error}}
        (self.root / key / "result.json").write_text(json.dumps(result))
        return replace(row, error=self.error)


class AnsweringEndpoints(OpenEndpoints):
    """Endpoints for the failed-score test's model call, with the state and task operations of ``OpenEndpoints``.

    Values add no instance state. ``open`` ignores its inputs and starts an HTTP server on an unused loopback port.
    It yields that server's URL with no token; ``Handler`` defines its responses.
    Context exit stops and closes the server, including when the caller raises. Server setup errors propagate.
    """

    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        class Handler(BaseHTTPRequestHandler):
            """One request handler, constructed by this endpoint's server with only ``BaseHTTPRequestHandler`` state.

            ``do_POST`` accepts a body with a nonnegative integer ``Content-Length``, or an empty body without that header.
            It reads that many bytes and returns HTTP 200 with the JSON body of ``ANSWER``.
            The response has ``Content-Type: application/json`` and the body's byte length as ``Content-Length``.
            Invalid length conversion and I/O errors propagate. ``log_message`` ignores its arguments and writes nothing.
            Other request handling follows ``BaseHTTPRequestHandler``.
            """

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                body = json.dumps(ANSWER[1]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield CandidateEndpoint(f"http://127.0.0.1:{server.server_port}", None)
        finally:
            server.shutdown()
            server.server_close()


class CalledThenFailedLab(TaskLab):
    """A stateless ``TaskLab`` for the worker test of a failure after a model call.

    ``run`` requires ``agent["kwargs"]`` to be a mapping with an ``api_base`` string naming a reachable HTTP base URL.
    It ignores ``task_path``, ``key``, ``tags``, ``overrides``, and all other agent entries.
    It POSTs ``{"model": "m", "messages": []}`` as JSON to ``{api_base}/chat/completions``, with a 10-second timeout.
    After reading the response, it returns a ``RolloutRow`` with empty rewards and no trial URI.
    Its error is ``VerifierTimeoutError: the verifier ran past 600 s``.
    Input and request errors propagate; the lab keeps no state or trial files.
    ``build_environment`` ignores both inputs and returns ``""`` to simulate a successful build without starting an environment.
    """

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        api_base = cast(Mapping[str, str], agent["kwargs"])["api_base"]
        request = urllib.request.Request(
            f"{api_base}/chat/completions",
            data=b'{"model": "m", "messages": []}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
        return RolloutRow(rewards={}, error="VerifierTimeoutError: the verifier ran past 600 s", trial_uri=None)

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


class TimedOutThenScoredLab(CalledThenFailedLab):
    """A lab whose agent calls the model and runs out of the task's time, and whose verifier then scores what the agent
    left: Harbor records ``AgentTimeoutError`` in the trial's ``result.json`` under ``root``, with a reward of 0.25."""

    def __init__(self, root: Path) -> None:
        self.root = root

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        trial = self.root / key
        trial.mkdir(parents=True)
        error = "AgentTimeoutError: the agent ran past 900 s"
        result = {"exception_info": {"exception_type": "AgentTimeoutError", "exception_message": error}}
        (trial / "result.json").write_text(json.dumps(result))
        return RolloutRow(rewards={"reward": 0.25}, error=error, trial_uri=trial.as_uri())


class CalledThenVerifierSandboxErrorLab(CalledThenFailedLab):
    """A lab whose agent calls the model, and whose separate verifier's sandbox then ends the trial with an error of
    the class ``exception_type`` and the error ``error``, as Harbor records it in the trial's ``result.json`` under
    ``root``."""

    def __init__(self, root: Path, exception_type: str, error: str) -> None:
        self.root = root
        self.exception_type = exception_type
        self.error = error

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        trial = self.root / key
        trial.mkdir(parents=True)
        result = {"exception_info": {"exception_type": self.exception_type, "exception_message": self.error}}
        (trial / "result.json").write_text(json.dumps(result))
        return RolloutRow(rewards={}, error=self.error, trial_uri=trial.as_uri())


def turn(path: str, status: int, response: dict[str, object] | None) -> CapturedTurn:
    return CapturedTurn("", path, status, {"messages": []}, response, None, False, 2.0, at=100.0)


class ServingRefusedWorker(EvaluationRolloutWorker):
    """A worker that fails the test when it asks to serve a candidate."""

    def served_candidate(
        self, rollout: EvaluationRollout, lease_lost: threading.Event, attempt: int
    ) -> ServedArtifact | None:
        raise AssertionError("a rollout that cannot run serves no candidate")


class ToolTaskEndpoints(OpenEndpoints):
    """Endpoints whose task asks its agent for an SSE MCP server."""

    def task_directory(self, rollout: EvaluationRollout) -> Path:
        task = super().task_directory(rollout)
        (task / "task.toml").write_text(
            '[[environment.mcp_servers]]\nname = "search"\ntransport = "sse"\nurl = "http://search:8000/sse"\n'
        )
        return task


class HeldEndpoints(UnreachableEndpoints):
    """Endpoints whose store keeps a call only once ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        assert self.release.wait(10)
        super().add_call(rollout, call)


RATE, PAYMENT, ACCESS = UpstreamLimit.RATE, UpstreamLimit.PAYMENT, UpstreamLimit.ACCESS

ANSWER = (200, {"choices": [{"message": {"role": "assistant", "content": "5"}, "finish_reason": "stop"}]}, {})

WRAPPED_402 = (
    402,
    {"error": {"message": 'Provider - {"error":{"code":402}}', "type": None, "param": None, "code": "402"}},
    {},
)

IN_FLIGHT = (
    402,
    {"error": {"code": 402, "metadata": {"limit_source": "openrouter_in_flight_budget"}}},
    {"Retry-After": "1"},
)

RATE_LIMITED_ERROR = re.compile(
    r"the model provider refused \d+ of the rollout's model calls, the last one with HTTP 429 \(rate_limit\)\. "
    r"Retry after (\d+) s\."
)

PAYMENT_ERROR = (
    "the model provider refused 1 of the rollout's model calls, the last one with HTTP 402 (payment_required). "
    "Check the provider balance or key limit, or reduce the request size before retrying."
)

ACCESS_ERROR = (
    "the model provider refused 1 of the rollout's model calls, the last one with HTTP {status} (access_denied). "
    "Check the provider key and its permissions before retrying."
)


@contextmanager
def scripted_provider(replies: list[tuple[int, dict, dict[str, str]]]) -> Iterator[tuple[str, list[dict]]]:
    """A model provider on loopback that answers the calls in order with ``replies``, and with the last one after
    them. Each reply is a status, a JSON body and headers. It yields its URL and the list of each call's JSON body.
    A test can change ``replies`` in place, as a provider whose account gets credits again."""
    bodies: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, body, headers = replies[min(len(bodies), len(replies)) - 1]
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", bodies
    finally:
        server.shutdown()
        server.server_close()


class ProviderRuntime(InferenceRuntime):
    """A runtime that answers each call of any artifact from the provider at ``base_url``, through Reef's HTTP
    handler, as a hosted sampler does. It loads nothing and serves no route."""

    def __init__(self, base_url: str) -> None:
        super().__init__(base_url=base_url)
        self.handler = HttpInferenceHandler(base_url, timeout_s=10, error_label="inference provider")

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.handler

    @property
    def serves_any_artifact(self) -> bool:
        return True

    def activate_checkpoint(self, artifact, *, scenario=None) -> str:
        return "load-0"

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        return None


class CallingLab(TaskLab):
    """A test ``TaskLab`` that sends a fixed schedule of chat calls to the rollout's endpoint and starts no sandbox.

    Values: ``calls`` is a positive int (number of requests per trial); ``reward`` is the reward written by each
    trial, a float, or None for a verifier that writes no reward; ``fails_after_refusal`` is a bool controlling
    whether a non-200 final status produces an agent error; ``tool_calls`` is None (no call carries ``tools``) or a
    tuple of bools with ``len(tool_calls) == calls`` where ``tool_calls[i]`` says whether step ``i`` carries a
    non-empty ``tools`` list; ``statuses`` records the HTTP status of every call across trials in call order;
    ``runs`` is the non-negative count of ``run`` calls.

    Purpose: rollout-worker tests pass it to ``provider_rollouts`` to simulate an agent's call sequence against a
    scripted provider. ``run`` requires ``agent["kwargs"]["api_base"]``, sends ``calls`` ``POST /chat/completions``
    requests (continuing after non-200 replies), increments ``runs``, and returns
    ``RolloutRow(rewards={"reward": reward}, error=..., trial_uri=None)``, with no rewards for a ``reward`` of None,
    and with an ``AgentError`` string iff ``statuses[-1] != 200`` and ``fails_after_refusal`` is True, else
    ``error=None``. ``build_environment`` returns ``""``. Construction raises ``ValueError`` if ``calls < 1`` or
    ``tool_calls`` does not have one bool per step."""

    def __init__(
        self,
        calls: int,
        reward: float | None,
        *,
        fails_after_refusal: bool = True,
        tool_calls: Sequence[bool] | None = None,
    ) -> None:
        if isinstance(calls, bool) or not isinstance(calls, int) or calls < 1:
            raise ValueError("calls is a positive integer")
        schedule: tuple[bool, ...] | None = None
        if tool_calls is not None:
            schedule = tuple(tool_calls)
            if len(schedule) != calls or not all(isinstance(flag, bool) for flag in schedule):
                raise ValueError("tool_calls has one bool for each call")
        self.calls = calls
        self.reward = reward
        self.fails_after_refusal = fails_after_refusal
        self.tool_calls = schedule
        self.statuses: list[int] = []
        self.runs = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.runs += 1
        api_base = cast(Mapping[str, str], agent["kwargs"])["api_base"]
        for step in range(self.calls):
            body: dict[str, object] = {"model": "m", "messages": [{"role": "user", "content": f"step {step}"}]}
            if self.tool_calls is not None and self.tool_calls[step]:
                body["tools"] = [{"type": "function", "function": {"name": "bash"}}]
            request = urllib.request.Request(
                f"{api_base}/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    self.statuses.append(response.status)
            except urllib.error.HTTPError as exc:
                self.statuses.append(exc.code)
        last = self.statuses[-1]
        error = f"AgentError: the model call answered {last}" if last != 200 and self.fails_after_refusal else None
        rewards = {} if self.reward is None else {"reward": self.reward}
        return RolloutRow(rewards=rewards, error=error, trial_uri=None)

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def provider_rollouts(
    tmp_path: Path,
    provider_url: str,
    lab: TaskLab,
    repeats: int = 1,
    *,
    rollout_preparer: RolloutPreparer | None = None,
) -> tuple[WorkQueue, list[EvaluationRollout], ServedWorker, Mock]:
    """``repeats`` queued rollouts of one task, in queue order, whose candidate the provider at ``provider_url``
    answers through one runtime; the worker that runs them in ``lab`` through the evaluation's own endpoints and
    capture proxy, each prepared by ``rollout_preparer``; and the mock candidate store that keeps their calls."""
    task = tmp_path / "tasks" / "add"
    task.mkdir(parents=True)
    (task / "task.toml").write_text("")
    artifacts = candidate_artifacts()
    artifacts.candidate.return_value = (
        ProviderRuntime(provider_url),
        Artifact(SnapshotRef(revision="storage:checkpoint", parent_revision=None), None, artifact_id="artifact-1"),
    )
    artifacts.candidate_task_version.return_value = (task, None)
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 3})
    agent = {"name": "x", "kwargs": {"api_base": "{base_url}/v1"}}
    values = [replace(rollout(repeat), agent=agent) for repeat in range(repeats)]
    for value in values:
        queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    endpoints = LocalCandidateEndpoints(artifacts)
    worker = ServedWorker(queue, endpoints, worker_id="w", lab=lab, rollout_preparer=rollout_preparer)
    return queue, values, worker, artifacts


def kept_codes(worker: EvaluationRolloutWorker, artifacts: Mock) -> list[tuple[int, object]]:
    """The status and the error code of each call that the rollouts kept, in order, once ``worker`` holds none for
    the store: a rollout ends before its calls are kept."""
    worker.pending_calls.wait_at_most(0)
    codes: list[tuple[int, object]] = []
    for kept in artifacts.add_evaluation_call.call_args_list:
        call = cast(EvaluationCall, kept.args[3])
        error = (call.response or {}).get("error")
        codes.append((call.summary.status, error.get("code") if isinstance(error, Mapping) else None))
    return codes


BUSY = [(429, {"error": {"message": "busy"}}, {"Retry-After": "0"})] * artifact_endpoint.RATE_LIMIT_TRIES


def timed_turn(
    status: int, started_at: float, duration_s: float, *, with_tools: bool | list[object] = False
) -> CapturedTurn:
    """A chat call that started at ``started_at`` and answered ``status`` after ``duration_s`` seconds."""
    request: dict[str, object] = {"messages": []}
    if isinstance(with_tools, list):
        request["tools"] = with_tools
    elif with_tools:
        request["tools"] = [{"type": "function", "function": {"name": "bash"}}]
    response: dict[str, object] | None = ANSWER[1] if status == 200 else None
    if status == 402:
        response = {"error": {"code": "payment_required"}}
    elif status == 429:
        response = {"error": {"code": "rate_limit"}}
    return CapturedTurn(
        "", "/v1/chat/completions", status, request, response, None, False, duration_s, at=started_at + duration_s
    )


MODERATED_403 = {
    "error": {
        "code": 403,
        "message": "the input was flagged",
        "metadata": {"reasons": ["violence"], "flagged_input": "...", "provider_name": "p", "model_slug": "m"},
    }
}

ATIF = {"schema_version": "ATIF-v1.4", "agent": {"name": "judge"}, "steps": [{"source": "user"}]}


def judge_call(**fields: object) -> str:
    reply = {"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7}}
    return json.dumps({"request": {"messages": []}, "response": reply, "started_at": 1, "duration_s": 0.5, **fields})


def e2b_rollout() -> EvaluationRollout:
    return replace(rollout(), sandbox="e2b")


class TemplateBuilds:
    """A stand-in for ``build_task_template`` of Reef's e2b sandbox: each call takes the next of ``outcomes``, an
    exception to raise or None for a ready template, and keeps the task directory in ``paths``."""

    def __init__(self, *outcomes: Exception | None) -> None:
        self.outcomes = list(outcomes)
        self.paths: list[Path] = []

    async def __call__(self, task_path: Path) -> str:
        self.paths.append(task_path)
        outcome = self.outcomes.pop(0)
        if outcome is not None:
            raise outcome
        return "add__0123456789ab"


DEADLINE_BEHAVIORS = ("waiting", "late_result", "busy")


class DeadlineBuilder(TaskTemplateBuilder):
    """A ``TaskTemplateBuilder`` that tests the deadline of one template attempt: it outlives a short deadline in the
    way that ``behavior`` names.

    Values: ``behavior`` is one of ``DEADLINE_BEHAVIORS``. ``calls`` lists the task name of each ``build`` call, in
    call order; it starts empty. ``cancelled`` is set exactly when a ``build`` call received cancellation; it starts
    clear.
    Operations: ``build(scenario, task_name, task_directory)`` first appends ``task_name`` to ``calls``. Then:

    - ``busy``: the first call raises ``TimeoutError`` (no free builder); each later call returns None at once.
    - ``waiting``: the call sleeps 30 seconds and returns None. On cancellation it sets ``cancelled`` and raises
      ``CancelledError`` again.
    - ``late_result``: as ``waiting``, but on cancellation it sets ``cancelled`` and returns None. The worker must
      not take this return as a ready template.

    The constructor raises ``ValueError`` for another ``behavior``.
    Purpose: ``test_a_template_attempt_stops_at_its_deadline`` gives it to a ``TaskTemplateWorker`` and reads
    ``calls`` and ``cancelled``.
    """

    def __init__(self, behavior: str) -> None:
        if behavior not in DEADLINE_BEHAVIORS:
            raise ValueError(f"behavior must be one of {DEADLINE_BEHAVIORS}, not {behavior!r}")
        self.behavior = behavior
        self.calls: list[str] = []
        self.cancelled = threading.Event()

    async def build_for_version(
        self, owner: str | None, scenario: str, task_name: str, task_directory: Path, *, task_digest: str | None
    ) -> None:
        self.calls.append(task_name)
        if self.behavior == "busy":
            if len(self.calls) == 1:
                raise TimeoutError("builder busy")
            return
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled.set()
            if self.behavior == "waiting":
                raise


class RecordedBuilder(TaskTemplateBuilder):
    """A ``TaskTemplateBuilder`` that keeps the arguments of each build in ``builds`` and builds nothing."""

    def __init__(self) -> None:
        self.builds: list[tuple[str, str, Path]] = []

    async def build_for_version(
        self, owner: str | None, scenario: str, task_name: str, task_directory: Path, *, task_digest: str | None
    ) -> None:
        self.builds.append((scenario, task_name, task_directory))


class OwnedEndpoints(OpenEndpoints):
    """``OpenEndpoints`` whose scenario record stores the owner ``owner``, or none when it is None."""

    def __init__(self, root: Path, owner: str | None) -> None:
        super().__init__(root)
        self.owner = owner

    def task_owner(self, rollout: EvaluationRollout) -> str | None:
        return self.owner


class OwnerBuilder(TaskTemplateBuilder):
    """A builder that finds templates by owner: it keeps ``(owner, scenario, task_name)`` of each build in ``builds``
    and builds nothing."""

    def __init__(self) -> None:
        self.builds: list[tuple[str | None, str, str]] = []

    async def build_for_version(
        self, owner: str | None, scenario: str, task_name: str, task_directory: Path, *, task_digest: str | None
    ) -> None:
        self.builds.append((owner, scenario, task_name))


def finished_template(queue: WorkQueue, value: EvaluationRollout, error: str | None) -> None:
    """Add the template item of ``value``'s task, and end it: finished when ``error`` is None, else failed for good
    with ``error``."""
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    assert queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND]).id == item_id
    if error is None:
        queue.finish(EVALUATIONS_QUEUE, item_id, "builder", {})
    else:
        queue.fail(EVALUATIONS_QUEUE, item_id, "builder", error, retryable=False)


class EnvironmentLab(CalledThenFailedLab):
    """A lab whose agent calls the model, as in ``CalledThenFailedLab``, and whose trial then scores 1. It keeps the
    Harbor environment config of each trial in ``environments``."""

    def __init__(self) -> None:
        self.environments: list[Mapping[str, object]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.environments.append(overrides["environment"])
        await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        return RolloutRow(rewards={"reward": 1.0}, error=None, trial_uri=None)


PREPARED_ENTRY: dict[str, str | None] = {
    "directory": "environment",
    "source_image": None,
    "image": "registry.example/tasks/add@sha256:" + "f" * 64,
    "template_id": None,
    "start": None,
    "ready": None,
}

TASK_DIGEST = "1" * 64


class ImageBuilder(TaskTemplateBuilder):
    """A builder that makes no template and returns ``images`` as the prepared images of each task version, as it is:
    a tuple of ``PreparedImage`` values, None, or an invalid value that the worker must refuse."""

    def __init__(self, images: object) -> None:
        self.images = images

    async def build_for_version(self, owner, scenario, task_name, task_directory, *, task_digest):
        return self.images


class DigestEndpoints(AnsweringEndpoints):
    """``AnsweringEndpoints`` whose task directory has the files digest ``digest``, or an unknown one for None."""

    def __init__(self, root: Path, digest: str | None) -> None:
        super().__init__(root)
        self.digest = digest

    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        return self.task_directory(rollout), self.digest


def tree_rollout() -> EvaluationRollout:
    tree = TreeHarness("codex", "responses", {"AGENTS.md": "Be brief."}, {"REEF_AGENT_TIMEOUT_SECONDS": "60"})
    return replace(e2b_rollout(), agent=None, tree=tree, owner="w", requires_prepared_templates=True)


class HeldLab(CalledThenFailedLab):
    """A ``TaskLab`` whose trial of each task in ``tasks`` makes one model call, as ``CalledThenFailedLab``, then runs
    until ``released[task]`` is set, and ends with the reward 1.

    ``started[task]`` is set once the call has an answer. A cancelled trial sets ``cleaned_up[task]`` as it stops, as
    Harbor stops the sandbox of a cancelled trial. Each of the three maps holds one event for each task.
    """

    def __init__(self, *tasks: str) -> None:
        self.started = {task: threading.Event() for task in tasks}
        self.released = {task: threading.Event() for task in tasks}
        self.cleaned_up = {task: threading.Event() for task in tasks}

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        task = Path(task_path).name
        await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        self.started[task].set()
        try:
            while not self.released[task].is_set():
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            self.cleaned_up[task].set()
            raise
        return RolloutRow(rewards={"reward": 1.0}, error=None, trial_uri=None)


def held_rollout(task_index: int, task_name: str) -> EvaluationRollout:
    """The rollout of task ``task_name`` at ``task_index``, whose agent calls the model through the rollout's
    endpoint, as ``HeldLab`` needs."""
    return replace(
        rollout(),
        task_index=task_index,
        task_name=task_name,
        agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}},
    )


def add_rollout(queue: WorkQueue, value: EvaluationRollout) -> None:
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))


class GatedCutoffWorker(ServedWorker):
    """A ``ServedWorker`` whose cutoff waits, once the timer of ``finish_timeout_s`` calls it, until the test sets
    ``cutoff_allowed``. So the test decides what ends before the cutoff, with no race against the clock.

    ``cutoff_reached`` is set when the timer calls the cutoff, and ``cutoff_count`` counts the calls.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cutoff_reached = threading.Event()
        self.cutoff_allowed = threading.Event()
        self.cutoff_count = 0

    def cancel_rollouts(self) -> None:
        self.cutoff_count += 1
        self.cutoff_reached.set()
        self.cutoff_allowed.wait(10)
        super().cancel_rollouts()


class SlowCancelBuilder(TaskTemplateBuilder):
    """A builder whose build runs until it is cancelled, and whose cancellation ends only when ``ended`` is set, as a
    build that waits for its builder to answer. ``started`` is set when the build starts; ``saw_end`` is whether
    ``ended`` was set within 10 s of the cancellation."""

    def __init__(self, ended: threading.Event) -> None:
        self.ended = ended
        self.started = threading.Event()
        self.saw_end = False

    async def build_for_version(
        self, owner: str | None, scenario: str, task_name: str, task_directory: Path, *, task_digest: str | None
    ) -> None:
        self.started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.saw_end = await asyncio.to_thread(self.ended.wait, 10)
            raise


class RecordingAgentLab(TaskLab):
    """A ``TaskLab`` double that records the agent and environment overrides passed to ``run`` and returns no calls.

    Values hold ``recorded``, a list of ``(agent, overrides)`` pairs collected in call order, initially empty.
    ``run`` appends ``(dict(agent), dict(overrides))`` and returns a failed ``RolloutRow`` with no rewards.
    ``build_environment`` returns an empty string without external side effects.
    """

    def __init__(self) -> None:
        self.recorded: list[tuple[dict[str, object], dict[str, object]]] = []

    async def run(
        self,
        task_path: Path,
        agent: Mapping[str, object],
        *,
        key: str,
        tags: Mapping[str, str],
        overrides: Mapping[str, object],
    ) -> RolloutRow:
        self.recorded.append((dict(agent), dict(overrides)))
        return RolloutRow(rewards={}, error="recorded")

    async def build_environment(self, task_path: Path, *, overrides: Mapping[str, object]) -> str:
        return ""


class TimedTaskEndpoints(CandidateEndpoints):
    """Test ``CandidateEndpoints`` whose task directory declares ``[agent].timeout_sec`` in ``task.toml``.

    Values hold ``root`` (``Path``), ``task_timeout_sec`` (``float | None``), and ``calls`` / ``trajectories`` lists
    (initially empty). ``task_directory`` creates ``root / rollout.task_name``, writes
    ``[agent]\\ntimeout_sec = <value>\\n`` when ``task_timeout_sec`` is not None (or an empty ``task.toml``
    otherwise), and returns that directory. ``open`` yields ``CandidateEndpoint("http://127.0.0.1:9", None)`` without
    starting a server. ``add_call`` and ``add_trajectory`` append to ``calls`` and ``trajectories``.
    """

    def __init__(self, root: Path, task_timeout_sec: float | None) -> None:
        self.root = root
        self.task_timeout_sec = task_timeout_sec
        self.calls: list[EvaluationCall] = []
        self.trajectories: list[EvaluationTrajectory] = []

    def task_directory(self, rollout: EvaluationRollout) -> Path:
        task = self.root / rollout.task_name
        task.mkdir(parents=True, exist_ok=True)
        content = f"[agent]\ntimeout_sec = {self.task_timeout_sec}\n" if self.task_timeout_sec is not None else ""
        (task / "task.toml").write_text(content, encoding="utf-8")
        return task

    def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
        return self.task_directory(rollout), rollout.task_digest

    @contextmanager
    def open(self, rollout: EvaluationRollout, served: ServedArtifact | None) -> Iterator[CandidateEndpoint]:
        yield CandidateEndpoint("http://127.0.0.1:9", None)

    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        self.calls.append(call)

    def add_trajectory(self, rollout: EvaluationRollout, trajectory: EvaluationTrajectory) -> None:
        self.trajectories.append(trajectory)


class FakeSandboxService:
    """A sandbox service of one test, which each worker of the test reaches, as the processes of a deployment do.

    ``sandboxes`` holds the running sandboxes, and ``started`` counts the starts. Once ``moving`` is set, the service
    asks to move the sandboxes of each attempt. Each stop shows the sandboxes gone or not by the next of
    ``stop_answers`` (the last one repeats), and ``stops`` counts the stops. ``handoffs`` keeps the ``handoffs`` of
    each attempt that opened, in order.
    """

    def __init__(self, name: str = "service") -> None:
        self.name = name
        self.lock = threading.Lock()
        self.sandboxes: set[str] = set()
        self.started = 0
        self.moving = threading.Event()
        self.stop_answers = [True]
        self.stops = 0
        self.handoffs: list[int] = []

    def start(self) -> str:
        """Start a sandbox. It joins the open attempt (``OPEN_FAKE_SANDBOXES``), when there is one."""
        with self.lock:
            self.started += 1
            sandbox_id = f"sandbox-{self.started}"
            self.sandboxes.add(sandbox_id)
        attempt = OPEN_FAKE_SANDBOXES.get()
        if attempt is not None:
            attempt.sandbox_ids.add(sandbox_id)
        return sandbox_id


class FakeSandboxes(AttemptSandboxes):
    """The sandboxes ``sandbox_ids`` of one attempt on ``service``. A ``pinned`` attempt cannot move."""

    def __init__(self, service: FakeSandboxService, sandbox_ids: set[str], *, pinned: bool = False) -> None:
        self.service = service
        self.sandbox_ids = sandbox_ids
        self.pinned = pinned

    async def move_requested(self) -> None:
        while True:
            await asyncio.sleep(0.01)
            if self.service.moving.is_set():
                return

    def record(self) -> JsonValue | None:
        if self.pinned or not self.sandbox_ids:
            return None
        return {"service": self.service.name, "sandboxes": [*sorted(self.sandbox_ids)]}

    async def stop(self) -> bool:
        with self.service.lock:
            self.service.stops += 1
            answers = self.service.stop_answers
            gone = answers.pop(0) if len(answers) > 1 else answers[0]
            if gone:
                self.service.sandboxes -= self.sandbox_ids
                self.sandbox_ids.clear()
        return gone


OPEN_FAKE_SANDBOXES: ContextVar[FakeSandboxes | None] = ContextVar("open_fake_sandboxes", default=None)


class FakeHandoff(SandboxHandoff):
    """The handoff of ``service``. It reads only the records of a service with its name."""

    def __init__(self, service: FakeSandboxService) -> None:
        self.service = service

    @contextmanager
    def attempt(self, handoffs: int) -> Iterator[AttemptSandboxes]:
        self.service.handoffs.append(handoffs)
        sandboxes = FakeSandboxes(self.service, set())
        token = OPEN_FAKE_SANDBOXES.set(sandboxes)
        try:
            yield sandboxes
        finally:
            OPEN_FAKE_SANDBOXES.reset(token)

    def recover(self, record: JsonValue) -> AttemptSandboxes:
        if not isinstance(record, dict) or record.get("service") != self.service.name:
            raise HandoffRecordError("the record is of another sandbox service")
        listed = record["sandboxes"]
        assert isinstance(listed, list)
        return FakeSandboxes(self.service, {str(sandbox_id) for sandbox_id in listed})


class SandboxLab(TaskLab):
    """A lab whose trial starts one sandbox on ``service`` and runs until ``finish`` is set; then it ends with no model
    call. ``started`` and ``cancelled`` count the trials that started and that a cancel stopped."""

    def __init__(self, root: Path, service: FakeSandboxService, finish: threading.Event) -> None:
        self.root = root
        self.service = service
        self.finish = finish
        self.started = 0
        self.cancelled = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.started += 1
        # The trial runs in a task of the worker's event loop; the sandbox joins the attempt that the worker opened.
        self.service.start()
        try:
            while not self.finish.is_set():
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        trial = self.root / f"{key}-{self.started}"
        trial.mkdir(parents=True)
        return RolloutRow(rewards={}, error="the agent made no model call", trial_uri=trial.as_uri())

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


class HandoffCase:
    """One queued rollout on a coordination store whose leases last ``lease_seconds``, the fake sandbox service of the
    test (``service``), and a ``SandboxLab`` on it whose trials end once ``finish`` is set."""

    def __init__(self, root: Path, *, service: str = "service", lease_seconds: float = 60.0) -> None:
        self.queue = memory_coordination(lease_seconds=lease_seconds).work_queue
        self.rollout = rollout()
        add_rollout(self.queue, self.rollout)
        self.service = FakeSandboxService(service)
        self.finish = threading.Event()
        self.lab = SandboxLab(root / "trials", self.service, self.finish)
        self.endpoints = OpenEndpoints(root / "tasks")

    def worker(
        self, worker_id: str = "w", *, handoff: bool = True, rollout_preparer: RolloutPreparer | None = None
    ) -> ServedWorker:
        """A worker of the rollout that prepares each attempt with ``rollout_preparer``; with ``handoff``, it has a
        handoff of ``service`` of its own, as a process has."""
        return ServedWorker(
            self.queue,
            self.endpoints,
            worker_id=worker_id,
            lab=self.lab,
            rollout_preparer=rollout_preparer,
            sandbox_handoff=FakeHandoff(self.service) if handoff else None,
        )

    def item(self) -> WorkItem:
        item = self.queue.read(EVALUATIONS_QUEUE, self.rollout.item_id())
        assert item is not None
        return item

    def held(self) -> WorkItem:
        """The rollout's item, taken as a worker takes it."""
        held = self.queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
        assert held is not None
        return held

    def wait_for_sandboxes(self, count: int) -> None:
        wait_until(lambda: self.service.started == count, message="the rollout started no sandbox")


class TrialEndingSandboxes(FakeSandboxes):
    """Sandboxes whose move request comes as the trial ends: the request sets ``ended``."""

    def __init__(self, service: FakeSandboxService, ended: asyncio.Event) -> None:
        super().__init__(service, {"sandbox-1"})
        self.ended = ended

    async def move_requested(self) -> None:
        self.ended.set()
