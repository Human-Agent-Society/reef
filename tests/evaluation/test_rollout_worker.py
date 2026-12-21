"""The evaluation service's worker: rollout items, candidate endpoints and failures."""

from __future__ import annotations

import asyncio
import errno
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest
from reef_client.serve import CapturedTurn
from sqlalchemy.exc import OperationalError
from tests.support.polling import wait_until
from tests.support.provider_streams import STREAMS, folded

from reef.artifact.artifact import Artifact
from reef.control.candidates import ScenarioCandidates
from reef.control.operations.evaluation_progress import rollout_failure_cause
from reef.core.errors import UpstreamLimit
from reef.core.evaluation import EvaluationCall, EvaluationTrajectory, PolicyModel
from reef.core.model_calls import reply_summary
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    AGENT_TIMEOUT_ENV,
    AGENT_TIMEOUT_MULTIPLIER_ENV,
    CAPACITY_WAIT_ERROR,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_CONTRACT,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    PREPARED_DIGEST_RESULT,
    PREPARED_IMAGES_RESULT,
    RETRY_WAIT_METADATA,
    SANDBOX_REQUEUE_COUNT_METADATA,
    SANDBOX_STOP_RECORD_METADATA,
    TASK_TEMPLATE_KIND,
    TASK_TEMPLATE_KIND_CONTRACT,
    EvaluationRollout,
    RolloutResult,
    TaskTemplateResult,
    TreeHarnessSpec,
    agent_calls_kept,
    agent_timeout_multiplier,
    agent_timeout_seconds,
    item_position,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.inference import SERVE_ARTIFACT_KIND, SERVING_QUEUE
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service import artifact_endpoint
from reef.evaluation.service import calls as service_calls
from reef.evaluation.service.calls import (
    ModelCallRefusal,
    PendingCalls,
    RolloutCalls,
    evaluation_call,
    verifier_output,
)
from reef.evaluation.service.endpoints import (
    CandidateArtifacts,
    CandidateEndpoint,
    CandidateEndpoints,
    LocalCandidateEndpoints,
)
from reef.evaluation.service.harnesses import TREE_AGENT_TIMEOUT_S, TreeHarness, artifact_agent
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.evaluation.service.worker import (
    EvaluationRolloutWorker,
    MovableAttempt,
    check_finish_timeout,
    failed_attempt,
    run_while_held,
    stop_sandboxes,
)
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.task_environment import environment_config
from reef.execution.workers import ItemDeferredError, ItemFailedError, ServiceWorkers, WorkerStoppedError
from reef.harness.harbor.rollouts import DEFAULT_AGENT, RolloutRow, TaskLab
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.http import HttpInferenceHandler
from reef.protocol.base import JsonValue, MessageError, ReefError
from reef.protocol.evaluation.scores import FAILED, RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.store import memory_coordination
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


def test_each_rollout_opens_its_candidate_with_its_own_session_key(monkeypatch) -> None:
    from reef.evaluation.service import endpoints as service_endpoints

    opened = []

    class RecordedEndpoint:
        def __init__(self, *args, session_key: str | None, **kwargs) -> None:
            opened.append(session_key)
            self.url = "http://127.0.0.1:1"

        def __enter__(self) -> RecordedEndpoint:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(service_endpoints, "ArtifactEndpoint", RecordedEndpoint)
    artifacts = candidate_artifacts()
    artifacts.candidate.return_value = (Mock(), Mock())
    endpoints = LocalCandidateEndpoints(artifacts)
    for value in (rollout(0), rollout(1), rollout(0)):
        with endpoints.open(value, None):
            pass
    # The repeats of one task are other conversations; an attempt again of one rollout is the same one.
    assert opened == ["evaluation:e1:2:0", "evaluation:e1:2:1", "evaluation:e1:2:0"]


def test_the_default_endpoints_hold_the_task_directory_in_its_task_file_store(tmp_path) -> None:
    artifacts = candidate_artifacts()
    task = tmp_path / "add"
    artifacts.candidate_task_version.return_value = (task, None)
    events = []

    @contextmanager
    def hold(path):
        events.append(("hold", path))
        yield
        events.append(("release", path))

    artifacts.hold_task.side_effect = hold
    endpoints = LocalCandidateEndpoints(artifacts)
    with endpoints.held_task_version(rollout()) as (path, digest):
        events.append(("trial", path))
    assert (digest, events) == (None, [("hold", task), ("trial", task), ("release", task)])
    # A task file store that has no room for the files makes the rollout wait, not fail.
    artifacts.candidate_task_version.side_effect = OSError(errno.ENOSPC, "the task cache needs 10 more bytes")
    with pytest.raises(ItemDeferredError, match="waiting for task file space"), endpoints.held_task_version(rollout()):
        pass
    artifacts.candidate_task_version.side_effect = OSError(errno.EIO, "the disk failed")
    with pytest.raises(OSError, match="the disk failed"), endpoints.held_task_version(rollout()):
        pass


def test_the_scenario_candidates_hold_a_task_directory_in_the_deployments_task_file_store(tmp_path) -> None:
    store = Mock()
    candidates = Mock(data_store=Mock(task_files=store))
    assert ScenarioCandidates.hold_task(candidates, tmp_path) is store.hold.return_value
    store.hold.assert_called_once_with(tmp_path)
    with ScenarioCandidates.hold_task(Mock(data_store=None), tmp_path):
        pass
    with LocalTaskFileStore(tmp_path / "files").hold(tmp_path):
        pass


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


@pytest.mark.parametrize("failing", [False, True])
def test_the_trial_observer_reads_a_failed_trial_and_its_failure_changes_nothing(tmp_path, caplog, failing):
    observer = ReadingObserver(failing)
    worker = ServedWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        trial_observer=observer,
    )
    with pytest.raises(ReefError, match="the rollout reached no model: the sandbox did not start"):
        worker.score(rollout(), threading.Event(), 2)
    [(trial, exception)] = observer.trials
    assert trial == EvaluationTrial("s", "e1", 2, "add", 0, 2, trial.directory, "the sandbox did not start")
    assert exception == "SandboxError: the image did not build"
    failed = "the trial observer failed on rollout evaluation_rollout:e1:00002:00000"
    assert (failed in caplog.text) == failing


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


def test_the_endpoints_hold_the_task_directory_until_the_trial_ends(tmp_path):
    endpoints = HeldTaskEndpoints(tmp_path / "tasks")
    lab = HoldCheckingLab(tmp_path / "trials", endpoints)
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w", lab=lab)
    with pytest.raises(ReefError, match="the rollout reached no model"):
        worker.score(rollout(), threading.Event(), 1)
    # The verifier is the last step of a trial, so the hold covers it; the hold ends with the rollout.
    assert lab.held_at_end == [True]
    assert not endpoints.holding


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


@pytest.mark.unit
def test_a_rollout_whose_sandbox_found_no_capacity_waits_and_its_worker_runs_other_rollouts(tmp_path):
    queue = memory_coordination().work_queue
    # A large task finds no capacity, and a small task after it can start.
    large = replace(rollout(), task_index=0, task_name="large")
    small = replace(rollout(), task_index=1, task_name="small")
    for value in (large, small):
        queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = SandboxErrorLab(tmp_path / "t", "SandboxCapacityError", "no node has 12 vCPUs free", frozenset({"large"}))
    worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
    taken_at = time.time()
    assert worker.run_once()
    waiting = queue.read(EVALUATIONS_QUEUE, large.item_id())
    # It waits outside the queue: final, marked to run again, and available at the end of its wait.
    assert (waiting.state, waiting.error) == ("failed", CAPACITY_WAIT_ERROR)
    assert waiting.metadata[RETRY_WAIT_METADATA] is True
    assert waiting.available_at >= taken_at + worker.first_deferral_seconds
    assert waiting.deferred_attempt_count == waiting.stopped_attempt_count == waiting.attempt_count == 1
    # The same worker starts the small rollout at once: only the refused rollout waits.
    assert worker.run_once()
    other = queue.read(EVALUATIONS_QUEUE, small.item_id())
    assert (other.attempt_count, other.stopped_attempt_count) == (1, 0)
    assert other.error == "ReefError: the rollout reached no model: the sandbox did not start"


@pytest.mark.unit
def test_a_rollout_that_its_worker_lost_is_not_parked(tmp_path):
    queue = memory_coordination().work_queue
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = SandboxErrorLab(tmp_path / "t", "SandboxCapacityError", "full", frozenset({"none"}))
    worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
    held = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
    # A cancel ends the rollout while its worker parks it: the rollout stays cancelled, with no mark.
    queue.cancel(EVALUATIONS_QUEUE, held.id, "cancelled by request")
    worker.defer(held, "waiting for sandbox capacity: full")
    cancelled = queue.read(EVALUATIONS_QUEUE, held.id)
    assert (cancelled.state, cancelled.error) == ("failed", "cancelled by request")
    assert not cancelled.metadata.get(RETRY_WAIT_METADATA)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("exception_type", "state", "error", "given_back"),
    [
        # A refusal for want of capacity at a sandbox's start, in Reef's name. The rollout waits, and the attempt
        # does not count.
        ("SandboxCapacityError", "failed", CAPACITY_WAIT_ERROR, 1),
        # A sandbox request that the service refused as invalid: the rollout fails at once, with the reason.
        ("SandboxRequestError", "failed", "the sandbox service refused the sandbox: {reason}", 0),
        # Modal's own error, which comes from after the sandbox's creation, such as from a command of the agent: an
        # ordinary failed attempt, retried as any other.
        ("ResourceExhaustedError", "queued", "ReefError: the rollout reached no model: {reason}", 0),
        # A sandbox that did not start in time: also an ordinary failed attempt, with the cause of a failed start.
        ("EnvironmentStartTimeoutError", "queued", "ReefError: the rollout reached no model: {reason}", 0),
    ],
    ids=["capacity", "invalid-request", "other-provider-error", "start-timeout"],
)
def test_the_error_that_ended_a_trial_decides_whether_its_rollout_waits_fails_or_retries(
    tmp_path, exception_type, state, error, given_back
):
    queue = memory_coordination().work_queue
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    reason = "the service's reason"
    lab = SandboxErrorLab(tmp_path / "t", exception_type, reason)
    observer = ReadingObserver()
    worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab, trial_observer=observer)
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.result, item.error) == (state, None, error.format(reason=reason))
    assert (item.attempt_count, item.stopped_attempt_count, item.deferred_attempt_count) == (1, given_back, given_back)
    # The trial observer learns whether the attempt was given back for want of capacity, so its logs can show it.
    [(trial, _)] = observer.trials
    assert trial.deferred == bool(given_back)
    # A request that the service refused and a start that timed out have a cause. A wait for capacity is no failure,
    # and an error that the list does not name leaves the cause to the reader.
    causes = {"SandboxRequestError": "sandbox_start_failed", "EnvironmentStartTimeoutError": "sandbox_start_failed"}
    expected = {"attempt": 1, "cause": causes[exception_type]} if exception_type in causes else None
    assert item.metadata.get(FAILURE_CAUSE_METADATA) == expected


@pytest.mark.unit
def test_a_failure_cause_holds_only_when_its_attempt_ends_the_rollout(tmp_path):
    queue = memory_coordination().work_queue
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    workers = [ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id=name) for name in ("a", "b", "c")]
    first = queue.take(EVALUATIONS_QUEUE, "a", [EVALUATION_ROLLOUT_KIND])
    failure = failed_attempt(ReefError("the service failed"), 1, "provider_unavailable")
    workers[0].fail_attempt(first, failure.error, failure.metadata)
    record = {"attempt": 1, "cause": "provider_unavailable"}
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).metadata[FAILURE_CAUSE_METADATA] == record
    second = queue.take(EVALUATIONS_QUEUE, "b", [EVALUATION_ROLLOUT_KIND])
    workers[1].fail_attempt(second, ReefError("the sandbox stopped"), {})
    # The lease of the last attempt expires before its worker fails it: the queue ends the rollout, so the worker's
    # late failure and its cause change nothing.
    last = queue.take(EVALUATIONS_QUEUE, "c", [EVALUATION_ROLLOUT_KIND])
    assert last is not None and last.attempt_count == 3
    queue.maintenance.requeue_expired(now=time.time() + 3600)
    failure = failed_attempt(ItemFailedError("no credit"), 3, "provider_credit")
    workers[2].fail_attempt(last, failure.error, failure.metadata)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == ("failed", "the worker's lease expired")
    assert item.metadata[FAILURE_CAUSE_METADATA] == record
    # The record names an earlier attempt, so the rollout has the cause of any other failure.
    assert rollout_failure_cause(item) == "harness_error"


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


@pytest.mark.unit
def test_a_rollout_that_called_the_model_and_failed_finishes_with_its_reason(tmp_path):
    queue = memory_coordination().work_queue
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    worker = ServedWorker(queue, AnsweringEndpoints(tmp_path / "tasks"), worker_id="w", lab=CalledThenFailedLab())
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == ("finished", None)
    assert item.result == {
        "score": FAILED,
        "rewards": None,
        "error": "VerifierTimeoutError: the verifier ran past 600 s",
        "trial_exception": None,
        "truncated_calls": 0,
    }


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


@pytest.mark.unit
def test_a_scored_rollout_whose_agent_ran_out_of_time_keeps_the_class_of_the_error(tmp_path):
    queue = memory_coordination().work_queue
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = TimedOutThenScoredLab(tmp_path / "trials")
    worker = ServedWorker(queue, AnsweringEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # The score stands, and the result says that the time limit cut the rollout short.
    assert (item.state, item.error) == ("finished", None)
    assert item.result == {
        "score": 0.25,
        "rewards": {"reward": 0.25},
        "error": None,
        "trial_exception": "AgentTimeoutError",
        "truncated_calls": 0,
    }


@pytest.mark.unit
def test_the_calls_of_a_rollout_count_the_replies_that_the_token_limit_cut_short(tmp_path):
    calls = RolloutCalls(OpenEndpoints(tmp_path), rollout(), 1, PendingCalls())
    try:
        for path, status, response in (
            ("/v1/chat/completions", 200, {"choices": [{"finish_reason": "length"}]}),
            ("/v1/chat/completions", 200, {"choices": [{"finish_reason": "stop"}]}),
            ("/v1/responses", 200, {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}),
            ("/v1/messages", 200, {"stop_reason": "max_tokens"}),
            # A message names a stop at the context window.
            ("/v1/messages", 200, {"stop_reason": "model_context_window_exceeded"}),
            # A failed call has no reply, so it is not a truncated one.
            ("/v1/chat/completions", 500, {"choices": [{"finish_reason": "length"}]}),
        ):
            calls.call_captured(turn(path, status, response))
    finally:
        calls.close()
    # A call that ends after the trial is not kept, so it counts in neither count.
    calls.call_captured(turn("/v1/chat/completions", 200, {"choices": [{"finish_reason": "length"}]}))
    assert (calls.submitted, calls.truncated) == (6, 4)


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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("exception_type", "state", "error", "given_back"),
    [
        # It waits for capacity outside the queue, and runs again.
        ("SandboxCapacityError", "failed", CAPACITY_WAIT_ERROR, 1),
        # The verifier's sandbox request fails the same way again, so the rollout fails at once.
        ("SandboxRequestError", "failed", "the sandbox service refused the sandbox: {reason}", 0),
    ],
    ids=["no-capacity", "invalid-request"],
)
def test_a_rollout_whose_verifier_sandbox_was_refused_gets_no_score(
    tmp_path, exception_type, state, error, given_back
):
    queue = memory_coordination().work_queue
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    reason = "the service's reason"
    lab = CalledThenVerifierSandboxErrorLab(tmp_path / "trials", exception_type, reason)
    worker = ServedWorker(queue, AnsweringEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # The agent called the model, but the rollout gets no score of 0.
    assert (item.state, item.result, item.error) == (state, None, error.format(reason=reason))
    assert (item.attempt_count, item.stopped_attempt_count, item.deferred_attempt_count) == (1, given_back, given_back)
    # A refused request is a failure with a cause. A rollout that waits for capacity has no cause.
    cause = {"attempt": 1, "cause": "sandbox_start_failed"} if exception_type == "SandboxRequestError" else None
    assert item.metadata.get(FAILURE_CAUSE_METADATA) == cause


def turn(path: str, status: int, response: dict[str, object] | None) -> CapturedTurn:
    return CapturedTurn("", path, status, {"messages": []}, response, None, False, 2.0, at=100.0)


@pytest.mark.unit
def test_a_rollout_item_round_trips_and_names_its_place_in_the_evaluation():
    value = rollout(repeat=1)
    queue = memory_coordination().work_queue
    item = queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    assert item.id == rollout_item_id("e1", 2, 1) == "evaluation_rollout:e1:00002:00001"
    assert rollout_of(item) == value


@pytest.mark.unit
def test_a_rollout_that_cannot_reach_its_candidate_is_retried_then_fails():
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 2})
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    worker = ServedWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")

    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).state == "queued"
    assert worker.run_once() is True
    failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert failed.state == "failed" and "cannot be served" in failed.error
    assert worker.run_once() is False


@pytest.mark.unit
def test_the_rollouts_of_one_candidate_ask_inference_to_serve_it_one_at_a_time():
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None))
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")
    served = ServedArtifact("artifact-1", "http://engine", "sampler:artifact-1")
    lease_lost = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        waits = [pool.submit(worker.served_candidate, rollout(repeat), lease_lost, 1) for repeat in (0, 1)]
        wait_until(lambda: len(queue.items(SERVING_QUEUE)) == 2)
        first = queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND])
        # The second item waits for the first, so inference has a free slot for other work.
        assert first is not None and queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None
        queue.finish(SERVING_QUEUE, first.id, "inference", {"served": served.to_json()})
        second = queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND])
        assert second is not None
        queue.finish(SERVING_QUEUE, second.id, "inference", {"served": served.to_json()})
        assert [wait.result(5) for wait in waits] == [served, served]


@pytest.mark.unit
def test_dedicated_evaluations_do_not_block_each_other_or_shared_serving():
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None))
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")
    dedicated = {"dedicated_evaluation": True}
    requests = [
        replace(rollout(), serving_config=dedicated),
        replace(rollout(1), serving_config=dedicated),
        replace(rollout(), evaluation_id="e2", serving_config=dedicated),
        replace(rollout(), evaluation_id="e3"),
        replace(rollout(), evaluation_id="e4", serving_config={}),
    ]
    lease_lost = threading.Event()
    with ThreadPoolExecutor(len(requests)) as pool:
        try:
            for count, request in enumerate(requests, 1):
                pool.submit(worker.served_candidate, request, lease_lost, 1)
                wait_until(lambda count=count: len(queue.items(SERVING_QUEUE)) == count)
            # Keep the first start of each server in flight. The two duplicates must wait.
            pending = queue.items(SERVING_QUEUE)
            for index in (0, 2, 3):
                item = queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND])
                assert item is not None and item.id == pending[index].id
            assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None
        finally:
            lease_lost.set()


@pytest.mark.unit
def test_a_rollout_that_stops_waiting_for_its_candidate_cancels_its_serve_item():
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None))
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")
    lease_lost = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        wait = pool.submit(worker.served_candidate, rollout(), lease_lost, 2)
        wait_until(lambda: len(queue.items(SERVING_QUEUE)) == 1)
        lease_lost.set()
        with pytest.raises(WorkLeaseLostError):
            wait.result(5)
    (item,) = queue.items(SERVING_QUEUE)
    assert item.id == f"serve_artifact:{rollout().item_id()}:2"
    assert item.state == "failed" and "stopped waiting" in item.error
    assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None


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


@pytest.mark.unit
@pytest.mark.parametrize(
    "cancel_error", [None, OperationalError("cancel", {}, OSError("disconnected")), ValueError("bad cancel")]
)
def test_cleanup_after_a_failed_candidate_read(tmp_path, monkeypatch, cancel_error):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None))
    worker = EvaluationRolloutWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="evaluation")

    def unavailable(queue_name, item_id):
        raise OSError("temporary queue read failure")

    monkeypatch.setattr(queue, "read", unavailable)
    if cancel_error is not None:
        monkeypatch.setattr(queue, "cancel", Mock(side_effect=cancel_error))
    if isinstance(cancel_error, ValueError):
        with pytest.raises(ValueError, match="bad cancel") as caught:
            worker.served_candidate(rollout(), threading.Event(), 1)
        assert isinstance(caught.value.__context__, OSError)
    else:
        with pytest.raises(OSError, match="temporary queue read failure"):
            worker.served_candidate(rollout(), threading.Event(), 1)
    if cancel_error is None:
        assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None


@pytest.mark.unit
def test_a_tree_rollout_whose_task_needs_what_the_agent_lacks_fails_for_good_before_serving(tmp_path):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 3})
    value = replace(rollout(), agent=None, tree=TreeHarness("codex", "openai-responses", {}))
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    worker = ServingRefusedWorker(queue, ToolTaskEndpoints(tmp_path), worker_id="evaluation-1")

    assert worker.run_once() is True
    failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert failed.state == "failed" and failed.attempt_count == 1
    assert failed.error == "task 'add' needs mcp_servers, which adapter 'codex' does not give its agent"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "reply", "expected"),
    [
        (
            "/v1/chat/completions",
            {
                "choices": [{"message": {"tool_calls": [{"id": "a"}, {"id": "b"}]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 2100, "completion_tokens": 340},
            },
            (2100, 340, "tool_calls", 2),
        ),
        (
            "/v1/responses",
            {
                "status": "completed",
                "output": [{"type": "reasoning"}, {"type": "function_call"}, {"type": "message"}],
                "usage": {"input_tokens": 50, "output_tokens": 7},
            },
            (50, 7, "completed", 1),
        ),
        (
            "/v1/responses",
            {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []},
            (None, None, "max_output_tokens", 0),
        ),
        (
            "/v1/messages?beta=true",
            {
                "content": [{"type": "text"}, {"type": "tool_use"}],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 3, "cache_read_input_tokens": 40, "output_tokens": 9},
            },
            (43, 9, "tool_use", 1),
        ),
        ("/v1/chat/completions", {"choices": "none"}, (None, None, None, 0)),
        ("/v1/embeddings", {"usage": {"prompt_tokens": 4}}, (None, None, None, 0)),
    ],
)
def test_a_reply_summary_reads_each_model_api_dialect(path, reply, expected):
    assert reply_summary(path, reply) == expected


@pytest.mark.unit
def test_a_captured_call_becomes_an_evaluation_call_and_a_failed_one_keeps_its_error_body():
    answered = evaluation_call(
        turn("/v1/chat/completions", 200, {"choices": [{"finish_reason": "stop"}]}), rollout(repeat=1), 2, 5
    )
    assert answered.summary.to_json() == {
        "caller": "agent",
        "label": None,
        "attempt": 2,
        "index": 5,
        "path": "/v1/chat/completions",
        "status": 200,
        "started_at": 98.0,
        "duration_s": 2.0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "finish_reason": "stop",
        "tool_calls": 0,
    }
    assert (answered.summary.task_index, answered.summary.repeat) == (2, 1)
    error = {"error": {"message": "the engine stopped"}}
    failed = evaluation_call(turn("/v1/chat/completions", 502, error), rollout(), 1, 0)
    assert failed.summary.finish_reason is None and failed.summary.tool_calls == 0
    assert failed.request == {"messages": []} and failed.response == error
    trained = evaluation_call(
        turn("/v1/chat/completions", 200, {"choices": [], "training": {"ids": [1]}}), rollout(), 1, 0
    )
    assert trained.response == {"choices": []}
    # A captured body that is no JSON object is kept as None, with the call's status.
    for status in (200, 429):
        kept = evaluation_call(turn("/v1/chat/completions", status, []), rollout(), 1, 0)
        assert (kept.summary.status, kept.summary.finish_reason, kept.response) == (status, None, None)


@pytest.mark.unit
def test_rollout_calls_number_the_calls_in_order_and_a_refused_call_does_not_stop_the_rollout(caplog):
    endpoints = UnreachableEndpoints(refused_index=1)
    pending = PendingCalls()
    calls = RolloutCalls(endpoints, rollout(), 3, pending)
    for status in (200, 500, 200):
        calls.call_captured(turn("/v1/chat/completions", status, None))
    calls.close()
    pending.wait_at_most(0)
    assert calls.submitted == 3, "the count of the attempt includes the call that the store refused"
    assert [(call.summary.attempt, call.summary.index, call.summary.status) for call in endpoints.calls] == [
        (3, 0, 200),
        (3, 2, 200),
    ]
    assert "could not keep call 1 of rollout evaluation_rollout:e1:00002:00000" in caplog.text


class HeldEndpoints(UnreachableEndpoints):
    """Endpoints whose store keeps a call only once ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def add_call(self, rollout: EvaluationRollout, call: EvaluationCall) -> None:
        assert self.release.wait(10)
        super().add_call(rollout, call)


@pytest.mark.unit
def test_a_rollout_ends_before_the_store_keeps_its_calls_and_the_stop_waits_for_them(monkeypatch):
    endpoints, pending = HeldEndpoints(), PendingCalls()
    calls = RolloutCalls(endpoints, rollout(), 1, pending)
    for _ in range(3):
        calls.call_captured(turn("/v1/chat/completions", 200, None))
    calls.close()
    assert (pending.count, endpoints.calls) == (3, []), "close does not wait for a slow store"
    # Above the limit, the next rollout that ends waits until the store catches up.
    monkeypatch.setattr(service_calls, "MAX_PENDING_CALLS", 1)
    other = RolloutCalls(endpoints, rollout(1), 1, pending)
    other.call_captured(turn("/v1/chat/completions", 200, None))
    closing = threading.Thread(target=other.close)
    closing.start()
    closing.join(0.2)
    assert closing.is_alive()
    endpoints.release.set()
    closing.join(10)
    pending.wait_at_most(0)
    # Each rollout's writer keeps its calls in order; the two writers run at once.
    by_rollout = [
        [call.summary.index for call in endpoints.calls if call.summary.repeat == repeat] for repeat in (0, 1)
    ]
    assert by_rollout == [[0, 1, 2], [0]]
    # A call that ends after its trial is not kept, and its attempt does not count it.
    calls.call_captured(turn("/v1/chat/completions", 200, None))
    assert (calls.submitted, pending.count) == (3, 0)


@pytest.mark.unit
def test_a_stopping_worker_returns_once_the_store_keeps_its_last_call():
    worker = ServedWorker(memory_coordination().work_queue, UnreachableEndpoints(), worker_id="w")
    worker.pending_calls.add()
    stopping = threading.Thread(target=worker.stop)
    stopping.start()
    stopping.join(0.2)
    assert stopping.is_alive(), "the process closes the data store when the stop returns"
    worker.pending_calls.done()
    stopping.join(10)
    assert not stopping.is_alive()


@pytest.mark.unit
def test_the_count_of_agent_calls_is_complete_when_the_store_keeps_each_counted_call():
    def ended(counts: object) -> WorkItem:
        value = rollout()
        item = WorkItem(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json())
        return replace(item, metadata={AGENT_CALLS_METADATA: counts})

    assert agent_calls_kept(ended({"1": 2, "2": 1}), {1: 2, 2: 1})
    assert not agent_calls_kept(ended({"1": 2, "2": 1}), {1: 2})
    # No count, as from an older Reef or a worker that stopped first, or an invalid one, asks for no call.
    for counts in (None, {}, {"1": "2"}, {"1": -1}, {"x": 3}, {"1": True}):
        assert agent_calls_kept(ended(counts), {})


RATE, PAYMENT, ACCESS = UpstreamLimit.RATE, UpstreamLimit.PAYMENT, UpstreamLimit.ACCESS
ANSWER = (200, {"choices": [{"message": {"role": "assistant", "content": "5"}, "finish_reason": "stop"}]}, {})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "response", "refusal"),
    [
        (429, {"error": {"code": "rate_limit", "retry_after_seconds": 30}}, ModelCallRefusal(RATE, 429, 30)),
        (402, {"error": {"code": "payment_required"}}, ModelCallRefusal(PAYMENT, 402, None)),
        # A capture of an older endpoint names no code, and its outer 402 still names a payment refusal.
        (402, {"error": {"message": "inference provider returned 402"}}, ModelCallRefusal(PAYMENT, 402, None)),
        # A wait that is no number of seconds, and a body that is no object, name no wait.
        (402, {"error": {"retry_after_seconds": True}}, ModelCallRefusal(PAYMENT, 402, None)),
        (429, [], ModelCallRefusal(RATE, 429, None)),
        # A 401, and a 403 that names no other limit, refuse access.
        (401, {"error": {"message": "invalid key"}}, ModelCallRefusal(ACCESS, 401, None)),
        (403, {"error": {"code": "access_denied"}}, ModelCallRefusal(ACCESS, 403, None)),
        # A 200 answer is no refusal, whatever its body names; nor is another failure.
        (200, {"choices": [], "error": {"code": "payment_required"}}, None),
        (502, {"error": {"message": "the engine stopped"}}, None),
    ],
)
def test_rollout_calls_read_each_refusal_and_a_later_answer_clears_only_a_rate_limit(status, response, refusal):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    calls.call_captured(turn("/v1/chat/completions", status, response))
    assert calls.last_call_refusal == refusal
    calls.call_captured(turn("/v1/chat/completions", 200, ANSWER[1]))
    calls.close()
    kept = None if refusal is None or refusal.limit is RATE else refusal
    assert (calls.all_refusals.last, calls.last_call_refusal) == (kept, None)


# A gateway's wrapping of the provider's 402: its code is text, and the provider's number is in its message.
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

    Values: ``calls`` is a positive int (number of requests per trial); ``reward`` is the float reward written by each
    trial; ``fails_after_refusal`` is a bool controlling whether a non-200 final status produces an agent error;
    ``tool_calls`` is None (no call carries ``tools``) or a tuple of bools with ``len(tool_calls) == calls`` where
    ``tool_calls[i]`` says whether step ``i`` carries a non-empty ``tools`` list; ``statuses`` records the HTTP status
    of every call across trials in call order; ``runs`` is the non-negative count of ``run`` calls.

    Purpose: rollout-worker tests pass it to ``provider_rollouts`` to simulate an agent's call sequence against a
    scripted provider. ``run`` requires ``agent["kwargs"]["api_base"]``, sends ``calls`` ``POST /chat/completions``
    requests (continuing after non-200 replies), increments ``runs``, and returns
    ``RolloutRow(rewards={"reward": reward}, error=..., trial_uri=None)`` with an ``AgentError`` string iff
    ``statuses[-1] != 200`` and ``fails_after_refusal`` is True, else ``error=None``. ``build_environment`` returns
    ``""``. Construction raises ``ValueError`` if ``calls < 1`` or ``tool_calls`` does not have one bool per step."""

    def __init__(
        self,
        calls: int,
        reward: float,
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
        return RolloutRow(rewards={"reward": self.reward}, error=error, trial_uri=None)

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def provider_rollouts(
    tmp_path: Path, provider_url: str, lab: TaskLab, repeats: int = 1
) -> tuple[WorkQueue, list[EvaluationRollout], ServedWorker, Mock]:
    """``repeats`` queued rollouts of one task, in queue order, whose candidate the provider at ``provider_url``
    answers through one runtime; the worker that runs them in ``lab`` through the evaluation's own endpoints and
    capture proxy; and the mock candidate store that keeps their calls."""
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
    return queue, values, ServedWorker(queue, LocalCandidateEndpoints(artifacts), worker_id="w", lab=lab), artifacts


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


@pytest.mark.unit
def test_a_failed_trial_after_a_402_fails_its_rollout_once_and_spares_the_other_rollouts(tmp_path):
    # The second call gets a gateway's 402; the other rollout's calls, and those of the retry, are answered.
    lab = CallingLab(2, reward=0.0)
    with scripted_provider([ANSWER, WRAPPED_402, ANSWER]) as (url, bodies):
        queue, (refused, other), worker, artifacts = provider_rollouts(tmp_path, url, lab, repeats=2)
        assert worker.run_once()
        failed = queue.read(EVALUATIONS_QUEUE, refused.item_id())
        # The agent got the outer 402; the rollout has no score, keeps no provider text, and does not run again.
        assert lab.statuses == [200, 402] and len(bodies) == 2
        assert (failed.state, failed.attempt_count, failed.result) == ("failed", 1, None)
        assert failed.error == PAYMENT_ERROR
        assert kept_codes(worker, artifacts) == [(200, None), (402, "payment_required")]
        # The other rollout of the evaluation still runs, and a retry of the refused one runs it again.
        assert queue.read(EVALUATIONS_QUEUE, other.item_id()).state == "queued"
        lab.reward = 1.0
        assert worker.run_once()
        queue.retry(EVALUATIONS_QUEUE, refused.item_id())
        assert worker.run_once()
    for value, attempts in ((other, 1), (refused, 2)):
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert (item.state, item.attempt_count, RolloutScore.from_json(item.result["score"]).value) == (
            "finished",
            attempts,
            1.0,
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("replies", "reward"),
    [([ANSWER, WRAPPED_402], 0.0), ([ANSWER, WRAPPED_402], 1.0), ([WRAPPED_402], 1.0)],
)
def test_a_refused_last_call_fails_the_rollout_even_without_an_agent_error(tmp_path, replies, reward):
    # Each trial exits with no agent error (as OpenCode does on HTTP 402/429), and its verifier writes a reward.
    lab = CallingLab(len(replies), reward=reward, fails_after_refusal=False)
    with scripted_provider(replies) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    # The provider got each call once: no 402 is sent again.
    assert len(bodies) == len(replies)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, item.result, item.error) == ("failed", 1, None, PAYMENT_ERROR)
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "provider_credit"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("replies", "error"),
    [
        # A later answer does not clear a refusal that reached the agent.
        ([ANSWER, WRAPPED_402, ANSWER], PAYMENT_ERROR),
        # A key revoked during the rollout: the agent stops on the 401.
        ([ANSWER, (401, {"error": {"message": "invalid key"}}, {})], ACCESS_ERROR.format(status=401)),
        # A 403 that names no spending cap refuses access.
        ([ANSWER, (403, {"error": {"message": "Forbidden"}}, {}), ANSWER], ACCESS_ERROR.format(status=403)),
    ],
)
def test_a_refusal_that_reached_the_agent_fails_the_rollout_once_whatever_calls_follow(tmp_path, replies, error):
    lab = CallingLab(len(replies), reward=0.0)
    with scripted_provider(replies) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    # The provider got each call once: the endpoint sends no refusal of payment or access again.
    assert lab.statuses == [status for status, _, _ in replies] and len(bodies) == len(replies)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, item.result, item.error) == ("failed", 1, None, error)
    cause = "provider_credit" if error == PAYMENT_ERROR else "provider_access"
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": cause}


@pytest.mark.unit
def test_a_rate_limit_that_the_endpoint_sent_again_to_an_answer_keeps_the_score(tmp_path, monkeypatch):
    monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
    busy = (429, {"error": {"message": "busy"}}, {"Retry-After": "0"})
    lab = CallingLab(2, reward=0.0)
    with scripted_provider([ANSWER, busy, ANSWER]) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    # The agent never saw the 429, so the verifier's 0 is a score of the model.
    assert lab.statuses == [200, 200] and len(bodies) == 3
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, RolloutScore.from_json(item.result["score"]).value) == ("finished", 0.0)


#: A 429 that the endpoint tries ``RATE_LIMIT_TRIES`` times, so that the agent gets it.
BUSY = [(429, {"error": {"message": "busy"}}, {"Retry-After": "0"})] * artifact_endpoint.RATE_LIMIT_TRIES


@pytest.mark.unit
@pytest.mark.parametrize(
    ("replies", "statuses", "error"),
    [
        # The agent sends a rate-limited call again on its own, so a later answer means that it lost no step.
        ([ANSWER, *BUSY, ANSWER], [200, 429, 200], None),
        ([ANSWER, *BUSY], [200, 429], RATE_LIMITED_ERROR),
        # An agent does not send a refusal of payment or access again, so a later answer does not clear it.
        ([ANSWER, WRAPPED_402, ANSWER], [200, 402, 200], PAYMENT_ERROR),
        ([ANSWER, (401, {"error": {"message": "invalid key"}}, {}), ANSWER], [200, 401, 200], "access_denied"),
    ],
)
def test_a_later_answer_clears_a_rate_limit_that_reached_the_agent_but_no_other_refusal(
    tmp_path, monkeypatch, replies, statuses, error
):
    monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
    lab = CallingLab(len(statuses), reward=0.0)
    with scripted_provider(replies) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    assert lab.statuses == statuses and len(bodies) == len(replies)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    if error is None:
        assert (item.state, RolloutScore.from_json(item.result["score"]).value) == ("finished", 0.0)
        return
    assert (item.state, item.attempt_count, item.result) == ("failed", 1, None)
    if isinstance(error, re.Pattern):
        assert error.fullmatch(item.error) is not None
    else:
        assert error in item.error


@pytest.mark.unit
@pytest.mark.parametrize(
    ("replies", "tool_calls", "fails_after_refusal", "expected_state", "expected_error"),
    [
        # Main-loop 402 masked by a trailing 200 OK auxiliary title-generation call (no tools).
        ([WRAPPED_402, ANSWER], [True, False], False, "failed", PAYMENT_ERROR),
        # Earlier main-loop turn succeeded, next main-loop turn hit 402, then trailing 200 OK title call.
        ([ANSWER, WRAPPED_402, ANSWER], [True, True, False], False, "failed", PAYMENT_ERROR),
        # Exhausted 429 on main-loop call masked by a trailing 200 OK auxiliary call.
        (
            [(429, {"error": {"message": "concurrency limit"}}, {"Retry-After": "600"}), ANSWER],
            [True, False],
            False,
            "failed",
            RATE_LIMITED_ERROR,
        ),
        # Auxiliary title call failed with 402 before or after a clean tool-bearing main loop (no trial error): kept.
        ([WRAPPED_402, ANSWER, ANSWER], [False, True, True], False, "finished", None),
        ([ANSWER, ANSWER, WRAPPED_402], [True, True, False], False, "finished", None),
        # Required tool-less step refused after a tool-bearing 200, failing the trial with result.error: rollout fails.
        ([ANSWER, WRAPPED_402], [True, False], True, "failed", PAYMENT_ERROR),
    ],
)
def test_auxiliary_calls_without_tools_do_not_mask_or_trigger_provider_refusal_failures(
    tmp_path, replies, tool_calls, fails_after_refusal, expected_state, expected_error
):
    lab = CallingLab(
        len(replies),
        reward=1.0 if expected_state == "finished" else 0.0,
        fails_after_refusal=fails_after_refusal,
        tool_calls=tool_calls,
    )
    with scripted_provider(replies) as (url, _):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count) == (expected_state, 1)
    # Each exit of the attempt writes its count of agent calls before the item ends, and the store keeps them all.
    assert item.metadata[AGENT_CALLS_METADATA] == {"1": len(replies)}
    worker.pending_calls.wait_at_most(0)
    assert artifacts.add_evaluation_call.call_count == len(replies)
    assert agent_calls_kept(item, {1: len(replies)}) and not agent_calls_kept(item, {1: len(replies) - 1})
    if expected_state == "finished":
        assert item.error is None
        assert RolloutScore.from_json(item.result["score"]).value == 1.0
        return
    assert item.result is None
    if isinstance(expected_error, re.Pattern):
        assert expected_error.fullmatch(item.error or "") is not None
    else:
        assert item.error == expected_error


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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("turns", "refused", "expected_answered"),
    [
        # The agent sent each 429 again on its own, and a later main-loop call answered: 1 of 4, 4 of 9, 7 of 10.
        ([(200, True), (429, True), (200, True), (200, True)], None, 3),
        (
            [
                (429, True),
                (429, True),
                (200, True),
                (200, True),
                (429, True),
                (200, True),
                (429, True),
                (200, True),
                (200, True),
            ],
            None,
            5,
        ),
        (
            [
                (429, True),
                (429, True),
                (429, True),
                (429, True),
                (429, True),
                (429, True),
                (200, True),
                (200, True),
                (429, True),
                (200, True),
            ],
            None,
            3,
        ),
        # A trailing 200 OK auxiliary call (no tools or empty tools list) does not clear a 402 on the main loop.
        ([(402, True), (200, False)], (ModelCallRefusal(PAYMENT, 402, None), 1), 0),
        ([(200, True), (402, True), (200, False)], (ModelCallRefusal(PAYMENT, 402, None), 1), 1),
        ([(200, True), (402, True), (200, [])], (ModelCallRefusal(PAYMENT, 402, None), 1), 1),
        # A refused auxiliary call does not fail a main loop that the provider answered.
        ([(402, False), (200, True), (200, True)], None, 2),
        # A 429 with no later main-loop answer counts, also after an auxiliary answer.
        ([(200, True), (429, True)], (ModelCallRefusal(RATE, 429, None), 1), 1),
        ([(429, True), (200, False)], (ModelCallRefusal(RATE, 429, None), 1), 0),
        # An answer clears the 429s before it, but no payment refusal.
        ([(402, True), (429, True), (200, True)], (ModelCallRefusal(PAYMENT, 402, None), 1), 1),
        ([(429, True), (402, True), (429, True)], (ModelCallRefusal(RATE, 429, None), 3), 0),
    ],
)
def test_rollout_calls_count_lasting_refusals_and_unanswered_rate_limits_and_ignore_auxiliary_calls(
    turns, refused, expected_answered
):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    for index, (status, with_tools) in enumerate(turns):
        calls.call_captured(timed_turn(status, 1000.0 + index, 0.2, with_tools=with_tools))
    calls.close()
    expected_refusal = None if refused is None else refused[0].reason(refused[1])
    assert (calls.refusal(trial_failed=False), calls.answered) == (expected_refusal, expected_answered)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("turns", "refused"),
    [
        # A failed trial counts a refused last auxiliary call.
        ([(200, True), (402, False)], (ModelCallRefusal(PAYMENT, 402, None), 1)),
        ([(200, True), (429, False)], (ModelCallRefusal(RATE, 429, None), 1)),
        # It does not count a refused auxiliary call that another call followed.
        ([(402, False), (200, True), (429, False), (200, True)], None),
        ([(402, False), (429, True), (200, True)], None),
        ([(200, False), (200, True)], None),
    ],
)
def test_a_failed_trial_counts_a_refused_last_call_when_no_tool_bearing_refusal_counts(turns, refused):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    for index, (status, with_tools) in enumerate(turns):
        calls.call_captured(timed_turn(status, 1000.0 + index, 0.2, with_tools=with_tools))
    calls.close()
    assert calls.refusal(trial_failed=True) == (None if refused is None else refused[0].reason(refused[1]))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("turns", "failure"),
    [
        # No failed call, and a refusal of a provider's limit is no failure of the service.
        ([(200, 0, 10), (429, 10, 1), (200, 11, 10)], None),
        # A short failure in a long run of calls leaves the score: 10 s of 1000 s.
        ([(200, 0, 500), (502, 500, 10), (200, 510, 490)], None),
        # So do a few short failures: 30 s of 1000 s.
        ([(200, 0, 300), (502, 300, 10), (200, 310, 300), (503, 610, 10), (500, 620, 10), (200, 630, 370)], None),
        # A call that waited out the request timeout took much of the time: 300 s of 1000 s.
        (
            [(200, 0, 400), (502, 400, 300), (200, 700, 300)],
            (
                "the inference service failed 1 of 3 model calls, which took 300 s of 1000 s of model calls; "
                "the rollout has no score"
            ),
        ),
        # The agent stopped on a failed call, however short it was.
        (
            [(200, 0, 990), (503, 990, 1)],
            (
                "the inference service failed 1 of 2 model calls, the last one among them, which took 1 s of 991 s of "
                "model calls; the rollout has no score"
            ),
        ),
    ],
)
def test_rollout_calls_name_a_service_failure_that_took_the_last_call_or_much_of_the_time(turns, failure):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    for status, started_at, duration_s in turns:
        calls.call_captured(timed_turn(status, 1000.0 + started_at, duration_s))
    calls.close()
    assert calls.service_failure() == failure


@pytest.mark.unit
@pytest.mark.parametrize(("route", "ending"), list(STREAMS))
def test_a_stream_that_ends_before_its_terminal_event_is_a_failed_call_of_the_service(route, ending):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    request = {"messages": [], "stream": True, "tools": [{"type": "function", "function": {"name": "bash"}}]}
    calls.call_captured(timed_turn(200, 1000.0, 10.0, with_tools=True))
    calls.call_captured(
        CapturedTurn("", route, 200, request, folded(STREAMS[route, ending]), None, True, 1.0, at=1011.0)
    )
    calls.close()
    if ending == "complete":
        assert (calls.answered, calls.service_failure()) == (2, None)
    else:
        assert calls.answered == 1
        assert calls.service_failure() == (
            "the inference service failed 1 of 2 model calls, the last one among them, which took 1 s of 11 s of "
            "model calls; the rollout has no score"
        )


@pytest.mark.unit
def test_a_rollout_whose_inference_service_failed_its_last_call_gets_no_score_and_runs_again(tmp_path, monkeypatch):
    # The endpoint sends a call again after a 502; a short wait keeps those tries fast.
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", 0.01)
    # The trial ends without an agent error, and its verifier writes 0, as a verifier does for work never done.
    lab = CallingLab(2, reward=0.0, fails_after_refusal=False)
    broken = (502, {"error": {"message": "the engine stopped"}}, {})
    with scripted_provider([ANSWER, broken]) as (url, _):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        # The attempt failed with no score, and the rollout waits for another attempt.
        assert lab.statuses == [200, 502]
        assert (item.state, item.attempt_count, item.result) == ("queued", 1, None)
        assert "the inference service failed 1 of 2 model calls, the last one among them" in (item.error or "")
        while worker.run_once():
            pass
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # The service stayed down, so the rollout ends with no score once its attempts are used.
    assert (item.state, item.attempt_count, item.result) == ("failed", 3, None)
    assert lab.runs == 3


@pytest.mark.unit
def test_a_rate_limited_call_is_sent_again_in_the_same_sandbox_and_the_rollout_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
    busy = (429, {"error": {"message": "No deployments available for selected model"}}, {"Retry-After": "0"})
    # An answer whose body has an error code is still an answer.
    answer = (200, {**ANSWER[1], "error": {"code": "payment_required"}}, {})
    lab = CallingLab(1, reward=1.0)
    with scripted_provider([busy, IN_FLIGHT, answer]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, RolloutScore.from_json(item.result["score"]).value) == ("finished", 1, 1.0)
    # One sandbox: the provider got the same call three times, and the agent and the call log saw one answer.
    assert lab.runs == 1 and len(bodies) == 3 and bodies[0] == bodies[1] == bodies[2]
    assert lab.statuses == [200] and kept_codes(worker, artifacts) == [(200, "payment_required")]


@pytest.mark.unit
def test_a_rate_limit_longer_than_a_call_can_wait_fails_the_rollout_once_and_sends_nothing_early(tmp_path):
    busy = (429, {"error": {"message": "concurrency limit"}}, {"Retry-After": "600"})
    lab = CallingLab(2, reward=0.0)
    with scripted_provider([busy]) as (url, bodies):
        queue, (first, second), worker, _ = provider_rollouts(tmp_path, url, lab, repeats=2)
        started = time.monotonic()
        assert worker.run_once()
        # The agent got the refusal at once, and its second call reached no provider: the route waits 600 s.
        assert lab.statuses == [429, 429] and len(bodies) == 1 and time.monotonic() - started < 30
        failed = queue.read(EVALUATIONS_QUEUE, first.item_id())
        assert (failed.state, failed.attempt_count, lab.runs) == ("failed", 1, 1)
        reason = RATE_LIMITED_ERROR.fullmatch(failed.error)
        assert reason is not None and 590 <= int(reason.group(1)) <= 600
        # The worker takes the next rollout at once, and it sends nothing to the provider before the wait ends.
        assert queue.read(EVALUATIONS_QUEUE, second.item_id()).state == "queued"
        assert worker.run_once()
    assert queue.read(EVALUATIONS_QUEUE, second.item_id()).state == "failed" and len(bodies) == 1
    assert queue.read(EVALUATIONS_QUEUE, first.item_id()).state == "failed", "no automatic retry"


@pytest.mark.unit
@pytest.mark.parametrize("spending_cap", [True, False])
def test_a_403_fails_the_rollout_once_as_a_spending_cap_or_a_refusal_of_access(tmp_path, spending_cap):
    metadata = {"metadata": {"limit_source": "openrouter_workspace_budget"}} if spending_cap else {}
    lab = CallingLab(1, reward=0.0)
    with scripted_provider([(403, {"error": {"code": 403, "message": "Forbidden", **metadata}}, {})]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert lab.statuses == [403] and len(bodies) == 1
    assert (item.state, item.attempt_count) == ("failed", 1)
    if spending_cap:
        assert item.error == (
            "the model provider refused 1 of the rollout's model calls, the last one with HTTP 403 "
            "(payment_required). Check the provider's spending cap, or wait until it resets, before retrying."
        )
        assert kept_codes(worker, artifacts) == [(403, "payment_required")]
        return
    # Any other 403 refuses access, so another sandbox would meet the same refusal.
    assert (item.error, kept_codes(worker, artifacts)) == (ACCESS_ERROR.format(status=403), [(403, "access_denied")])


#: OpenRouter's 403 for an input that its moderation flagged.
MODERATED_403 = {
    "error": {
        "code": 403,
        "message": "the input was flagged",
        "metadata": {"reasons": ["violence"], "flagged_input": "...", "provider_name": "p", "model_slug": "m"},
    }
}


@pytest.mark.unit
def test_a_moderation_403_refuses_no_access_and_fails_only_the_attempt(tmp_path):
    lab = CallingLab(1, reward=0.0)
    with scripted_provider([(403, MODERATED_403, {})]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # The provider refused the content, not the key: the queue runs the rollout again, as after any failed attempt.
    assert lab.statuses == [403] and len(bodies) == 1
    assert (item.state, item.attempt_count, kept_codes(worker, artifacts)) == ("queued", 1, [(403, None)])


ATIF = {"schema_version": "ATIF-v1.4", "agent": {"name": "judge"}, "steps": [{"source": "user"}]}


def judge_call(**fields: object) -> str:
    reply = {"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7}}
    return json.dumps({"request": {"messages": []}, "response": reply, "started_at": 1, "duration_s": 0.5, **fields})


@pytest.mark.unit
def test_the_verifier_output_keeps_valid_calls_and_trajectories_and_skips_the_rest(tmp_path, monkeypatch):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    lines = [
        judge_call(label="judge:fidelity"),
        "",
        judge_call(status=503, response={"error": "busy"}),
        "[1, 2]",
        judge_call(started_at="noon"),
        judge_call(path=7),
        judge_call(label=""),
        judge_call(),
    ]
    (judge / "calls.jsonl").write_text("\n".join(lines))
    (judge / "trajectory-b.json").write_text(json.dumps(ATIF))
    (judge / "trajectory-a.json").write_text('{"schema_version": "ATIF-v1.4"}')
    (judge / "trajectory-c.json").symlink_to(tmp_path / "secret.json")
    monkeypatch.setattr("reef.evaluation.service.calls.MAX_VERIFIER_CALLS", 2)

    calls, trajectories, skipped = verifier_output(tmp_path, rollout(), 2)

    assert [
        (call.summary.index, call.summary.status, call.summary.label, call.summary.prompt_tokens) for call in calls
    ] == [(0, 200, "judge:fidelity", 7), (1, 503, None, None)]
    assert {call.summary.caller for call in calls} == {"verifier"}
    assert [(trajectory.index, trajectory.name) for trajectory in trajectories] == [(0, "trajectory-b.json")]
    # Four bad lines, one call over the limit, a file that is no ATIF document and a symbolic link.
    assert skipped == 7
    assert verifier_output(None, rollout(), 1) == ([], [], 0)
    assert verifier_output(tmp_path / "missing", rollout(), 1) == ([], [], 0)


@pytest.mark.unit
def test_the_verifier_output_skips_a_file_over_the_byte_limit(tmp_path, monkeypatch):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    (judge / "calls.jsonl").write_text(judge_call())
    (judge / "trajectory.json").write_text(json.dumps(ATIF))
    monkeypatch.setattr("reef.evaluation.service.calls.MAX_VERIFIER_BYTES", len(judge_call()) + 10)
    calls, trajectories, skipped = verifier_output(tmp_path, rollout(), 1)
    assert (len(calls), trajectories, skipped) == (1, [], 1)


@pytest.mark.unit
def test_a_verifier_output_that_cannot_be_kept_is_logged_and_changes_nothing(tmp_path, caplog):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    (judge / "calls.jsonl").write_text("\n".join([judge_call(), "{}", judge_call()]))
    endpoints = UnreachableEndpoints(refused_index=0)
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w")
    worker.keep_verifier_output(rollout(), 1, tmp_path)
    assert [call.summary.index for call in endpoints.calls] == [1]
    assert "skipped 1 verifier lines or files of rollout evaluation_rollout:e1:00002:00000" in caplog.text
    assert "could not keep verifier call 0 of rollout evaluation_rollout:e1:00002:00000" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(("event", "error"), [("lease_lost", WorkLeaseLostError), ("stopped", WorkerStoppedError)])
def test_a_running_trial_is_cancelled_once_the_worker_loses_the_rollout_or_stops(monkeypatch, event, error):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    cancelled = threading.Event()

    async def endless_trial():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    events = {"lease_lost": threading.Event(), "stopped": threading.Event()}
    threading.Timer(0.1, events[event].set).start()
    with pytest.raises(error):
        asyncio.run(run_while_held(endless_trial(), events["lease_lost"], events["stopped"]))
    assert cancelled.is_set()


@pytest.mark.unit
@pytest.mark.parametrize("lease_lost", [False, True])
def test_work_that_ended_before_the_stop_keeps_its_result_unless_the_lease_is_lost(lease_lost):
    lost, stopped = threading.Event(), threading.Event()
    stopped.set()
    if lease_lost:
        lost.set()

    async def held() -> str:
        ended = asyncio.get_running_loop().create_future()
        ended.set_result("scored")
        return await run_while_held(ended, lost, stopped)

    if lease_lost:
        with pytest.raises(WorkLeaseLostError):
            asyncio.run(held())
    else:
        assert asyncio.run(held()) == "scored"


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


@pytest.mark.unit
def test_a_template_item_waits_again_for_a_template_that_found_no_free_builder(monkeypatch, tmp_path):
    pytest.importorskip("e2b")
    builds = TemplateBuilds(TimeoutError("the template was waiting after 600 s"), None)
    monkeypatch.setattr("reef.execution.sandbox.e2b.build_task_template", builds)
    queue = memory_coordination().work_queue
    endpoints = OpenEndpoints(tmp_path / "tasks")
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, endpoints, DockerfileTemplateBuilder(), worker_id="w")
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    assert builds.paths == [endpoints.task_directory(value)] * 2


@pytest.mark.unit
def test_a_template_item_builds_from_the_stored_files_not_the_trials_view(monkeypatch, tmp_path):
    pytest.importorskip("e2b")

    class ViewEndpoints(OpenEndpoints):
        def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
            raise AssertionError("the trials' view waits until the task's template build is done")

        def stored_task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
            return self.task_directory(rollout), rollout.task_digest

    builds = TemplateBuilds(None)
    monkeypatch.setattr("reef.execution.sandbox.e2b.build_task_template", builds)
    queue = memory_coordination().work_queue
    endpoints = ViewEndpoints(tmp_path / "tasks")
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, endpoints, DockerfileTemplateBuilder(), worker_id="w")
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    assert builds.paths == [endpoints.task_directory(value)]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        (TimeoutError("the template was waiting after 600 s"), "the template of task 'add' was not ready after 0 s"),
        (ReefError("template build of add failed"), "template build of add failed"),
    ],
)
def test_a_template_item_fails_as_retryable_when_its_template_is_not_ready(monkeypatch, tmp_path, outcome, message):
    pytest.importorskip("e2b")
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.02)
    monkeypatch.setattr("reef.execution.sandbox.e2b.build_task_template", TemplateBuilds(outcome))
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, OpenEndpoints(tmp_path / "tasks"), DockerfileTemplateBuilder(), worker_id="w")
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert item.state == "queued" and message in str(item.error)


#: The ways in which a ``DeadlineBuilder`` outlives the deadline of a template attempt.
DEADLINE_BEHAVIORS = ("waiting", "late_result", "busy")


class DeadlineBuilder(TaskTemplateBuilder):
    """A ``TaskTemplateBuilder`` that tests the deadline of one template attempt: it outlives a short deadline in the
    way that ``behavior`` names.

    Values: ``behavior`` is one of ``DEADLINE_BEHAVIORS``. ``calls`` lists the task name of each ``build`` call, in
    call order; it starts empty. ``cancelled`` is set exactly when a ``build`` call received cancellation; it starts
    clear.
    Operations: ``build(scenario, task_name, task_directory)`` first appends ``task_name`` to ``calls``. Then:

    - ``busy``: the first call raises ``TimeoutError`` (no free builder); each later call returns None at once.
    - ``waiting``: the call sleeps 0.1 s and returns None. On cancellation it sets ``cancelled`` and raises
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
            await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            self.cancelled.set()
            if self.behavior == "waiting":
                raise


@pytest.mark.unit
@pytest.mark.parametrize("behavior", DEADLINE_BEHAVIORS)
def test_a_template_attempt_stops_at_its_deadline(monkeypatch, tmp_path, behavior):
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.02)
    builder = DeadlineBuilder(behavior)
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, OpenEndpoints(tmp_path), builder, worker_id="w")
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert (item.state, item.attempt_count, builder.calls) == ("queued", 1, [value.task_name])
    assert "was not ready" in str(item.error)
    assert builder.cancelled.is_set() == (behavior != "busy")


class RecordedBuilder(TaskTemplateBuilder):
    """A ``TaskTemplateBuilder`` that keeps the arguments of each build in ``builds`` and builds nothing."""

    def __init__(self) -> None:
        self.builds: list[tuple[str, str, Path]] = []

    async def build_for_version(
        self, owner: str | None, scenario: str, task_name: str, task_directory: Path, *, task_digest: str | None
    ) -> None:
        self.builds.append((scenario, task_name, task_directory))


@pytest.mark.unit
def test_an_expired_task_lookup_starts_no_template_build(tmp_path, monkeypatch):
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.02)
    endpoints = OpenEndpoints(tmp_path)
    resolve = endpoints.task_version

    def slow_lookup(rollout):
        time.sleep(0.05)
        return resolve(rollout)

    monkeypatch.setattr(endpoints, "task_version", slow_lookup)
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    builder = RecordedBuilder()
    worker = TaskTemplateWorker(queue, endpoints, builder, worker_id="w")
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert item.state == "queued" and "was not ready" in str(item.error)
    assert builder.builds == []


@pytest.mark.unit
def test_a_template_item_builds_with_the_deployments_builder_and_not_from_the_dockerfile(monkeypatch, tmp_path):
    monkeypatch.setattr("reef.execution.sandbox.e2b.build_task_template", TemplateBuilds())
    queue = memory_coordination().work_queue
    endpoints = OpenEndpoints(tmp_path / "tasks")
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    builder = RecordedBuilder()
    assert TaskTemplateWorker(queue, endpoints, builder, worker_id="w").run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    assert builder.builds == [(value.scenario, value.task_name, endpoints.task_directory(value))]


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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("queued_owner", "record_owner", "error"),
    [
        # An item that an older Reef queued names no owner: the record's owner counts.
        (None, "workspace-7", None),
        ("workspace-7", "workspace-7", None),
        # A scenario of the same name with another owner, or none, gets no template of this evaluation.
        ("workspace-7", "workspace-9", "has the owner 'workspace-9' now, not 'workspace-7'"),
        ("workspace-7", None, "has no owner now, not 'workspace-7'"),
    ],
)
def test_a_template_item_builds_for_the_owner_of_the_scenarios_record_and_never_for_another(
    tmp_path, queued_owner, record_owner, error
):
    queue = memory_coordination().work_queue
    # The scenario's name is a slug that says nothing of its owner.
    value = replace(e2b_rollout(), scenario="eval-run-3f9a", owner=queued_owner)
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    builder = OwnerBuilder()
    worker = TaskTemplateWorker(queue, OwnedEndpoints(tmp_path / "tasks", record_owner), builder, worker_id="w")
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    if error is None:
        assert item.state == "finished"
        assert builder.builds == [(record_owner, "eval-run-3f9a", "add")]
        return
    assert (item.state, item.attempt_count, builder.builds) == ("failed", 1, [])
    assert error in str(item.error)


@pytest.mark.unit
def test_a_template_item_gives_the_builder_its_pinned_task_digest(tmp_path):
    versions = []

    class VersionBuilder(DockerfileTemplateBuilder):
        async def build_for_version(self, owner, scenario, task_name, task_directory, *, task_digest):
            versions.append((owner, task_name, task_digest))

    class InheritedVersionBuilder(VersionBuilder):
        pass

    class VersionEndpoints(OwnedEndpoints):
        def task_version(self, rollout):
            return self.task_directory(rollout), rollout.task_digest

    queue = memory_coordination().work_queue
    owner = "workspace-7"
    digest = "1" * 64
    value = replace(e2b_rollout(), owner=owner, task_digest=digest)
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    builder = InheritedVersionBuilder()
    worker = TaskTemplateWorker(queue, VersionEndpoints(tmp_path / "tasks", owner), builder, worker_id="w")
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    assert versions == [(owner, value.task_name, digest)]


@pytest.mark.unit
def test_a_pinned_rollout_refuses_a_mismatched_resolution(tmp_path):
    class WrongVersionEndpoints(OwnedEndpoints):
        def task_version(self, rollout):
            return self.task_directory(rollout), "0" * 64

    endpoints = WrongVersionEndpoints(tmp_path, "workspace-7")
    worker = EvaluationRolloutWorker(memory_coordination().work_queue, endpoints, worker_id="w")
    value = replace(rollout(), task_digest="1" * 64)
    with pytest.raises(ItemFailedError, match="returned different files"):
        worker.score(value, threading.Event(), 1)


@pytest.mark.unit
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("resolver", ["base", "explicit"])
def test_template_and_trial_resolve_the_same_local_task(tmp_path, pinned, resolver):
    current, explicit, admitted = (tmp_path / name for name in ("current", "explicit", "admitted"))
    for directory in (current, explicit, admitted):
        directory.mkdir()
        (directory / "task.toml").write_text("")

    class Endpoints(LocalCandidateEndpoints):
        """Local endpoints whose trial opens without an inference server."""

        open = OpenEndpoints.open

    class ExplicitVersionEndpoints(Endpoints):
        """Endpoints that resolve unpinned versions to their own directory and known digest."""

        def task_version(self, rollout):
            if rollout.task_digest is None:
                return explicit, explicit_digest
            return super().task_version(rollout)

        def stored_task_version(self, rollout):
            if rollout.task_digest is None:
                return explicit, explicit_digest
            return super().stored_task_version(rollout)

    class Builder(RecordedBuilder):
        """A builder that records the directory and digest passed to preparation."""

        async def build_for_version(self, owner, scenario, task_name, task_directory, *, task_digest):
            prepared.append((task_directory, task_digest))

    class Lab(NoSandboxLab):
        """A lab that checks the trial uses the prepared directory, then simulates no sandbox."""

        async def run(self, task_path, agent, *, key, tags, overrides):
            [expected] = prepared
            assert Path(task_path) == expected[0]
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)

    artifacts = candidate_artifacts()
    artifacts.task_owner.return_value = None
    current_digest, admitted_digest, explicit_digest = "0" * 64, "1" * 64, "2" * 64
    artifacts.candidate_task_version.return_value = (current, current_digest)
    artifacts.candidate_task_for_digest.return_value = admitted
    endpoints = {"base": Endpoints, "explicit": ExplicitVersionEndpoints}[resolver](artifacts)
    value = replace(e2b_rollout(), task_digest=admitted_digest if pinned else None)
    queue = memory_coordination().work_queue
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    prepared = []
    assert TaskTemplateWorker(queue, endpoints, Builder(), worker_id="template").run_once()
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    if pinned:
        assert prepared == [(admitted, admitted_digest)]
    elif resolver == "base":
        assert prepared == [(current, current_digest)]
    else:
        assert prepared == [(explicit, explicit_digest)]
    worker = ServedWorker(queue, endpoints, worker_id="rollout", lab=Lab(tmp_path / "trials"))
    with pytest.raises(ReefError, match="the rollout reached no model: the sandbox did not start"):
        worker.score(replace(value, requires_prepared_templates=True), threading.Event(), 1)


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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("template_error", "reason"),
    [
        ("the registry holds no image of task add", "the registry holds no image of task add"),
        (None, "the queue no longer holds its template item"),
    ],
)
def test_a_rollout_that_requires_prepared_templates_runs_no_trial_without_them(tmp_path, template_error, reason):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 3})
    value = replace(e2b_rollout(), requires_prepared_templates=True)
    if template_error is not None:
        finished_template(queue, value, template_error)
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    # No candidate is served and the lab runs no trial, which would write under ``trials``.
    lab = NoSandboxLab(tmp_path / "trials")
    worker = ServingRefusedWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1", lab=lab)
    assert worker.run_once() is True
    failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (failed.state, failed.attempt_count) == ("failed", 1)
    assert failed.error == f"the templates of task 'add' were not prepared: {reason}"
    assert not (tmp_path / "trials").exists()


class EnvironmentLab(CalledThenFailedLab):
    """A ``CalledThenFailedLab`` that keeps the Harbor environment config of each trial in ``environments``."""

    def __init__(self) -> None:
        self.environments: list[Mapping[str, object]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.environments.append(overrides["environment"])
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


@pytest.mark.unit
@pytest.mark.parametrize("requires", [True, False])
def test_the_trial_of_a_rollout_that_requires_prepared_templates_builds_no_template(tmp_path, requires):
    queue = memory_coordination().work_queue
    value = replace(
        e2b_rollout(),
        agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}},
        requires_prepared_templates=requires,
    )
    finished_template(queue, value, None)
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = EnvironmentLab()
    worker = ServedWorker(queue, AnsweringEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).state == "finished"
    [environment] = lab.environments
    # Only a rollout that requires prepared templates tells Reef's e2b class not to build one.
    assert environment["import_path"] == "reef.execution.sandbox.e2b:E2BTrialEnvironment"
    assert ("builds_templates" in environment.get("kwargs", {})) == requires
    if requires:
        assert environment["kwargs"]["builds_templates"] is False
    # A template item whose builder gave no images gives its trials none.
    assert "prepared_images" not in environment.get("kwargs", {})


#: The JSON object of a synthetic prepared image of a task's environment, which a builder verified.
PREPARED_ENTRY: dict[str, str | None] = {
    "directory": "environment",
    "source_image": None,
    "image": "registry.example/tasks/add@sha256:" + "f" * 64,
    "template_id": None,
    "start": None,
    "ready": None,
}
#: The files digest of the task of ``e2b_rollout``, as its endpoints resolve it.
TASK_DIGEST = "1" * 64


class ImageBuilder(TaskTemplateBuilder):
    """A builder that makes no template and gives ``images`` as the prepared images of each task version."""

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


@pytest.mark.unit
@pytest.mark.parametrize("requires", [False, True])
def test_a_trial_starts_the_prepared_images_that_its_template_item_made_for_its_task_files(tmp_path, requires):
    queue = memory_coordination().work_queue
    value = replace(
        e2b_rollout(),
        agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}},
        requires_prepared_templates=requires,
    )
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    endpoints = DigestEndpoints(tmp_path / "tasks", TASK_DIGEST)
    assert TaskTemplateWorker(queue, endpoints, ImageBuilder([PREPARED_ENTRY]), worker_id="t").run_once()
    template = queue.read(EVALUATIONS_QUEUE, item_id)
    # The item keeps the images with the task files that they were verified for.
    assert template.state == "finished"
    assert template.result == {PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: TASK_DIGEST}
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = EnvironmentLab()
    assert ServedWorker(queue, endpoints, worker_id="w", lab=lab).run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).state == "finished"
    [environment] = lab.environments
    assert environment["kwargs"]["prepared_images"] == [PREPARED_ENTRY]
    assert environment["kwargs"]["task_directory"] == str(endpoints.task_directory(value))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("result", "resolved"),
    [
        ({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: "2" * 64}, TASK_DIGEST),
        ({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: None}, TASK_DIGEST),
        ({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: TASK_DIGEST}, None),
        # The result of an item that an older Reef finished.
        ({}, TASK_DIGEST),
    ],
    ids=["other-files", "unknown-template-files", "unknown-trial-files", "older-reef"],
)
def test_a_trial_starts_no_prepared_image_of_other_or_unknown_task_files(tmp_path, result, resolved):
    queue = memory_coordination().work_queue
    value = replace(e2b_rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    assert queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND]).id == item_id
    queue.finish(EVALUATIONS_QUEUE, item_id, "builder", result)
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    lab = EnvironmentLab()
    assert ServedWorker(queue, DigestEndpoints(tmp_path / "tasks", resolved), worker_id="w", lab=lab).run_once()
    [environment] = lab.environments
    assert "prepared_images" not in environment.get("kwargs", {})


@pytest.mark.unit
def test_a_template_item_whose_builder_gives_forged_images_fails_as_retryable(tmp_path):
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    forged = [{**PREPARED_ENTRY, "image": "registry.example/tasks/add:latest"}]
    endpoints = DigestEndpoints(tmp_path / "tasks", TASK_DIGEST)
    assert TaskTemplateWorker(queue, endpoints, ImageBuilder(forged), worker_id="t").run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert item.state == "queued" and "host/repository@sha256" in str(item.error)


@pytest.mark.unit
def test_only_a_rollout_on_e2b_requires_prepared_templates():
    with pytest.raises(ValueError, match="only a rollout on e2b requires prepared templates"):
        replace(rollout(), requires_prepared_templates=True)
    with pytest.raises(ValueError, match="owner is a non-empty string or None"):
        replace(e2b_rollout(), owner="")
    value = replace(e2b_rollout(), owner="workspace-7", requires_prepared_templates=True)
    item = memory_coordination().work_queue.append(
        NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json())
    )
    assert rollout_of(item) == value


def tree_rollout() -> EvaluationRollout:
    tree = TreeHarness("codex", "responses", {"AGENTS.md": "Be brief."}, {"REEF_AGENT_TIMEOUT_SECONDS": "60"})
    return replace(e2b_rollout(), agent=None, tree=tree, owner="w", requires_prepared_templates=True)


@pytest.mark.unit
def test_the_messages_of_the_evaluations_queue_store_the_json_that_reef_stored_before_them():
    tree = tree_rollout()
    assert type(tree.tree) is TreeHarnessSpec
    assert TreeHarness.from_spec(tree.tree).to_json() == tree.tree.to_json()
    pinned = replace(tree, task_digest=TASK_DIGEST)
    # The payload as ``EvaluationRollout.to_payload`` wrote it: ``task_digest`` is left out when None.
    old = {
        "scenario": "s",
        "evaluation_id": "e1",
        "artifact_id": "artifact-1",
        "component": "weights",
        "task_index": 2,
        "task_name": "add",
        "repeat": 0,
        "model": {"name": "m", "adapter": "a"},
        "agent": None,
        "sandbox": "e2b",
        "selection": {"weights": "artifact-1"},
        "tree": {
            "adapter": "codex",
            "api": "responses",
            "files": {"AGENTS.md": "Be brief."},
            "env": {"REEF_AGENT_TIMEOUT_SECONDS": "60"},
        },
        "log_probs": False,
        "owner": "w",
        "requires_prepared_templates": True,
    }
    assert tree.to_json() == old and pinned.to_json() == {**old, "task_digest": TASK_DIGEST}
    assert rollout(1).to_json()["agent"] == {"name": "x"} and rollout(1).to_json()["tree"] is None
    for value in (rollout(1), tree, pinned):
        assert EvaluationRollout.from_json(value.to_json()) == value
    # A rollout that an older Reef queued has none of the last four keys, its tree has no env, and it names its
    # sandbox environment.
    older = {
        ("environment" if key == "sandbox" else key): item
        for key, item in old.items()
        if key not in ("log_probs", "owner", "requires_prepared_templates")
    }
    older["tree"] = {"adapter": "codex", "api": "responses", "files": {"AGENTS.md": "Be brief."}}
    assert EvaluationRollout.from_json(older) == replace(
        tree, tree=replace(tree.tree, env={}), owner=None, requires_prepared_templates=False
    )
    # The two kinds share the payload: a template item is the task's first rollout.
    template = TASK_TEMPLATE_KIND_CONTRACT.new_work(
        EVALUATIONS_QUEUE, template_item_id("e1", 2), "s", TASK_TEMPLATE_KIND, tree
    )
    assert rollout_of(memory_coordination().work_queue.append(template)) == tree

    # The rollout result as ``run_item`` wrote it: ``{score, rewards, error}``, null too.
    scored = RolloutResult(RolloutScore(0.5), {"reward": 0.5, "steps": 3}, truncated_calls=0)
    failed = RolloutResult(RolloutScore(None), None, "the agent timed out", truncated_calls=0)
    cut_short = RolloutResult(RolloutScore(0.5), {"reward": 0.5}, None, "AgentTimeoutError", 2)
    new_keys = {"trial_exception": None, "truncated_calls": 0}
    assert scored.to_json() == {"score": 0.5, "rewards": {"reward": 0.5, "steps": 3}, "error": None} | new_keys
    assert failed.to_json() == {"score": FAILED, "rewards": None, "error": "the agent timed out"} | new_keys
    assert cut_short.to_json() == {
        "score": 0.5,
        "rewards": {"reward": 0.5},
        "error": None,
        "trial_exception": "AgentTimeoutError",
        "truncated_calls": 2,
    }
    hinted = RolloutResult(RolloutScore(0.5), None, truncated_calls=0, extra_instructions=("Read the lock file.",))
    assert hinted.to_json()["extra_instructions"] == ["Read the lock file."]
    assert RolloutResult.from_json(hinted.to_json()) == hinted
    assert RolloutResult.from_json(scored.to_json()).extra_instructions == ()
    with pytest.raises(MessageError, match="extra_instructions"):
        RolloutResult.from_json({**scored.to_json(), "extra_instructions": [""]})
    for refused in (True, -1, "2"):
        with pytest.raises(MessageError, match="truncated_calls"):
            RolloutResult.from_json({"score": 1.0, "truncated_calls": refused})
    for result in (scored, failed, cut_short):
        assert RolloutResult.from_json(result.to_json()) == result
    # A result that an older Reef stored has only its score: how its trial ended is unknown, not "no error".
    older = RolloutResult.from_json({"score": 1.0})
    assert older == RolloutResult(RolloutScore(1.0))
    assert (older.trial_exception, older.truncated_calls) == (None, None)
    with pytest.raises(MessageError, match="truncated_calls"):
        RolloutResult.from_json({"score": 1.0, "trial_exception": "AgentTimeoutError"})

    # The template result: ``{}`` without images, else the images and the digest that the builder made them for.
    images = TaskTemplateResult.from_json({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: None})
    assert TaskTemplateResult().to_json() == {}
    assert images.to_json() == {PREPARED_IMAGES_RESULT: [PREPARED_ENTRY], PREPARED_DIGEST_RESULT: None}
    for result in (TaskTemplateResult(), images, replace(images, task_digest=TASK_DIGEST)):
        assert TaskTemplateResult.from_json(result.to_json()) == result
    assert EVALUATIONS_CONTRACT.work_kind(TASK_TEMPLATE_KIND) is TASK_TEMPLATE_KIND_CONTRACT


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scenario": None}, "scenario must be a non-empty string"),
        ({"task_index": -1}, "task_index must be an integer from 0"),
        ({"agent": None}, "exactly one of agent and tree"),
        ({"model": {"name": "m"}}, "a policy model is an object of name and adapter"),
        ({"tree": {"adapter": "codex", "api": "responses"}}, "tree: files must be a JSON object"),
        ({"log_probs": "yes"}, "log_probs must be true or false"),
        ({"task_digest": "abc"}, "task_digest must be a files digest"),
    ],
)
def test_a_payload_that_is_not_a_rollout_raises_message_error(change, message):
    with pytest.raises(MessageError, match=re.escape(message)):
        EvaluationRollout.from_json({**rollout().to_json(), **change})


@pytest.mark.unit
def test_a_missing_key_of_a_rollout_or_a_bad_result_raises_message_error_and_not_key_error():
    payload = rollout().to_json()
    for key in ("agent", "tree", "selection"):
        with pytest.raises(MessageError, match=key):
            EvaluationRollout.from_json({name: value for name, value in payload.items() if name != key})
    with pytest.raises(MessageError, match="score"):
        RolloutResult.from_json({"rewards": None})
    with pytest.raises(MessageError, match="rewards must be a JSON object"):
        RolloutResult.from_json({"score": 1.0, "rewards": [1.0]})
    with pytest.raises(MessageError, match=PREPARED_IMAGES_RESULT):
        TaskTemplateResult.from_json({PREPARED_IMAGES_RESULT: [PREPARED_ENTRY, PREPARED_ENTRY]})


@pytest.mark.unit
def test_a_malformed_rollout_payload_is_retried_until_its_attempts_run_out():
    # The workers fail no error for good by its type (``permanent_errors``), and a bad payload is no exception.
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 2})
    payload = {key: value for key, value in rollout().to_json().items() if key != "scenario"}
    queue.append(NewWork(EVALUATIONS_QUEUE, rollout().item_id(), "s", EVALUATION_ROLLOUT_KIND, payload))
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    assert item.state == "queued" and "scenario must be a non-empty string" in item.error
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, rollout().item_id()).state == "failed"


@pytest.mark.unit
def test_the_id_of_a_rollout_or_template_item_names_its_evaluation_task_and_repeat():
    assert item_position(rollout_item_id("e:1", 3, 4)) == ("e:1", 3, 4)
    assert item_position(template_item_id("e:1", 3)) == ("e:1", 3, 0)
    with pytest.raises(ValueError, match="not the ID of an item of the evaluations queue"):
        item_position("serve_artifact:e1:00003")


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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("on_stop", "finish_timeout_s", "state", "error"),
    [
        ("requeue", None, "queued", "the worker stopped"),
        ("finish", None, "finished", None),
        # A rollout that finishes before the timeout ends the stop, and the stop ends the timer.
        ("finish", 3600.0, "finished", None),
    ],
)
def test_a_stopping_worker_requeues_or_finishes_the_rollouts_that_it_runs(
    tmp_path, monkeypatch, on_stop, finish_timeout_s, state, error
):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    queue = memory_coordination().work_queue
    value = held_rollout(2, "add")
    add_rollout(queue, value)
    lab = HeldLab("add")
    worker = ServedWorker(
        queue,
        AnsweringEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=lab,
        slots=2,
        on_stop=on_stop,
        finish_timeout_s=finish_timeout_s,
    )
    assert worker.run_once() is True
    assert lab.started["add"].wait(10)
    worker.begin_stop()
    timer = worker.cancel_timer
    assert (timer is None) == (finish_timeout_s is None)
    # The rollout ends only when the lab lets it, so a worker that cancels it stops first.
    threading.Timer(0.3, lab.released["add"].set).start()
    worker.stop()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == (state, error)
    assert lab.cleaned_up["add"].is_set() == (on_stop == "requeue")
    if on_stop == "finish":
        assert item.result == RolloutResult(RolloutScore(1.0), {"reward": 1.0}, truncated_calls=0).to_json()
        assert not worker.rollouts_cancelled.is_set()
    assert worker.cancel_timer is None and (timer is None or not timer.is_alive())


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


@pytest.mark.unit
def test_a_stopping_worker_keeps_the_rollout_that_finishes_in_time_and_gives_back_the_one_that_runs_at_the_cutoff(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    # Each rollout has one attempt: a stop that counted as an attempt would leave it none.
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 1})
    in_time, at_cutoff, fresh = held_rollout(0, "in-time"), held_rollout(1, "at-cutoff"), held_rollout(2, "fresh")
    add_rollout(queue, in_time)
    add_rollout(queue, at_cutoff)
    lab = HeldLab("in-time", "at-cutoff", "fresh")
    endpoints = AnsweringEndpoints(tmp_path / "tasks")
    # Three slots: the worker has a free slot while it stops, and still takes no new rollout.
    worker = GatedCutoffWorker(
        queue, endpoints, worker_id="w", lab=lab, poll_seconds=0.01, slots=3, on_stop="finish", finish_timeout_s=0.05
    )
    workers = ServiceWorkers()
    workers.add(worker)
    workers.start()
    assert lab.started["in-time"].wait(10) and lab.started["at-cutoff"].wait(10)

    workers.begin_stop()
    timer = worker.cancel_timer
    # Another stop request keeps the cutoff of the first.
    workers.begin_stop()
    assert timer is not None and worker.cancel_timer is timer
    add_rollout(queue, fresh)
    assert worker.cutoff_reached.wait(10)
    lab.released["in-time"].set()
    wait_until(lambda: queue.read(EVALUATIONS_QUEUE, in_time.item_id()).state == "finished")
    worker.cutoff_allowed.set()
    workers.stop()

    finished = queue.read(EVALUATIONS_QUEUE, in_time.item_id())
    assert (finished.state, finished.attempt_count, finished.stopped_attempt_count) == ("finished", 1, 0)
    assert finished.result == RolloutResult(RolloutScore(1.0), {"reward": 1.0}, truncated_calls=0).to_json()
    given_back = queue.read(EVALUATIONS_QUEUE, at_cutoff.item_id())
    assert (given_back.state, given_back.error) == ("queued", "the worker stopped")
    assert (given_back.attempt_count, given_back.stopped_attempt_count) == (1, 1)
    assert queue.has_attempts_left(given_back)
    assert lab.cleaned_up["at-cutoff"].is_set() and not lab.cleaned_up["in-time"].is_set()
    assert queue.read(EVALUATIONS_QUEUE, fresh.item_id()).attempt_count == 0
    assert worker.cutoff_count == 1 and worker.cancel_timer is None and not timer.is_alive()
    # Another worker starts the rollout that was given back from its start, and finishes it.
    lab.released["at-cutoff"].set()
    assert ServedWorker(queue, endpoints, worker_id="w2", lab=lab).run_once() is True
    restarted = queue.read(EVALUATIONS_QUEUE, at_cutoff.item_id())
    assert (restarted.state, restarted.attempt_count, restarted.stopped_attempt_count) == ("finished", 2, 1)


@pytest.mark.unit
def test_a_rollout_that_the_worker_takes_as_its_stop_begins_goes_back_with_no_trial(tmp_path, monkeypatch):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 1})
    value = held_rollout(2, "add")
    add_rollout(queue, value)
    # No candidate is served and the lab runs no trial, which would write under ``trials``.
    lab = NoSandboxLab(tmp_path / "trials")
    worker = ServingRefusedWorker(
        queue, UnreachableEndpoints(), worker_id="w", lab=lab, on_stop="finish", finish_timeout_s=60.0
    )
    take = queue.take

    def take_as_the_stop_begins(*args, **kwargs):
        item = take(*args, **kwargs)
        worker.begin_stop()
        return item

    monkeypatch.setattr(queue, "take", take_as_the_stop_begins)
    assert worker.run_once() is False
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == ("queued", "the worker stopped")
    assert (item.attempt_count, item.stopped_attempt_count) == (1, 1) and queue.has_attempts_left(item)
    assert not (tmp_path / "trials").exists()
    # A stopping worker takes no rollout at all.
    assert worker.run_once() is False
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()).attempt_count == 1
    worker.stop()
    assert worker.cancel_timer is None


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


@pytest.mark.unit
def test_the_cutoff_of_the_rollouts_does_not_wait_for_the_stop_of_the_template_worker(tmp_path, monkeypatch):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    queue = memory_coordination().work_queue
    value = held_rollout(2, "add")
    add_rollout(queue, value)
    template = e2b_rollout()
    template_id = template_item_id(template.evaluation_id, template.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, template_id, "s", TASK_TEMPLATE_KIND, template.to_json()))
    lab = HeldLab("add")
    endpoints = AnsweringEndpoints(tmp_path / "tasks")
    rollouts = ServedWorker(
        queue, endpoints, worker_id="w", lab=lab, poll_seconds=0.01, on_stop="finish", finish_timeout_s=0.05
    )
    # The template worker's stop waits until the rollout worker has cancelled its rollouts.
    builder = SlowCancelBuilder(rollouts.rollouts_cancelled)
    # As in a process of the evaluation service: the template worker is added last, so it stops first.
    workers = ServiceWorkers()
    workers.add(rollouts)
    workers.add(TaskTemplateWorker(queue, endpoints, builder, worker_id="t", poll_seconds=0.01))
    workers.start()
    assert lab.started["add"].wait(10) and builder.started.wait(10)

    workers.stop()

    assert builder.saw_end
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.stopped_attempt_count) == ("queued", 1) and lab.cleaned_up["add"].is_set()
    template_item = queue.read(EVALUATIONS_QUEUE, template_id)
    assert (template_item.state, template_item.stopped_attempt_count) == ("queued", 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("on_stop", "finish_timeout_s", "message"),
    [
        ("drain", None, "on_stop must be one of requeue, finish, not 'drain'"),
        ("requeue", 60.0, "finish_timeout_s needs on_stop: finish"),
        ("finish", 0.0, "finish_timeout_s is a number of seconds above 0"),
        ("finish", math.inf, "finish_timeout_s is a number of seconds above 0"),
        # Longer than a timer can wait, and an int too large for a float.
        ("finish", math.nextafter(threading.TIMEOUT_MAX, math.inf), "at most"),
        ("finish", 10**400, "at most"),
    ],
)
def test_a_worker_refuses_an_unknown_stop_and_a_timeout_that_it_cannot_keep(on_stop, finish_timeout_s, message):
    with pytest.raises(ValueError, match=message):
        ServedWorker(
            memory_coordination().work_queue,
            UnreachableEndpoints(),
            worker_id="w",
            on_stop=on_stop,
            finish_timeout_s=finish_timeout_s,
        )


@pytest.mark.unit
def test_the_longest_finish_timeout_is_a_wait_that_the_timer_can_keep():
    # ``threading.Timer`` waits on a timed lock, which takes ``TIMEOUT_MAX`` and refuses a much longer timeout.
    assert threading.Lock().acquire(timeout=threading.TIMEOUT_MAX)
    with pytest.raises(OverflowError):
        threading.Lock().acquire(timeout=2 * threading.TIMEOUT_MAX)
    check_finish_timeout("finish", threading.TIMEOUT_MAX)


@pytest.mark.unit
def test_tree_harness_agent_timeout_env_caps_agent_and_sandbox_timeouts(tmp_path: Path) -> None:
    """When ``REEF_AGENT_TIMEOUT_SECONDS`` is unset, ``TreeHarness.agent`` preserves ``TREE_AGENT_TIMEOUT_S`` and sets
    no ``override_timeout_sec``. When set, it overrides unbounded tasks, caps longer task timeouts, preserves shorter
    task timeouts, and bounds the E2B ``sandbox_timeout_secs``."""
    unbounded_task = tmp_path / "unbounded"
    unbounded_task.mkdir()
    (unbounded_task / "task.toml").write_text("", encoding="utf-8")

    long_task = tmp_path / "long"
    long_task.mkdir()
    (long_task / "task.toml").write_text("[agent]\ntimeout_sec = 7200\n", encoding="utf-8")

    short_task = tmp_path / "short"
    short_task.mkdir()
    (short_task / "task.toml").write_text("[agent]\ntimeout_sec = 600\n", encoding="utf-8")

    string_short_task = tmp_path / "string-short"
    string_short_task.mkdir()
    (string_short_task / "task.toml").write_text('[agent]\ntimeout_sec = "600"\n', encoding="utf-8")

    default_tree = TreeHarness("opencode", "openai-chat", {})
    default_agent = default_tree.agent(tmp_path / "default", task_directory=unbounded_task)
    assert "override_timeout_sec" not in default_agent
    assert cast(Mapping[str, object], default_agent["kwargs"])["timeout_s"] == TREE_AGENT_TIMEOUT_S
    default_env = environment_config("e2b", unbounded_task, default_agent)
    assert "sandbox_timeout_secs" not in default_env.get("kwargs", {})

    capped_tree = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: "1800"})
    unbounded_agent = capped_tree.agent(tmp_path / "capped-unbounded", task_directory=unbounded_task)
    assert unbounded_agent["override_timeout_sec"] == 1800.0
    assert cast(Mapping[str, object], unbounded_agent["kwargs"])["timeout_s"] == 1800.0
    bounded_env = environment_config("e2b", unbounded_task, unbounded_agent)
    sandbox_timeout = bounded_env["kwargs"]["sandbox_timeout_secs"]
    assert isinstance(sandbox_timeout, int) and 1800 < sandbox_timeout < 86400

    long_agent = capped_tree.agent(tmp_path / "capped-long", task_directory=long_task)
    assert long_agent["override_timeout_sec"] == 1800.0
    assert cast(Mapping[str, object], long_agent["kwargs"])["timeout_s"] == 1800.0

    short_agent = capped_tree.agent(tmp_path / "capped-short", task_directory=short_task)
    assert short_agent["override_timeout_sec"] == 600.0
    assert cast(Mapping[str, object], short_agent["kwargs"])["timeout_s"] == 600.0

    string_short_agent = capped_tree.agent(tmp_path / "capped-string-short", task_directory=string_short_task)
    assert string_short_agent["override_timeout_sec"] == 600.0
    assert cast(Mapping[str, object], string_short_agent["kwargs"])["timeout_s"] == 600.0

    subsecond_tree = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: "0.5"})
    subsecond_agent = subsecond_tree.agent(tmp_path / "subsecond", task_directory=unbounded_task)
    assert subsecond_agent["override_timeout_sec"] == 0.5
    assert cast(Mapping[str, object], subsecond_agent["kwargs"])["timeout_s"] == 1.0


@pytest.mark.unit
@pytest.mark.parametrize("raw", ["", " ", "0", "-5", "abc", "nan", "inf", "-inf"])
def test_tree_harness_refuses_invalid_agent_timeout_env(raw: str) -> None:
    """``agent_timeout_seconds`` and ``TreeHarness`` reject non-positive, non-finite, or non-numeric values of
    ``REEF_AGENT_TIMEOUT_SECONDS``."""
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_ENV):
        agent_timeout_seconds({AGENT_TIMEOUT_ENV: raw})
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_ENV):
        TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: raw})


@pytest.mark.unit
def test_tree_harness_agent_timeout_multiplier_scales_task_timeout(tmp_path: Path) -> None:
    """``REEF_AGENT_TIMEOUT_MULTIPLIER`` multiplies the task's ``[agent].timeout_sec`` into ``override_timeout_sec``,
    the command timeout and a longer E2B sandbox lifetime; it leaves a task without a limit unbounded, and
    ``REEF_AGENT_TIMEOUT_SECONDS`` caps the scaled limit."""
    unbounded_task = tmp_path / "unbounded"
    unbounded_task.mkdir()
    (unbounded_task / "task.toml").write_text("", encoding="utf-8")
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text("[agent]\ntimeout_sec = 1200\n", encoding="utf-8")

    scaled_tree = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "2.5"})
    scaled = scaled_tree.agent(tmp_path / "scaled", task_directory=task)
    assert scaled["override_timeout_sec"] == 3000.0
    assert cast(Mapping[str, object], scaled["kwargs"])["timeout_s"] == 3000.0
    scaled_lifetime = environment_config("e2b", task, scaled)["kwargs"]["sandbox_timeout_secs"]
    task_lifetime = environment_config("e2b", task, {})["kwargs"]["sandbox_timeout_secs"]
    assert isinstance(scaled_lifetime, int) and isinstance(task_lifetime, int)
    assert scaled_lifetime == task_lifetime + 1800

    unbounded = scaled_tree.agent(tmp_path / "scaled-unbounded", task_directory=unbounded_task)
    assert "override_timeout_sec" not in unbounded
    assert cast(Mapping[str, object], unbounded["kwargs"])["timeout_s"] == TREE_AGENT_TIMEOUT_S

    shorter = TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "0.5"})
    assert shorter.agent(tmp_path / "shorter", task_directory=task)["override_timeout_sec"] == 600.0

    capped_tree = TreeHarness(
        "opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "2.5", AGENT_TIMEOUT_ENV: "2000"}
    )
    assert capped_tree.agent(tmp_path / "capped", task_directory=task)["override_timeout_sec"] == 2000.0
    assert (
        capped_tree.agent(tmp_path / "capped-unbounded", task_directory=unbounded_task)["override_timeout_sec"]
        == 2000.0
    )
    loose_cap = TreeHarness(
        "opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: "2.5", AGENT_TIMEOUT_ENV: "7200"}
    )
    assert loose_cap.agent(tmp_path / "loose", task_directory=task)["override_timeout_sec"] == 3000.0


@pytest.mark.unit
@pytest.mark.parametrize("raw", ["", " ", "0", "-2", "abc", "nan", "inf"])
def test_tree_harness_refuses_invalid_agent_timeout_multiplier(raw: str) -> None:
    """``agent_timeout_multiplier`` and ``TreeHarness`` reject a ``REEF_AGENT_TIMEOUT_MULTIPLIER`` that is not a
    positive finite number."""
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_MULTIPLIER_ENV):
        agent_timeout_multiplier({AGENT_TIMEOUT_MULTIPLIER_ENV: raw})
    with pytest.raises(ValueError, match=AGENT_TIMEOUT_MULTIPLIER_ENV):
        TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_MULTIPLIER_ENV: raw})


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


@pytest.mark.unit
def test_rollout_worker_applies_agent_timeout_cap_with_task_directory(tmp_path: Path) -> None:
    """``EvaluationRolloutWorker.score`` passes ``task_directory`` into ``TreeHarness.agent`` so
    ``REEF_AGENT_TIMEOUT_SECONDS`` caps the task's timeout and bounds E2B ``sandbox_timeout_secs``."""
    lab = RecordingAgentLab()
    endpoints = TimedTaskEndpoints(tmp_path / "tasks", task_timeout_sec=3600.0)
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w", lab=lab)
    capped_rollout = replace(
        rollout(),
        agent=None,
        sandbox="e2b",
        tree=TreeHarness("opencode", "openai-chat", {}, env={AGENT_TIMEOUT_ENV: "1200"}),
    )
    with pytest.raises(ReefError, match="recorded"):
        worker.score(capped_rollout, threading.Event(), 1)
    [(recorded_agent, recorded_overrides)] = lab.recorded
    assert recorded_agent["override_timeout_sec"] == 1200.0
    assert cast(Mapping[str, object], recorded_agent["kwargs"])["timeout_s"] == 1200.0
    env_override = cast(Mapping[str, object], recorded_overrides["environment"])
    env_kwargs = cast(Mapping[str, object], env_override["kwargs"])
    task_dir = tmp_path / "tasks" / capped_rollout.task_name
    uncapped_timeout = environment_config("e2b", task_dir, {})["kwargs"]["sandbox_timeout_secs"]
    expected_timeout = environment_config("e2b", task_dir, {"override_timeout_sec": 1200.0})["kwargs"][
        "sandbox_timeout_secs"
    ]
    assert env_kwargs["sandbox_timeout_secs"] == expected_timeout
    assert isinstance(expected_timeout, int) and isinstance(uncapped_timeout, int)
    assert expected_timeout < uncapped_timeout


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


#: The attempt of ``FakeHandoff`` that the running code belongs to.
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


@pytest.fixture
def quick_handoffs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short checks of the lease, and short pauses between the stops of moving sandboxes."""
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    monkeypatch.setattr("reef.evaluation.service.worker.HANDOFF_STOP_FIRST_PAUSE_S", 0.01)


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

    def worker(self, worker_id: str = "w", *, handoff: bool = True) -> ServedWorker:
        """A worker of the rollout; with ``handoff``, it has a handoff of ``service`` of its own, as a process has."""
        return ServedWorker(
            self.queue,
            self.endpoints,
            worker_id=worker_id,
            lab=self.lab,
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


@pytest.mark.unit
def test_a_worker_without_a_handoff_opens_no_attempt_and_moves_no_sandbox(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    case.service.moving.set()

    def end_trial() -> None:
        case.wait_for_sandboxes(1)
        time.sleep(0.1)
        case.finish.set()

    threading.Thread(target=end_trial, daemon=True).start()
    assert case.worker(handoff=False).run_once()
    item = case.item()
    # The trial runs to its end, and its failure counts: nothing moves, and no record is kept.
    assert (case.lab.started, case.lab.cancelled, case.service.stops) == (1, 0, 0)
    assert case.service.sandboxes == {"sandbox-1"} and (item.attempt_count, item.stopped_attempt_count) == (1, 0)
    assert not {SANDBOX_REQUEUE_COUNT_METADATA, SANDBOX_STOP_RECORD_METADATA} & set(item.metadata)


@pytest.mark.unit
def test_a_requested_move_hands_the_attempt_back_unused_and_the_next_attempt_gets_the_count(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    worker = case.worker()
    # A sandbox that no attempt started, such as an interactive session, stays.
    interactive = case.service.start()

    def request_move() -> None:
        case.wait_for_sandboxes(2)
        case.service.moving.set()

    threading.Thread(target=request_move, daemon=True).start()
    assert worker.run_once()
    item = case.item()
    assert item.state == "queued" and case.queue.has_attempts_left(item)
    assert (item.attempt_count, item.stopped_attempt_count, item.metadata[SANDBOX_REQUEUE_COUNT_METADATA]) == (1, 1, 1)
    assert item.metadata.get(SANDBOX_STOP_RECORD_METADATA) is None
    assert (case.lab.cancelled, case.service.sandboxes) == (1, {interactive})

    # The next attempt gets the count. It then ends with no model call, which counts.
    case.service.moving.clear()
    case.finish.set()
    assert worker.run_once()
    item = case.item()
    assert case.service.handoffs == [0, 1] and (item.attempt_count, item.stopped_attempt_count) == (2, 1)


@pytest.mark.unit
def test_the_next_owner_stops_the_recorded_sandboxes_before_it_runs_a_trial(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    case.service.stop_answers = [False]
    # The workers share only the queue and the sandbox service, as two processes do.
    first, second = case.worker("first"), case.worker("second")

    def stop_first_worker() -> None:
        case.wait_for_sandboxes(1)
        case.service.moving.set()
        wait_until(lambda: case.service.stops > 0, message="the worker did not try to stop the sandbox")
        first.rollouts_cancelled.set()

    threading.Thread(target=stop_first_worker, daemon=True).start()
    assert first.run_once()
    item = case.item()
    # The stop stayed unknown when the worker stopped: the record stays, and the attempt does not count.
    assert item.state == "queued" and item.stopped_attempt_count == 1
    assert item.metadata[SANDBOX_STOP_RECORD_METADATA] == {"service": "service", "sandboxes": ["sandbox-1"]}
    assert SANDBOX_REQUEUE_COUNT_METADATA not in item.metadata

    case.service.moving.clear()
    with case.service.lock:
        case.service.stop_answers = [False, True]
    assert second.run_once()
    item = case.item()
    assert item.state == "queued" and item.metadata.get(SANDBOX_STOP_RECORD_METADATA) is None
    assert (item.metadata[SANDBOX_REQUEUE_COUNT_METADATA], case.lab.started, case.service.sandboxes) == (1, 1, set())
    case.finish.set()
    assert second.run_once()
    assert (case.lab.started, case.service.handoffs) == (2, [0, 1])


@pytest.mark.unit
def test_a_rollout_cancelled_while_its_stop_is_unknown_is_not_handed_back(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path, lease_seconds=0.3)
    # No stop shows the sandbox gone.
    case.service.stop_answers = [False]

    def move_then_cancel() -> None:
        case.wait_for_sandboxes(1)
        case.service.moving.set()
        wait_until(lambda: case.service.stops >= 2, message="the worker did not try to stop the sandbox")
        case.queue.cancel(EVALUATIONS_QUEUE, case.rollout.item_id(), "the evaluation was cancelled")

    threading.Thread(target=move_then_cancel, daemon=True).start()
    assert case.worker().run_once()
    item = case.item()
    assert (item.state, item.error) == ("failed", "the evaluation was cancelled")
    assert SANDBOX_REQUEUE_COUNT_METADATA not in item.metadata and item.stopped_attempt_count == 0
    # The sandbox can still run, so its record stays for a retry of the rollout.
    assert "sandbox-1" in case.service.sandboxes
    assert item.metadata[SANDBOX_STOP_RECORD_METADATA] == {"service": "service", "sandboxes": ["sandbox-1"]}


@pytest.mark.unit
@pytest.mark.parametrize("has_handoff", [False, True])
def test_a_record_that_the_worker_cannot_stop_fails_the_attempt_and_runs_no_trial(
    tmp_path: Path, has_handoff: bool
) -> None:
    # The worker has no handoff, or the handoff of another sandbox service.
    case = HandoffCase(tmp_path, service="other")
    record: JsonValue = {"service": "service", "sandboxes": ["sandbox-1"]}
    case.queue.write_metadata(EVALUATIONS_QUEUE, case.rollout.item_id(), SANDBOX_STOP_RECORD_METADATA, record)
    assert case.worker(handoff=has_handoff).run_once()
    item = case.item()
    # The attempt counts and the rollout is retried, as on another worker whose handoff can stop the sandboxes. It does
    # not wait for capacity again and again, and no trial runs while the sandboxes can still run.
    assert (item.state, item.attempt_count, item.deferred_attempt_count) == ("queued", 1, 0)
    assert item.error is not None and item.error.startswith("HandoffRecordError")
    assert (item.metadata[SANDBOX_STOP_RECORD_METADATA], case.lab.started, case.service.stops) == (record, 0, 0)


class TrialEndingSandboxes(FakeSandboxes):
    """Sandboxes whose move request comes as the trial ends: the request sets ``ended``."""

    def __init__(self, service: FakeSandboxService, ended: asyncio.Event) -> None:
        super().__init__(service, {"sandbox-1"})
        self.ended = ended

    async def move_requested(self) -> None:
        self.ended.set()


@pytest.mark.unit
def test_a_trial_that_ends_first_keeps_its_result_and_an_attempt_that_cannot_move_runs_on(
    quick_handoffs: None, tmp_path: Path
) -> None:
    case = HandoffCase(tmp_path)
    queue, held, service = case.queue, case.held(), case.service
    service.moving.set()

    async def runs() -> list[str]:
        ended = asyncio.Event()

        async def trial_until_the_request() -> str:
            await ended.wait()
            return "scored"

        async def trial_for_a_while() -> str:
            await asyncio.sleep(0.1)
            return "scored again"

        lease_lost, stopped = threading.Event(), threading.Event()
        ending = MovableAttempt(TrialEndingSandboxes(service, ended), queue, held)
        first = await run_while_held(trial_until_the_request(), lease_lost, stopped, ending)
        # A sandbox start with an unknown outcome pins the attempt: a request does not move it.
        pinned = MovableAttempt(FakeSandboxes(service, {"sandbox-2"}, pinned=True), queue, held)
        second = await run_while_held(trial_for_a_while(), lease_lost, stopped, pinned)
        return [first, second]

    assert asyncio.run(runs()) == ["scored", "scored again"]
    assert SANDBOX_STOP_RECORD_METADATA not in case.item().metadata and service.stops == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("event", "error", "stops"),
    # A stale owner leaves the sandboxes to the lease holder; a stopping worker tries once and claims nothing.
    [("lease_lost", WorkLeaseLostError, 0), ("stopped", WorkerStoppedError, 1)],
)
def test_a_stop_whose_outcome_stays_unknown_ends_with_the_lease_or_the_worker(
    event: str, error: type[Exception], stops: int
) -> None:
    service = FakeSandboxService()
    service.stop_answers = [False]
    events = {"lease_lost": threading.Event(), "stopped": threading.Event()}
    events[event].set()
    with pytest.raises(error):
        asyncio.run(stop_sandboxes(FakeSandboxes(service, {"sandbox-1"}), events["lease_lost"], events["stopped"]))
    assert service.stops == stops


@pytest.mark.unit
def test_the_handoff_record_is_a_contract_key_that_only_the_lease_holder_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert {SANDBOX_REQUEUE_COUNT_METADATA, SANDBOX_STOP_RECORD_METADATA} <= set(EVALUATIONS_CONTRACT.metadata)
    case = HandoffCase(tmp_path)
    sandboxes = FakeSandboxes(case.service, {"sandbox-b", "sandbox-a"})
    attempt = MovableAttempt(sandboxes, case.queue, case.held())
    with monkeypatch.context() as storage:
        storage.setattr(case.queue, "write_metadata", Mock(side_effect=OSError("store unavailable")))
        assert not attempt.save_stop_record()
    assert SANDBOX_STOP_RECORD_METADATA not in case.item().metadata
    assert attempt.save_stop_record()
    kept = {"service": "service", "sandboxes": ["sandbox-a", "sandbox-b"]}
    assert case.item().metadata[SANDBOX_STOP_RECORD_METADATA] == kept

    # A cancel ends the lease: the stale claim writes nothing.
    case.queue.cancel(EVALUATIONS_QUEUE, case.rollout.item_id(), "the evaluation was cancelled")
    sandboxes.sandbox_ids = {"sandbox-c"}
    with pytest.raises(WorkLeaseLostError):
        attempt.save_stop_record()
    assert case.item().metadata[SANDBOX_STOP_RECORD_METADATA] == kept


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "response", "cause"),
    [
        (402, {"error": {"message": "no credit"}}, "provider_credit"),
        (401, {"error": {"message": "invalid key"}}, "provider_access"),
        (429, {"error": {"message": "busy"}}, "provider_throttled"),
    ],
)
def test_rollout_calls_name_the_cause_of_a_refusal_that_leaves_no_score(status, response, cause):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    assert calls.refusal_and_cause(trial_failed=True) is None
    calls.call_captured(turn("/v1/chat/completions", status, response))
    calls.close()
    assert calls.refusal_and_cause(trial_failed=False) == (calls.refusal(trial_failed=False), cause)


def test_harbor_item_options_preserve_the_model_route_and_leave_defaults_alone() -> None:
    options = {"max_turns": 8, "temperature": 0, "enable_summarize": False}
    agent = artifact_agent(json.dumps({"name": "terminus-2", "kwargs": options}).encode())
    assert agent == {**DEFAULT_AGENT, "kwargs": {**DEFAULT_AGENT["kwargs"], **options}}
    assert artifact_agent(b'{"name":"terminus-2"}') == DEFAULT_AGENT
    assert "max_turns" not in DEFAULT_AGENT["kwargs"]


@pytest.mark.parametrize(
    "data",
    [
        b"[" * 17000,
        b'{"name":"terminus-2","name":"terminus-2"}',
        b'{"name":"missing"}',
        b'{"name":"terminus-2","import_path":"module:Class"}',
        b'{"name":"terminus-2","base_url":"other"}',
        b'{"name":"terminus-2","kwargs":{"llm_kwargs":{}}}',
        b'{"name":"terminus-2","kwargs":{"api_base":"other"}}',
        b'{"name":"terminus-2","kwargs":{"max_turns":true}}',
        b'{"name":"terminus-2","kwargs":{"max_turns":0}}',
        b'{"name":"terminus-2","kwargs":{"max_turns":1001}}',
        b'{"name":"terminus-2","kwargs":{"enable_summarize":"false"}}',
        b'{"name":"terminus-2","kwargs":{"temperature":-1}}',
        b'{"name":"terminus-2","kwargs":{"temperature":NaN}}',
        b'{"name":"terminus-2","kwargs":null}',
    ],
)
def test_harbor_item_rejects_unbound_agents_and_unsupported_options(data: bytes) -> None:
    with pytest.raises(ValueError):
        artifact_agent(data)
