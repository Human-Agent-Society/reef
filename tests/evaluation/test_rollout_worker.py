"""Evaluation rollout worker execution, templates, and retry tests."""

from __future__ import annotations

import asyncio
import errno
import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from harbor.utils.import_path import import_class
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy.exc import OperationalError
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.rollout_worker import (
    ACCESS,
    ANSWER,
    PAYMENT,
    PAYMENT_ERROR,
    PREPARATION_OPEN,
    RATE,
    WRAPPED_402,
    AnsweringEndpoints,
    CalledThenFailedLab,
    CalledThenVerifierSandboxErrorLab,
    CallingLab,
    EnvironmentLab,
    FakeSandboxService,
    HeldEndpoints,
    HeldTaskEndpoints,
    HoldCheckingLab,
    NoSandboxLab,
    OpenEndpoints,
    ReadingObserver,
    RecordedPreparation,
    RecordingPreparer,
    SandboxErrorLab,
    SandboxLab,
    ServedWorker,
    ServingRefusedWorker,
    TimedOutThenScoredLab,
    ToolTaskEndpoints,
    UnreachableEndpoints,
    add_rollout,
    candidate_artifacts,
    judge_call,
    kept_codes,
    provider_rollouts,
    rollout,
    scripted_provider,
    turn,
)

from reef.control.candidates import ScenarioCandidates
from reef.control.evaluation_progress import rollout_failure_cause
from reef.core.model_calls import reply_summary
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    CAPACITY_WAIT_ERROR,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_WAIT_METADATA,
    agent_calls_kept,
)
from reef.core.work.inference import SERVE_ARTIFACT_KIND, SERVING_QUEUE
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service import calls as service_calls
from reef.evaluation.service.calls import (
    ModelCallRefusal,
    PendingCalls,
    RolloutCalls,
    evaluation_call,
    verifier_output,
)
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.harnesses import TreeHarness, agent_harness, artifact_agent, harbor_agent, terminus_agent
from reef.evaluation.service.rollout_results import failed_attempt
from reef.evaluation.service.trials import EvaluationTrial
from reef.evaluation.service.worker import EvaluationRolloutWorker, preparation_of
from reef.execution.workers import ItemDeferredError, ItemFailedError
from reef.harness.harbor.rollouts import DEFAULT_AGENT
from reef.harness.harbor.terminus import ContextEndedTerminus2, Terminus2WithDeps
from reef.plugins.evaluation import (
    EvaluationRollout,
    PolicyModel,
    PreparedRollout,
    ReefEvalLab,
    RolloutPreparer,
    RolloutRow,
    TaskLab,
    TrialObserver,
)
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import FAILED, RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.train.slime_backend.rollouts import TRAINING_AGENT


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


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
def test_package_staging_defers_only_capacity_failures(tmp_path, monkeypatch, code):
    from reef.harness.harbor.releases import PACKAGE, scope_of

    endpoints = OpenEndpoints(tmp_path)
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w")
    kwargs = {"scope": scope_of("owner"), "release": "sha256:" + "a" * 64, "item": "app"}
    work = replace(rollout(), owner="owner", sandbox="e2b", agent={"name": PACKAGE, "kwargs": kwargs})
    monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", '{"e2b":"workspace"}')
    monkeypatch.setattr(endpoints, "task_owner", lambda rollout: "owner")
    files = Mock()
    monkeypatch.setattr(endpoints, "package_files", lambda owner, item: files)
    files.paths.return_value = ["agent.json"]
    files.read_bytes.side_effect = OSError(code, "no space")
    with pytest.raises(ItemDeferredError, match="waiting for Harbor package space"):
        worker.score(work, threading.Event(), 1)
    files.read_bytes.side_effect = ValueError("grant revoked")
    with pytest.raises(ItemFailedError, match="grant revoked"):
        worker.score(work, threading.Event(), 1)


def test_the_scenario_candidates_hold_a_task_directory_in_the_deployments_task_file_store(tmp_path) -> None:
    store = Mock()
    candidates = Mock(data_store=Mock(task_files=store))
    assert ScenarioCandidates.hold_task(candidates, tmp_path) is store.hold.return_value
    store.hold.assert_called_once_with(tmp_path)
    with ScenarioCandidates.hold_task(Mock(data_store=None), tmp_path):
        pass
    with LocalTaskFileStore(tmp_path / "files").hold(tmp_path):
        pass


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


@pytest.mark.integration
@pytest.mark.parametrize("has_lab", [True, False])
def test_a_deployment_prepares_the_harness_and_the_lab_of_an_attempt(tmp_path, has_lab):
    trials: list[tuple[object, str, TaskLab]] = []

    class VariantLab(TaskLab):
        def __init__(self, inner: TaskLab, variant: str) -> None:
            self.inner = inner
            self.variant = variant

        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            trials.append((agent["name"], self.variant, self.inner))
            return RolloutRow(rewards={}, error="the variant ran")

        async def build_environment(self, task_path, *, overrides) -> str:
            return await self.inner.build_environment(task_path, overrides=overrides)

    class VariantRollout(PreparedRollout):
        def __init__(self, rollout: EvaluationRollout, variant: str) -> None:
            super().__init__(rollout)
            self.variant = variant

        def wrap_lab(self, lab: TaskLab) -> TaskLab:
            return VariantLab(lab, self.variant)

    class VariantPreparer(RolloutPreparer):
        @contextmanager
        def prepare(self, rollout: EvaluationRollout, attempt: int) -> Iterator[PreparedRollout]:
            yield VariantRollout(replace(rollout, agent={"name": "variant-agent"}), f"variant-{attempt}")

    lab = NoSandboxLab(tmp_path / "trials") if has_lab else None
    worker = ServedWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=lab,
        rollout_preparer=VariantPreparer(),
        work_directory=tmp_path / "work",
    )
    with pytest.raises(ReefError, match="the variant ran"):
        worker.score(rollout(), threading.Event(), 2)
    [(agent, variant, inner)] = trials
    assert (agent, variant) == ("variant-agent", "variant-2")
    if has_lab:
        assert inner is lab
    else:
        # A worker without a lab of its own runs reef-eval's lab in the directory of the attempt.
        assert isinstance(inner, ReefEvalLab) and inner.work_dir.parent.parent == tmp_path / "work"
    with pytest.raises(TypeError, match="rollout is an EvaluationRollout"):
        PreparedRollout(rollout().to_json())


@pytest.mark.integration
def test_the_preparation_is_open_from_before_the_task_hold_until_after_the_score(tmp_path):
    prepared_agent = {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}
    preparer = RecordingPreparer({"agent": prepared_agent})
    events = preparer.events

    class RecordedEndpoints(AnsweringEndpoints):
        @contextmanager
        def held_task_version(self, rollout: EvaluationRollout) -> Iterator[tuple[Path, str | None]]:
            events.append(("hold", rollout.agent, PREPARATION_OPEN.get()))
            yield self.task_version(rollout)
            events.append("release")

    class RecordedObserver(TrialObserver):
        def observe(self, trial: EvaluationTrial) -> None:
            events.append(("observe", trial.attempt, PREPARATION_OPEN.get()))

    worker = ServedWorker(
        memory_coordination().work_queue,
        RecordedEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=EnvironmentLab(),
        trial_observer=RecordedObserver(),
        rollout_preparer=preparer,
    )
    assert worker.score(rollout(), threading.Event(), 2).score.value == 1.0
    assert events == [
        ("open", rollout(), 2),
        ("hold", prepared_agent, True),
        ("trial", "prepared", True),
        ("observe", 2, True),
        "release",
        "close",
    ]
    assert not PREPARATION_OPEN.get()


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["failed-trial", "no-capacity", "lost-lease"])
def test_the_preparation_closes_once_when_its_trial_gives_no_score(tmp_path, monkeypatch, ending):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    lease_lost = threading.Event()

    class LeaseLosingLab(SandboxLab):
        """Its trial loses the lease of the worker, and then runs until the worker cancels it."""

        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            lease_lost.set()
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)

    trials = tmp_path / "trials"
    lab, error = {
        "failed-trial": (NoSandboxLab(trials), ReefError),
        "no-capacity": (SandboxErrorLab(trials, "SandboxCapacityError", "full"), ItemDeferredError),
        "lost-lease": (LeaseLosingLab(trials, FakeSandboxService(), threading.Event()), WorkLeaseLostError),
    }[ending]
    preparer = RecordingPreparer()
    endpoints = OpenEndpoints(tmp_path / "tasks")
    worker = ServedWorker(
        memory_coordination().work_queue, endpoints, worker_id="w", lab=lab, rollout_preparer=preparer
    )
    with pytest.raises(error):
        worker.score(rollout(), lease_lost, 1)
    assert preparer.events == [("open", rollout(), 1), ("trial", "x", True), "close"]


@pytest.mark.integration
@pytest.mark.parametrize(("owner", "step"), [(OpenEndpoints, "held_task_version"), (RecordedPreparation, "wrap_lab")])
def test_the_preparation_closes_once_when_a_step_before_the_trial_fails(tmp_path, monkeypatch, owner, step):
    monkeypatch.setattr(owner, step, Mock(side_effect=OSError("the step failed")))
    preparer = RecordingPreparer()
    worker = ServedWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        rollout_preparer=preparer,
    )
    with pytest.raises(OSError, match="the step failed"):
        worker.score(rollout(), threading.Event(), 1)
    assert preparer.events == [("open", rollout(), 1), "close"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("raised", "state", "error", "given_back"),
    [
        (ItemFailedError("no such variant"), "failed", "no such variant", 0),
        (ItemDeferredError("no free license"), "failed", CAPACITY_WAIT_ERROR, 1),
        (ReefError("the registry timed out"), "queued", "ReefError: the registry timed out", 0),
        (asyncio.CancelledError(), "queued", "ReefError: the rollout preparer was cancelled while it opened", 0),
    ],
    ids=["fails-for-good", "waits", "retries", "cancelled"],
)
def test_the_error_of_an_opening_preparation_decides_whether_its_rollout_fails_waits_or_retries(
    tmp_path, raised, state, error, given_back
):
    class RefusingPreparer(RolloutPreparer):
        def prepare(self, rollout: EvaluationRollout, attempt: int) -> AbstractContextManager[PreparedRollout]:
            raise raised

    queue = memory_coordination().work_queue
    add_rollout(queue, rollout())
    worker = ServingRefusedWorker(
        queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w", rollout_preparer=RefusingPreparer()
    )
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    assert (item.state, item.error, item.attempt_count) == (state, error, 1)
    assert item.stopped_attempt_count == item.deferred_attempt_count == given_back
    assert FAILURE_CAUSE_METADATA not in item.metadata


@pytest.mark.integration
def test_an_error_of_a_closing_preparation_replaces_a_wait_for_capacity(tmp_path):
    queue = memory_coordination().work_queue
    add_rollout(queue, rollout())
    worker = ServedWorker(
        queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=SandboxErrorLab(tmp_path / "trials", "SandboxCapacityError", "full"),
        rollout_preparer=RecordingPreparer(close_error=RuntimeError("the cleanup failed")),
    )
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    # The rollout does not wait: it runs again, and the attempt counts.
    assert (item.state, item.error) == ("queued", "RuntimeError: the cleanup failed")
    assert (item.attempt_count, item.stopped_attempt_count, item.deferred_attempt_count) == (1, 0, 0)


@pytest.mark.integration
@pytest.mark.parametrize(
    "changes",
    [
        {"task_name": "other"},
        {"repeat": 1},
        {"model": PolicyModel("other", "a")},
        {"sandbox": "e2b"},
        {"owner": "other"},
        {"task_digest": "a" * 64},
    ],
    ids=lambda changes: next(iter(changes)),
)
def test_a_preparer_that_changes_more_than_the_harness_fails_the_rollout_for_good(tmp_path, changes):
    preparer = RecordingPreparer({"agent": {"name": "prepared"}, **changes})
    worker = ServingRefusedWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        rollout_preparer=preparer,
    )
    with pytest.raises(ItemFailedError) as caught:
        worker.score(rollout(), threading.Event(), 1)
    assert str(caught.value) == "the rollout preparer changed more than the harness of the rollout"
    assert preparer.events == [("open", rollout(), 1), "close"]
    assert list(tmp_path.iterdir()) == [], "the worker resolved the task or ran a trial"


@pytest.mark.integration
def test_a_preparer_that_changes_the_selection_in_place_fails_the_rollout_for_good(tmp_path):
    class SelectionEditor(RolloutPreparer):
        """A test preparer, with no state, for a rollout whose ``selection`` maps ``"weights"`` to a mapping with the
        key ``"model"``. ``prepare`` sets that key to ``"other"`` in place, and gives the same rollout."""

        @contextmanager
        def prepare(self, rollout, attempt):
            rollout.selection["weights"]["model"] = "other"
            yield PreparedRollout(rollout)

    worker = ServingRefusedWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        rollout_preparer=SelectionEditor(),
    )
    with pytest.raises(ItemFailedError, match="changed more than the harness"):
        worker.score(replace(rollout(), selection={"weights": {"model": "a"}}), threading.Event(), 1)


@pytest.mark.integration
def test_a_preparer_that_gives_1_for_a_true_serving_setting_fails_the_rollout_for_good(tmp_path):
    queued = replace(rollout(), serving_config={"dedicated_evaluation": True})
    preparer = RecordingPreparer({"serving_config": {"dedicated_evaluation": 1}})
    worker = ServingRefusedWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        rollout_preparer=preparer,
    )
    # Python's 1 == True, but only True selects the dedicated server.
    with pytest.raises(ItemFailedError, match="changed more than the harness"):
        worker.score(queued, threading.Event(), 1)


@pytest.mark.integration
def test_an_error_of_a_closing_preparation_replaces_a_score(tmp_path):
    trials: list[tuple[int, str]] = []

    class RecordedObserver(TrialObserver):
        def observe(self, trial: EvaluationTrial) -> None:
            trials.append((trial.attempt, trial.error))

    prepared_agent = {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}
    preparer = RecordingPreparer({"agent": prepared_agent}, close_error=RuntimeError("the cleanup failed"))
    worker = ServedWorker(
        memory_coordination().work_queue,
        AnsweringEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=EnvironmentLab(),
        trial_observer=RecordedObserver(),
        rollout_preparer=preparer,
    )
    with pytest.raises(RuntimeError, match="the cleanup failed"):
        worker.score(rollout(), threading.Event(), 1)
    # The trial ended without an error, and the block closed after it.
    assert trials == [(1, "")] and preparer.events[-1] == "close"


@pytest.mark.integration
@pytest.mark.parametrize("close_error", [ItemDeferredError("no license"), asyncio.CancelledError("no license")])
def test_a_closing_preparation_that_asks_to_wait_fails_its_scored_attempt(tmp_path, close_error):
    queue = memory_coordination().work_queue
    add_rollout(queue, rollout())
    prepared_agent = {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}
    worker = ServedWorker(
        queue,
        AnsweringEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=EnvironmentLab(),
        rollout_preparer=RecordingPreparer({"agent": prepared_agent}, close_error=close_error),
    )
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    # A close never makes the attempt wait or stop the worker: the attempt counts, and the rollout runs again.
    assert item.state == "queued" and item.error.endswith(
        f"raised {type(close_error).__name__} while it closed: no license"
    )
    assert (item.attempt_count, item.deferred_attempt_count) == (1, 0)


@pytest.mark.integration
def test_a_cancellation_of_wrap_lab_fails_the_attempt(tmp_path):
    class CancelledWrap(PreparedRollout):
        def wrap_lab(self, lab: TaskLab) -> TaskLab:
            raise asyncio.CancelledError

    class CancellingPreparer(RolloutPreparer):
        @contextmanager
        def prepare(self, rollout: EvaluationRollout, attempt: int) -> Iterator[PreparedRollout]:
            yield CancelledWrap(rollout)

    queue = memory_coordination().work_queue
    add_rollout(queue, rollout())
    worker = ServedWorker(
        queue,
        AnsweringEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=EnvironmentLab(),
        rollout_preparer=CancellingPreparer(),
    )
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    assert (item.state, item.attempt_count) == ("queued", 1)
    assert item.error == "ReefError: the rollout preparation was cancelled while it wrapped the lab"


@pytest.mark.integration
def test_a_failed_attempt_keeps_its_cause_when_its_preparation_fails_to_close(tmp_path):
    preparer = RecordingPreparer(
        {"agent": {"name": "prepared"}, "task_name": "other"}, close_error=RuntimeError("the cleanup failed")
    )
    worker = ServingRefusedWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        rollout_preparer=preparer,
    )
    with pytest.raises(ItemFailedError, match="changed more than the harness"):
        worker.score(rollout(), threading.Event(), 1)
    assert preparer.events[-1] == "close"
    # The failure keeps its own cause.
    with pytest.raises(ItemFailedError, match="refused") as caught, preparation_of(preparer, rollout(), 1):
        raise ItemFailedError("refused") from LookupError("HTTP 402")
    assert isinstance(caught.value.__cause__, LookupError)


@pytest.mark.integration
def test_a_prepared_harness_keeps_the_calls_and_the_payload_on_the_queued_rollout(tmp_path):
    preparer = RecordingPreparer({"agent": {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}})
    with scripted_provider([ANSWER]) as (url, _):
        queue, (value,), worker, artifacts = provider_rollouts(
            tmp_path, url, CallingLab(2, reward=1.0), rollout_preparer=preparer
        )
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.payload) == ("finished", value.to_json())
    assert item.metadata[AGENT_CALLS_METADATA] == {"1": 2}
    assert kept_codes(worker, artifacts) == [(200, None), (200, None)]
    for index, kept in enumerate(artifacts.add_evaluation_call.call_args_list):
        assert kept.args[:3] == ("s", "e1", "artifact-1")
        summary = kept.args[3].summary
        assert (summary.task_index, summary.repeat, summary.attempt, summary.index) == (2, 0, 1, index)
    assert ("trial", "prepared", True) in preparer.events


def test_each_trial_runs_in_a_directory_of_its_own_under_the_work_directory(tmp_path) -> None:
    work_directory = tmp_path / "state" / "evaluation-trials"
    used: list[Path] = []

    class RecordingWorker(ServedWorker):
        def rollout_runner(self, rollout, endpoint, work_dir, *args):
            assert work_dir.is_dir()
            used.append(work_dir)
            return super().rollout_runner(rollout, endpoint, work_dir, *args)

    worker = RecordingWorker(
        memory_coordination().work_queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        work_directory=work_directory,
    )
    for repeat in (0, 1):
        with pytest.raises(ReefError, match="the rollout reached no model"):
            worker.score(rollout(repeat), threading.Event(), 1)
    assert [directory.parent for directory in used] == [work_directory, work_directory]
    assert used[0] != used[1]
    assert list(work_directory.iterdir()) == [], "a trial's directory goes when the trial ended"


def test_the_endpoints_hold_the_task_directory_until_the_trial_ends(tmp_path):
    endpoints = HeldTaskEndpoints(tmp_path / "tasks")
    lab = HoldCheckingLab(tmp_path / "trials", endpoints)
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w", lab=lab)
    with pytest.raises(ReefError, match="the rollout reached no model"):
        worker.score(rollout(), threading.Event(), 1)
    # The verifier is the last step of a trial, so the hold covers it; the hold ends with the rollout.
    assert lab.held_at_end == [True]
    assert not endpoints.holding


# Fixes: 5178f3d43
@pytest.mark.unit
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 7))
@example(1)
@example(3)
def test_a_rollout_whose_sandbox_found_no_capacity_waits_and_its_worker_runs_other_rollouts(blocked) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        queue = memory_coordination().work_queue
        # A large task finds no capacity, and a small task after it can start.
        large = [replace(rollout(), task_index=i, task_name=f"large-{i}") for i in range(blocked)]
        small = replace(rollout(), task_index=blocked, task_name="small")
        for value in (*large, small):
            queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
        lab = SandboxErrorLab(
            tmp_path / "t",
            "SandboxCapacityError",
            "no node has 12 vCPUs free",
            frozenset(value.task_name for value in large),
        )
        worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
        taken_at = time.time()
        for value in large:
            assert worker.run_once()
            waiting = queue.read(EVALUATIONS_QUEUE, value.item_id())
            # Each waits outside the queue until its own delay has elapsed.
            assert (waiting.state, waiting.error) == ("failed", CAPACITY_WAIT_ERROR)
            assert waiting.metadata[RETRY_WAIT_METADATA] is True
            assert waiting.available_at >= taken_at + worker.first_deferral_seconds
            assert waiting.deferred_attempt_count == waiting.stopped_attempt_count == waiting.attempt_count == 1
        # The same worker starts the small rollout at once: only the refused rollout waits.
        assert worker.run_once()
        other = queue.read(EVALUATIONS_QUEUE, small.item_id())
        assert (other.attempt_count, other.stopped_attempt_count) == (1, 0)
        assert other.error == "ReefError: the rollout reached no model: the sandbox did not start"


@pytest.mark.integration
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


@pytest.mark.integration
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
    # A request that the service refused and a start that timed out have a cause, and an error that the list does
    # not name has the cause of any other failure. A wait for capacity is no failure.
    causes = {
        "SandboxRequestError": "sandbox_start_failed",
        "EnvironmentStartTimeoutError": "sandbox_start_failed",
        "ResourceExhaustedError": "harness_error",
    }
    expected = {"attempt": 1, "cause": causes[exception_type]} if exception_type in causes else None
    assert item.metadata.get(FAILURE_CAUSE_METADATA) == expected


@pytest.mark.integration
def test_a_failure_cause_holds_only_when_its_attempt_ends_the_rollout(tmp_path):
    queue = memory_coordination().work_queue
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    workers = [ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id=name) for name in ("a", "b", "c")]
    first = queue.take(EVALUATIONS_QUEUE, "a", [EVALUATION_ROLLOUT_KIND])
    failure = failed_attempt("the service failed", 1, "provider_unavailable")
    assert isinstance(failure.error, ReefError) and not isinstance(failure.error, ItemFailedError)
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
    failure = failed_attempt("no credit", 3, "provider_credit")
    assert isinstance(failure.error, ItemFailedError)
    workers[2].fail_attempt(last, failure.error, failure.metadata)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == ("failed", "the worker's lease expired")
    assert item.metadata[FAILURE_CAUSE_METADATA] == record
    # The record names an earlier attempt, and the lease of the last attempt expired: its worker was lost.
    assert rollout_failure_cause(item) == "worker_lost"


@pytest.mark.integration
def test_a_rollout_that_called_the_model_and_whose_verifier_failed_finishes_with_its_reason(tmp_path):
    queue = memory_coordination().work_queue
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    error = "VerifierTimeoutError: the verifier ran past 600 s"
    lab = CalledThenVerifierSandboxErrorLab(tmp_path / "trials", "VerifierTimeoutError", error)
    worker = ServedWorker(queue, AnsweringEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # A failed verifier counts with no retry (CAUSE_ACTIONS): the rollout finishes with no score.
    assert (item.state, item.error, item.attempt_count) == ("finished", None, 1)
    assert item.result == {
        "score": FAILED,
        "rewards": None,
        "error": error,
        "trial_exception": "VerifierTimeoutError",
        "truncated_calls": 0,
    }
    assert rollout_failure_cause(item) == "verifier_failed"


@pytest.mark.integration
def test_a_rollout_that_called_the_model_and_failed_for_another_reason_runs_again_with_its_cause(tmp_path):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 2})
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    worker = ServedWorker(queue, AnsweringEndpoints(tmp_path / "tasks"), worker_id="w", lab=CalledThenFailedLab())
    error = "ReefError: the trial gave no reward: VerifierTimeoutError: the verifier ran past 600 s"
    # The trial names no class of error, so the failure has the cause of any other failure, which runs again.
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error, item.result) == ("queued", error, None)
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # The queue gives no more attempts, so the rollout fails with the cause of its last attempt.
    assert (item.state, item.error, item.attempt_count) == ("failed", error, 2)
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 2, "cause": "harness_error"}
    assert rollout_failure_cause(item) == "harness_error"


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("exception_type", "state", "error", "given_back"),
    [
        # It waits for capacity outside the queue, and runs again.
        ("SandboxCapacityError", "failed", CAPACITY_WAIT_ERROR, 1),
        # A refused sandbox request fails the rollout at once, without retrying.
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


# Fixes: 4ce043051
@pytest.mark.unit
@settings(max_examples=8, deadline=None)
@given(st.booleans(), st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=15))
@example(False, "add")
@example(True, "add")
@example(False, "other-task")
@example(True, "other-task")
def test_a_tree_rollout_whose_task_needs_what_the_agent_lacks_fails_for_good_before_serving(
    prepared, task_name
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 3})
        harness = {"agent": None, "tree": TreeHarness("codex", "openai-responses", {})}
        # The check is on the harness that runs, so a preparer that gives the tree does not skip it.
        value = replace(rollout(), task_name=task_name, **({} if prepared else harness))
        queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
        worker = ServingRefusedWorker(
            queue,
            ToolTaskEndpoints(tmp_path),
            worker_id="evaluation-1",
            rollout_preparer=RecordingPreparer(harness) if prepared else None,
        )

        assert worker.run_once() is True
        failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert failed.state == "failed" and failed.attempt_count == 1
        assert failed.error == f"task '{task_name}' needs mcp_servers, which adapter 'codex' does not give its agent"
        assert not worker.run_once()


@pytest.mark.integration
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
    captured = evaluation_call(turn(path, 200, reply), rollout(), 1, 0).summary.to_json()
    assert (
        tuple(captured[key] for key in ("prompt_tokens", "completion_tokens", "finish_reason", "tool_calls"))
        == expected
    )


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
def test_a_drain_is_true_only_once_the_store_write_of_each_call_ended():
    worker = ServedWorker(memory_coordination().work_queue, UnreachableEndpoints(), worker_id="w")
    worker.pending_calls.add()
    assert worker.drain(0.05) is False
    worker.pending_calls.done()
    assert worker.drain(0) is True
    worker.stop()


@pytest.mark.integration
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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("status", "response", "refusal"),
    [
        (429, {"error": {"code": "rate_limit", "retry_after_seconds": 30}}, ModelCallRefusal(RATE, 429, 30)),
        (402, {"error": {"code": "payment_required"}}, ModelCallRefusal(PAYMENT, 402, None)),
        # A wait that is no number of seconds, and a body that is no object, name no wait.
        (402, {"error": {"retry_after_seconds": True}}, ModelCallRefusal(PAYMENT, 402, None)),
        (429, [], ModelCallRefusal(RATE, 429, None)),
        (401, {"error": {"message": "invalid key"}}, ModelCallRefusal(ACCESS, 401, None)),
        # A 200 answer is no refusal, whatever its body names.
        (200, {"choices": [], "error": {"code": "payment_required"}}, None),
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


@pytest.mark.integration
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


@pytest.mark.integration
@pytest.mark.parametrize("replies", [[ANSWER, WRAPPED_402], [WRAPPED_402]])
def test_a_refused_last_call_fails_the_rollout_even_without_an_agent_error(tmp_path, replies):
    # Each trial exits with no agent error (as OpenCode does on HTTP 402/429), and its verifier writes a reward.
    lab = CallingLab(len(replies), reward=1.0, fails_after_refusal=False)
    with scripted_provider(replies) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    # The provider got each call once: no 402 is sent again.
    assert len(bodies) == len(replies)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, item.result, item.error) == ("failed", 1, None, PAYMENT_ERROR)
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "provider_credit"}


def test_harbor_item_options_preserve_the_model_route_and_leave_defaults_alone() -> None:
    options = {"max_turns": 8, "temperature": 0, "enable_summarize": False}
    agent = artifact_agent(json.dumps({"name": "terminus-2", "kwargs": options}).encode())
    assert agent == {**DEFAULT_AGENT, "kwargs": {**DEFAULT_AGENT["kwargs"], **options}}
    assert artifact_agent(b'{"name":"terminus-2"}') == DEFAULT_AGENT
    assert "max_turns" not in DEFAULT_AGENT["kwargs"]
    # A request that names the agent with these options alone gets the same agent.
    assert harbor_agent({"name": "terminus-2", "kwargs": options}) == agent
    with pytest.raises(ValueError, match="max_turns"):
        harbor_agent({"name": "terminus-2", "kwargs": {"max_turns": 0}})
    # Any other configuration is the whole one of the agent, as a client wrote it.
    whole = {"name": "terminus-2", "model_name": "openai/{model}", "kwargs": {"max_turns": 5000}}
    assert harbor_agent(whole) == whole
    assert harbor_agent({"name": "terminus-2", "kwargs": {"api_base": "x"}})["kwargs"] == {"api_base": "x"}


def test_the_options_of_terminus_2_give_the_agent_that_a_training_job_runs() -> None:
    # A Slime task job that names no agent, and the examples' agent that says how the model thinks and how long it
    # replies.
    alone = {"name": "terminus-2", "kwargs": {"enable_summarize": False}}
    ended = {"name": "terminus-2", "kwargs": {"enable_summarize": False, "score_full_context": True}}
    assert harbor_agent(ended) == TRAINING_AGENT
    calls = {"enable_thinking": False, "max_reply_tokens": 16384}
    assert terminus_agent(calls)["kwargs"] == {
        **DEFAULT_AGENT["kwargs"],
        "llm_kwargs": {
            "api_key": "{api_key}",
            "max_tokens": 16384,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
    }
    # Nothing changes without the new options: the plain agent, whose run fails when its context is full.
    assert harbor_agent(alone) == {**DEFAULT_AGENT, "kwargs": {**DEFAULT_AGENT["kwargs"], "enable_summarize": False}}
    assert harbor_agent({"name": "terminus-2", "kwargs": {"score_full_context": False}}) == DEFAULT_AGENT
    assert DEFAULT_AGENT["kwargs"]["llm_kwargs"] == {"api_key": "{api_key}"}
    # An item with dependencies keeps both.
    for harness, class_name in ((alone, "Terminus2WithDeps"), (ended, "ContextEndedTerminus2WithDeps")):
        agent = artifact_agent(json.dumps(harness).encode(), ("rg",))
        agent_class = import_class(str(agent["import_path"]))
        assert (agent_class.__name__, agent_class.options_model.__name__) == (class_name, "Terminus2DependencyOptions")
        assert issubclass(agent_class, Terminus2WithDeps)
        assert issubclass(agent_class, ContextEndedTerminus2) == (harness is ended)
        assert agent_harness(agent).base == "terminus-2" and "reef-deps.json" in agent_harness(agent).plugin
    assert agent_harness(TRAINING_AGENT) == agent_harness(DEFAULT_AGENT)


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
        b'{"name":"terminus-2","kwargs":{"enable_thinking":"false"}}',
        b'{"name":"terminus-2","kwargs":{"enable_thinking":null}}',
        b'{"name":"terminus-2","kwargs":{"max_reply_tokens":0}}',
        b'{"name":"terminus-2","kwargs":{"max_reply_tokens":131073}}',
        b'{"name":"terminus-2","kwargs":{"max_reply_tokens":true}}',
        b'{"name":"terminus-2","kwargs":{"max_reply_tokens":1.5}}',
        b'{"name":"terminus-2","kwargs":{"score_full_context":1,"enable_summarize":false}}',
        b'{"name":"terminus-2","kwargs":{"score_full_context":true}}',
        b'{"name":"terminus-2","kwargs":{"score_full_context":true,"enable_summarize":true}}',
        b'{"name":"terminus-2","kwargs":{"chat_template_kwargs":{"enable_thinking":false}}}',
    ],
)
def test_harbor_item_rejects_unbound_agents_and_unsupported_options(data: bytes) -> None:
    with pytest.raises(ValueError):
        artifact_agent(data)


@pytest.mark.integration
def test_the_verifier_output_keeps_a_call_whose_text_holds_a_line_separator(tmp_path):
    """JSON leaves U+2028 and similar separators unescaped in a string: such a call is still one line."""
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    request = {"messages": [{"role": "user", "content": "first\u2028second\u2029third\x85fourth"}]}
    line = json.dumps(json.loads(judge_call(request=request)), ensure_ascii=False)
    (judge / "calls.jsonl").write_text(f"{judge_call()}\n{line}\n", encoding="utf-8")
    calls, trajectories, skipped = verifier_output(tmp_path, rollout(), 1)
    assert (len(calls), trajectories, skipped) == (2, [], 0)
