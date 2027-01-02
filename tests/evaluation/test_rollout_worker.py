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

from reef.control.candidates import ScenarioCandidates
from reef.control.evaluations.progress import rollout_failure_cause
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
from reef.evaluation.service.attempt import preparation_of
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
from reef.evaluation.service.worker import EvaluationRolloutWorker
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
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.evaluation.scores import FAILED, RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.train.slime_backend.rollouts import TRAINING_AGENT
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
def test_each_new_attempt_rebinds_the_harness_and_reuses_only_an_explicit_lab(tmp_path, has_lab):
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

    for attempt in (1, 2, 5):
        with pytest.raises(ReefError, match="the variant ran"):
            worker.score(rollout(), threading.Event(), attempt)
        agent, variant, inner = trials[-1]
        assert (agent, variant) == ("variant-agent", f"variant-{attempt}")
        if has_lab:
            assert inner is lab
        else:
            assert isinstance(inner, ReefEvalLab) and inner.work_dir.parent.parent == tmp_path / "work"
    assert len(trials) == 3
    if not has_lab:
        assert len({lab.work_dir for _, _, lab in trials}) == 3
    with pytest.raises(TypeError, match="rollout is an EvaluationRollout"):
        PreparedRollout(rollout().to_json())


@pytest.mark.integration
@pytest.mark.parametrize("close_fails", [True, False])
def test_preparation_spans_task_hold_and_observation_but_only_a_clean_close_returns_the_score(tmp_path, close_fails):
    prepared_agent = {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}
    fault = RuntimeError("the cleanup failed") if close_fails else None
    preparer = RecordingPreparer({"agent": prepared_agent}, close_error=fault)
    events = preparer.events

    class RecordedEndpoints(AnsweringEndpoints):
        @contextmanager
        def held_task_version(self, rollout: EvaluationRollout) -> Iterator[tuple[Path, str | None]]:
            events.append(("hold", rollout.agent, PREPARATION_OPEN.get()))
            yield self.task_version(rollout)
            events.append("release")

    class RecordedObserver(TrialObserver):
        def observe(self, trial: EvaluationTrial) -> None:
            events.append(("observe", trial.attempt, trial.error, PREPARATION_OPEN.get()))

    worker = ServedWorker(
        memory_coordination().work_queue,
        RecordedEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=EnvironmentLab(),
        trial_observer=RecordedObserver(),
        rollout_preparer=preparer,
    )
    if close_fails:
        with pytest.raises(RuntimeError, match="the cleanup failed"):
            worker.score(rollout(), threading.Event(), 2)
    else:
        assert worker.score(rollout(), threading.Event(), 2).score.value == 1.0
    assert events == [
        ("open", rollout(), 2),
        ("hold", prepared_agent, True),
        ("trial", "prepared", True),
        ("observe", 2, "", True),
        "release",
        "close",
    ]
    assert not PREPARATION_OPEN.get()


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["failed-trial", "no-capacity", "lost-lease", "held_task_version", "wrap_lab"])
def test_a_failed_preparation_or_trial_closes_once_and_never_contaminates_the_next_attempt(
    tmp_path, monkeypatch, ending
):
    monkeypatch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)
    lease_lost = threading.Event()

    class LeaseLosingLab(SandboxLab):
        """Its trial loses the lease of the worker, and then runs until the worker cancels it."""

        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            lease_lost.set()
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)

    trials = tmp_path / "trials"
    preparer = RecordingPreparer()
    with monkeypatch.context() as patch:
        before_trial = ending in ("wrap_lab", "held_task_version")
        if before_trial:
            owner = RecordedPreparation if ending == "wrap_lab" else OpenEndpoints
            patch.setattr(owner, ending, Mock(side_effect=OSError("the step failed")))
            lab, error = NoSandboxLab(trials), OSError
        else:
            lab, error = {
                "failed-trial": (NoSandboxLab(trials), ReefError),
                "no-capacity": (SandboxErrorLab(trials, "SandboxCapacityError", "full"), ItemDeferredError),
                "lost-lease": (LeaseLosingLab(trials, FakeSandboxService(), threading.Event()), WorkLeaseLostError),
            }[ending]
        endpoints = OpenEndpoints(tmp_path / "tasks")
        worker = ServedWorker(
            memory_coordination().work_queue, endpoints, worker_id="w", lab=lab, rollout_preparer=preparer
        )

        with pytest.raises(error, match="the step failed" if before_trial else None):
            worker.score(rollout(), lease_lost, 1)
    trial = [] if before_trial else [("trial", "x", True)]
    assert preparer.events == [("open", rollout(), 1), *trial, "close"]
    assert not PREPARATION_OPEN.get()
    retry = ServedWorker(
        memory_coordination().work_queue,
        AnsweringEndpoints(tmp_path / "retry"),
        worker_id="fresh",
        lab=EnvironmentLab(),
        rollout_preparer=preparer,
    )
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    assert retry.score(value, threading.Event(), 2).score.value == 1.0
    assert preparer.events[-3:] == [("open", value, 2), ("trial", "x", True), "close"]
    assert not PREPARATION_OPEN.get()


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
def test_failed_opening_charges_only_the_owning_attempt_and_retries_via_a_fresh_worker(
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

    if state == "queued":
        successor = ServedWorker(
            queue, OpenEndpoints(tmp_path / "retry"), worker_id="fresh", lab=NoSandboxLab(tmp_path / "trials")
        )
        assert successor.run_once()
        retried = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
        assert retried.attempt_count == 2 and retried.error != error
        assert retried.metadata[FAILURE_CAUSE_METADATA]["attempt"] == 2
    else:
        assert not worker.run_once()
        assert queue.read(EVALUATIONS_QUEUE, rollout().item_id()) == item


@pytest.mark.integration
@pytest.mark.parametrize("capacity", [False, True])
@pytest.mark.parametrize("fault", [RuntimeError, ItemDeferredError, asyncio.CancelledError])
def test_failed_close_charges_an_attempt_even_after_success_or_capacity_deferral(tmp_path, capacity, fault):
    queue = memory_coordination().work_queue
    add_rollout(queue, rollout())
    prepared_agent = {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}
    preparer = RecordingPreparer({"agent": prepared_agent}, close_error=fault("the cleanup failed"))
    worker = ServedWorker(
        queue,
        AnsweringEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=SandboxErrorLab(tmp_path / "trials", "SandboxCapacityError", "full") if capacity else EnvironmentLab(),
        rollout_preparer=preparer,
    )
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    assert item.state == "queued" and item.result is None
    if fault is RuntimeError:
        assert item.error == "RuntimeError: the cleanup failed"
    else:
        assert item.error.endswith(f"raised {fault.__name__} while it closed: the cleanup failed")
    assert (item.attempt_count, item.stopped_attempt_count, item.deferred_attempt_count) == (1, 0, 0)
    assert preparer.events.count("close") == 1 and not PREPARATION_OPEN.get()
    retry = ServedWorker(
        queue,
        AnsweringEndpoints(tmp_path / "next"),
        worker_id="fresh",
        lab=EnvironmentLab(),
        rollout_preparer=RecordingPreparer({"agent": prepared_agent}),
    )
    assert retry.run_once()
    result = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    assert (result.state, result.attempt_count, result.result["score"]) == ("finished", 2, 1.0)


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(
    fields=st.sets(
        st.sampled_from(["task_name", "repeat", "model", "sandbox", "owner", "task_digest", "serving_config"]),
        min_size=1,
    ),
    cleanup_fails=st.booleans(),
)
@example({"task_name"}, True)
@example({"task_name"}, False)
@example({"repeat"}, False)
@example({"model"}, False)
@example({"sandbox"}, False)
@example({"owner"}, False)
@example({"task_digest"}, False)
@example({"serving_config"}, False)
def test_no_combination_of_non_harness_edits_can_start_a_trial_even_if_cleanup_fails(fields, cleanup_fails):
    # Python compares 1 equal to True, but only a boolean selects the dedicated server.
    changes = {
        "task_name": "other",
        "repeat": 1,
        "model": PolicyModel("other", "a"),
        "sandbox": "e2b",
        "owner": "other",
        "task_digest": "a" * 64,
        "serving_config": {"dedicated_evaluation": 1},
    }
    queued = replace(rollout(), serving_config={"dedicated_evaluation": True})
    fault = RuntimeError("the cleanup failed") if cleanup_fails else None
    preparer = RecordingPreparer({"agent": {"name": "prepared"}, **{k: changes[k] for k in fields}}, close_error=fault)
    with TemporaryDirectory() as root:
        directory = Path(root)
        worker = ServingRefusedWorker(
            memory_coordination().work_queue,
            OpenEndpoints(directory / "tasks"),
            worker_id="w",
            lab=NoSandboxLab(directory / "trials"),
            rollout_preparer=preparer,
        )
        with pytest.raises(ItemFailedError) as caught:
            worker.score(queued, threading.Event(), 1)
        assert str(caught.value) == "the rollout preparer changed more than the harness of the rollout"
        assert preparer.events == [("open", queued, 1), "close"]
        assert not list(directory.iterdir()) and not PREPARATION_OPEN.get()
        if cleanup_fails:
            with pytest.raises(ItemFailedError, match="refused") as caught, preparation_of(preparer, rollout(), 2):
                raise ItemFailedError("refused") from LookupError("HTTP 402")
            assert isinstance(caught.value.__cause__, LookupError)


@pytest.mark.integration
def test_in_place_selection_edits_cannot_mutate_the_queued_payload_or_start_a_sandbox(tmp_path):
    class SelectionEditor(RolloutPreparer):
        """A test preparer, with no state, for a rollout whose ``selection`` maps ``"weights"`` to a mapping with the
        key ``"model"``. ``prepare`` sets that key to ``"other"`` in place, and gives the same rollout."""

        @contextmanager
        def prepare(self, rollout, attempt):
            rollout.selection["weights"]["model"] = "other"
            yield PreparedRollout(rollout)

    queue = memory_coordination().work_queue
    value = replace(rollout(), selection={"weights": {"model": "a"}})
    add_rollout(queue, value)
    worker = ServingRefusedWorker(
        queue,
        OpenEndpoints(tmp_path / "tasks"),
        worker_id="w",
        lab=NoSandboxLab(tmp_path / "trials"),
        rollout_preparer=SelectionEditor(),
    )
    assert worker.run_once() and not worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, item.payload) == ("failed", 1, value.to_json())
    assert "changed more than the harness" in item.error
    assert not list(tmp_path.iterdir())


@pytest.mark.integration
def test_wrap_cancellation_is_retryable_and_releases_the_task_for_a_successor(tmp_path):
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

    prepared_agent = {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}
    next_worker = ServedWorker(
        queue,
        AnsweringEndpoints(tmp_path / "tasks"),
        worker_id="fresh",
        lab=EnvironmentLab(),
        rollout_preparer=RecordingPreparer({"agent": prepared_agent}),
    )
    assert next_worker.run_once()
    scored = queue.read(EVALUATIONS_QUEUE, rollout().item_id())
    assert scored.state == "finished" and scored.attempt_count == 2 and scored.error is None


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(count=st.integers(1, 4), repeats=st.integers(1, 3))
@example(count=2, repeats=1)
@example(count=3, repeats=2)
def test_prepared_trials_keep_their_queued_identity_and_restart_call_numbers_per_repeat(count, repeats):
    preparer = RecordingPreparer({"agent": {"name": "prepared", "kwargs": {"api_base": "{base_url}/v1"}}})
    with TemporaryDirectory() as directory, scripted_provider([ANSWER]) as (url, _):
        queue, values, worker, artifacts = provider_rollouts(
            Path(directory), url, CallingLab(count, reward=1.0), repeats=repeats, rollout_preparer=preparer
        )
        payloads = [v.to_json() for v in values]
        for _ in values:
            assert worker.run_once()
        assert not worker.run_once()
        for value, payload in zip(values, payloads, strict=True):
            item = queue.read(EVALUATIONS_QUEUE, value.item_id())
            assert (item.state, item.payload) == ("finished", payload)
            assert item.metadata[AGENT_CALLS_METADATA] == {"1": count}
        assert kept_codes(worker, artifacts) == [(200, None)] * (count * repeats)
    identities = []
    for kept in artifacts.add_evaluation_call.call_args_list:
        assert kept.args[:3] == ("s", "e1", "artifact-1")
        summary = kept.args[3].summary
        identities.append((summary.task_index, summary.repeat, summary.attempt, summary.index))
    assert sorted(identities) == [(2, r, 1, i) for r in range(repeats) for i in range(count)]
    assert preparer.events.count(("trial", "prepared", True)) == repeats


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
@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 7))
@example(1)
@example(3)
def test_cancelled_and_deferred_rollouts_cannot_block_a_smaller_task_or_be_parked_twice(blocked) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        queue = memory_coordination().work_queue
        # A large task finds no capacity, and a small task after it can start.
        large = [replace(rollout(), task_index=i, task_name=f"large-{i}") for i in range(blocked)]
        small = replace(rollout(), task_index=blocked, task_name="small")
        cancelled = replace(small, task_index=blocked + 1, task_name="cancelled")
        for value in (cancelled, *large, small):
            queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
        lab = SandboxErrorLab(
            tmp_path / "t",
            "SandboxCapacityError",
            "no node has 12 vCPUs free",
            frozenset(value.task_name for value in large),
        )
        worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w", lab=lab)
        stale = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
        assert stale is not None and stale.id == cancelled.item_id()
        queue.cancel(EVALUATIONS_QUEUE, stale.id, "cancelled by request")
        worker.defer(stale, "waiting for sandbox capacity: full")
        taken_at = time.time()
        for value in large:
            assert worker.run_once()
            waiting = queue.read(EVALUATIONS_QUEUE, value.item_id())
            assert waiting is not None
            # Each waits outside the queue until its own delay has elapsed.
            assert (waiting.state, waiting.error) == ("failed", CAPACITY_WAIT_ERROR)
            assert waiting.metadata[RETRY_WAIT_METADATA] is True
            assert waiting.available_at >= taken_at + worker.first_deferral_seconds
            assert waiting.deferred_attempt_count == waiting.stopped_attempt_count == waiting.attempt_count == 1
        # The same worker starts the small rollout at once: only the refused rollout waits.
        assert worker.run_once()
        other = queue.read(EVALUATIONS_QUEUE, small.item_id())
        assert other is not None
        assert (other.attempt_count, other.stopped_attempt_count) == (1, 0)
        assert other.error == "ReefError: the rollout reached no model: the sandbox did not start"

        # Replayed deferrals after another item runs must not resurrect cancelled work.
        worker.defer(stale, "waiting for sandbox capacity: full")
        ended = queue.read(EVALUATIONS_QUEUE, stale.id)
        assert ended is not None
        assert (ended.state, ended.error) == ("failed", "cancelled by request")
        assert not ended.metadata.get(RETRY_WAIT_METADATA)
        assert ended.deferred_attempt_count == 0
        first = queue.read(EVALUATIONS_QUEUE, large[0].item_id())
        assert first is not None and first.deferred_attempt_count == 1


@pytest.mark.integration
@pytest.mark.parametrize(
    ("verifier", "exception_type", "state", "error", "given_back"),
    [
        # A refusal for want of capacity at a sandbox's start, in Reef's name. The rollout waits, and the attempt
        # does not count.
        (False, "SandboxCapacityError", "failed", CAPACITY_WAIT_ERROR, 1),
        # A sandbox request that the service refused as invalid: the rollout fails at once, with the reason.
        (False, "SandboxRequestError", "failed", "the sandbox service refused the sandbox: {reason}", 0),
        # Modal's own error, which comes from after the sandbox's creation, such as from a command of the agent: an
        # ordinary failed attempt, retried as any other.
        (False, "ResourceExhaustedError", "queued", "ReefError: the rollout reached no model: {reason}", 0),
        # A sandbox that did not start in time: also an ordinary failed attempt, with the cause of a failed start.
        (False, "EnvironmentStartTimeoutError", "queued", "ReefError: the rollout reached no model: {reason}", 0),
        (True, "SandboxCapacityError", "failed", CAPACITY_WAIT_ERROR, 1),
        (True, "SandboxRequestError", "failed", "the sandbox service refused the sandbox: {reason}", 0),
    ],
    ids=[
        "capacity",
        "invalid-request",
        "other-provider-error",
        "start-timeout",
        "verifier-capacity",
        "verifier-invalid",
    ],
)
def test_sandbox_failures_before_and_after_the_model_call_control_the_next_workers_retry(
    tmp_path, verifier, exception_type, state, error, given_back
):
    queue = memory_coordination().work_queue
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}}) if verifier else rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    reason = "the service's reason"
    endpoints = AnsweringEndpoints(tmp_path / "tasks") if verifier else OpenEndpoints(tmp_path / "tasks")
    lab = (CalledThenVerifierSandboxErrorLab if verifier else SandboxErrorLab)(tmp_path / "t", exception_type, reason)
    observer = Mock(spec=TrialObserver)
    worker = ServedWorker(queue, endpoints, worker_id="w", lab=lab, trial_observer=observer)
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.result, item.error) == (state, None, error.format(reason=reason))
    assert (item.attempt_count, item.stopped_attempt_count, item.deferred_attempt_count) == (1, given_back, given_back)
    # The trial observer learns whether the attempt was given back for want of capacity, so its logs can show it.
    observer.observe.assert_called_once()
    trial = observer.observe.call_args.args[0]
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

    # The next worker either retries the same rollout or leaves the refusal untouched.
    successor = ServedWorker(queue, endpoints, worker_id="other", lab=lab, trial_observer=observer)
    assert successor.run_once() == (state == "queued")
    latest = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert latest.attempt_count == observer.observe.call_count == 1 + (state == "queued")
    if state == "queued":
        assert latest.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 2, "cause": causes[exception_type]}
    else:
        assert (latest.state, latest.result, latest.error) == (state, None, error.format(reason=reason))


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(limit=st.integers(2, 6), unknown=st.booleans())
@example(limit=3, unknown=True)
def test_last_lease_expiry_beats_earlier_causes_and_late_credit_failures(limit, unknown):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: limit})
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    with TemporaryDirectory() as directory:
        for attempt in range(1, limit + 1):
            owner = f"worker-{attempt}"
            worker = ServedWorker(queue, OpenEndpoints(Path(directory) / "tasks"), worker_id=owner)
            held = queue.take(EVALUATIONS_QUEUE, owner, [EVALUATION_ROLLOUT_KIND])
            assert held is not None and held.attempt_count == attempt
            if attempt == limit:
                queue.maintenance.requeue_expired(now=time.time() + 3600)
                failure = failed_attempt("no credit", attempt, "provider_credit")
                assert isinstance(failure.error, ItemFailedError)
                worker.fail_attempt(held, failure.error, failure.metadata)
                break
            if attempt == 1 or not unknown:
                failure = failed_attempt("the service failed", attempt, "provider_unavailable")
                assert isinstance(failure.error, ReefError) and not isinstance(failure.error, ItemFailedError)
                worker.fail_attempt(held, failure.error, failure.metadata)
            else:
                worker.fail_attempt(held, ReefError("the sandbox stopped"), {})
            retry = queue.read(EVALUATIONS_QUEUE, value.item_id())
            assert retry.state == "queued"
            assert retry.metadata[FAILURE_CAUSE_METADATA] == {
                "attempt": 1 if unknown else attempt,
                "cause": "provider_unavailable",
            }
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.error) == ("failed", "the worker's lease expired")
    assert item.metadata[FAILURE_CAUSE_METADATA] == {
        "attempt": 1 if unknown else limit - 1,
        "cause": "provider_unavailable",
    }
    assert rollout_failure_cause(item) == "worker_lost"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("retries", "outcome"), [(0, "verifier"), (1, "verifier"), (1, "exhausted"), (0, "scored"), (2, "scored")]
)
def test_after_model_calls_the_final_trial_determines_the_score_and_cause(tmp_path, retries, outcome):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: retries + 1})
    value = replace(rollout(), agent={"name": "x", "kwargs": {"api_base": "{base_url}/v1"}})
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    error = "VerifierTimeoutError: the verifier ran past 600 s"
    endpoints = AnsweringEndpoints(tmp_path / "tasks")
    for attempt in range(1, retries + 2):
        lab: TaskLab
        if attempt <= retries or outcome == "exhausted":
            lab = CalledThenFailedLab()
        elif outcome == "verifier":
            lab = CalledThenVerifierSandboxErrorLab(tmp_path / "trials", "VerifierTimeoutError", error)
        else:
            lab = TimedOutThenScoredLab(tmp_path / "trials")
        worker = ServedWorker(queue, endpoints, worker_id=f"w-{attempt}", lab=lab)
        assert worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert item.attempt_count == attempt
        if attempt <= retries or outcome == "exhausted":
            # The same text without a recorded exception class is an ordinary harness failure.
            status = "queued" if attempt <= retries else "failed"
            assert (item.state, item.error, item.result) == (
                status,
                f"ReefError: the trial gave no reward: {error}",
                None,
            )
            assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": attempt, "cause": "harness_error"}
    assert not worker.run_once()
    if outcome == "exhausted":
        assert rollout_failure_cause(item) == "harness_error"
        return
    assert (item.state, item.error) == ("finished", None)
    if outcome == "verifier":
        assert rollout_failure_cause(item) == "verifier_failed"
        assert item.result == {
            "score": FAILED,
            "rewards": None,
            "error": error,
            "trial_exception": "VerifierTimeoutError",
            "truncated_calls": 0,
        }
    else:
        assert item.result == {
            "score": 0.25,
            "rewards": {"reward": 0.25},
            "error": None,
            "trial_exception": "AgentTimeoutError",
            "truncated_calls": 0,
        }


@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(0, 5), max_size=24))
@example(list(range(6)))
def test_call_counts_match_each_reply_prefix_and_freeze_when_the_trial_closes(indices):
    replies = (
        ("/v1/chat/completions", 200, {"choices": [{"finish_reason": "length"}]}),
        ("/v1/chat/completions", 200, {"choices": [{"finish_reason": "stop"}]}),
        ("/v1/responses", 200, {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}),
        ("/v1/messages", 200, {"stop_reason": "max_tokens"}),
        # A message names a stop at the context window.
        ("/v1/messages", 200, {"stop_reason": "model_context_window_exceeded"}),
        # A failed call has no reply, so it is not a truncated one.
        ("/v1/chat/completions", 500, {"choices": [{"finish_reason": "length"}]}),
    )
    with TemporaryDirectory() as directory:
        calls = RolloutCalls(OpenEndpoints(Path(directory)), rollout(), 1, PendingCalls())
        truncated = 0
        try:
            for total, index in enumerate(indices, 1):
                calls.call_captured(turn(*replies[index]))
                truncated += index in {0, 2, 3, 4}
                assert (calls.submitted, calls.truncated) == (total, truncated)
        finally:
            calls.close()
        for reply in replies:
            calls.call_captured(turn(*reply))
            assert (calls.submitted, calls.truncated) == (len(indices), truncated)


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(limit=st.integers(1, 5))
@example(limit=2)
def test_unreachable_candidates_consume_exactly_the_budget_across_workers(limit):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: limit})
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    for attempt in range(1, limit + 1):
        worker = ServedWorker(queue, UnreachableEndpoints(), worker_id=f"evaluation-{attempt}")
        assert worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert item.attempt_count == attempt
        assert item.state == ("failed" if attempt == limit else "queued")
        assert item.result is None and "cannot be served" in item.error
    assert not worker.run_once()


@pytest.mark.integration
@pytest.mark.parametrize("cancel_first", [False, True])
def test_same_server_waiters_advance_on_finish_or_cancellation_while_other_servers_run(cancel_first):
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

    lost = [threading.Event() for _ in requests]
    with ThreadPoolExecutor(len(requests)) as pool:
        try:
            waits = []
            for i, request in enumerate(requests):
                waits.append(pool.submit(worker.served_candidate, request, lost[i], 2))
                wait_until(lambda count=i + 1: len(queue.items(SERVING_QUEUE)) == count)
            pending = queue.items(SERVING_QUEUE)
            assert [work.id for work in pending] == [f"serve_artifact:{request.item_id()}:2" for request in requests]

            def claim(index):
                item = queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND])
                assert item is not None and item.id == pending[index].id

            def finish(index):
                served = ServedArtifact("artifact-1", f"http://engine-{index}", "sampler:artifact-1")
                queue.finish(SERVING_QUEUE, pending[index].id, "inference", {"served": served.to_json()})
                assert waits[index].result(5) == served

            for i in (0, 2, 3):
                claim(i)
            assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None
            if cancel_first:
                lost[0].set()
                with pytest.raises(WorkLeaseLostError):
                    waits[0].result(5)
                abandoned = queue.read(SERVING_QUEUE, pending[0].id)
                assert abandoned.state == "failed" and "stopped waiting" in abandoned.error
            else:
                finish(0)
            claim(1)
            assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None
            finish(3)
            claim(4)
            for i in (4, 1, 2):
                finish(i)
            assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None
        finally:
            for event in lost:
                event.set()


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(attempt=st.integers(1, 20))
@example(attempt=2)
def test_a_lost_waiter_cancels_only_its_own_attempt_and_frees_the_next_start(attempt):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None))
    worker = EvaluationRolloutWorker(queue, UnreachableEndpoints(), worker_id="evaluation-1")
    lease_lost = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        wait = pool.submit(worker.served_candidate, rollout(), lease_lost, attempt)
        wait_until(lambda: len(queue.items(SERVING_QUEUE)) == 1)
        lease_lost.set()
        with pytest.raises(WorkLeaseLostError):
            wait.result(5)
    (item,) = queue.items(SERVING_QUEUE)
    assert item.id == f"serve_artifact:{rollout().item_id()}:{attempt}"
    assert item.state == "failed" and "stopped waiting" in item.error
    assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None

    served = ServedArtifact("artifact-1", "http://engine", "sampler:artifact-1")
    successor = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        try:
            next_wait = pool.submit(worker.served_candidate, rollout(), successor, attempt + 1)
            wait_until(lambda: len(queue.items(SERVING_QUEUE)) == 2)
            next_work = queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND])
            assert next_work.id == f"serve_artifact:{rollout().item_id()}:{attempt + 1}"
            queue.finish(SERVING_QUEUE, next_work.id, "inference", {"served": served.to_json()})
            assert next_wait.result(5) == served
        finally:
            successor.set()
    assert queue.read(SERVING_QUEUE, item.id).state == "failed"


@pytest.mark.integration
@pytest.mark.parametrize(
    "cancel_error", [None, OperationalError("cancel", {}, OSError("disconnected")), ValueError("bad cancel")]
)
def test_failed_candidate_reads_preserve_the_exception_and_leave_recoverable_work(tmp_path, monkeypatch, cancel_error):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None))
    worker = EvaluationRolloutWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="evaluation")

    def unavailable(queue_name, item_id):
        raise OSError("temporary queue read failure")

    read = queue.read
    cancel = queue.cancel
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

    item_id = f"serve_artifact:{rollout().item_id()}:1"
    item = read(SERVING_QUEUE, item_id)
    assert item.state == ("failed" if cancel_error is None else "queued")
    if cancel_error is not None:
        cancel(SERVING_QUEUE, item_id, "worker stopped")
    assert read(SERVING_QUEUE, item_id).state == "failed"
    assert queue.take(SERVING_QUEUE, "inference", [SERVE_ARTIFACT_KIND]) is None


# Fixes: 4ce043051
@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.booleans(), st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=15))
@example(False, "add")
@example(True, "add")
@example(False, "other-task")
@example(True, "other-task")
def test_tree_capability_errors_survive_requeue_without_serving_or_mutating_the_task(prepared, task_name) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 3})
        tree = TreeHarness("codex", "openai-responses", {})
        harness = {"agent": None, "tree": tree}
        # The check is on the harness that runs, so a preparer that gives the tree does not skip it.
        value = replace(rollout(), task_name=task_name)
        if not prepared:
            value = replace(value, agent=None, tree=tree)
        queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
        worker = ServingRefusedWorker(
            queue,
            ToolTaskEndpoints(tmp_path),
            worker_id="evaluation-1",
            rollout_preparer=RecordingPreparer(harness) if prepared else None,
        )

        assert worker.run_once() is True
        failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert failed is not None
        assert failed.state == "failed" and failed.attempt_count == 1
        assert failed.error == f"task '{task_name}' needs mcp_servers, which adapter 'codex' does not give its agent"
        assert not worker.run_once()

        queue.retry(EVALUATIONS_QUEUE, value.item_id())
        assert worker.run_once()
        repeated = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert repeated is not None
        assert (repeated.state, repeated.error, repeated.attempt_count) == ("failed", failed.error, 2)
        assert repeated.payload == value.to_json()
        assert not queue.items(SERVING_QUEUE)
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


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    st.integers(0, 100),
    st.integers(1, 10),
    st.integers(0, 1000),
    st.lists(st.integers(0, 50000), max_size=20),
    st.text(max_size=40),
)
@example(1, 2, 5, [1], "the engine stopped")
def test_capture_preserves_call_identity_and_errors_while_stripping_only_training_data(
    repeat, attempt, index, ids, message
):
    answered = evaluation_call(
        turn("/v1/chat/completions", 200, {"choices": [{"finish_reason": "stop"}]}),
        rollout(repeat=repeat),
        attempt,
        index,
    )
    assert answered.summary.to_json() == {
        "caller": "agent",
        "label": None,
        "attempt": attempt,
        "index": index,
        "path": "/v1/chat/completions",
        "status": 200,
        "started_at": 98.0,
        "duration_s": 2.0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "finish_reason": "stop",
        "tool_calls": 0,
    }
    assert (answered.summary.task_index, answered.summary.repeat) == (2, repeat)
    error = {"error": {"message": message}}
    failed = evaluation_call(turn("/v1/chat/completions", 502, error), rollout(), 1, 0)
    assert failed.summary.finish_reason is None and failed.summary.tool_calls == 0
    assert failed.request == {"messages": []} and failed.response == error
    trained = evaluation_call(
        turn("/v1/chat/completions", 200, {"choices": [], "message": message, "training": {"ids": ids}}),
        rollout(),
        1,
        0,
    )
    assert trained.response == {"choices": [], "message": message}
    # A captured body that is no JSON object is kept as None, with the call's status.
    for status in (200, 429):
        kept = evaluation_call(turn("/v1/chat/completions", status, []), rollout(), 1, 0)
        assert (kept.summary.status, kept.summary.finish_reason, kept.response) == (status, None, None)


@pytest.mark.integration
@pytest.mark.parametrize("refused", [None, 0, 1, 2])
def test_refused_store_writes_leave_a_gap_without_reordering_or_blocking_worker_shutdown(caplog, monkeypatch, refused):
    endpoints = HeldEndpoints()
    endpoints.refused_index = refused
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w")
    pending = worker.pending_calls
    calls = RolloutCalls(endpoints, rollout(), 3, pending)
    statuses = (200, 500, 200)
    for status in statuses:
        calls.call_captured(turn("/v1/chat/completions", status, None))
    calls.close()
    assert (pending.count, endpoints.calls) == (3, [])
    monkeypatch.setattr(service_calls, "MAX_PENDING_CALLS", 1)
    other = RolloutCalls(endpoints, rollout(1), 1, pending)
    other.call_captured(turn("/v1/chat/completions", 200, None))
    with ThreadPoolExecutor(2) as pool:
        try:
            closing = pool.submit(other.close)
            assert not worker.drain(0.05)
            stopping = pool.submit(worker.stop)
            assert not pending.wait_at_most(0, timeout_seconds=0.1)
            assert not closing.done() and not stopping.done()
        finally:
            endpoints.release.set()
        closing.result(10)
        stopping.result(10)
    assert worker.drain(0)
    calls.call_captured(turn("/v1/chat/completions", 200, None))
    assert (calls.submitted, other.submitted, pending.count) == (3, 1, 0)
    assert [
        (c.summary.attempt, c.summary.index, c.summary.status) for c in endpoints.calls if c.summary.repeat == 0
    ] == [(3, i, status) for i, status in enumerate(statuses) if i != refused]
    assert [c.summary.index for c in endpoints.calls if c.summary.repeat == 1] == ([] if refused == 0 else [0])
    if refused is not None:
        assert f"could not keep call {refused} of rollout evaluation_rollout:e1:00002:00000" in caplog.text


@pytest.mark.property
@given(st.lists(st.integers(0, 100), min_size=1, max_size=8))
@example([2, 1])
def test_no_surplus_on_one_attempt_can_hide_a_missing_call_on_another(counts):
    def ended(counts: JsonValue) -> WorkItem:
        value = rollout()
        item = WorkItem(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json())
        return replace(item, metadata={AGENT_CALLS_METADATA: counts})

    item = ended({str(i): count for i, count in enumerate(counts, 1)})
    kept = dict(enumerate(counts, 1))
    assert agent_calls_kept(item, kept)
    for attempt, count in kept.items():
        surplus = {i: n + 1 for i, n in kept.items() if i != attempt}
        assert agent_calls_kept(item, surplus) == (count == 0)
        if count:
            assert not agent_calls_kept(item, {**surplus, attempt: count - 1})
        assert agent_calls_kept(item, {**surplus, attempt: count + 1})
    # No count, as from an older Reef or a worker that stopped first, or an invalid one, asks for no call.
    for malformed in (None, {}, {"1": "2"}, {"1": -1}, {"x": 3}, {"1": True}):
        assert agent_calls_kept(ended(malformed), {})


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(0, 6), max_size=18))
@example([0, 6, 1, 6, 2, 6, 3, 6, 4, 6, 5, 6])
@example([1, 3, 6, 0, 4, 0, 6])
def test_answered_calls_clear_transient_refusals_but_never_erase_access_or_credit_errors(indices):
    replies = (
        (429, {"error": {"code": "rate_limit", "retry_after_seconds": 30}}, ModelCallRefusal(RATE, 429, 30)),
        (402, {"error": {"code": "payment_required"}}, ModelCallRefusal(PAYMENT, 402, None)),
        # A wait that is no number of seconds, and a body that is no object, name no wait.
        (402, {"error": {"retry_after_seconds": True}}, ModelCallRefusal(PAYMENT, 402, None)),
        (429, [], ModelCallRefusal(RATE, 429, None)),
        (401, {"error": {"message": "invalid key"}}, ModelCallRefusal(ACCESS, 401, None)),
        # A 200 answer is no refusal, whatever its body names.
        (200, {"choices": [], "error": {"code": "payment_required"}}, None),
        (200, ANSWER[1], None),
    )
    pending = PendingCalls()
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, pending)
    unresolved = []
    try:
        for i in indices:
            status, response, refusal = replies[i]
            calls.call_captured(turn("/v1/chat/completions", status, response))
            assert calls.last_call_refusal == refusal
            if refusal is not None:
                unresolved.append(refusal)
            elif i == 6:
                unresolved = [value for value in unresolved if value.limit is not RATE]
            assert calls.all_refusals.last == (unresolved[-1] if unresolved else None)
            assert calls.all_refusals.lasting + calls.all_refusals.rate == len(unresolved)
    finally:
        calls.close()
        pending.wait_at_most(0)


@pytest.mark.integration
@pytest.mark.parametrize(("count", "fails"), [(2, True), (1, False), (2, False), (3, True)])
def test_credit_refusal_overrides_rewards_and_spares_other_rollouts_until_an_explicit_retry(tmp_path, count, fails):
    # The last call gets a gateway's 402; the other rollout's calls, and those of the retry, are answered.
    lab = CallingLab(count, reward=0.0 if fails else 1.0, fails_after_refusal=fails)
    with scripted_provider([ANSWER] * (count - 1) + [WRAPPED_402, ANSWER]) as (url, bodies):
        queue, (refused, other), worker, artifacts = provider_rollouts(tmp_path, url, lab, repeats=2)
        assert worker.run_once()
        failed = queue.read(EVALUATIONS_QUEUE, refused.item_id())
        # The agent got the outer 402; the rollout has no score, keeps no provider text, and does not run again.
        assert lab.statuses == [200] * (count - 1) + [402] and len(bodies) == count
        assert (failed.state, failed.attempt_count, failed.result) == ("failed", 1, None)
        assert failed.error == PAYMENT_ERROR
        assert kept_codes(worker, artifacts) == [(200, None)] * (count - 1) + [(402, "payment_required")]
        assert failed.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "provider_credit"}
        # The other rollout of the evaluation still runs, and a retry of the refused one runs it again.
        assert queue.read(EVALUATIONS_QUEUE, other.item_id()).state == "queued"
        lab.reward = 1.0
        assert worker.run_once()
        queue.retry(EVALUATIONS_QUEUE, refused.item_id())
        assert worker.run_once()
        assert len(bodies) == 3 * count
        assert not worker.run_once()
    for value, attempts in ((other, 1), (refused, 2)):
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert (item.state, item.attempt_count, RolloutScore.from_json(item.result["score"]).value) == (
            "finished",
            attempts,
            1.0,
        )


def test_harbor_item_options_preserve_the_model_route_and_leave_defaults_alone() -> None:
    options = {"max_turns": 8, "temperature": 0, "enable_summarize": False}
    agent = artifact_agent(json.dumps({"name": "terminus-2", "kwargs": options}).encode())
    assert isinstance(DEFAULT_AGENT["kwargs"], dict)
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
    assert isinstance(DEFAULT_AGENT["kwargs"], dict)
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


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.text(alphabet="abcd\u2028\u2029\x85\r\n", max_size=30), min_size=1, max_size=8))
@example(["first\u2028second\u2029third\x85fourth"])
def test_verifier_jsonl_preserves_every_separator_and_the_order_of_adjacent_calls(messages):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        judge = root / "verifier" / "judge"
        judge.mkdir(parents=True)
        requests = [{"messages": []}, *[{"messages": [{"role": "user", "content": message}]} for message in messages]]
        lines = [json.dumps(json.loads(judge_call(request=request)), ensure_ascii=False) for request in requests]
        (judge / "calls.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        calls, trajectories, skipped = verifier_output(root, rollout(), 1)
        assert (trajectories, skipped) == ([], 0)
        assert [call.request for call in calls] == requests
        assert [call.summary.index for call in calls] == list(range(len(requests)))
