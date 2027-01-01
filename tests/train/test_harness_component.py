"""The harness training component: each training job as one run of the method, its starts, and its state across jobs.

Each job runs on the component's own job thread over the pi deployment of ``tests.support.harness_jobs``, whose fake
binary scores rules that hold the marker higher.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import threading
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import (
    COMPONENT,
    PI_SEED,
    TASKS,
    TEST_METHOD,
    UNCHANGED,
    IdleMethod,
    changed_rules,
    harness_deployment,
    harness_jobs,
    harness_live,
)
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_for_value
from tests.support.trajectories import recorded_trajectory

from reef.artifact.artifact import Artifact
from reef.artifact.components import ScenarioComponents
from reef.artifact.files import DirectoryFiles
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.live_objects import DeploymentChecks
from reef.core.plugins import PluginConfigError
from reef.core.training_jobs import JobStatus
from reef.core.training_request import TrainingRequest, request_parameter
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOBS_QUEUE, job_kind
from reef.evaluation.harness.scoring import TaskScorer
from reef.evaluation.harness.settings import EvaluationSettings
from reef.execution.executor.base import Executor
from reef.execution.executor.config import ExecutorSettings
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.process import LocalExecutor
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runs.run import TaskResult
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import TrainingArtifactLayout
from reef.train.harness_backend.agent.settings import AgentSettings
from reef.train.harness_backend.backend import JobProgress
from reef.train.harness_backend.component import OUTCOME_FILE, TREE_DIR, HarnessTrainingComponent
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod
from reef.train.harness_backend.settings import HarnessJobSettings
from reef.train.harness_backend.state import HarnessState
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE
from reef.train.service.job_queue import cancel_scenario_job
from reef.train.service.worker import TrainingJobWorker

MARKER = TreePatch(changed_rules("marker rules\n"))


class ComparingMethod(IdleMethod):
    """A method that refuses a job whose evaluation does not compare the candidate with the served tree."""

    @classmethod
    def check_job_settings(
        cls, config: Mapping[str, Any], descriptor: AdapterDescriptor, evaluation: EvaluationSettings
    ) -> None:
        if evaluation.policy != "compare":
            raise PluginConfigError(f"evaluation.policy must be compare, not {evaluation.policy}")


def component_of(tmp_path: Path, method) -> HarnessTrainingComponent:
    _, live = harness_jobs(tmp_path, method)
    component = live.harness_component
    assert isinstance(component, HarnessTrainingComponent)
    return component


def seed_start(component: HarnessTrainingComponent, tmp_path: Path) -> str:
    """The start of a job from the seed tree: the component's import of a snapshot that holds the seed."""
    artifact_dir = tmp_path / "seed-snapshot"
    if not artifact_dir.is_dir():
        PI_SEED.write(artifact_dir)
    return component.import_start(artifact_dir)


def job(component: HarnessTrainingComponent, name: str, *, start: str, previous: str | None = None):
    """The job ``name`` of scenario ``demo``: one trace from ``start``, after ``previous``, with the method
    whose objects ``component_of`` gave the component."""
    return TrainingJob(
        name,
        component.facts.name,
        start,
        job_data_ref(JobData(name, (recorded_trajectory(f"{name}-trace", {"messages": []}, 0.0),))),
        {"evaluation_tasks": None, "objective": TEST_METHOD},
        scenario="demo",
        component=COMPONENT,
        previous_job_id=previous,
    )


def ended(component: HarnessTrainingComponent, job_id: str, seconds: float = 30.0) -> JobStatus:
    def read_status() -> JobStatus | None:
        try:
            status = component.status(job_id)
        except KeyError:
            return None
        return status if status.state != "running" else None

    return wait_for_value(
        read_status,
        timeout_seconds=seconds,
        interval_seconds=0.02,
        message=f"job {job_id} did not end",
    )


@pytest.mark.integration
def test_a_kept_tree_is_the_jobs_checkpoint_and_names_the_parts_it_changed(
    tmp_path: Path,
) -> None:
    component = component_of(tmp_path, lambda workspace, services: MARKER)
    component.start_jobs()
    try:
        first = job(component, "one", start=seed_start(component, tmp_path))
        component.submit(first)
        status = ended(component, "one")
        assert status.state == "finished" and status.metrics == {}
        (checkpoint,) = status.checkpoints
        # The job's metrics are the checkpoint's: the job's end carries none of its own.
        assert checkpoint.metrics["selected"] is True
        # The tree's checksum names the head that the job ran on.
        assert checkpoint.metrics["head_checksum"] == PI_SEED.checksum()
        assert "head_release_id" not in checkpoint.metrics
        assert checkpoint.path == checkpoint.artifact_path
        assert HarnessTree.read(Path(checkpoint.path)) == PI_SEED.apply(MARKER)
        # The training worker records these parts with the checkpoint.
        assert component.changed_parts(first.start, checkpoint) == {"rules"}
        assert component.changed_parts(checkpoint.path, checkpoint) == frozenset()
        # The next job starts from the checkpoint and continues the state after this job.
        component.submit(job(component, "two", start=checkpoint.path, previous="one"))
        second = ended(component, "two")
        assert second.state == "finished" and second.checkpoints == ()
        assert second.metrics["skipped"] == UNCHANGED
        assert second.metrics["head_checksum"] == PI_SEED.apply(MARKER).checksum()
        assert component.state_after("two")[0] == 2 and component.state_after(None)[0] == 0
    finally:
        component.close()


@pytest.mark.integration
def test_a_resumed_job_commits_its_settled_step_and_runs_no_second_step(tmp_path: Path) -> None:
    calls = []

    def method(workspace, services):
        calls.append(workspace.step)
        return MARKER

    component = component_of(tmp_path, method)
    component.start_jobs()
    component.submit(job(component, "one", start=seed_start(component, tmp_path)))
    first = ended(component, "one")
    component.close()
    # A restart before the job's end was durable: the job has its outcome, but no result yet.
    (component.job_directory("one") / "result.json").unlink()
    (component.job_directory("one") / "checkpoints.json").unlink()
    restarted = component_of(tmp_path, method)
    restarted.start_jobs()
    try:
        assert ended(restarted, "one").checkpoints == first.checkpoints
        assert calls == [1]
    finally:
        restarted.close()


@pytest.mark.unit
@pytest.mark.parametrize("with_directory", [True, False])
def test_adopted_resumed_harness_outcome_rebases_checkpoint_path(tmp_path: Path, with_directory: bool) -> None:
    calls: list[int] = []

    def method(workspace, services):
        calls.append(workspace.step)
        return MARKER

    component = component_of(tmp_path, method)
    # Use a different jobs-root basename and mount depth than the original host's recorded path.
    component.jobs_root = tmp_path / "hosts" / "b" / "custom-jobs-root"
    job_dir = component.job_directory("one")
    tree_dir = job_dir / TREE_DIR
    PI_SEED.apply(MARKER).write(tree_dir)

    host_a_dir = "/host-a/shared/jobs/one"
    checkpoint: dict[str, str] = {"path": f"{host_a_dir}/{TREE_DIR}"}
    if with_directory:
        checkpoint["directory"] = host_a_dir
    submitted = job(component, "one", start=seed_start(component, tmp_path))
    write_json(
        job_dir / JOB_FILE,
        {
            "scenario": submitted.scenario,
            "start": submitted.start,
            "data": {**submitted.data.to_dict(), "path": str(submitted.data.path), "task_paths": []},
            "parameters": dict(submitted.parameters),
            "component": submitted.component,
        },
    )
    write_json(
        job_dir / OUTCOME_FILE,
        {
            "steps": 1,
            "harness": component.state_after(None)[1].to_json(),
            "metrics": {"score": 1.0},
            "checkpoint": checkpoint,
            "error": None,
        },
    )

    component.start_jobs(resume_existing=False)
    try:
        component.submit(submitted)
        status = ended(component, "one")
        assert status.state == "finished", status.error
        assert calls == []
        assert len(status.checkpoints) == 1
        assert status.checkpoints[0].path == str(tree_dir)
        assert status.checkpoints[0].artifact_path == str(tree_dir)
        assert Path(status.checkpoints[0].artifact_path).is_dir()
        recorded = read_json(job_dir / CHECKPOINTS_FILE)
        assert recorded is not None
        assert recorded["checkpoints"] == [
            {
                "step": 0,
                "path": str(tree_dir),
                "artifact_path": str(tree_dir),
                "metrics": {"score": 1.0},
                "directory": str(job_dir),
            }
        ]
    finally:
        component.close()


@pytest.mark.integration
def test_a_failed_step_ends_its_job_with_its_error_and_keeps_the_state(tmp_path: Path) -> None:
    def method(workspace, services):
        raise RuntimeError("the method failed")

    component = component_of(tmp_path, method)
    component.start_jobs()
    try:
        component.submit(job(component, "one", start=seed_start(component, tmp_path)))
        status = ended(component, "one")
        assert status.state == "failed" and status.error == "RuntimeError: the method failed"
        assert status.metrics["skipped"] == "step failed" and status.metrics["error"] == status.error
        # The failed job counts, so the next one claims the next job record; the harness state stays.
        steps, state = component.state_after("one")
        assert steps == 1 and state == component.state_after(None)[1]
        # A job that never settled changed nothing: the state after it is the state after the job it names.
        (component.job_directory("lost")).mkdir()
        assert component.state_after("lost") == component.state_after(None)
    finally:
        component.close()


@pytest.mark.integration
def test_starts_and_jobs_are_checked_before_a_job_runs(tmp_path: Path) -> None:
    component = component_of(tmp_path, lambda workspace, services: None)
    assert component.facts.artifact_format is None and component.facts.shares_scenarios
    # A scenario that starts from no artifact starts from the empty tree.
    assert component.facts.default_start().files == {}
    # An imported start is a copy of the snapshot's tree, under its checksum, without the repository's own files.
    artifact_dir = tmp_path / "snapshot"
    PI_SEED.apply(MARKER).write(artifact_dir)
    # An import's directory holds the tree alone.
    TrainingArtifactLayout(component).check(DirectoryFiles(artifact_dir))
    (artifact_dir / ".gitattributes").write_text("* filter=lfs\n")
    (artifact_dir / "reef-artifact.json").write_text("{}\n")
    start = component.import_start(artifact_dir)
    assert Path(start).name == PI_SEED.apply(MARKER).checksum()
    assert HarnessTree.read(Path(start)) == PI_SEED.apply(MARKER) and component.import_start(artifact_dir) == start
    broken = tmp_path / "broken"
    HarnessTree({"rules.md": ""}).write(broken)
    with pytest.raises(ValueError, match="fails validation"):
        component.import_start(broken)
    valid = job(component, "valid", start=seed_start(component, tmp_path))
    for broken_job, message in (
        (replace(valid, component=None), "names the scenario component"),
        (replace(valid, parameters={"evaluation_tasks": None}), "names its method: parameters.objective"),
        (replace(valid, parameters={"objective": "x:Y"}), "x"),
        (replace(valid, parameters={**valid.parameters, "harness": {}}), "take no harness"),
        (replace(valid, parameters={**valid.parameters, "evaluation_tasks": "t"}), "evaluation_tasks"),
        (replace(valid, parameters={**valid.parameters, "request": "r"}), "training request"),
    ):
        with pytest.raises(ValueError, match=message):
            component.check_job(broken_job)
    # A job names its method, and runs no evaluation. Each method runs its own check of the job: one that evaluates its
    # candidates needs an evaluation, which code gives with the job's objects.
    for method in sorted(component.facts.builtin_algorithms or frozenset()):
        component.check_job(replace(valid, parameters={"objective": method}))
    comparing = f"{__name__}:ComparingMethod"
    with pytest.raises(ValueError, match=r"policy must be compare.*This job runs no evaluation"):
        component.check_job(replace(valid, parameters={"objective": comparing}))
    scorer = {"module": "tests.support.harness_jobs:FixedScorer", "config": {"score": 0.5}}
    evaluation = {"policy": "compare", "statistic": "mean", "scorer": scorer, "tasks": ["task"]}
    compared = HarnessJobSettings(comparing, EvaluationSettings.from_config(evaluation, setting="evaluation"))
    assert component.job_objects(compared).settings == compared
    component.close()


@pytest.mark.integration
def test_a_job_with_train_tasks_and_no_scorer_is_refused_at_its_check(tmp_path: Path) -> None:
    component = component_of(tmp_path, lambda workspace, services: None)
    task = tmp_path / "train-one"
    task.mkdir()
    (task / "instruction.md").write_text("Do the task.\n")
    tasks = job_data_ref(JobData("tasks", (TaskSample(task),)))
    traces = job(component, "one", start=seed_start(component, tmp_path))
    # The registered objects of this job hold a scorer.
    component.check_job(replace(traces, data=tasks))
    # A method that no code registered runs without one. It takes trajectories, and no tasks.
    unscored = replace(traces, parameters={"objective": "reefine"})
    component.check_job(unscored)
    with pytest.raises(ValueError, match=r"train tasks needs a scorer: set JobObjects\.scorer"):
        component.check_job(replace(unscored, data=tasks))
    with pytest.raises(ValueError, match="needs a scorer"):
        component.submit(replace(unscored, data=tasks))
    component.close()


@pytest.mark.integration
def test_the_component_reports_the_running_jobs_progress_and_the_ended_jobs_records(tmp_path: Path) -> None:
    """No other process reads the component's directories: the training worker copies ``job_progress`` into the
    job's item and stores ``job_records`` in the artifact store."""
    seen: list[Mapping[str, Any] | None] = []

    def method(workspace, services):
        seen.append(component.job_progress("one"))
        return MARKER

    component = component_of(tmp_path, method)
    assert component.job_progress("one") is None and component.job_records("one") is None
    component.start_jobs()
    try:
        component.submit(job(component, "one", start=seed_start(component, tmp_path)))
        ended(component, "one")
    finally:
        component.close()
    (progress,) = seen
    assert progress is not None and JobProgress.from_json(progress).phase == "proposing"
    assert component.job_progress("one") is None
    records = component.job_records("one")
    assert records is not None and records.is_dir()
    assert records.parent.name == "steps"
    # A deleted scenario's directory moves aside, under its ID, which no later scenario uses.
    scenario_dir = records.parent.parent.parent
    component.archive_scenario(scenario_dir.name)
    assert not scenario_dir.exists() and component.job_records("one") is None
    (archived,) = (scenario_dir.parent / "archived").iterdir()
    assert archived.name == scenario_dir.name


class KillsOneWorkerScorer(TaskScorer):
    """Scores every run, but the first one kills its worker process, as the OOM killer does.

    ``alive`` names the file the first worker writes before it exits, so that a fresh worker of a new pool scores
    its runs.
    """

    def __init__(self, alive: Path) -> None:
        self.alive = alive

    def score(self, task: str, result: TaskResult) -> float:
        try:
            os.close(os.open(self.alive, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return 1.0
        os._exit(9)


@pytest.mark.integration
def test_a_job_after_a_dead_run_worker_runs_on_new_workers(tmp_path: Path) -> None:
    """A run worker that died retires the pool that lost it; the next job of the scenario builds a new one."""
    scorer = KillsOneWorkerScorer(tmp_path / "first-worker-was-here")
    _, live = harness_jobs(
        tmp_path,
        lambda workspace, services: MARKER,
        score=scorer,
        worker_executor=ExecutorSettings("mp", workers=2),
    )
    component = live.harness_component
    assert isinstance(component, HarnessTrainingComponent)
    component.start_jobs()
    try:
        start = seed_start(component, tmp_path)
        component.submit(job(component, "one", start=start))
        first = ended(component, "one")
        assert first.state == "failed" and "ExecutorFailedError" in (first.error or "")
        # The pool that lost its worker is kept no longer: the next job gets a pool of its own.
        component.submit(job(component, "two", start=start))
        second = ended(component, "two")
        assert second.state == "finished", second.error
        component.submit(job(component, "three", start=start))
        assert ended(component, "three").state == "finished"
    finally:
        component.close()


@pytest.mark.integration
def test_a_job_after_a_run_pool_that_failed_to_start_runs_on_new_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An executor that failed to start retires the pool that met it; the next job gets new workers."""
    created: list[Any] = []
    create = Executor.create

    def create_once(config: Any) -> Any:
        created.append(config)
        if len(created) == 1:
            raise ConnectionError("the run executor did not start")
        return create(config)

    monkeypatch.setattr(Executor, "create", staticmethod(create_once))
    component = component_of(tmp_path, lambda workspace, services: MARKER)
    component.start_jobs()
    try:
        start = seed_start(component, tmp_path)
        component.submit(job(component, "one", start=start))
        first = ended(component, "one")
        assert first.state == "failed" and "ConnectionError" in (first.error or "")
        component.submit(job(component, "two", start=start))
        second = ended(component, "two")
        assert second.state == "finished", second.error
        # Each pool started an executor of its own: the pool that could not start is not kept.
        assert len(created) == 2
    finally:
        component.close()


def make_sleeping_agent(root: Path, *, sleep_seconds: float = 15.0) -> tuple[Path, Path]:
    """Write a stand-in coding agent that sleeps while writing its PID, unless ``fast`` exists beside it."""
    agent_dir = root / "agent"
    agent_dir.mkdir(exist_ok=True)
    binary = agent_dir / "agent"
    fast = agent_dir / "fast"
    binary.write_text(
        f"""#!/usr/bin/env python3
import os, pathlib, time
folder = pathlib.Path(__file__).parent
if (folder / "fast").exists():
    (folder / f"fast-run-{{os.getpid()}}").write_text(str(time.time()))
    raise SystemExit(0)
record = folder / f"run-{{time.time():.6f}}-{{os.getpid()}}"
for _ in range({int(sleep_seconds * 20)}):
    record.write_text(str(time.time()))
    time.sleep(0.05)
""",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return binary, fast


def recorded_runs(agent_dir: Path) -> list[tuple[float, int]]:
    """Each slow agent run as ``(start_timestamp, pid)``, oldest first."""
    found: list[tuple[float, int]] = []
    for path in sorted(agent_dir.glob("run-*")):
        _, start, pid = path.name.split("-")
        found.append((float(start), int(pid)))
    return found


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def request_job(component: HarnessTrainingComponent, name: str, *, start: str, previous: str | None = None):
    data = job_data_ref(JobData(name, (recorded_trajectory(f"{name}-trace", {"messages": []}, 0.0),)))
    request = TrainingRequest(text="Answer in French", session="s", artifact_id="base", id=f"request-{name}")
    return TrainingJob(
        name,
        component.facts.name,
        start,
        data,
        {"objective": "reefine", "request": request_parameter(request)},
        scenario="demo",
        component=COMPONENT,
        previous_job_id=previous,
    )


def kill_pids(pids: list[int]) -> None:
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.integration
def test_cancelling_a_running_harness_job_stops_its_agent_and_unblocks_the_next_job(tmp_path: Path) -> None:
    binary, fast = make_sleeping_agent(tmp_path)
    settings = HarnessJobSettings("reefine", EvaluationSettings(tasks=TASKS, policy="none"))
    component = harness_live(
        settings,
        ReefineMethod(),
        deployment=harness_deployment(tmp_path, {}),
        agent=AgentSettings("pi", LocalExecutor(), 60.0, str(binary)),
    ).harness_component
    assert isinstance(component, HarnessTrainingComponent)
    start = seed_start(component, tmp_path)
    component.start_jobs()
    started = time.monotonic()
    try:
        component.submit(request_job(component, "one", start=start))
        runs = wait_for_value(
            lambda: recorded_runs(binary.parent) or None,
            timeout_seconds=10.0,
            interval_seconds=0.02,
            message="agent of job one never started",
        )
        first_pid = runs[0][1]
        component.cancel("one")
        fast.write_text("go\n", encoding="utf-8")
        component.submit(request_job(component, "two", start=start, previous="one"))

        wait_for_value(
            lambda: True if not process_alive(first_pid) else None,
            timeout_seconds=5.0,
            interval_seconds=0.02,
            message="cancelled agent process kept running",
        )
        first = ended(component, "one", seconds=5.0)
        second = ended(component, "two", seconds=10.0)
        assert time.monotonic() - started < 10.0
        assert first.state == "failed" and first.error == "cancelled"
        assert not (component.job_directory("one") / OUTCOME_FILE).exists()
        assert component.state_after("one") == (0, HarnessState())
        assert second.state == "finished"
        assert list(binary.parent.glob("fast-run-*"))
    finally:
        kill_pids([pid for _, pid in recorded_runs(binary.parent)])
        component.close()


@pytest.mark.integration
def test_cancelling_a_running_harness_job_through_training_worker(tmp_path: Path) -> None:
    binary, fast = make_sleeping_agent(tmp_path)
    base = tmp_path / "base"
    base.mkdir()
    settings = HarnessJobSettings("reefine", EvaluationSettings(tasks=TASKS, policy="none"))
    component = harness_live(
        settings,
        ReefineMethod(),
        deployment=harness_deployment(tmp_path, {}),
        agent=AgentSettings("pi", LocalExecutor(), 60.0, str(binary)),
    ).harness_component
    assert isinstance(component, HarnessTrainingComponent)
    start = seed_start(component, tmp_path)
    queue = memory_coordination(lease_seconds=30).work_queue
    stores = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    stores("demo").register(Artifact.local(base), metadata={})
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    worker = TrainingJobWorker(
        component,
        queue,
        data_store,
        stores,
        checks=DeploymentChecks(ScenarioComponents()),
        worker_id="w",
        poll_seconds=0.05,
    )

    def enqueue(name: str) -> None:
        item = request_job(component, name, start=start)
        queue.append(NewWork(JOBS_QUEUE, name, "demo", job_kind("harness"), JobPayload.of(item).to_json()))

    worker.start()
    started = time.monotonic()
    try:
        enqueue("one")
        runs = wait_for_value(
            lambda: recorded_runs(binary.parent) or None,
            timeout_seconds=10.0,
            interval_seconds=0.02,
            message="agent of job one never started",
        )
        first_pid = runs[0][1]
        answer = cancel_scenario_job(queue, "demo", "one")
        assert answer["state"] == "failed"
        fast.write_text("go\n", encoding="utf-8")
        enqueue("two")

        wait_for_value(
            lambda: True if not process_alive(first_pid) else None,
            timeout_seconds=5.0,
            interval_seconds=0.02,
            message="cancelled agent process kept running",
        )
        assert ended(component, "one", seconds=5.0).error == "cancelled"
        assert not (component.job_directory("one") / OUTCOME_FILE).exists()
        assert component.state_after("one") == (0, HarnessState())
        assert ended(component, "two", seconds=10.0).state == "finished"
        assert list(binary.parent.glob("fast-run-*"))
        assert time.monotonic() - started < 10.0
    finally:
        kill_pids([pid for _, pid in recorded_runs(binary.parent)])
        worker.stop()


@pytest.mark.integration
def test_closing_the_component_stops_a_running_harness_agent(tmp_path: Path) -> None:
    binary, _ = make_sleeping_agent(tmp_path)
    settings = HarnessJobSettings("reefine", EvaluationSettings(tasks=TASKS, policy="none"))
    component = harness_live(
        settings,
        ReefineMethod(),
        deployment=harness_deployment(tmp_path, {}),
        agent=AgentSettings("pi", LocalExecutor(), 60.0, str(binary)),
    ).harness_component
    assert isinstance(component, HarnessTrainingComponent)
    start = seed_start(component, tmp_path)
    component.start_jobs()
    try:
        component.submit(request_job(component, "one", start=start))
        runs = wait_for_value(
            lambda: recorded_runs(binary.parent) or None,
            timeout_seconds=10.0,
            interval_seconds=0.02,
            message="agent of job one never started",
        )
        first_pid = runs[0][1]
        closed_at = time.monotonic()
        component.close()
        assert time.monotonic() - closed_at < 5.0
        assert not process_alive(first_pid)
        assert not (component.job_directory("one") / OUTCOME_FILE).exists()
        assert not (component.job_directory("one") / "result.json").exists()
    finally:
        kill_pids([pid for _, pid in recorded_runs(binary.parent)])
        component.close()


class BlockingOnceScorer(TaskScorer):
    """Blocks the first score call until ``release`` is set; later calls score immediately."""

    def __init__(self, entered: threading.Event, release: threading.Event) -> None:
        self.entered = entered
        self.release = release
        self.lock = threading.Lock()
        self.blocked = False

    def score(self, task: str, result: TaskResult) -> float:
        should_block = False
        with self.lock:
            if not self.blocked:
                self.blocked = True
                should_block = True
        if should_block:
            self.entered.set()
            self.release.wait(15.0)
        return 1.0 if "marker" in result.trajectory[-1]["rules"] else 0.0


@pytest.mark.integration
def test_cancelling_a_harness_job_blocked_in_evaluation_unblocks_the_next_job(tmp_path: Path) -> None:
    entered = threading.Event()
    release = threading.Event()
    _, live = harness_jobs(
        tmp_path,
        lambda workspace, services: MARKER,
        score=BlockingOnceScorer(entered, release),
        worker_executor=ExecutorSettings("uni", workers=1),
    )
    component = live.harness_component
    assert isinstance(component, HarnessTrainingComponent)
    component.start_jobs()
    try:
        start = seed_start(component, tmp_path)
        component.submit(job(component, "one", start=start))
        assert entered.wait(10.0)
        cancelled_at = time.monotonic()
        component.cancel("one")
        assert time.monotonic() - cancelled_at < 2.0
        first = ended(component, "one", seconds=5.0)
        assert first.state == "failed" and first.error == "cancelled"
        assert not (component.job_directory("one") / OUTCOME_FILE).exists()
        assert component.state_after("one") == (0, HarnessState())
        component.submit(job(component, "two", start=start, previous="one"))
        second = ended(component, "two", seconds=10.0)
        assert second.state == "finished", second.error
        assert len(second.checkpoints) == 1
    finally:
        release.set()
        component.close()


@pytest.mark.integration
def test_cancelling_a_harness_job_running_an_evaluation_agent_stops_it_before_next_job(tmp_path: Path) -> None:
    agent_dir = tmp_path / "eval-agent"
    agent_dir.mkdir()
    binary = agent_dir / "pi"
    fast = agent_dir / "fast"
    binary.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys, time
folder = pathlib.Path(__file__).parent
if (folder / "fast").exists():
    old_alive = []
    for path in sorted(folder.glob("run-*")):
        old_pid = int(path.name.split("-")[-1])
        try:
            os.kill(old_pid, 0)
        except ProcessLookupError:
            continue
        old_alive.append(old_pid)
    (folder / f"fast-run-{os.getpid()}").write_text(json.dumps({"at": time.time(), "old_alive": old_alive}))
    prompt = sys.argv[-1]
    package = pathlib.Path(sys.argv[sys.argv.index("-e") + 1])
    session_dir = pathlib.Path(os.environ["PI_CODING_AGENT_SESSION_DIR"])
    session_dir.mkdir(parents=True, exist_ok=True)
    rules_path = package / "rules.md"
    event = {"type": "agent_end", "prompt": prompt, "rules": rules_path.read_text() if rules_path.exists() else ""}
    (session_dir / "session.jsonl").write_text(json.dumps(event) + "\\n")
    raise SystemExit(0)
record = folder / f"run-{time.time():.6f}-{os.getpid()}"
for _ in range(300):
    record.write_text(str(time.time()))
    time.sleep(0.05)
""",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    _, live = harness_jobs(
        tmp_path,
        lambda workspace, services: MARKER,
        worker_executor=ExecutorSettings("uni", workers=1),
        binary=str(binary),
    )
    component = live.harness_component
    assert isinstance(component, HarnessTrainingComponent)
    component.start_jobs()
    try:
        start = seed_start(component, tmp_path)
        component.submit(job(component, "one", start=start))
        runs = wait_for_value(
            lambda: recorded_runs(agent_dir) or None,
            timeout_seconds=10.0,
            interval_seconds=0.02,
            message="evaluated agent process of job one never started",
        )
        first_pid = runs[0][1]
        cancelled_at = time.monotonic()
        component.cancel("one")
        assert time.monotonic() - cancelled_at < 2.0
        fast.write_text("go\n", encoding="utf-8")
        component.submit(job(component, "two", start=start, previous="one"))
        first = ended(component, "one", seconds=5.0)
        second = ended(component, "two", seconds=10.0)
        assert first.state == "failed" and first.error == "cancelled"
        assert not process_alive(first_pid)
        assert not (component.job_directory("one") / OUTCOME_FILE).exists()
        assert component.state_after("one") == (0, HarnessState())
        assert second.state == "finished", second.error
        assert len(second.checkpoints) == 1
        fast_runs = sorted(agent_dir.glob("fast-run-*"))
        assert fast_runs
        assert json.loads(fast_runs[0].read_text(encoding="utf-8"))["old_alive"] == []
    finally:
        kill_pids([pid for _, pid in recorded_runs(agent_dir)])
        component.close()


@pytest.mark.unit
def test_cancelling_a_harness_job_after_writing_session_jsonl_leaves_record_dir_free_for_next_job(
    tmp_path: Path,
) -> None:
    agent_dir = tmp_path / "eval-agent-session"
    agent_dir.mkdir()
    binary = agent_dir / "pi"
    fast = agent_dir / "fast"
    wrote_session = agent_dir / "wrote-session"
    binary.write_text(
        """#!/usr/bin/env python3
import json, os, pathlib, sys, time
folder = pathlib.Path(__file__).parent
session_dir = pathlib.Path(os.environ["PI_CODING_AGENT_SESSION_DIR"])
session_dir.mkdir(parents=True, exist_ok=True)
if (folder / "fast").exists():
    prompt = sys.argv[-1]
    package = pathlib.Path(sys.argv[sys.argv.index("-e") + 1])
    rules_path = package / "rules.md"
    event = {"type": "agent_end", "prompt": prompt, "rules": rules_path.read_text() if rules_path.exists() else ""}
    (session_dir / "session.jsonl").write_text(json.dumps(event) + "\\n")
    raise SystemExit(0)
(session_dir / "session.jsonl").write_text(json.dumps({"type": "agent_end", "partial": True}) + "\\n")
pid_tmp = folder / "wrote-session.tmp"
pid_tmp.write_text(str(os.getpid()))
os.replace(pid_tmp, folder / "wrote-session")
record = folder / f"run-{time.time():.6f}-{os.getpid()}"
for _ in range(300):
    record.write_text(str(time.time()))
    time.sleep(0.05)
""",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    _, live = harness_jobs(
        tmp_path,
        lambda workspace, services: MARKER,
        worker_executor=ExecutorSettings("uni", workers=1),
        binary=str(binary),
    )
    component = live.harness_component
    assert isinstance(component, HarnessTrainingComponent)
    component.start_jobs()
    try:
        start = seed_start(component, tmp_path)
        component.submit(job(component, "one", start=start))

        def read_session_pid() -> int | None:
            try:
                text = wrote_session.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            return int(text) if text.isdigit() else None

        first_pid = wait_for_value(
            read_session_pid,
            timeout_seconds=10.0,
            interval_seconds=0.02,
            message="evaluated agent process of job one never wrote session.jsonl",
        )
        component.cancel("one")
        fast.write_text("go\n", encoding="utf-8")
        component.submit(job(component, "two", start=start, previous="one"))
        first = ended(component, "one", seconds=5.0)
        second = ended(component, "two", seconds=10.0)
        assert first.state == "failed" and first.error == "cancelled"
        assert not process_alive(first_pid)
        assert second.state == "finished", second.error
        assert len(second.checkpoints) == 1
    finally:
        kill_pids([pid for _, pid in recorded_runs(agent_dir)])
        component.close()


@pytest.mark.integration
def test_cancel_retires_backend_while_holding_jobs_lock(tmp_path: Path) -> None:
    component = component_of(tmp_path, lambda workspace, services: MARKER)
    events: list[tuple[str, bool]] = []

    def lock_busy_from_other_thread() -> bool:
        acquired: list[bool] = []

        def probe() -> None:
            got = component.jobs_lock.acquire(blocking=False)
            acquired.append(got)
            if got:
                component.jobs_lock.release()

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        return not acquired[0]

    class FakeBackend:
        def cancel_evaluation(self) -> None:
            events.append(("backend", lock_busy_from_other_thread()))

    class FakeScope:
        def request_stop(self) -> None:
            events.append(("scope", lock_busy_from_other_thread()))

    backend: Any = FakeBackend()
    scope: Any = FakeScope()
    component.running_backends["one"] = backend
    component.running_scopes["one"] = scope
    try:
        component.cancel("one")
        assert events == [("backend", True), ("scope", False)]
    finally:
        component.running_backends.pop("one", None)
        component.running_scopes.pop("one", None)
        component.close()


@pytest.mark.integration
def test_reefine_agent_trial_on_another_thread_stops_with_its_process_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.evaluation.harness.history import History
    from reef.harness.adapters import get_adapter
    from reef.harness.runs.model_binding import ModelBinding, ModelBindings
    from reef.train.harness_backend.calls import JobCalls
    from reef.train.harness_backend.contract import AgentExecution
    from reef.train.harness_backend.methods.reefine.agent import AgentRun, ReefineAgent
    from reef.train.harness_backend.methods.reefine.agent_gateway import ReefineGateway
    from reef.train.harness_backend.services import JobServices
    from reef.train.harness_backend.workspace import Workspace

    binary, _ = make_sleeping_agent(tmp_path)
    descriptor = get_adapter("pi")
    history = History.open(tmp_path / "history")
    models = ModelBindings(ModelBinding(base_url="http://127.0.0.1:1", model="m", api_key="k"))
    workspace = Workspace.create(
        tmp_path / "step",
        history_dir=history.root,
        step=1,
        tree=PI_SEED,
        descriptor=descriptor,
        task_directories=False,
        tasks=(),
        repeats=1,
        samples=(),
    )
    calls = JobCalls([])
    services = JobServices(
        workspace=workspace,
        descriptor=descriptor,
        evaluator=None,
        history=history,
        head=PI_SEED.checksum(),
        models=models,
        job_calls=calls,
    )
    agent = ReefineAgent(AgentExecution(descriptor, LocalExecutor(), str(binary), 60.0), trial_timeout_s=60.0)
    scope = ProcessScope()
    token = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        run = AgentRun(workspace, services, PI_SEED, agent)
    finally:
        CURRENT_PROCESS_SCOPE.reset(token)
    gateway = ReefineGateway(models.served, calls, (), None)
    gateway.start()
    run.gateway = gateway
    results: list[dict[str, Any]] = []
    trial_thread = threading.Thread(target=lambda: results.append(run.trial("hello")), daemon=True)
    try:
        trial_thread.start()
        runs = wait_for_value(
            lambda: recorded_runs(binary.parent) or None,
            timeout_seconds=10.0,
            interval_seconds=0.02,
            message="trial process never started",
        )
        trial_pid = runs[0][1]
        scope.request_stop()
        trial_thread.join(timeout=5.0)
        assert not trial_thread.is_alive()
        assert not process_alive(trial_pid)
        assert results and results[0]["ran"] is False
        assert "stopped" in results[0]["error"]
        import tempfile

        mkdtemp_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def record_mkdtemp(*args: Any, **kwargs: Any) -> str:
            mkdtemp_calls.append((args, kwargs))
            raise AssertionError("mkdtemp must not run for a stopped scope")

        monkeypatch.setattr(tempfile, "mkdtemp", record_mkdtemp)
        after_stop = run.trial("after stop")
        assert mkdtemp_calls == []
        assert after_stop["ran"] is False
        assert after_stop["candidate"] == PI_SEED.checksum()
        assert after_stop["error"] == "the execution environment was stopped"
    finally:
        kill_pids([pid for _, pid in recorded_runs(binary.parent)])
        gateway.stop()
