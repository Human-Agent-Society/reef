"""Concurrency protocol tests for scenario commits (issue #78, phase 1).

The version pointer (serving head + commit_number) must move under one
concurrency protocol: per-scenario latches serialize the commit flow, and
every serving-head move is fenced with the head the writer observed.
"""

from __future__ import annotations

import threading
import time
from contextlib import closing
from pathlib import Path

import pytest
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import wait_until
from tests.support.records import report, token_inference
from tests.support.runtime_stubs import StubTrainingComponent, live_objects

from reef.artifact.artifact import Artifact, ArtifactConflictError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.workers.serving import ServingWorker
from reef.core.snapshot import SnapshotRef
from reef.core.training_jobs import SavedCheckpoint
from reef.protocol.records import AgentRecord
from reef.samples.service.worker import SamplesWorker
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from reef.train.types.results import TrainingCommit


class CountingComponent(StubTrainingComponent):
    """A stub training component that counts the jobs it trains, across threads."""

    def __init__(self, checkpoint_root: Path) -> None:
        super().__init__(checkpoint_root)
        self.lock = threading.Lock()
        self.train_calls = 0

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        with self.lock:
            self.train_calls += 1
        return super().train(job)


def sft_inference(agent_record_id: str, artifact_id: str) -> AgentRecord:
    """An inference record from the artifact that served the scenario when it was created.

    Accepts race with commits, so no record can name the artifact that serves
    it. The tests set ``max_artifact_lag`` to their job count instead: every
    record stays within the window of every later artifact.
    """
    return token_inference(agent_record_id, artifact_id=artifact_id)


def run_workers(thread_count: int, worker) -> list[Exception]:
    errors: list[Exception] = []
    started: list[threading.Event] = [threading.Event() for _ in range(thread_count)]

    def guarded(seed: int, started_event: threading.Event) -> None:
        started_event.set()
        try:
            worker(seed)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=guarded, args=(seed, started[seed])) for seed in range(thread_count)]
    for index, thread in enumerate(threads):
        thread.start()
        started[index].wait(timeout=0.1)
    for thread in threads:
        thread.join()
    return errors


#: The commits of one batch: the job's submission, its one checkpoint and its end.
COMMITS_PER_JOB = 3


def wait_for_jobs(dispatcher: Dispatcher, expected: int) -> None:
    """Wait until the scenario's trainer has finished ``expected`` jobs."""
    wait_until(
        lambda: dispatcher.lifecycle.registry.get_or_create("math").trainer.state["finished_jobs"] == expected,
        timeout_seconds=60.0,
        message=f"math did not finish exactly {expected} training jobs",
    )


def poll_jobs_quickly(dispatcher: Dispatcher) -> None:
    """Poll each queue in the training path quickly.

    Every batch needs samples and a job check before training, and the start of
    the last checkpoint's serving. Leaving any of these queues at its production
    interval adds a wait to each of the sequential jobs.
    """
    for worker in dispatcher.workers.snapshot():
        if isinstance(worker, (SamplesWorker, ServingWorker, TrainingCheckWorker, TrainingJobWorker)):
            worker.poll_seconds = 0.01


@pytest.mark.unit
def test_activate_requires_the_observed_head(tmp_path) -> None:
    initial = tmp_path / "initial"
    initial.mkdir()
    backend = InMemoryRepositoryBackend("math", directory=tmp_path / "repository")
    head = backend.register(Artifact.local(initial), metadata={})
    repository = Repository(backend, head, current_artifact=head, checkpoint_artifact=head)

    stale = SnapshotRef(revision="stale", parent_revision=None)
    advanced = SnapshotRef(revision="live:proc:w1:1", parent_revision=head.revision)
    with pytest.raises(ArtifactConflictError, match="active artifact moved"):
        repository.activate(advanced, expected=stale)

    assert repository.current_artifact == head

    repository.activate(advanced, expected=head)
    assert repository.current_artifact == advanced


@pytest.mark.unit
def test_concurrent_accepts_train_and_commit_exactly_once_per_batch(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    component = CountingComponent(tmp_path / "checkpoints")
    pairs_per_thread = 4
    thread_count = 4
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=live_objects(component),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            recipes=FixedRecipe(TestPolicyRecipe(max_artifact_lag=pairs_per_thread * thread_count)),
        ).start()
    ) as dispatcher:
        poll_jobs_quickly(dispatcher)
        base_artifact_id = dispatcher.lifecycle.registry.get_or_create("math").serving_artifact_id()

        def worker(seed: int) -> None:
            for offset in range(pairs_per_thread):
                index = seed * pairs_per_thread + offset
                dispatcher.records.accept_record(sft_inference(f"i{index}", base_artifact_id))
                dispatcher.records.accept_record(report(f"r{index}", f"i{index}"))

        errors = run_workers(thread_count, worker)

        assert errors == []
        total = pairs_per_thread * thread_count
        wait_for_jobs(dispatcher, total)
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        assert component.train_calls == total
        assert len({job.job_id for job in component.submitted}) == total
        assert scenario.trainer.state["jobs"] == []
        assert scenario.commit_number == COMMITS_PER_JOB * total
        # Each job published one saved checkpoint; the head is the last one.
        head = Path(scenario.repository.materialize(scenario.repository.require_current_artifact()).local_path)
        assert (head / "model.txt").read_text() == f"w{total}"


@pytest.mark.unit
def test_async_worker_serializes_slow_trainer_commits(tmp_path, monkeypatch) -> None:
    """A slow commit must not let another job commit the same pending result.

    Accepts can wake the training worker while it is committing pending result
    P. The worker must finish that trainer and version-chain commit before preparing
    another batch; otherwise P could be recorded as two commits.
    """
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    component = CountingComponent(tmp_path / "checkpoints")
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=live_objects(component),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            recipes=FixedRecipe(TestPolicyRecipe(max_artifact_lag=4)),
        ).start()
    ) as dispatcher:
        poll_jobs_quickly(dispatcher)
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        base_artifact_id = scenario.serving_artifact_id()
        original_prepare_commit = scenario.trainer.jobs.prepare_commit

        def slow_prepare_commit(result, correlation_metrics=None):
            time.sleep(0.05)
            return original_prepare_commit(result, correlation_metrics)

        monkeypatch.setattr(scenario.trainer.jobs, "prepare_commit", slow_prepare_commit)

        def worker(seed: int) -> None:
            dispatcher.records.accept_record(sft_inference(f"i{seed}", base_artifact_id))
            dispatcher.records.accept_record(report(f"r{seed}", f"i{seed}"))

        errors = run_workers(4, worker)

        assert errors == []
        wait_for_jobs(dispatcher, 4)
        assert component.train_calls == 4
        assert scenario.commit_number == COMMITS_PER_JOB * 4


@pytest.mark.unit
def test_concurrent_checkpoint_commits_form_one_linear_chain(tmp_path) -> None:
    with closing(
        assemble_dispatcher(
            backend_factory=InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        dispatcher.lifecycle.registry.get_or_create("chat")
        commits_per_thread = 3
        thread_count = 4

        def worker(seed: int) -> None:
            for offset in range(commits_per_thread):
                index = seed * commits_per_thread + offset
                candidate = tmp_path / f"candidate-{index}"
                candidate.mkdir()
                (candidate / "model.txt").write_text(f"v{index}")
                dispatcher.lifecycle.registry.get("chat").training_commits.commit(
                    TrainingCommit(state=None, artifact=Artifact.local(candidate))
                )

        errors = run_workers(thread_count, worker)

        assert errors == []
        total = commits_per_thread * thread_count
        scenario = dispatcher.lifecycle.registry.get_or_create("chat")
        assert scenario.commit_number == total

        backend = scenario.repository.backend
        assert backend.current() == scenario.repository.current_artifact
        # Walk the durable snapshot chain: every publish linked exactly one parent, so
        # the chain from the tip reaches the root snapshot in total + 1 hops, with no
        # forks or skipped links.
        node = backend.current()
        nodes = 0
        while True:
            nodes += 1
            if node.parent_revision is None:
                break
            node = backend.resolve_snapshot(node.parent_revision)
        assert nodes == total + 1


@pytest.mark.unit
def test_scenario_readers_and_served_models_do_not_race_unload_or_reload(tmp_path) -> None:
    from reef.control.operations import recipe_sets

    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        dispatcher.lifecycle.registry.get_or_create("chat")
        publisher = dispatcher.lifecycle.publisher
        assert publisher is not None
        stop = threading.Event()
        errors: list[BaseException] = []

        def reloader() -> None:
            try:
                while not stop.is_set():
                    dispatcher.lifecycle.registry.reload("chat")
            except BaseException as exc:
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(15):
                    publisher.desired("chat")
                    recipe_sets.set_trajectories(dispatcher, "chat", ["missing"], {})
                    current = dispatcher.lifecycle.registry.get_optional("chat")
                    if current is not None:
                        publisher.publish(current)
            except BaseException as exc:
                errors.append(exc)
            finally:
                stop.set()

        t1 = threading.Thread(target=reloader)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        t2.join(timeout=15)
        stop.set()
        t1.join(timeout=15)
        assert not t1.is_alive() and not t2.is_alive()
        assert errors == []
