"""Concurrency protocol tests for scenario commits (issue #78, phase 1).

The version pointer (serving head + commit_number) must move under one
concurrency protocol: per-scenario latches serialize the commit flow, and
every serving-head move is fenced with the head the writer observed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactConflictError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations import recipe_sets
from reef.control.workers.serving import ServingWorker
from reef.core.snapshot import SnapshotRef
from reef.core.training_jobs import SavedCheckpoint
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from reef.train.types.results import TrainingCommit
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.request_training import file_request, trained_sessions
from tests.support.runtime_stubs import StubTrainingComponent, live_objects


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


def run_workers(thread_count: int, worker: Callable[[int], None]) -> None:
    """Run ``worker(seed)`` in ``thread_count`` threads that start together; raise the first error of a worker."""
    ready = threading.Barrier(thread_count)

    def run(seed: int) -> None:
        ready.wait(timeout=30)
        worker(seed)

    with ThreadPoolExecutor(max_workers=thread_count) as executor:
        tuple(executor.map(run, range(thread_count)))


#: The commits of one request: the job's submission, its one checkpoint and its end.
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

    Every request needs a job check before training, and the start of
    the last checkpoint's serving. Leaving any of these queues at its production
    interval adds a wait to each of the sequential jobs.
    """
    for worker in dispatcher.workers.snapshot():
        if isinstance(worker, (ServingWorker, TrainingCheckWorker, TrainingJobWorker)):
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
def test_concurrent_requests_train_and_commit_exactly_once_each(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    component = CountingComponent(tmp_path / "checkpoints")
    requests_per_thread = 2
    thread_count = 4
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=live_objects(component),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        poll_jobs_quickly(dispatcher)
        dispatcher.lifecycle.registry.get_or_create("math")

        def worker(seed: int) -> None:
            for offset in range(requests_per_thread):
                # Accepts race with commits.
                file_request(dispatcher, "math", f"t{seed * requests_per_thread + offset}")

        run_workers(thread_count, worker)

        total = requests_per_thread * thread_count
        wait_for_jobs(dispatcher, total)
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        assert component.train_calls == total
        assert len({job.job_id for job in component.submitted}) == total
        assert sorted(session for job in component.submitted for session in trained_sessions(job)) == [
            f"t{index}" for index in range(total)
        ]
        assert scenario.trainer.state["jobs"] == []
        assert scenario.commit_number == COMMITS_PER_JOB * total
        # Each job published one saved checkpoint; the head is the last one.
        head = Path(scenario.repository.materialize(scenario.repository.require_current_artifact()).local_path)
        assert (head / "model.txt").read_text() == f"w{total}"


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

        run_workers(thread_count, worker)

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


# Fixes: a4518b4ce
@pytest.mark.unit
@settings(max_examples=3, deadline=None)
@given(st.lists(st.permutations(("desired", "sets", "publish")), min_size=1, max_size=5))
@example([("desired", "sets", "publish")] * 15)
def test_scenario_readers_and_served_models_do_not_race_unload_or_reload(orders) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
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
                    for order in orders:
                        for action in order:
                            if action == "desired":
                                publisher.desired("chat")
                            elif action == "sets":
                                recipe_sets.set_trajectories(dispatcher, "chat", ["missing"], {})
                            else:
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


def publication_dispatcher(root):
    return assemble_dispatcher(
        backend_factory=InMemoryRepositoryBackend.factory(directory=root / "repository"),
        live=live_objects(),
        local_artifact_dir=root / "staged",
        scenario_storage=SQLiteScenarioStorage(directory=root / "records"),
        coordination=memory_coordination(),
    ).start()


def weight_commit(root):
    path = root / "candidate"
    path.mkdir()
    (path / "model.txt").write_text("candidate")
    return TrainingCommit(state=None, artifact=Artifact.local(path))


@pytest.mark.integration
@settings(max_examples=4, deadline=None)
@given(unavailable=st.integers(0, 3))
def test_an_activation_with_a_lost_reply_does_not_block_the_next_operation(unavailable):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        with closing(publication_dispatcher(root)) as dispatcher:
            scenario = dispatcher.lifecycle.registry.get_or_create("demo")
            seed = scenario.serving_artifact_id()
            scenario.training_commits.commit(weight_commit(root))
            active = scenario.serving_artifact_id()
            assert active != seed
            append = scenario.commits.append

            def lost(record):
                append(record)
                raise ConnectionError("reply lost")

            registry = dispatcher.lifecycle.registry
            with registry.lock_for("demo"):
                with patch.object(scenario.commits, "append", side_effect=lost), pytest.raises(ConnectionError):
                    dispatcher.serving.activate("demo", seed)
                with patch.object(registry.factory, "load_or_create", side_effect=ConnectionError("still down")):
                    for _ in range(unavailable):
                        with pytest.raises(ConnectionError):
                            dispatcher.serving.activate("demo", active)
                dispatcher.serving.activate("demo", active)
            current = dispatcher.lifecycle.registry.require("demo")
            assert current.commit_number == current.store.history()[-1].commit_number
            assert current.serving_artifact_id() == active


@pytest.mark.integration
@settings(max_examples=8, deadline=None)
@given(first=st.sampled_from(("publisher", "list", "status", "get_or_create")), committed=st.booleans())
def test_first_reader_after_a_lost_reply_recovers_the_serialized_selection(first, committed):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        with closing(publication_dispatcher(root)) as dispatcher:
            registry = dispatcher.lifecycle.registry
            publisher = dispatcher.lifecycle.publisher
            assert publisher is not None
            # Keep the background publisher from running before the chosen reader.
            with registry.lock_for("demo"):
                scenario = registry.get_or_create("demo")
                seed = scenario.serving_artifact_id()
                scenario.training_commits.commit(weight_commit(root))
                previous = scenario.serving_artifact_id()
                assert previous != seed
                publisher.publish(scenario)
                requests = publisher.coordination.serving_requests
                active = requests.current_request("demo")
                assert active.payload["artifact_id"] == previous
                before = scenario.store.history()
                append = scenario.commits.append

                def lost(record):
                    if committed:
                        append(record)
                    raise ConnectionError("reply lost")

                with patch.object(scenario.commits, "append", side_effect=lost), pytest.raises(ConnectionError):
                    dispatcher.serving.activate("demo", seed)
                expected = seed if committed else previous
                # A concurrent snapshot read can see the old history before COMMIT finishes.
                # Recovering through the store's writer lock sees the final outcome.
                with patch.object(scenario.store, "history", return_value=before):
                    if first == "list":
                        assert dispatcher.scenarios.list()[0]["components"] == {"weights": expected}
                    elif first == "status":
                        status = dispatcher.training_status.scenario_status("demo")
                        assert status["artifacts"]["weights"]["active"] == expected
                    elif first == "get_or_create":
                        assert registry.get_or_create("demo").artifact_selection().components["weights"] == expected
                    publisher.publish_in_round(scenario, None, active)
                request = requests.current_request("demo")
                assert request.payload["artifact_id"] == expected
                assert request.payload["selection"] == {"weights": expected}
                current = registry.get("demo")
                assert not current.commits.operation_unsettled
                assert current.commit_number == current.store.history()[-1].commit_number == 1 + int(committed)


@pytest.mark.integration
@pytest.mark.parametrize("inside_copy", [False, True])
def test_an_artifact_push_allows_readers_to_observe_only_the_previous_commit(tmp_path, monkeypatch, inside_copy):
    with closing(publication_dispatcher(tmp_path)) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("demo")
        previous = scenario.artifact_selection()
        repository = scenario.repository
        storage = repository.backend._storage
        publish = storage.copy_artifact if inside_copy else repository.publish
        entered, release = threading.Event(), threading.Event()

        def slow_publish(*args, **kwargs):
            entered.set()
            assert release.wait(timeout=10)
            return publish(*args, **kwargs)

        if inside_copy:
            monkeypatch.setattr(storage, "copy_artifact", slow_publish)
        else:
            monkeypatch.setattr(repository, "publish", slow_publish)
        with ThreadPoolExecutor(2) as pool:
            work = pool.submit(scenario.training_commits.commit, weight_commit(tmp_path))
            try:
                assert entered.wait(timeout=5)
                assert pool.submit(scenario.artifact_selection).result(timeout=2) == previous
                rows = pool.submit(dispatcher.scenarios.list).result(timeout=2)
                assert rows[0]["components"] == previous.artifact_ids
                status = pool.submit(dispatcher.training_status.build).result(timeout=2)
                demo = status["scenarios"]["demo"]
                assert demo["commit_number"] == 0
                assert demo["artifacts"]["weights"]["active"] == previous.components["weights"]
            finally:
                release.set()
            work.result(timeout=5)
        assert scenario.artifact_selection() != previous


@pytest.mark.integration
@settings(deadline=None)
@given(stage=st.sampled_from(["before_write", "before_commit", "after_commit"]))
@example(stage="before_write")
def test_a_refusal_before_the_commit_boundary_keeps_the_live_scenario(stage):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        with closing(publication_dispatcher(root)) as dispatcher:
            registry = dispatcher.lifecycle.registry
            with registry.lock_for("demo"):
                scenario = registry.get_or_create("demo")
                seed = scenario.serving_artifact_id()
                scenario.training_commits.commit(weight_commit(root))
                previous = scenario.serving_artifact_id()
                assert previous != seed
                append = scenario.store.append_commit

                def interrupted(*args, **kwargs):
                    if stage == "after_commit":
                        append(*args, **kwargs)
                    raise ConnectionError("interrupted")

                owner, method = (
                    (scenario.commits, "append") if stage == "before_write" else (scenario.store, "append_commit")
                )
                with patch.object(owner, method, side_effect=interrupted), pytest.raises(ConnectionError):
                    dispatcher.serving.activate("demo", seed)
                current = registry.get_or_create("demo")
                if stage == "before_write":
                    assert current is scenario
                assert current.serving_artifact_id() == (seed if stage == "after_commit" else previous)
                assert (
                    current.commit_number == current.store.history()[-1].commit_number == 1 + (stage == "after_commit")
                )
