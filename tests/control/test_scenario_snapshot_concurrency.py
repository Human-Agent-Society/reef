"""Snapshot readers stay live during evolution without observing partial publication."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event

import pytest

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactPublicationError
from reef.artifact.backend import DefaultStart
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.scenario import Scenario
from reef.core.errors import CommitPendingError
from reef.core.training_jobs import SavedCheckpoint
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.job_queue import JobQueueComponent
from reef.train.types.results import TrainingCommit
from tests.support.component_trainers import wait_for_job_check
from tests.support.coordination import memory_coordination
from tests.support.request_training import queue_request
from tests.support.runtime_stubs import StubTrainingComponent, live_objects


class _LocalJobs(StubTrainingComponent):
    """A training component whose ``n``-th job saves one checkpoint holding ``model.txt`` = ``step <n>``, with the
    metric ``score`` = ``n``. Its scenarios start from ``model.txt`` = ``initial``."""

    def __init__(self, artifact_dir: Path) -> None:
        super().__init__(artifact_dir, name="local", shares_scenarios=True)

    def stub_default_start(self) -> DefaultStart:
        return DefaultStart(files={"model.txt": "initial"})

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        step = len(self.submitted)
        assert self.checkpoint_root is not None
        path = self.checkpoint_root / str(step)
        path.mkdir(parents=True)
        (path / "model.txt").write_text(f"step {step}", encoding="utf-8")
        return (SavedCheckpoint(0, str(path), str(path), {"score": float(step)}),)


class _SubmissionHold:
    """Holds the trainer's cycle that submits a job, before the job enters the jobs queue (``JobQueueComponent.submit``).

    While ``block`` is true, the cycle sets ``started`` and waits for ``resume``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.block = False
        self.started = Event()
        self.resume = Event()
        submit = JobQueueComponent.submit

        def held(component: JobQueueComponent, job: TrainingJob) -> None:
            if self.block:
                self.started.set()
                assert self.resume.wait(10), "test did not release the cycle"
            submit(component, job)

        monkeypatch.setattr(JobQueueComponent, "submit", held)


@pytest.fixture
def submission_hold(monkeypatch):
    hold = _SubmissionHold(monkeypatch)
    yield hold
    hold.resume.set()


@pytest.fixture
def local_scenario(tmp_path):
    backend = _LocalJobs(tmp_path / "candidates")
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(backend),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        # Control's local training workers run no cycle: a woken worker would prepare and commit the same result as
        # the test.
        hold_local_cycles=True,
    ).start()
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    assert scenario is not None
    try:
        yield scenario, backend
    finally:
        dispatcher.close()


def _next_commit(scenario: Scenario) -> TrainingCommit:
    """The trainer's next commit, once it has one: a job's submission after the training service checked the job,
    or the news of the running job after the training worker reported it."""
    deadline = time.monotonic() + 10
    while (result := scenario.next_commit()) is None:
        assert time.monotonic() < deadline, "the trainer had no commit"
        time.sleep(0.01)
    return result


def _finish(scenario: Scenario) -> None:
    """Commit what is left of the running job, when one runs, up to its end."""
    while scenario.trainer.job_running:
        scenario.training_commits.commit(_next_commit(scenario))


def _prepare(scenario: Scenario) -> TrainingCommit:
    """Commit the end of the last job and the submission of the next one; the next job's checkpoint, which publishes
    its artifact, not committed yet."""
    _finish(scenario)
    queue_request(scenario)
    scenario.training_commits.commit(_next_commit(scenario))
    result = _next_commit(scenario)
    assert result.artifact is not None
    return result


def _model_text(artifact: Artifact) -> str:
    local_path = artifact.materialize().local_path
    assert local_path is not None
    return local_path.joinpath("model.txt").read_text(encoding="utf-8")


@pytest.mark.integration
def test_readers_see_a_complete_catalog_through_submission_activation_and_publication(
    local_scenario, submission_hold, monkeypatch
) -> None:
    scenario, _ = local_scenario
    initial_ref = scenario.repository.require_current_artifact()
    scenario.training_commits.commit(_prepare(scenario))
    _finish(scenario)
    current_ref = scenario.repository.require_current_artifact()
    expected_rows = scenario.artifact_catalog.artifact_rows()
    expected_selection = scenario.artifact_selection()
    queue_request(scenario)
    # The cycle that waits is the one that submits the job, so the job's check has its answer first.
    wait_for_job_check(scenario)
    submission_hold.block = True
    writer_started = Event()

    def write():
        writer_started.set()
        return scenario.artifact_changes.activate(scenario.repository.materialize(initial_ref).artifact_id)

    with ThreadPoolExecutor(max_workers=7) as executor:
        training = executor.submit(scenario.next_commit)
        try:
            assert submission_hold.started.wait(2), "the cycle did not start"
            writer = executor.submit(write)
            assert writer_started.wait(2), "writer did not start"
            # A queued writer must wait on the operation lock without first
            # taking the publication lock and starving the read-side callers.
            catalog = executor.submit(scenario.artifact_catalog.artifact_rows)
            selection = executor.submit(scenario.artifact_selection)

            assert catalog.result(timeout=2) == expected_rows
            assert selection.result(timeout=2) == expected_selection
            assert next(row for row in expected_rows if row["active"])["metrics"]["score"] == 1.0
            with pytest.raises(TimeoutError):
                writer.result(timeout=0.1)
            assert not training.done()
        finally:
            submission_hold.resume.set()

        result = training.result(timeout=2)
        assert result.metrics["training_job"]["event"] == "submitted"
        # The submission waits for its commit, so the activation is refused.
        with pytest.raises(CommitPendingError, match="waits for its commit"):
            writer.result(timeout=2)
        assert scenario.repository.require_current_artifact() == current_ref
        assert scenario.commit_number == 3
    # Finish that same submission and its checkpoint. Readers now wait only during durable publication.
    scenario.training_commits.commit(result)
    scenario.training_commits.commit(_next_commit(scenario))
    second = scenario.repository.require_current_artifact()
    assert scenario.commit_number == 5
    with monkeypatch.context() as patch:
        check_publication(scenario, patch, initial_ref, second, None)
    assert scenario.repository.require_current_artifact() == initial_ref
    assert scenario.repository.require_checkpoint_artifact() == second
    third = _prepare(scenario)
    assert scenario.commit_number == 8
    with monkeypatch.context() as patch:
        check_publication(scenario, patch, initial_ref, second, third)
    _finish(scenario)
    assert [record.commit_number for record in scenario.store.history()] == list(range(1, 11))
    assert scenario.repository.require_current_artifact() == scenario.repository.require_checkpoint_artifact()


def check_publication(scenario, monkeypatch, initial_ref, second, result):
    committing = result is not None
    previous_ref = scenario.repository.require_current_artifact()
    before = scenario.commit_number
    publication_started = Event()
    resume_publication = Event()

    assert scenario.store.durable
    assert isinstance(scenario.store, CommitHistoryScenarioStore)
    journal = scenario.store.commit_history
    assert journal is not None
    original = journal.append

    def block_publication(value):
        publication_started.set()
        assert resume_publication.wait(10), "test did not release publication"
        return original(value)

    monkeypatch.setattr(journal, "append", block_publication)
    readers_started = [Event() for _ in range(2)]

    def read_catalog():
        readers_started[0].set()
        return scenario.artifact_catalog.artifact_rows()

    def read_selection():
        readers_started[1].set()
        return scenario.artifact_selection()

    with ThreadPoolExecutor(max_workers=5) as executor:
        writer = (
            executor.submit(scenario.training_commits.commit, result)
            if committing
            else executor.submit(
                scenario.artifact_changes.activate, scenario.repository.materialize(initial_ref).artifact_id
            )
        )
        try:
            assert publication_started.wait(2), "publication did not start"
            # The head stays put until the journal commits, and publication reads wait for it.
            assert scenario.repository.require_current_artifact() == previous_ref
            assert scenario.commit_number == before
            readers = [executor.submit(read) for read in (read_catalog, read_selection)]
            for started in readers_started:
                assert started.wait(2), "reader did not start"
            for reader in readers:
                with pytest.raises(TimeoutError):
                    reader.result(timeout=0.1)
        finally:
            resume_publication.set()

        writer.result(timeout=2)
        catalog, selection = [reader.result(timeout=2) for reader in readers]

    current_ref = scenario.repository.require_current_artifact()
    assert scenario.commit_number == before + 1
    # The catalog marks exactly one active artifact; an activation adds no row.
    [active] = [row for row in catalog if row["active"]]
    assert active["snapshot"].revision == current_ref.revision
    assert active["operation"] == ("training" if committing else "creation")
    assert (active.get("metrics") or {}).get("score") == (3.0 if committing else None)
    assert selection == scenario.artifact_selection(current_ref)
    assert _model_text(scenario.repository.materialize(current_ref)) == ("step 3" if committing else "initial")
    assert next(row for row in catalog if row["snapshot"] == second)["metrics"]["score"] == 2.0
    assert catalog == scenario.artifact_catalog.artifact_rows()
    assert len(catalog) == (4 if committing else 3)


def test_pointer_failure_is_reported_and_repaired_before_next_commit(local_scenario, monkeypatch):
    scenario, _ = local_scenario
    backend = scenario.repository.backend
    first = _prepare(scenario)

    def unavailable(*args, **kwargs):
        raise ArtifactPublicationError("storage unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "commit_snapshot", unavailable)
        scenario.training_commits.commit(first)
        committed = scenario.repository.require_current_artifact()
        # The job's submission, then its checkpoint.
        assert scenario.commit_number == 2
        assert scenario.repository.checkpoint_artifact == committed
        assert scenario.commits.commit_status["artifact_head_sync"] == {
            "state": "pending",
            "error": "storage unavailable",
        }
        # The job's end is the next commit: it repairs the committed parent first, which fails.
        ended = _next_commit(scenario)
        assert ended.artifact is None

        def unexpected_publish(*args, **kwargs):
            pytest.fail("a commit must not publish while its committed parent is unsynchronized")

        patch.setattr(backend, "publish", unexpected_publish)
        with pytest.raises(ArtifactPublicationError, match="storage unavailable"):
            scenario.training_commits.commit(ended)
        assert scenario.commit_number == 2
        assert len(scenario.store.history()) == 2
        assert scenario.repository.require_current_artifact() == committed

    # Retry the same prepared commit after storage recovers; the committed
    # parent is repaired first, and the commit advances exactly once.
    scenario.training_commits.commit(ended)
    assert scenario.commit_number == 3
    assert len(scenario.store.history()) == 3
    assert scenario.repository.checkpoint_artifact == backend.current()
    assert scenario.commits.commit_status["artifact_head_sync"] == {
        "state": "synchronized",
        "error": None,
    }


def test_a_commit_stops_when_the_backend_head_moved_from_outside_reef(local_scenario, tmp_path):
    scenario, _ = local_scenario
    backend = scenario.repository.backend
    scenario.training_commits.commit(_prepare(scenario))
    committed = scenario.repository.require_checkpoint_artifact()
    assert backend.current() == committed
    foreign_path = tmp_path / "foreign"
    foreign_path.mkdir()
    (foreign_path / "model.txt").write_text("another writer")
    # A writer outside Reef moves the head, so no process of Reef learns of it.
    foreign = backend.publish(Artifact.local(foreign_path), expected_parent=committed)
    ended = _next_commit(scenario)
    assert ended.artifact is None
    with pytest.raises(ArtifactConflictError):
        scenario.training_commits.commit(ended)
    assert scenario.commit_number == 2
    assert len(scenario.store.history()) == 2
    assert scenario.commits.commit_status["artifact_head_sync"]["state"] == "conflict"
    assert backend.current() == foreign


def test_a_retried_commit_reads_the_backend_head_again(local_scenario, monkeypatch, tmp_path):
    scenario, _ = local_scenario
    backend = scenario.repository.backend
    first = _prepare(scenario)
    jobs = type(scenario.trainer.jobs)
    settle_commit = jobs.settle_commit

    def stopped(*args, **kwargs):
        raise RuntimeError("the process stopped")

    # The first attempt records the checkpoint and moves the head, and then stops.
    with monkeypatch.context() as patch:
        patch.setattr(jobs, "settle_commit", stopped)
        with pytest.raises(RuntimeError, match="the process stopped"):
            scenario.training_commits.commit(first)
    committed = scenario.repository.require_checkpoint_artifact()
    assert backend.current() == committed
    assert scenario.commits.commit_status["artifact_head_sync"]["state"] == "synchronized"
    foreign_path = tmp_path / "foreign"
    foreign_path.mkdir()
    (foreign_path / "model.txt").write_text("another writer")
    # A writer outside Reef moves the head before the retry.
    foreign = backend.publish(Artifact.local(foreign_path), expected_parent=committed)
    monkeypatch.setattr(jobs, "settle_commit", settle_commit)
    scenario.training_commits.commit(first)
    assert scenario.commit_number == 2
    assert scenario.commits.commit_status["artifact_head_sync"]["state"] == "conflict"
    assert backend.current() == foreign


def test_pointer_conflict_preserves_the_commit_and_activation_leaves_the_backend_head(
    local_scenario, monkeypatch, tmp_path
):
    scenario, _ = local_scenario
    backend = scenario.repository.backend
    initial = scenario.repository.require_current_artifact()
    first = _prepare(scenario)
    foreign_path = tmp_path / "foreign"
    foreign_path.mkdir()
    (foreign_path / "model.txt").write_text("another writer")
    commit_snapshot = backend.commit_snapshot
    unrelated = None

    def competing_writer(ref, *, expected_parent):
        nonlocal unrelated
        unrelated = backend.publish(Artifact.local(foreign_path), expected_parent=expected_parent)
        commit_snapshot(ref, expected_parent=expected_parent)

    with monkeypatch.context() as patch:
        patch.setattr(backend, "commit_snapshot", competing_writer)
        scenario.training_commits.commit(first)
    assert scenario.commit_number == 2
    assert scenario.commits.commit_status["artifact_head_sync"]["state"] == "conflict"
    assert backend.current() == unrelated
    # An activation writes to the commit history only: the conflicted backend head stays as it is.
    assert (
        scenario.artifact_changes.activate(scenario.repository.materialize(initial).artifact_id).artifact_id
        == scenario.repository.materialize(initial).artifact_id
    )
    assert scenario.repository.require_current_artifact() == initial
    assert scenario.commit_number == 3
    assert backend.current() == unrelated
    assert scenario.commits.commit_status["artifact_head_sync"]["state"] == "conflict"


def test_activation_does_no_storage_io(local_scenario, monkeypatch):
    scenario, _ = local_scenario
    initial = scenario.repository.require_current_artifact()
    scenario.training_commits.commit(_prepare(scenario))
    backend = scenario.repository.backend
    tip = backend.current()

    def unavailable(*args, **kwargs):
        raise ArtifactPublicationError("storage unavailable")

    with monkeypatch.context() as patch:
        for method in ("commit_snapshot", "publish", "register"):
            patch.setattr(backend, method, unavailable)
        activated = scenario.artifact_changes.activate(scenario.repository.materialize(initial).artifact_id)
    assert activated.artifact_id == scenario.repository.materialize(initial).artifact_id
    assert scenario.commit_number == 3
    assert scenario.store.history()[-1].operation == "activate"
    assert scenario.repository.require_current_artifact() == initial
    # The chain tip stays the parent of the next publication, and the backend head never moves backward.
    assert scenario.repository.checkpoint_artifact == tip
    assert backend.current() == tip
    assert scenario.commits.commit_status["artifact_head_sync"] == {
        "state": "synchronized",
        "error": None,
    }
    scenario.training_commits.commit(_prepare(scenario))
    assert scenario.repository.require_current_artifact().parent_revision == tip.revision


def test_committed_record_retry_reports_pointer_failure_without_repeating_step(local_scenario, monkeypatch):
    scenario, _ = local_scenario
    result = _prepare(scenario)
    append_commit = scenario.store.append_commit

    def lose_ack(**keywords):
        append_commit(**keywords)
        raise OSError("commit acknowledgment lost")

    with monkeypatch.context() as patch:
        patch.setattr(scenario.store, "append_commit", lose_ack)
        with pytest.raises(OSError, match="acknowledgment lost"):
            scenario.training_commits.commit(result)
    committed = scenario.store.history()[-1]

    def unavailable(*args, **kwargs):
        raise ArtifactPublicationError("storage unavailable")

    monkeypatch.setattr(scenario.repository.backend, "commit_snapshot", unavailable)
    scenario.training_commits.commit(result)
    assert scenario.commit_number == 2
    assert len(scenario.store.history()) == 2
    assert scenario.trainer.state == result.state
    assert scenario.repository.require_current_artifact() == committed.snapshot
    assert scenario.repository.checkpoint_artifact == committed.snapshot
    assert scenario.commits.commit_status["artifact_head_sync"] == {
        "state": "pending",
        "error": "storage unavailable",
    }


@pytest.mark.integration
def test_published_checkpoint_survives_flush_and_discard_failures_without_a_duplicate_commit(
    local_scenario, monkeypatch, caplog
) -> None:
    scenario, _ = local_scenario
    backend = scenario.repository.backend
    first = _prepare(scenario)
    message = "failed to flush local repository"
    real_commit_snapshot = backend.commit_snapshot
    flush_pending = False
    ensure_calls = []

    def fail_flush(ref, *, expected_parent):
        nonlocal flush_pending
        # Move the head before failing the flush to exercise the head == checkpoint path on retry.
        real_commit_snapshot(ref, expected_parent=expected_parent)
        flush_pending = True
        raise OSError(message)

    def ensure_durable(ref):
        ensure_calls.append(ref)
        if flush_pending:
            raise OSError(message)

    assert first.artifact is not None and first.artifact.content is not None
    content = first.artifact.content

    def fail_discard(*args, **kwargs):
        raise OSError("failed to flush content discard")

    with (
        monkeypatch.context() as patch,
        caplog.at_level(logging.WARNING, logger="reef.control.scenario.training_commits"),
    ):
        patch.setattr(backend.contents, "discard", fail_discard)
        patch.setattr(backend, "commit_snapshot", fail_flush)
        patch.setattr(backend, "ensure_durable", ensure_durable)
        scenario.training_commits.commit(first)
        assert f"could not discard the stored content {content}" in caplog.text
        committed = scenario.repository.require_current_artifact()
        # The head already moved to committed, while finish_commit settles the trainer despite the flush OSError.
        assert backend.current() == committed
        assert scenario.commit_number == 2
        assert scenario.trainer.state == first.state
        assert scenario.repository.checkpoint_artifact == committed
        assert scenario.commits.commit_status["artifact_head_sync"] == {
            "state": "pending",
            "error": message,
        }

        ensure_calls.clear()
        ended = _next_commit(scenario)
        assert ended.artifact is None
        message = "failed to flush local repository on retry"

        def unexpected_publish(*args, **kwargs):
            pytest.fail("a commit must not publish while its committed parent is unsynchronized")

        patch.setattr(backend, "publish", unexpected_publish)
        with pytest.raises(OSError, match=message):
            scenario.training_commits.commit(ended)
        assert ensure_calls == [committed]
        assert scenario.commit_number == 2
        assert len(scenario.store.history()) == 2
        assert scenario.repository.require_current_artifact() == committed
        assert scenario.commits.commit_status["artifact_head_sync"] == {
            "state": "pending",
            "error": message,
        }

        flush_pending = False
        scenario.training_commits.commit(ended)
        assert ensure_calls == [committed, committed]
    assert scenario.commit_number == 3
    assert len(scenario.store.history()) == 3
    assert scenario.repository.checkpoint_artifact == backend.current()
    assert scenario.commits.commit_status["artifact_head_sync"] == {
        "state": "synchronized",
        "error": None,
    }
    assert _model_text(scenario.repository.materialize(committed)) == "step 1"
    scenario.training_commits.commit(_prepare(scenario))
    _finish(scenario)
    records = scenario.store.history()
    assert len(records) == scenario.commit_number == 6
    second = scenario.repository.require_current_artifact()
    assert second.parent_revision == committed.revision
    assert [record.snapshot for record in records if record.checkpoint] == [committed, second]
    assert _model_text(scenario.repository.materialize(second)) == "step 2"
