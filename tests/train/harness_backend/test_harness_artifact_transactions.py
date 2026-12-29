"""Published harnesses remain staged until their scenario journal commits."""

import copy
from pathlib import Path

import pytest
from tests.support.coordination import memory_coordination
from tests.support.git_lfs import fake_git_lfs
from tests.support.harness_jobs import changed_rules, harness_jobs, rebuilt_live
from tests.support.harness_service import checkpoint_result, create_harness_scenario, file_request

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactPublicationError
from reef.artifact.backend import ArtifactBackend
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.harness.tree.tree import TreePatch
from reef.storage.scenario.commit_history import CommitHistoryScenarioStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

__all__ = ["fake_git_lfs"]


#: The backends of a test whose fault leaves the remote head behind the journal or in conflict with it: Git moves that
#: head with its own conditional push. A Git case starts hundreds of processes, so the other tests use memory alone.
MEMORY_AND_GIT = pytest.mark.parametrize("publication_case", ["memory", "git"], indirect=True)


@pytest.fixture(params=["memory"])
def publication_case(tmp_path, request):
    # The method proposes one tree, whose rules score higher. ``steps`` holds the step of each of its runs.
    steps = []

    def improve(workspace, services):
        steps.append(workspace.step)
        return TreePatch(changed_rules("marker rules\n"))

    jobs, live = harness_jobs(tmp_path, improve, evaluation={"policy": "compare", "statistic": "mean"})
    memory = InMemoryRepositoryBackend.factory(directory=tmp_path / "memory")

    if request.param == "git":
        # The commit protocol, not Git LFS, is under test here; tests/artifact covers real LFS.
        request.getfixturevalue("fake_git_lfs")

    def factory():
        if request.param == "memory":
            return memory
        return GitLFSRepositoryBackend.factory(
            tmp_path / "artifacts.git",
            work_dir=tmp_path / "work",
            cache_dir=tmp_path / "cache",
        )

    return jobs, live, factory, steps, tmp_path / "records"


def commit_dispatcher(repository: ArtifactBackend, live: LiveObjects, records: Path | None) -> Dispatcher:
    """A dispatcher over ``repository`` and ``live`` whose commits only the test makes, with its journal in ``records``,
    or without a journal when None."""
    return assemble_dispatcher(
        repository,
        live=live,
        scenario_storage=SQLiteScenarioStorage(records),
        hold_local_cycles=True,
        coordination=memory_coordination(),
    ).start()


@pytest.mark.parametrize(
    ("publication_case", "recovery"),
    [("memory", "retry"), ("memory", "restart"), ("git", "retry")],
    indirect=["publication_case"],
)
def test_failed_selected_commit_never_serves_or_recovers_staged_artifact(publication_case, monkeypatch, recovery):
    jobs, live, factory, steps, records = publication_case
    dispatcher = commit_dispatcher(factory(), live, records)
    try:
        scenario = create_harness_scenario(dispatcher, "selected-commit")
        head = scenario.repository.require_current_artifact()
        file_request(scenario, jobs, "1")
        result = checkpoint_result(scenario)
        # The state after the job's submission, which the failed checkpoint commit keeps.
        previous = copy.deepcopy(scenario.trainer.state)
        assert result.artifact is not None and len(steps) == 1
        assert isinstance(scenario.store, CommitHistoryScenarioStore)
        journal = scenario.store.commit_history
        assert journal is not None
        append = journal.append

        def fail(record):
            assert scenario.repository.require_current_artifact() == head
            assert scenario.repository.backend.current() == head
            raise RuntimeError("journal unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(journal, "append", fail)
            with pytest.raises(RuntimeError, match="journal unavailable"):
                scenario.training_commits.commit(result)
        assert scenario.trainer.state == previous
        assert scenario.repository.require_current_artifact() == scenario.repository.backend.current() == head
        assert len(scenario.store.history()) == 1
        if recovery == "retry":

            def durable_append(record):
                assert scenario.repository.require_current_artifact() == scenario.repository.backend.current() == head
                return append(record)

            monkeypatch.setattr(journal, "append", durable_append)
            scenario.training_commits.commit(result)
            assert scenario.commit_number == 2
            assert scenario.trainer.state == result.state
            assert scenario.repository.require_current_artifact() == scenario.repository.backend.current() != head
            assert len(scenario.store.history()) == 2
    finally:
        dispatcher.close()
    # Each process makes its own harness component, as each service process does.
    restarted = commit_dispatcher(factory(), rebuilt_live(live, jobs.settings), records)
    try:
        scenario = restarted.lifecycle.registry.get_or_create("selected-commit")
        assert scenario.trainer.state == (result.state if recovery == "retry" else previous)
        assert scenario.commit_number == (2 if recovery == "retry" else 1)
        assert scenario.repository.require_current_artifact() == scenario.repository.backend.current()
        assert len(steps) == 1
    finally:
        restarted.close()


@MEMORY_AND_GIT
def test_restart_repairs_artifact_head_from_successful_journal_commit(publication_case, monkeypatch):
    jobs, live, factory, steps, records = publication_case
    dispatcher = commit_dispatcher(factory(), live, records)
    try:
        scenario = create_harness_scenario(dispatcher, "stale-artifact-head")
        old_head = scenario.repository.require_current_artifact()
        file_request(scenario, jobs, "1")
        result = checkpoint_result(scenario)

        def unavailable(*args, **kwargs):
            raise ArtifactPublicationError("backend pointer unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(scenario.repository.backend, "commit_snapshot", unavailable)
            scenario.training_commits.commit(result)
        assert scenario.commit_number == 2 and scenario.trainer.state == result.state
        committed_head = scenario.repository.require_current_artifact()
        assert committed_head != old_head
        assert scenario.repository.backend.current() == old_head
        assert scenario.repository.checkpoint_artifact == committed_head
        sync = scenario.commits.commit_status["artifact_head_sync"]
        assert sync == {
            "state": "pending",
            "error": "backend pointer unavailable",
        }
        assert dispatcher.training_status.build()["scenarios"]["stale-artifact-head"]["artifact_head_sync"] == sync
        assert scenario.store.history()[-1].snapshot == committed_head
    finally:
        dispatcher.close()
    # Each process makes its own harness component, as each service process does.
    restarted = commit_dispatcher(factory(), rebuilt_live(live, jobs.settings), records)
    try:
        scenario = restarted.lifecycle.registry.get_or_create("stale-artifact-head")
        assert scenario.commit_number == 2 and scenario.trainer.state == result.state
        assert (
            scenario.repository.require_current_artifact() == scenario.repository.backend.current() == committed_head
        )
        assert len(scenario.store.history()) == 2 and len(steps) == 1
    finally:
        restarted.close()


def test_without_a_journal_the_backend_publication_remains_the_commit(publication_case, monkeypatch):
    jobs, live, factory, _, _ = publication_case
    dispatcher = commit_dispatcher(factory(), live, None)
    try:
        scenario = create_harness_scenario(dispatcher, "no-journal")
        head = scenario.repository.require_current_artifact()

        def unexpected(*args, **kwargs):
            pytest.fail("a non-journaled publication must commit its backend head directly")

        monkeypatch.setattr(scenario.repository.backend, "commit_snapshot", unexpected)
        file_request(scenario, jobs, "1")
        result = checkpoint_result(scenario)
        scenario.training_commits.commit(result)

        assert not scenario.store.durable
        assert scenario.trainer.state == result.state
        assert scenario.repository.require_current_artifact() == scenario.repository.backend.current() != head
        assert scenario.repository.checkpoint_artifact == scenario.repository.require_current_artifact()
        assert scenario.commits.commit_status["artifact_head_sync"] == {
            "state": "synchronized",
            "error": None,
        }
    finally:
        dispatcher.close()


def test_lost_journal_ack_retries_the_committed_snapshot_without_evaluating_again(publication_case, monkeypatch):
    jobs, live, factory, steps, records = publication_case
    dispatcher = commit_dispatcher(factory(), live, records)
    try:
        scenario = create_harness_scenario(dispatcher, "lost-journal-ack")
        file_request(scenario, jobs, "1")
        result = checkpoint_result(scenario)
        append_commit = scenario.store.append_commit

        def lose_ack(**keywords):
            append_commit(**keywords)
            raise OSError("journal acknowledgment lost")

        with monkeypatch.context() as patch:
            patch.setattr(scenario.store, "append_commit", lose_ack)
            with pytest.raises(OSError, match="acknowledgment lost"):
                scenario.training_commits.commit(result)
        committed = scenario.store.history()[-1]
        scenario.training_commits.commit(result)

        assert scenario.commit_number == 2 and len(steps) == 1
        assert scenario.repository.require_current_artifact() == committed.snapshot
        assert scenario.repository.materialize(committed.snapshot).local_path.is_dir()
        assert len(scenario.store.history()) == 2
    finally:
        dispatcher.close()


@MEMORY_AND_GIT
def test_postcommit_conflict_keeps_durable_step_and_rejects_unrelated_head(publication_case, monkeypatch):
    jobs, live, factory, steps, records = publication_case
    dispatcher = commit_dispatcher(factory(), live, records)
    try:
        scenario = create_harness_scenario(dispatcher, "postcommit-head-conflict")
        backend = scenario.repository.backend
        old_head = backend.current()
        competing_path = records.parent / "competing-artifact"
        competing_path.mkdir()
        (competing_path / "foreign.txt").write_text("another writer's artifact")
        metadata = dict(backend.metadata())
        # This writer publishes new bytes, so it cannot carry the root's component IDs.
        metadata.pop("components", None)
        competing = Artifact.local(competing_path, metadata=metadata)
        commit_snapshot = backend.commit_snapshot
        unrelated = None

        def conflict_after_journal(ref, *, expected_parent):
            nonlocal unrelated
            assert scenario.store.history()[-1].snapshot == ref
            unrelated = backend.publish(competing, expected_parent=expected_parent)
            return commit_snapshot(ref, expected_parent=expected_parent)

        file_request(scenario, jobs, "1")
        result = checkpoint_result(scenario)
        with monkeypatch.context() as patch:
            patch.setattr(backend, "commit_snapshot", conflict_after_journal)
            scenario.training_commits.commit(result)

        committed = scenario.store.history()[-1]
        assert scenario.commit_number == committed.commit_number == 2
        assert scenario.trainer.state == committed.algorithm_state == result.state
        assert scenario.repository.require_current_artifact() == committed.snapshot
        assert backend.current() == unrelated, scenario.commits.commit_status
        assert scenario.commits.commit_status["artifact_head_sync"]["state"] == "conflict"
        assert scenario.repository.checkpoint_artifact == committed.snapshot
        assert unrelated not in (old_head, committed.snapshot)
        with pytest.raises(ArtifactConflictError):
            scenario.repository.synchronize_checkpoint()
        assert backend.current() == unrelated and len(scenario.store.history()) == 2
    finally:
        dispatcher.close()

    # Each process makes its own harness component, as each service process does.
    restarted = commit_dispatcher(factory(), rebuilt_live(live, jobs.settings), records)
    try:
        with pytest.raises(ArtifactConflictError):
            restarted.lifecycle.registry.get_or_create("postcommit-head-conflict")
        assert len(steps) == 1
    finally:
        restarted.close()
