"""A scenario's committed snapshots as files: the head a harness backend builds on, and a snapshot by id.

The scenarios are real: a dispatcher over a pi harness, whose scenario starts
from the seed and trains on requests, steps committed through the scenario, and
activations and training starts through the dispatcher.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactNotFoundError
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import ScenarioArtifactFiles
from reef.harness.tree.tree import TreePatch
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.job_values import ArtifactTextFiles
from tests.support.harness_jobs import COMPONENT, PI_SEED, HarnessJobs, changed_rules, harness_jobs
from tests.support.harness_service import create_harness_scenario, harness_dispatcher, run_step

MARKER = TreePatch(changed_rules("marker rules\n"))
MARKED = PI_SEED.apply(MARKER)


def harness_scenario(
    tmp_path: Path, method, *, durable: bool = True, activation: dict[str, object] | None = None, **fields
) -> tuple[Dispatcher, Scenario, HarnessJobs]:
    jobs, live = harness_jobs(tmp_path, method, **fields)
    # The tests commit each step themselves (``run_step``), so no local cycle commits the same job.
    dispatcher = harness_dispatcher(
        tmp_path, live, hold_local_cycles=True, storage=None if durable else SQLiteScenarioStorage(None)
    )
    return dispatcher, create_harness_scenario(dispatcher, "demo", activation=activation), jobs


def snapshot_files(scenario: Scenario) -> ScenarioArtifactFiles:
    return ScenarioArtifactFiles(
        name=scenario.name, store=scenario.store, repository=scenario.repository, components=scenario.components
    )


def test_an_inactive_artifact_is_the_head_the_next_step_builds_on(tmp_path: Path) -> None:
    trees = []
    dispatcher, scenario, jobs = harness_scenario(
        tmp_path,
        lambda workspace, services: trees.append(workspace.tree()) or MARKER,
        activation={"module": "never"},
    )
    snapshots = snapshot_files(scenario)
    created = scenario.artifact_status()[COMPONENT]["active"]
    try:
        # Before a publish the head is the root snapshot, on which the scenario was created.
        assert scenario.repository.materialize(scenario.repository.start_artifact).artifact_id == created
        assert snapshots.head(COMPONENT) == snapshots.artifact(created, COMPONENT)
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(created, dict(PI_SEED.files))
        run_step(scenario, jobs, "1")
        # The activation rule kept the snapshot inactive, but it is the head: steps build on what training made.
        assert scenario.artifact_status()[COMPONENT]["active"] == created
        inactive = snapshots.head(COMPONENT)
        assert inactive.artifact_id != created and inactive.files == MARKED.files
        # Step 2 starts from the inactive tree, where the same patch changes nothing.
        assert run_step(scenario, jobs, "2").metrics["skipped"] == "the method left the head tree unchanged"
        assert trees == [PI_SEED, MARKED]
        # A step that published nothing keeps the head.
        assert snapshots.head(COMPONENT) == inactive
        # A committed snapshot reads by id; an id the scenario never committed is not found.
        assert snapshots.artifact(inactive.artifact_id, COMPONENT).files == MARKED.files
        with pytest.raises(ArtifactNotFoundError, match="has no artifact 'nope'"):
            snapshots.artifact("nope", COMPONENT)
    finally:
        dispatcher.close()


def test_a_training_start_moves_the_head_and_an_activation_does_not(tmp_path: Path) -> None:
    dispatcher, scenario, jobs = harness_scenario(
        tmp_path, lambda workspace, services: MARKER, activation={"module": "never"}
    )
    snapshots = snapshot_files(scenario)
    created = scenario.artifact_status()[COMPONENT]["active"]
    seed_artifact_id = scenario.artifact_status()[COMPONENT]["training_start"]
    try:
        run_step(scenario, jobs, "1")
        made = snapshots.head(COMPONENT).artifact_id
        assert seed_artifact_id is not None
        dispatcher.artifacts.train_from("demo", seed_artifact_id)
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(created, dict(PI_SEED.files))
        dispatcher.serving.activate("demo", made)
        assert scenario.artifact_status()[COMPONENT]["active"] == made
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(created, dict(PI_SEED.files))
    finally:
        dispatcher.close()


def test_a_sync_moves_the_head_to_the_persons_tree(tmp_path: Path) -> None:
    dispatcher, scenario, jobs = harness_scenario(tmp_path, lambda workspace, services: MARKER)
    snapshots = snapshot_files(scenario)
    person = PI_SEED.apply(TreePatch(changed_rules("person rules\n")))
    person.write(tmp_path / "person")
    try:
        run_step(scenario, jobs, "1")
        active = scenario.artifact_selection()
        synced = dispatcher.artifacts.sync_artifact(
            "demo", Artifact.local(tmp_path / "person"), component=COMPONENT, expected_selection=active, metrics={}
        )
        # The synced artifact serves and is the training start, so the next step builds on the person's tree.
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(synced.artifact_id, dict(person.files))
        history = scenario.store.history()
        with pytest.raises(ArtifactConflictError, match="changed its active artifacts"):
            dispatcher.artifacts.sync_artifact(
                "demo", Artifact.local(tmp_path / "person"), component=COMPONENT, expected_selection=active, metrics={}
            )
        assert scenario.store.history() == history
        assert scenario.artifact_selection().components[COMPONENT] == synced.artifact_id
    finally:
        dispatcher.close()

    # Recovery must restore the sync without appending a second record or overwriting the edited tree.
    dispatcher, recovered, _ = harness_scenario(tmp_path, lambda workspace, services: MARKER)
    try:
        assert snapshot_files(recovered).head(COMPONENT) == ArtifactTextFiles(synced.artifact_id, dict(person.files))
        assert recovered.store.history() == history
    finally:
        dispatcher.close()


def test_without_a_durable_history_the_head_is_the_served_artifact(tmp_path: Path) -> None:
    dispatcher, scenario, jobs = harness_scenario(tmp_path, lambda workspace, services: MARKER, durable=False)
    snapshots = snapshot_files(scenario)
    try:
        assert not scenario.store.durable
        run_step(scenario, jobs, "1")
        served = scenario.artifact_status()[COMPONENT]["active"]
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(served, dict(MARKED.files))
        assert snapshots.artifact(served, COMPONENT).files == MARKED.files
    finally:
        dispatcher.close()


def test_a_refused_sync_record_keeps_the_training_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trees = []
    dispatcher, scenario, jobs = harness_scenario(
        tmp_path, lambda workspace, services: trees.append(workspace.tree()) or MARKER
    )
    snapshots = snapshot_files(scenario)
    person = PI_SEED.apply(TreePatch(changed_rules("person rules\n")))
    person.write(tmp_path / "person")
    try:
        run_step(scenario, jobs, "1")
        active = scenario.artifact_selection()
        history = scenario.store.history()
        state = dict(scenario.trainer.state)
        head = snapshots.head(COMPONENT)

        def refuse(record):
            raise OSError("the store refused the write")

        monkeypatch.setattr(scenario.commits, "append", refuse)
        with pytest.raises(OSError, match="refused the write"):
            dispatcher.artifacts.sync_artifact(
                "demo", Artifact.local(tmp_path / "person"), component=COMPONENT, expected_selection=active, metrics={}
            )
        monkeypatch.undo()

        # No record was stored, so the active selection and the trainer's start both stay.
        assert scenario.store.history() == history
        assert scenario.artifact_selection() == active
        assert scenario.trainer.state == state
        assert snapshots.head(COMPONENT) == head

        # The next step still starts from the recorded head rather than the refused tree.
        assert run_step(scenario, jobs, "2").metrics["skipped"] == "the method left the head tree unchanged"
        assert trees == [PI_SEED, MARKED]

        # A repeated sync once the store recovers succeeds and moves the head.
        synced = dispatcher.artifacts.sync_artifact(
            "demo", Artifact.local(tmp_path / "person"), component=COMPONENT, expected_selection=active, metrics={}
        )
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(synced.artifact_id, dict(person.files))
    finally:
        dispatcher.close()


def test_sync_holds_trainer_lock_while_storing_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher, scenario, jobs = harness_scenario(tmp_path, lambda workspace, services: MARKER)
    person = PI_SEED.apply(TreePatch(changed_rules("person rules\n")))
    person.write(tmp_path / "person")
    try:
        run_step(scenario, jobs, "1")
        active = scenario.artifact_selection()
        append = scenario.commits.append
        activate = scenario.commits.repository.activate
        advance_to = scenario.commits.advance_to
        held_during: list[tuple[str, bool]] = []

        def record_lock(stage: str) -> None:
            held = not scenario.trainer._lock.acquire(blocking=False)
            if not held:
                scenario.trainer._lock.release()
            held_during.append((stage, held))

        def check_append(record):
            record_lock("append")
            return append(record)

        def check_activate(ref, *, expected):
            record_lock("activate")
            return activate(ref, expected=expected)

        def check_advance(record):
            record_lock("advance_to")
            return advance_to(record)

        monkeypatch.setattr(scenario.commits, "append", check_append)
        monkeypatch.setattr(scenario.commits.repository, "activate", check_activate)
        monkeypatch.setattr(scenario.commits, "advance_to", check_advance)
        dispatcher.artifacts.sync_artifact(
            "demo", Artifact.local(tmp_path / "person"), component=COMPONENT, expected_selection=active, metrics={}
        )
        assert held_during == [("append", True), ("activate", True), ("advance_to", True)]
    finally:
        dispatcher.close()


def test_a_sync_with_a_lost_append_acknowledgment_reconciles_the_training_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trees = []
    dispatcher, scenario, jobs = harness_scenario(
        tmp_path, lambda workspace, services: trees.append(workspace.tree()) or MARKER
    )
    snapshots = snapshot_files(scenario)
    person = PI_SEED.apply(TreePatch(changed_rules("person rules\n")))
    person.write(tmp_path / "person")
    try:
        run_step(scenario, jobs, "1")
        active = scenario.artifact_selection()
        state = dict(scenario.trainer.state)
        append, attempts = scenario.commits.append, []

        def append_then_lose_ack(record):
            attempts.append(record)
            stored = append(record)
            if len(attempts) == 1:
                raise OSError("lost append acknowledgment")
            return stored

        monkeypatch.setattr(scenario.commits, "append", append_then_lose_ack)
        synced = dispatcher.artifacts.sync_artifact(
            "demo", Artifact.local(tmp_path / "person"), component=COMPONENT, expected_selection=active, metrics={}
        )
        monkeypatch.undo()

        # The same append again returns the stored record, so selection, commit sequence and trainer all follow it.
        assert len(attempts) == 2 and scenario.store.history()[-1].operation == "sync"
        assert scenario.artifact_selection().components[COMPONENT] == synced.artifact_id
        assert scenario.commit_number == scenario.store.history()[-1].commit_number
        assert scenario.trainer.state != state
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(synced.artifact_id, dict(person.files))

        # The next training step starts from the synced tree rather than the stale pre-sync start.
        run_step(scenario, jobs, "2")
        assert trees == [PI_SEED, person]
    finally:
        dispatcher.close()
