"""A scenario's committed snapshots as files: the head a harness backend builds on, and a snapshot by id.

The scenarios are real: a dispatcher over a pi harness recipe whose base
snapshot is the seed, steps committed through the scenario, and activations and
training starts through the dispatcher.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.harness_jobs import COMPONENT, PI_SEED, changed_rules, harness_recipe
from tests.support.harness_service import harness_repository, run_step

from reef.artifact.artifact import Artifact, ArtifactConflictError, ArtifactNotFoundError
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import ScenarioArtifactFiles
from reef.core.plugins import PluginReference
from reef.evaluation.activation import NeverActivate
from reef.harness.tree.tree import TreePatch
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.job_values import ArtifactTextFiles

MARKER = TreePatch(changed_rules("marker rules\n"))
MARKED = PI_SEED.apply(MARKER)


def harness_scenario(tmp_path: Path, method, *, durable: bool = True, **fields) -> tuple[Dispatcher, Scenario]:
    recipe, live = harness_recipe(tmp_path, method, **fields)
    dispatcher = assemble_dispatcher(
        harness_repository(tmp_path),
        live=live,
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record" if durable else None),
        # The tests commit each step themselves (``run_step``), so no local cycle commits the same job.
        hold_local_cycles=True,
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    ).start()
    scenario = dispatcher.lifecycle.registry.get_or_create("demo")
    assert scenario is not None
    return dispatcher, scenario


def snapshot_files(scenario: Scenario) -> ScenarioArtifactFiles:
    return ScenarioArtifactFiles(
        name=scenario.name, store=scenario.store, repository=scenario.repository, components=scenario.components
    )


def test_the_head_is_the_latest_publish_and_a_step_that_published_nothing_keeps_it(tmp_path: Path) -> None:
    answers = iter((MARKER, None))
    dispatcher, scenario = harness_scenario(tmp_path, lambda workspace, services: next(answers))
    snapshots = snapshot_files(scenario)
    created = scenario.artifact_status()[COMPONENT]["active"]
    try:
        # The snapshot the scenario was created on is its root snapshot.
        assert scenario.repository.materialize(scenario.repository.start_artifact).artifact_id == created
        # Before a publish the head is the snapshot the scenario was created on, the one the catalog lists.
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(created, dict(PI_SEED.files))
        assert snapshots.artifact(created, COMPONENT).files == PI_SEED.files
        run_step(scenario, "1")
        published = scenario.artifact_status()[COMPONENT]["active"]
        assert published != created
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(published, dict(MARKED.files))
        assert run_step(scenario, "2").metrics["skipped"] == "the method left the head tree unchanged"
        assert snapshots.head(COMPONENT).artifact_id == published
        # Every committed snapshot reads by id, the root included; an id the scenario never committed is not found.
        assert snapshots.artifact(created, COMPONENT).files == PI_SEED.files
        assert snapshots.artifact(published, COMPONENT).files == MARKED.files
        with pytest.raises(ArtifactNotFoundError, match="has no artifact 'nope'"):
            snapshots.artifact("nope", COMPONENT)
    finally:
        dispatcher.close()


def test_an_inactive_artifact_is_the_head_the_next_step_builds_on(tmp_path: Path) -> None:
    trees = []
    dispatcher, scenario = harness_scenario(
        tmp_path,
        lambda workspace, services: trees.append(workspace.tree()) or MARKER,
        activation=PluginReference(NeverActivate, {}),
    )
    created = scenario.artifact_status()[COMPONENT]["active"]
    try:
        run_step(scenario, "1")
        # The activation rule kept the snapshot inactive, but it is the head: steps build on what training made.
        assert scenario.artifact_status()[COMPONENT]["active"] == created
        inactive = snapshot_files(scenario).head(COMPONENT)
        assert inactive.artifact_id != created and inactive.files == MARKED.files
        # Step 2 starts from the inactive tree, where the same patch changes nothing.
        assert run_step(scenario, "2").metrics["skipped"] == "the method left the head tree unchanged"
        assert trees == [PI_SEED, MARKED]
    finally:
        dispatcher.close()


def test_a_training_start_moves_the_head_and_an_activation_does_not(tmp_path: Path) -> None:
    dispatcher, scenario = harness_scenario(
        tmp_path, lambda workspace, services: MARKER, activation=PluginReference(NeverActivate, {})
    )
    snapshots = snapshot_files(scenario)
    created = scenario.artifact_status()[COMPONENT]["active"]
    seed_artifact_id = scenario.artifact_status()[COMPONENT]["training_start"]
    try:
        run_step(scenario, "1")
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
    dispatcher, scenario = harness_scenario(tmp_path, lambda workspace, services: MARKER)
    snapshots = snapshot_files(scenario)
    person = PI_SEED.apply(TreePatch(changed_rules("person rules\n")))
    person.write(tmp_path / "person")
    try:
        run_step(scenario, "1")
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
    dispatcher, recovered = harness_scenario(tmp_path, lambda workspace, services: MARKER)
    try:
        assert snapshot_files(recovered).head(COMPONENT) == ArtifactTextFiles(synced.artifact_id, dict(person.files))
        assert recovered.store.history() == history
    finally:
        dispatcher.close()


def test_without_a_durable_history_the_head_is_the_served_artifact(tmp_path: Path) -> None:
    dispatcher, scenario = harness_scenario(tmp_path, lambda workspace, services: MARKER, durable=False)
    snapshots = snapshot_files(scenario)
    try:
        assert not scenario.store.durable
        run_step(scenario, "1")
        served = scenario.artifact_status()[COMPONENT]["active"]
        assert snapshots.head(COMPONENT) == ArtifactTextFiles(served, dict(MARKED.files))
        assert snapshots.artifact(served, COMPONENT).files == MARKED.files
    finally:
        dispatcher.close()
