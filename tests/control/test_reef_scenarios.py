from __future__ import annotations

import importlib.util
import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.serving import wait_for_serving

from reef.artifact.artifact import Artifact
from reef.artifact.backend import DefaultStart
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import DirectorySource
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.stages import PipelineSettings
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.registration import ItemStart
from reef.control.scenario.registry import InstanceState
from reef.control.trainers.job_loop import JobLoopState
from reef.core.plugins import PluginReference
from reef.core.snapshot import SCENARIO_METADATA_KEY, ItemIdentity, RootSource
from reef.harness.adapters import get_adapter
from reef.protocol.records import AgentRecord, RequestType
from reef.samples.base import NoSamples
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot, SnapshotStart, TrainingComponent
from reef.train.harness_backend.facts import HarnessFacts
from reef.train.jobs.base import NoJobData


def test_dispatcher_constructor_has_no_redundant_scenario_binding_stores() -> None:
    parameters = inspect.signature(Dispatcher).parameters

    assert "recipe_store" not in parameters
    assert "release_id_store" not in parameters
    assert "recipe_resolver" not in parameters
    assert "recipe_validator" not in parameters
    assert "checkpoint_strategy" not in parameters


def test_artifact_state_and_metadata_are_not_parallel_public_types() -> None:
    assert importlib.util.find_spec("reef.scenarios") is None


def test_scenario_owns_recipe_derived_policy_and_its_root_snapshot(dispatcher_stack) -> None:
    scenario = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ).lifecycle.registry.get_or_create("math")

    assert not hasattr(scenario, "recipe")
    # A new scenario is at its root snapshot: a snapshot with no parent, made from the recipe's default start.
    root = scenario.repository.start_artifact
    assert root.parent_revision is None
    assert scenario.repository.current_artifact == scenario.repository.checkpoint_artifact == root


def test_commit_number_is_owned_by_scenario(dispatcher_stack) -> None:
    scenario = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ).lifecycle.registry.get_or_create("math")

    assert not hasattr(scenario.repository.start_artifact, "scenario")
    assert scenario.commit_number == 0
    assert scenario.repository.current_artifact.revision
    assert scenario.repository.checkpoint_artifact.revision
    assert not hasattr(scenario, "release_id")
    assert not hasattr(scenario, "selected_release_id")


def test_scenario_owns_scenario_scoped_repository(dispatcher_stack) -> None:
    scenario = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ).lifecycle.registry.get_or_create("math")

    repository = scenario.repository

    assert not hasattr(repository, "scenario")
    assert not hasattr(repository.start_artifact, "scenario")
    assert scenario.commit_number == 0
    assert repository.checkpoint_artifact == repository.current_artifact
    assert not hasattr(scenario, "base_artifact")
    assert not hasattr(scenario, "current_artifact")
    assert not hasattr(scenario, "checkpoint_artifact")


def test_scenario_metadata_round_trips(dispatcher_stack) -> None:
    from reef.storage.scenario.commits import parse_scenario_metadata, scenario_metadata_for

    scenario = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ).lifecycle.registry.get_or_create("math")
    source = RootSource("default", inputs={"seed": "s"})
    metadata = scenario_metadata_for(name=scenario.name, source=source, commit_number=scenario.commit_number)

    assert metadata["format"] == "reef-scenario/8"
    # The registration is carried by the root snapshot, so it names no start_artifact.
    assert "start_artifact" not in metadata
    assert metadata["source"] == {"kind": "default", "inputs": {"seed": "s"}}
    assert metadata["commit_number"] == 0
    assert metadata["operation"] == "training"
    assert "recipe" not in metadata
    checkpoint_head = scenario.repository.require_current_artifact()
    assert parse_scenario_metadata(metadata, checkpoint_head=checkpoint_head) == (
        "math",
        checkpoint_head,
        source,
        None,
    )

    # Metadata written before recipe identity was removed remain readable;
    # the deployment recipe now supplies those capabilities during recovery.
    assert parse_scenario_metadata(
        {**metadata, "recipe": "legacy-name"}, checkpoint_head=checkpoint_head
    ) == parse_scenario_metadata(metadata, checkpoint_head=checkpoint_head)


@pytest.mark.parametrize("operation", ["activate", "train_from", "rollback"])
def test_checkpoint_metadata_names_only_a_training_step(operation) -> None:
    """An artifact is made only by a training step; its metadata names no other operation."""
    from reef.core.snapshot import SnapshotRef
    from reef.storage.scenario.commits import parse_scenario_metadata, scenario_metadata_for

    base = SnapshotRef("base", None)
    metadata = scenario_metadata_for(name="math", source=RootSource("default"), start_artifact=base, commit_number=1)
    metadata["operation"] = operation
    metadata["record_progress"] = {"high_water_sequence": 0, "high_water_offset": 0, "consumed_ids": []}
    with pytest.raises(ValueError, match="operation must be 'training'"):
        parse_scenario_metadata(metadata, checkpoint_head=SnapshotRef("head", base.revision))


def test_dispatcher_restores_agent_record_from_configured_directory(dispatcher_stack, tmp_path) -> None:
    backend = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    agent_record_dir = tmp_path / "agent-record"
    first = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend,
            scenario_storage=SQLiteScenarioStorage(agent_record_dir),
            coordination=memory_coordination(),
        ).start()
    )
    record = AgentRecord.create(
        agent_record_id="persisted",
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"score": 1.0},
        created_at=1.0,
    )
    first.lifecycle.registry.get_or_create("math").records.append(record)

    second = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend,
            scenario_storage=SQLiteScenarioStorage(agent_record_dir),
            coordination=memory_coordination(),
        ).start()
    )

    assert second.lifecycle.registry.get_or_create("math").records.replay("math") == (record,)


def test_dispatcher_restores_algorithm_state_from_artifact_metadata(dispatcher_stack, tmp_path) -> None:
    backend = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    agent_record_dir = tmp_path / "agent-record"
    first = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend,
            scenario_storage=SQLiteScenarioStorage(agent_record_dir),
            coordination=memory_coordination(),
        ).start()
    )
    first.records.accept_record(
        AgentRecord.create(
            agent_record_id="first",
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"score": 1.0},
            created_at=1.0,
        ),
    )
    # recipe never trains, so step stays at 0 and records accumulate.
    assert first.lifecycle.registry.get_or_create("math").trainer.state == {}

    second = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend,
            scenario_storage=SQLiteScenarioStorage(agent_record_dir),
            coordination=memory_coordination(),
        ).start()
    )
    recovered = second.lifecycle.registry.get_or_create("math")

    # recipe publishes no artifact, so algorithm_state is not recovered
    # from artifact metadata. The trainer restarts from step 0.
    assert recovered.trainer.state == {}
    second.records.accept_record(
        AgentRecord.create(
            agent_record_id="second",
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"score": 1.0},
            created_at=2.0,
        )
    )
    assert recovered.trainer.state == {}


def test_scenario_close_closes_processor_before_records(dispatcher_stack) -> None:
    scenario = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ).lifecycle.registry.get_or_create("math")
    calls: list[str] = []

    def _spy(name: str, original):
        def wrapped() -> None:
            calls.append(name)
            original()

        return wrapped

    scenario.trainer._pipeline.close = _spy("processor", scenario.trainer._pipeline.close)
    scenario.records.close = _spy("records", scenario.records.close)

    scenario.close()
    scenario.close()

    # Processor teardown strictly precedes the store closing (a processor
    # worker must never observe a closed store), and close is idempotent.
    assert calls[:2] == ["processor", "records"]


def test_dispatcher_close_tears_down_scenarios_through_close() -> None:
    dispatcher = assemble_dispatcher(
        scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
    ).start()
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    closed: list[str] = []
    original = scenario.close
    scenario.close = lambda: (closed.append("scenario"), original())[-1]

    dispatcher.close()

    assert closed == ["scenario"]


def test_dispatcher_reload_closes_the_dropped_scenario_instance(dispatcher_stack) -> None:
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    )
    dropped = dispatcher.lifecycle.registry.get_or_create("math")
    closed: list[str] = []
    original = dropped.close
    dropped.close = lambda: (closed.append("dropped"), original())[-1]

    recovered = dispatcher.lifecycle.registry.reload("math")

    assert closed == ["dropped"]
    assert recovered is not dropped
    assert dispatcher.lifecycle.registry.get_or_create("math") is recovered


def test_lock_instance_tells_a_replaced_instance_from_a_removed_one() -> None:
    dispatcher = assemble_dispatcher(
        scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
    ).start()
    registry = dispatcher.lifecycle.registry
    try:
        dropped = dispatcher.lifecycle.registry.get_or_create("math")
        with registry.lock_instance(dropped) as state:
            assert state is InstanceState.CURRENT

        recovered = registry.reload("math")
        with registry.lock_instance(dropped) as state:
            assert state is InstanceState.REPLACED

        with registry.lock_for("math"):
            registry.unload("math")
        recovered.close()
        with registry.lock_instance(recovered) as state:
            assert state is InstanceState.REMOVED
    finally:
        dispatcher.close()


@pytest.mark.parametrize("operation", [None, "training"])
def test_checkpoint_metadata_decodes_directly_to_commit_record(operation) -> None:
    from reef.core.snapshot import SnapshotRef, encode_snapshot_ref
    from reef.storage.scenario.commits import (
        CommitRecord,
        RecordProgress,
        parse_scenario_metadata,
        scenario_metadata_for,
    )

    base = SnapshotRef("base-snapshot", None)
    head = SnapshotRef("checkpoint-snapshot", base.revision)
    # Persisted reef-scenario/8 metadata contains registration and recovery
    # fields; the containing artifact supplies the checkpoint snapshot identity.
    metadata = {
        "format": "reef-scenario/8",
        "scenario": "math",
        "source": {"kind": "item", "item": "upload-1", "uri": "s3://bucket/upload-1/", "version": ""},
        "start_artifact": encode_snapshot_ref(base),
        "commit_number": 3,
        "algorithm_state": {"steps": 3},
        "record_progress": {
            "high_water_sequence": 7,
            "high_water_offset": 5,
            "consumed_ids": ["old-record", "trained-record"],
        },
        "metrics": {"loss": 0.25},
    }
    if operation is not None:
        metadata["operation"] = operation
    metadata["training_job_id"] = "job-3"

    name, registered_base, source, checkpoint = parse_scenario_metadata(metadata, checkpoint_head=head)

    assert name == "math"
    assert registered_base == base
    assert source == RootSource("item", item="upload-1", uri="s3://bucket/upload-1/", version="")
    assert isinstance(checkpoint, CommitRecord)
    assert checkpoint.snapshot == head
    assert checkpoint.commit_number == 3
    assert checkpoint.checkpoint is True
    # Metadata that names no active_artifact belongs to a checkpoint the activation rule activated.
    assert checkpoint.activated is True
    assert checkpoint.algorithm_state == {"steps": 3}
    assert checkpoint.high_water_sequence == 7
    assert checkpoint.high_water_offset == 5
    assert checkpoint.consumed_ids == frozenset({"trained-record", "old-record"})
    assert checkpoint.operation == "training"
    assert checkpoint.operation_verified is (operation is not None)
    assert checkpoint.training_job_id == metadata.get("training_job_id")
    assert checkpoint.metrics == {"loss": 0.25}

    encoded = scenario_metadata_for(
        name=name,
        source=source,
        start_artifact=registered_base,
        commit_number=checkpoint.commit_number,
        algorithm_state=checkpoint.algorithm_state,
        record_progress=RecordProgress(
            checkpoint.high_water_sequence,
            checkpoint.high_water_offset,
            checkpoint.consumed_ids,
        ),
        metrics=checkpoint.metrics,
        training_job_id=checkpoint.training_job_id,
    )
    assert encoded == {
        **metadata,
        "format": "reef-scenario/8",
        "operation": "training",
        "record_progress": {
            "high_water_sequence": 7,
            "high_water_offset": 5,
            "consumed_ids": ["old-record", "trained-record"],
        },
    }

    metadata["algorithm_state"]["steps"] = 99
    metadata["metrics"]["loss"] = 99
    assert checkpoint.algorithm_state == {"steps": 3}
    assert checkpoint.metrics == {"loss": 0.25}


def test_checkpoint_metadata_names_the_artifact_that_serves_after_a_held_step() -> None:
    """A recovery without the commit history reads from the artifact head which artifact serves."""
    from reef.core.snapshot import SnapshotRef
    from reef.storage.scenario.commits import (
        RecordProgress,
        active_snapshot,
        parse_scenario_metadata,
        scenario_metadata_for,
        served_snapshot,
    )

    base = SnapshotRef("base-snapshot", None)
    served = SnapshotRef("served-snapshot", base.revision)
    head = SnapshotRef("held-snapshot", served.revision)
    progress = RecordProgress(0, 0, frozenset())
    source = RootSource("default")
    held = scenario_metadata_for(
        name="math",
        source=source,
        start_artifact=base,
        commit_number=2,
        record_progress=progress,
        active_artifact=served,
    )
    _, _, _, checkpoint = parse_scenario_metadata(held, checkpoint_head=head)
    assert checkpoint is not None and checkpoint.activated is False
    assert served_snapshot(held, checkpoint_head=head) == served
    assert active_snapshot((checkpoint,), served_snapshot(held, checkpoint_head=head)) == served

    candidate = scenario_metadata_for(
        name="math",
        source=source,
        start_artifact=base,
        commit_number=2,
        record_progress=progress,
        active_artifact=served,
        train_from="fixed-start",
        isolated=True,
    )
    _, _, _, trial = parse_scenario_metadata(candidate, checkpoint_head=head)
    assert trial is not None and trial.isolated and trial.train_from == "fixed-start"
    assert not trial.activates and not trial.sets_training_start
    assert served_snapshot(candidate, checkpoint_head=head) == served

    activated = scenario_metadata_for(
        name="math", source=source, start_artifact=base, commit_number=2, record_progress=progress
    )
    assert served_snapshot(activated, checkpoint_head=head) == head
    with pytest.raises(ValueError, match="active_artifact must be an object"):
        served_snapshot({**held, "active_artifact": "served-snapshot"}, checkpoint_head=head)
    with pytest.raises(ValueError, match="names no active_artifact"):
        scenario_metadata_for(name="math", source=source, active_artifact=served)
    with pytest.raises(ValueError, match="start_artifact exactly after commit number zero"):
        scenario_metadata_for(name="math", source=source, start_artifact=base)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"record_progress": None}, "requires record_progress"),
        ({"commit_number": True}, "commit_number must be non-negative"),
        ({"operation": "promote"}, "operation must be 'training'"),
        ({"start_artifact": None}, "after commit number zero requires start_artifact"),
        ({"source": {"kind": "base"}}, "a root source is"),
        # A scenario that an earlier Reef stored is refused, not read: it is created again.
        (
            {"format": "reef-scenario/4"},
            r"format 'reef-scenario/4'; this Reef reads reef-scenario/8",
        ),
    ],
)
def test_checkpoint_metadata_rejects_invalid_recovery_state(changes, message) -> None:
    from reef.core.snapshot import SnapshotRef, encode_snapshot_ref
    from reef.storage.scenario.commits import parse_scenario_metadata

    base = SnapshotRef("base", None)
    metadata = {
        "format": "reef-scenario/8",
        "scenario": "math",
        "source": {"kind": "default", "inputs": {}},
        "start_artifact": encode_snapshot_ref(base),
        "commit_number": 1,
        "record_progress": {
            "high_water_sequence": 0,
            "high_water_offset": 0,
            "consumed_ids": [],
        },
        **changes,
    }
    with pytest.raises(ValueError, match=message):
        parse_scenario_metadata(metadata, checkpoint_head=base)


class _RootImportingComponent(StubTrainingComponent):
    """A stub training component whose default start holds ``model.txt`` = ``model``, and whose trainer starts from
    an import of its scenario's root, as every component that imports snapshots does."""

    def __init__(self, model: str) -> None:
        super().__init__(shares_scenarios=True)
        self.model = model

    def stub_default_start(self) -> DefaultStart:
        return DefaultStart(files={"model.txt": self.model}, inputs={"model": self.model})

    def root_start(self, root: ScenarioRoot) -> str:
        return TrainingComponent.root_start(self, root)


def weights_dispatcher(tmp_path, backend_factory, model: str) -> Dispatcher:
    """A dispatcher of the test policy recipe whose training component's default start is the model ``model``."""
    component = _RootImportingComponent(model)
    return assemble_dispatcher(
        backend_factory,
        live=live_objects(component, StubInferenceRuntime(shared_by_training_scenarios=True)),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()


@pytest.mark.unit
def test_two_scenarios_own_distinct_root_snapshots(tmp_path) -> None:
    dispatcher = weights_dispatcher(tmp_path, InMemoryRepositoryBackend.factory(), "base-model")
    try:
        first, second = (dispatcher.lifecycle.registry.get_or_create(name) for name in ("first", "second"))
        roots = [scenario.repository.start_artifact for scenario in (first, second)]
        assert roots[0].revision != roots[1].revision
        # Equal default bytes still have independently allocated artifact IDs.
        assert (
            first.repository.materialize(roots[0]).artifact_id != second.repository.materialize(roots[1]).artifact_id
        )
        assert all(root.parent_revision is None for root in roots)
        (creation,) = first.artifact_catalog.artifacts()
        assert (
            creation["operation"] == "creation"
            and creation["artifact_id"] == first.repository.materialize(roots[0]).artifact_id
        )
        assert creation["source"] == {"kind": "default", "inputs": {"model": "base-model"}}
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_a_changed_default_start_neither_blocks_nor_changes_an_existing_scenario(tmp_path) -> None:
    """The old scenario keeps serving and training its own root; a new scenario gets the new default start."""
    backend_factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    first = weights_dispatcher(tmp_path, backend_factory, "old-model")
    old_root = first.lifecycle.registry.get_or_create("old").repository.start_artifact
    first.close()

    second = weights_dispatcher(tmp_path, backend_factory, "new-model")
    try:
        old = second.lifecycle.registry.get_or_create("old")
        assert old.repository.start_artifact == old.repository.require_current_artifact() == old_root
        # The runtime serves the old scenario's own root.
        wait_for_serving(second, "old")
        assert second.live.runtime.served == "old-model"
        assert old.served_artifact_id() == old.repository.materialize(old_root).artifact_id
        # The trainer's start names the scenario's own root, with the inputs that the root was made from.
        old_start = SnapshotStart.from_text(JobLoopState.from_dict(old.trainer.state).start)
        assert old_start == SnapshotStart(old_root.revision, RootSource("default", inputs={"model": "old-model"}))
        assert (old.repository.materialize(old_root).local_path / "model.txt").read_text() == "old-model"
        assert old.artifact_catalog.artifacts()[0]["source"] == {"kind": "default", "inputs": {"model": "old-model"}}

        new = second.lifecycle.registry.get_or_create("new")
        new_root = new.repository.materialize(new.repository.start_artifact)
        assert (new_root.local_path / "model.txt").read_text() == "new-model"
        new_start = SnapshotStart.from_text(JobLoopState.from_dict(new.trainer.state).start)
        assert new_start is not None and new_start.revision == new.repository.start_artifact.revision
    finally:
        second.close()


@pytest.mark.unit
def test_concurrent_creations_of_one_name_register_one_root(tmp_path) -> None:
    dispatcher = weights_dispatcher(tmp_path, InMemoryRepositoryBackend.factory(), "base-model")
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: dispatcher.lifecycle.create_scenario("shared"), range(8)))
        assert sum(created for _, created in results) == 1
        assert len({scenario.repository.start_artifact for scenario, _ in results}) == 1
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_a_scenario_stored_by_an_earlier_reef_is_refused_not_read(tmp_path) -> None:
    """A registration in ``reef-scenario/4`` named a shared base snapshot; this Reef refuses it with a clear error."""
    backend_factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    (tmp_path / "old-root").mkdir()
    stored = {"format": "reef-scenario/4", "scenario": "math", "base_artifact": {}, "commit_number": 0}
    backend_factory("math").register(Artifact.local(tmp_path / "old-root"), metadata={SCENARIO_METADATA_KEY: stored})
    dispatcher = assemble_dispatcher(
        backend_factory=backend_factory, scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
    ).start()
    try:
        with pytest.raises(
            ValueError,
            match=r"'reef-scenario/4'; this Reef reads reef-scenario/8",
        ):
            dispatcher.lifecycle.registry.get_or_create("math")
    finally:
        dispatcher.close()


class _NoArtifactStarts(_RootImportingComponent):
    """A component that, as Slime, starts only from its own default start."""

    def root_start(self, root: ScenarioRoot) -> str:
        if root.source.kind != "default":
            raise ValueError("this component trains only its configured weights")
        return self.base_start


@pytest.mark.unit
@pytest.mark.parametrize("component", ["weights", "harness"])
@pytest.mark.parametrize("accepts_item", [False, True])
def test_composite_item_roots_are_checked_before_registration(
    tmp_path: Path, component: str, accepts_item: bool
) -> None:
    training = _RootImportingComponent("base-model") if accepts_item else _NoArtifactStarts("base-model")
    # The deployment declares a pi harness beside the weights, which no job trains.
    live = replace(
        live_objects(training, StubInferenceRuntime(shared_by_training_scenarios=True)),
        harness=HarnessFacts(get_adapter("pi")),
    )
    recipe = TestPolicyRecipe()
    backend_factory = InMemoryRepositoryBackend.factory()
    directory = tmp_path / "item"
    directory.mkdir()
    if component == "weights":
        (directory / "config.json").write_text("{}")
        (directory / "model.safetensors").write_text("imported weights")
    else:
        (directory / "rules.md").write_text("imported rules")
    item = ItemStart(
        ItemIdentity("upload-1"),
        directory.as_uri(),
        DirectorySource(directory, source_version="v1", link=False),
        component,
    )
    dispatcher = assemble_dispatcher(
        backend_factory,
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    ).start()
    try:
        if accepts_item:
            scenario, created = dispatcher.lifecycle.create_scenario("retry", item)
            root = scenario.repository.materialize(scenario.repository.start_artifact)
            expected_file = "model.safetensors" if component == "weights" else "rules.md"
            assert root.local_path is not None
            expected_text = "imported weights" if component == "weights" else "imported rules"
            assert (root.local_path / component / expected_file).read_text() == expected_text
        else:
            with pytest.raises(ValueError, match="trains only its configured weights"):
                dispatcher.lifecycle.create_scenario("retry", item)
            assert backend_factory("retry").metadata() is None
            assert not dispatcher.scenarios.has("retry")
            scenario, created = dispatcher.lifecycle.create_scenario("retry")
        assert created
        assert scenario.repository.start_artifact.parent_revision is None
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_an_item_root_is_checked_by_the_layout_and_the_training_start_before_it_is_registered(tmp_path) -> None:
    """A creation from an item writes the item as the root snapshot; an item that the layout or the training
    component refuses registers nothing."""
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_text("w9")
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "notes.txt").write_text("no weights")

    def item(directory: Path) -> ItemStart:
        return ItemStart(
            ItemIdentity("upload-1"), directory.as_uri(), DirectorySource(directory, source_version="v1", link=False)
        )

    dispatcher = weights_dispatcher(tmp_path, InMemoryRepositoryBackend.factory(), "base-model")
    try:
        with pytest.raises(ValueError, match=r"config\.json and weight files"):
            dispatcher.lifecycle.create_scenario("refused", item(notes))
        assert not dispatcher.scenarios.has("refused")
        scenario, created = dispatcher.lifecycle.create_scenario("started", item(weights))
        assert created
        root = scenario.repository.start_artifact
        assert scenario.repository.require_current_artifact() == root and root.parent_revision is None
        assert (scenario.repository.materialize(root).local_path / "model.safetensors").read_text() == "w9"
        (row,) = scenario.artifact_catalog.artifacts()
        assert row["source"] == {"kind": "item", "item": "upload-1", "uri": weights.as_uri(), "version": "v1"}
    finally:
        dispatcher.close()

    component = _NoArtifactStarts("base-model")
    pinned = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        live=live_objects(component, StubInferenceRuntime(shared_by_training_scenarios=True)),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()
    try:
        with pytest.raises(ValueError, match="trains only its configured weights"):
            pinned.lifecycle.create_scenario("refused", item(weights))
        assert not pinned.scenarios.has("refused")
    finally:
        pinned.close()


@pytest.mark.unit
def test_a_stage_that_refuses_its_config_fails_the_scenario_with_a_recipe_config_error(tmp_path: Path) -> None:
    """The scenario factory builds the trainers from the recipe's stages, and reports a stage's refusal as an error
    of the recipe's config."""
    stages = PipelineSettings(samples=PluginReference(NoSamples, {"typo": 1}), jobs=PluginReference(NoJobData, {}))
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        recipes=FixedRecipe(Recipe(pipeline_stages=stages)),
    ).start()
    try:
        with pytest.raises(RecipeConfigError, match="typo"):
            dispatcher.lifecycle.registry.get_or_create("math")
        assert dispatcher.lifecycle.registry.get_optional("math") is None
    finally:
        dispatcher.close()
