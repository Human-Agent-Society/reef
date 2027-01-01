from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.backend import DefaultStart
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import DirectorySource
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.registration import ItemStart
from reef.control.scenario.registry import InstanceState
from reef.control.trainers.job_loop import JobLoopState
from reef.core.snapshot import ItemIdentity, RootSource
from reef.harness.adapters import get_adapter
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot, SnapshotStart, TrainingComponent
from reef.train.harness_backend.facts import HarnessFacts
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.serving import wait_for_serving


def test_scenario_metadata_round_trips() -> None:
    from reef.core.snapshot import SnapshotRef
    from reef.storage.scenario.commits import parse_scenario_metadata, scenario_metadata_for

    source = RootSource("default", inputs={"seed": "s"})
    metadata = scenario_metadata_for(name="math", source=source, commit_number=0)

    assert metadata["format"] == "reef-scenario/8"
    # The registration is carried by the root snapshot, so it names no start_artifact.
    assert "start_artifact" not in metadata
    assert metadata["source"] == {"kind": "default", "inputs": {"seed": "s"}}
    assert metadata["commit_number"] == 0
    assert metadata["operation"] == "training"
    assert "recipe" not in metadata
    checkpoint_head = SnapshotRef("root", None)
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
        ({"operation": "activate"}, "operation must be 'training'"),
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
    ).start()


@pytest.mark.integration
def test_concurrent_registrations_allocate_one_root_per_name_and_keep_it_across_default_changes(tmp_path) -> None:
    backend_factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    roots = {}
    with weights_dispatcher(tmp_path, backend_factory, "old-model") as dispatcher:
        names = ["old", "peer"] * 8
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(dispatcher.lifecycle.create_scenario, names))
        for name in set(names):
            registrations = [
                (scenario, created) for key, (scenario, created) in zip(names, results, strict=True) if key == name
            ]
            assert sum(created for _, created in registrations) == 1
            (root,) = {scenario.repository.start_artifact for scenario, _ in registrations}
            assert root.parent_revision is None
            scenario = registrations[0][0]
            assert scenario.commit_number == 0
            assert scenario.repository.current_artifact == scenario.repository.checkpoint_artifact == root
            (creation,) = scenario.artifact_catalog.artifacts()
            assert creation["operation"] == "creation"
            assert creation["artifact_id"] == scenario.repository.materialize(root).artifact_id
            assert creation["source"] == {"kind": "default", "inputs": {"model": "old-model"}}
            roots[name] = (root, creation["artifact_id"])
        assert roots["old"][0].revision != roots["peer"][0].revision
        assert roots["old"][1] != roots["peer"][1]
    old_root, old_id = roots["old"]
    second = weights_dispatcher(tmp_path, backend_factory, "new-model")
    try:
        old = second.lifecycle.registry.get_or_create("old")
        assert old is not None
        assert old.repository.start_artifact == old.repository.require_current_artifact() == old_root
        # The runtime serves the old scenario's own root.
        wait_for_serving(second, "old")
        assert second.live.runtime.served == "old-model"
        assert old.served_artifact_id() == old.repository.materialize(old_root).artifact_id
        # The trainer's start names the scenario's own root, with the inputs that the root was made from.
        start = JobLoopState.from_dict(old.trainer.state).start
        assert start
        old_start = SnapshotStart.from_text(start)
        assert old_start == SnapshotStart(old_root.revision, RootSource("default", inputs={"model": "old-model"}))
        old_path = old.repository.materialize(old_root).local_path
        assert old_path is not None
        assert (old_path / "model.txt").read_text() == "old-model"
        assert old.artifact_catalog.artifacts()[0]["source"] == {"kind": "default", "inputs": {"model": "old-model"}}

        new = second.lifecycle.registry.get_or_create("new")
        assert new is not None
        new_root = new.repository.materialize(new.repository.start_artifact)
        assert new_root.local_path is not None
        assert (new_root.local_path / "model.txt").read_text() == "new-model"
        start = JobLoopState.from_dict(new.trainer.state).start
        assert start
        new_start = SnapshotStart.from_text(start)
        assert new_start is not None and new_start.revision == new.repository.start_artifact.revision
        assert old.served_artifact_id() == old_id != new_root.artifact_id
        peer = second.lifecycle.registry.get_or_create("peer")
        assert peer is not None
        assert (peer.repository.start_artifact, peer.serving_artifact_id()) == roots["peer"]
    finally:
        second.close()


class _NoArtifactStarts(_RootImportingComponent):
    """A component that, as Slime, starts only from its own default start."""

    def root_start(self, root: ScenarioRoot) -> str:
        if root.source.kind != "default":
            raise ValueError("this component trains only its configured weights")
        return self.base_start


@pytest.mark.integration
@pytest.mark.parametrize("component", ["weights", "harness"])
@pytest.mark.parametrize("accepts_item", [False, True])
def test_only_an_accepted_composite_item_survives_removing_the_upload_and_reloading(
    tmp_path: Path, component: str, accepts_item: bool
) -> None:
    training = _RootImportingComponent("base-model") if accepts_item else _NoArtifactStarts("base-model")
    # The deployment declares a pi harness beside the weights, which no job trains.
    live = replace(
        live_objects(training, StubInferenceRuntime(shared_by_training_scenarios=True)),
        harness=HarnessFacts(get_adapter("pi")),
    )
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
        selection = scenario.artifact_selection()
        for path in directory.iterdir():
            path.unlink()
        reloaded = dispatcher.lifecycle.registry.reload("retry")
        assert reloaded.artifact_selection() == selection
        assert reloaded.commit_number == 0
        if accepts_item:
            saved = reloaded.repository.materialize(reloaded.repository.start_artifact)
            assert saved.local_path is not None
            assert (saved.local_path / component / expected_file).read_text() == expected_text
    finally:
        dispatcher.close()


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.binary(min_size=1, max_size=128))
@example(b"w9")
def test_bad_items_reserve_no_name_and_a_repaired_root_owns_its_bytes(data: bytes) -> None:
    with TemporaryDirectory() as root_dir:
        tmp_path = Path(root_dir)
        weights = tmp_path / "weights"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        (weights / "model.safetensors").write_bytes(data)
        notes = tmp_path / "notes"
        notes.mkdir()
        (notes / "notes.txt").write_text("no weights")

        def item(directory: Path) -> ItemStart:
            return ItemStart(
                ItemIdentity("upload-1"),
                directory.as_uri(),
                DirectorySource(directory, source_version="v1", link=False),
            )

        dispatcher = weights_dispatcher(tmp_path, InMemoryRepositoryBackend.factory(), "base-model")
        try:
            with pytest.raises(ValueError, match=r"config\.json and weight files"):
                dispatcher.lifecycle.create_scenario("refused", item(notes))
            assert not dispatcher.scenarios.has("refused")
            scenario, created = dispatcher.lifecycle.create_scenario("refused", item(weights))
            assert created
            root = scenario.repository.start_artifact
            assert scenario.repository.require_current_artifact() == root and root.parent_revision is None
            (weights / "model.safetensors").write_bytes(data + b"other")
            stored = scenario.repository.materialize(root).local_path
            assert stored is not None and (stored / "model.safetensors").read_bytes() == data
            (row,) = scenario.artifact_catalog.artifacts()
            assert row["source"] == {"kind": "item", "item": "upload-1", "uri": weights.as_uri(), "version": "v1"}
        finally:
            dispatcher.close()
