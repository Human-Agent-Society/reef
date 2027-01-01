"""Multi-component snapshots: the manifest, component views, per-component specs, and commits."""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactNotFoundError, ArtifactPublicationError, ArtifactValidator
from reef.artifact.backend import DefaultStart, StoredFiles
from reef.artifact.components import AcceptAnyArtifact, ComponentSpec, ScenarioComponents, TextFileTree
from reef.artifact.composite import compose_snapshot
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.control.assembly import assemble_dispatcher
from reef.control.operations.harness import harness_artifacts, harness_manifest
from reef.control.scenario.binding import activate_snapshot
from reef.control.scenario.factory import ScenarioFactory
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import COMPONENTS_METADATA_KEY, ComponentEntry, SnapshotComponents, snapshot_components
from reef.core.snapshot import SnapshotRef
from reef.evaluation.activation import NeverActivate
from reef.observability.base import NullExperimentTracker
from reef.protocol.base import ReefError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.types.results import TrainingCommit
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent
from tests.support.serving import wait_for_serving

WEIGHTS = "weights"
HARNESS = "harness"


def tree(root: Path, files: Mapping[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text)
    return root


class _RecordingValidator(ArtifactValidator):
    def __init__(self) -> None:
        self.seen: list[Path | None] = []

    def validate(self, artifact: Artifact) -> None:
        self.seen.append(artifact.local_path)


@pytest.mark.property
def test_component_ids_and_layout_survive_manifest_storage_and_a_new_revision() -> None:
    ids = {WEIGHTS: "w1", HARNESS: "h1", "tools": "t1"}
    for size in range(1, len(ids) + 1):
        for names in permutations(ids, size):
            entries = {name: ComponentEntry(ids[name], {"note": name}) for name in names}
            manifest = SnapshotComponents(entries)
            metadata = json.loads(json.dumps({COMPONENTS_METADATA_KEY: manifest.to_dict()}))
            restored = snapshot_components(metadata)
            assert restored == manifest
            carried = restored.carried_from("snapshot")
            expected = {name: ids[name] for name in names}
            assert carried.names == names
            assert carried.artifact_ids("new-snapshot") == expected
            assert carried.entries == entries
            assert carried.single == (size == 1)
            # Publish one replacement at a time, reusing the decoded metadata as a staging buffer.
            for name in names:
                assert carried.relative_path(name) == (Path(".") if size == 1 else Path(name))
                new_id = f"{name}-2"
                metadata[COMPONENTS_METADATA_KEY][name]["artifact_id"] = new_id
                metadata[COMPONENTS_METADATA_KEY][name]["metadata"]["note"] = "updated"
                revision = snapshot_components(metadata)
                assert revision is not None and revision.names == names
                assert revision.artifact_ids("next") == {**expected, name: new_id}
                assert revision.entries == {**entries, name: ComponentEntry(new_id, {"note": "updated"})}
                assert restored.entries == carried.entries == entries
                metadata[COMPONENTS_METADATA_KEY][name] = carried.to_dict()[name]


@pytest.mark.integration
def test_absent_and_invalid_component_manifests() -> None:
    assert snapshot_components(None) is None
    assert snapshot_components({"runtime_load_id": "inc:1"}) is None

    for names in permutations((WEIGHTS, HARNESS, "tools")):
        entries = {name: ComponentEntry(f"a{i}") for i, name in enumerate(names)}
        with pytest.raises(KeyError):
            SnapshotComponents(entries).relative_path("config")
        for index, name in enumerate(names):
            other = names[index - 1]
            damaged = {**entries, name: entries[other]}
            with pytest.raises(ValueError, match="one artifact ID"):
                SnapshotComponents(damaged)
            wire = {key: {"artifact_id": entry.artifact_id} for key, entry in damaged.items()}
            with pytest.raises(ValueError, match="one artifact ID"):
                snapshot_components({COMPONENTS_METADATA_KEY: wire})
        with pytest.raises(ValueError, match="directory name"):
            SnapshotComponents({**entries, "../escape": ComponentEntry("x")})
    with pytest.raises(ValueError, match="at least one"):
        SnapshotComponents({})


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.text("abc 09é", min_size=1, max_size=45), st.integers(1, 10**6))
@example("rules", 3)
def test_composed_snapshots_route_each_capability_to_its_own_files_and_keep_the_bound_ids(
    instructions: str, step: int
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        load_id = f"inc:{step}"
        runtime = StubInferenceRuntime()
        validator = _RecordingValidator()
        components = ScenarioComponents(
            components={
                WEIGHTS: ComponentSpec(validator=validator, kind="model_adapter"),
                HARNESS: ComponentSpec(files=TextFileTree()),
            }
        )
        assert components.names == (WEIGHTS, HARNESS)
        assert not components.single
        assert components.loaded_component == WEIGHTS
        assert components.files_component == HARNESS

        weights = Artifact.local(
            tree(tmp_path / "w", {"adapter_config.json": "{}"}), metadata={"runtime_load_id": load_id}
        )
        harness = Artifact.local(tree(tmp_path / "h", {"AGENTS.md": instructions}))
        composed = compose_snapshot({WEIGHTS: weights, HARNESS: harness}, directory=tmp_path / "snapshot")

        assert composed.components is not None
        assert composed.components.names == (WEIGHTS, HARNESS)
        with pytest.raises(ArtifactNotFoundError, match="holds components"):
            _ = composed.artifact_id
        view = composed.component(WEIGHTS)
        assert view.local_path is not None
        assert view.local_path == tmp_path / "snapshot" / WEIGHTS
        assert view.artifact_id == weights.artifact_id
        assert view.ref.revision == composed.ref.revision
        assert dict(view.metadata) == {"runtime_load_id": load_id}
        assert TextFileTree().read_files(composed.component(HARNESS)) == {"AGENTS.md": instructions}
        with pytest.raises(ArtifactNotFoundError):
            composed.component("config")

        # A snapshot without a manifest is its own only component, whatever the caller names.
        assert harness.component(HARNESS) is harness
        with pytest.raises(ArtifactPublicationError, match="at least two"):
            compose_snapshot({HARNESS: harness}, directory=tmp_path / "single")
        assert components.files_component is not None
        assert components.read_files(composed) == {"AGENTS.md": instructions}

        assert composed.local_path is not None and weights.local_path is not None and harness.local_path is not None
        components.validate(weights.local_path, WEIGHTS)
        components.validate(harness.local_path, HARNESS)
        assert validator.seen == [weights.local_path]
        with pytest.raises(ValueError, match="name the component"):
            components.validate(composed.local_path)
        activate_snapshot(components, composed, runtime, "agent")
        assert runtime.activated_ids == [weights.artifact_id]


@pytest.mark.integration
def test_published_components_survive_discard_and_reselection_in_a_fresh_repository(tmp_path: Path) -> None:
    root = tmp_path / "root"
    tree(root / WEIGHTS, {"adapter_config.json": "{}"})
    tree(root / HARNESS, {"AGENTS.md": "seed"})
    backend = InMemoryRepositoryBackend("agent", directory=tmp_path / "repository")
    manifest = SnapshotComponents({WEIGHTS: ComponentEntry("w0"), HARNESS: ComponentEntry("h0")})
    root_ref = backend.register(Artifact.local(root), metadata={COMPONENTS_METADATA_KEY: manifest.to_dict()})
    repository = Repository(
        backend, root_ref, current_artifact=root_ref, checkpoint_artifact=root_ref, local_dir=tmp_path / "local"
    )

    materialized = repository.materialize(root_ref)
    assert materialized.components == manifest
    assert TextFileTree().read_files(materialized.component(HARNESS)) == {"AGENTS.md": "seed"}

    # A snapshot staged by name: the evolved harness is stored content, and the weights are the bound artifact.
    backend.contents.store("h1", tree(tmp_path / "h1", {"AGENTS.md": "evolved"}))
    staged_manifest = SnapshotComponents({WEIGHTS: ComponentEntry("w0"), HARNESS: ComponentEntry("h1")})
    staged = repository.stage_stored(
        1,
        {WEIGHTS: StoredFiles(artifact_id="w0"), HARNESS: StoredFiles(content="h1")},
        {COMPONENTS_METADATA_KEY: staged_manifest.to_dict()},
        parent=root_ref,
    )
    # The staged snapshot has no local path; a reader of one component gets its files.
    assert staged.local_path is None
    assert TextFileTree().read_files(staged.component(HARNESS)) == {"AGENTS.md": "evolved"}
    sibling_ref = backend.publish_stored(
        {WEIGHTS: StoredFiles(artifact_id="w0"), HARNESS: StoredFiles(content="h1")},
        metadata={COMPONENTS_METADATA_KEY: staged_manifest.to_dict()},
        expected_parent=root_ref,
        advance_head=False,
    )
    assert backend.current() == root_ref
    assert backend.materialize(sibling_ref).components == staged_manifest
    published = repository.publish(staged, expected_parent=root_ref, metadata=staged.metadata)
    again = repository.materialize(published)
    assert again.components == staged_manifest
    assert TextFileTree().read_files(again.component(HARNESS)) == {"AGENTS.md": "evolved"}
    assert TextFileTree().read_files(again.component(WEIGHTS)) == {"adapter_config.json": "{}"}

    assert repository.materialize(root_ref).component(HARNESS).artifact_id == "h0"
    repository = Repository(
        backend, root_ref, current_artifact=published, checkpoint_artifact=published, local_dir=tmp_path / "reader"
    )
    # Selecting is a metadata operation: the view names its artifacts and has no file.
    view = repository.select(ArtifactSelection({WEIGHTS: "w0", HARNESS: "h1"}))
    assert view.local_path is None and not any((tmp_path / "reader").rglob("*.md"))
    assert view.components is not None and view.components.artifact_ids(view.ref.revision) == {
        WEIGHTS: "w0",
        HARNESS: "h1",
    }
    assert TextFileTree().read_files(view.component(HARNESS)) == {"AGENTS.md": "evolved"}
    assert not any((tmp_path / "reader").rglob("*.md"))
    # A reader of the whole view, such as a check of the snapshot, composes it under the repository's directory.
    composed = repository.materialize(view.ref)
    assert composed.local_path is not None
    assert composed is not view and (composed.local_path / HARNESS / "AGENTS.md").read_text() == "evolved"
    # A refused selection is discarded by the view that ``select`` returned, whichever object a reader registered.
    repository.discard(view)
    assert not composed.local_path.exists()
    assert view.ref.revision not in repository.selections

    next_view = repository.select(ArtifactSelection({WEIGHTS: "w0", HARNESS: "h1"}))
    assert next_view.local_path is None
    assert TextFileTree().read_files(repository.materialize(next_view.ref).component(HARNESS)) == {
        "AGENTS.md": "evolved"
    }
    assert repository.require_checkpoint_artifact() == published
    repository.discard(next_view)


@pytest.mark.property
def test_components_reject_ambiguous_component_sets() -> None:
    for left in ("model", "model_adapter"):
        for right in ("model", "model_adapter"):
            for first, second in permutations(("a", "b")):
                with pytest.raises(ValueError, match="at most one component loads"):
                    ScenarioComponents(components={first: ComponentSpec(kind=left), second: ComponentSpec(kind=right)})
    with pytest.raises(ValueError, match="file tree"):
        ScenarioComponents(
            components={"a": ComponentSpec(files=TextFileTree()), "b": ComponentSpec(files=TextFileTree())}
        )
    with pytest.raises(ValueError, match="directory name"):
        ScenarioComponents(components={"a/b": ComponentSpec()})
    # No process holds the files of a combination, so a snapshot of several components has no check of its own.
    with pytest.raises(ValueError, match="no check of its own"):
        ScenarioComponents(components={"a": ComponentSpec(), "b": ComponentSpec()}, validator=_RecordingValidator())


def commit_inactive(scenario: Scenario, artifact: Artifact, component: str) -> None:
    """Commit a training step of ``component`` that publishes ``artifact``, which waits for a person: the rule is
    ``never`` for this step."""
    rule = scenario.activation_rule
    scenario.set_activation_rule(NeverActivate())
    scenario.training_commits.commit(
        TrainingCommit(state={}, artifact=artifact, component=component), component=component
    )
    scenario.set_activation_rule(rule)


class SeededComponent(StubTrainingComponent):
    """A training component whose scenarios start from ``files``. The tests commit each training result themselves."""

    def __init__(self, name: str, spec: ComponentSpec, files: Mapping[str, str]) -> None:
        super().__init__(name=name, spec=spec)
        self.files = files

    def stub_default_start(self) -> DefaultStart:
        return DefaultStart(files=self.files)


def two_component_live(
    runtime: StubInferenceRuntime | None = None, weights: ComponentSpec | None = None
) -> LiveObjects:
    """The live objects of a deployment with weights and a harness tree, which have one trainer each: ``runtime``
    (by default a stub that answers from each artifact) serves the weights. ``weights`` declares the weights component; None is an adapter with no
    check. The weights start from an adapter config, and the harness from ``AGENTS.md``."""
    if runtime is None:
        runtime = StubInferenceRuntime()
        # The tests read and select artifacts beside the active selection, as a runtime that answers from each does.
        runtime.answers_each_artifact = True
    return LiveObjects(
        runtime=runtime,
        training=SeededComponent(
            WEIGHTS, ComponentSpec() if weights is None else weights, {"adapter_config.json": "{}"}
        ),
        harness=SeededComponent(HARNESS, ComponentSpec(files=TextFileTree()), {"AGENTS.md": "seed"}),
    )


@pytest.mark.integration
def test_component_commits_and_rejected_steps_preserve_the_other_component_and_its_training_start(
    tmp_path: Path,
) -> None:
    runtime = StubInferenceRuntime()
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=two_component_live(runtime),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "store"),
        coordination=memory_coordination(),
    ).start()
    try:
        scenario, _ = dispatcher.lifecycle.create_scenario("agent")
        components = scenario.components
        base = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert base.components is not None
        assert base.components.names == (WEIGHTS, HARNESS)
        base_weights = base.components.entries[WEIGHTS].artifact_id
        wait_for_serving(dispatcher, "agent")
        assert runtime.activated_ids == [base_weights]
        assert components.files_component is not None
        assert components.read_files(base) == {"AGENTS.md": "seed"}

        # A harness step carries the weights forward and does not reload them.
        evolved = Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "evolved"}))
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=evolved, component=HARNESS), component=HARNESS
        )
        after_harness = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert after_harness.components is not None
        assert after_harness.components.entries[WEIGHTS].artifact_id == base_weights
        assert after_harness.components.entries[HARNESS].artifact_id == evolved.artifact_id
        assert components.read_files(after_harness) == {"AGENTS.md": "evolved"}
        assert TextFileTree().read_files(after_harness.component(WEIGHTS)) == {"adapter_config.json": "{}"}
        wait_for_serving(dispatcher, "agent")
        assert runtime.activated_ids == [base_weights]

        # A weights step activates the new weights and keeps the evolved harness.
        trained = Artifact.local(
            tree(tmp_path / "w1", {"adapter_config.json": '{"r": 8}'}), metadata={"runtime_load_id": "inc:1"}
        )
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=trained, component=WEIGHTS), component=WEIGHTS
        )
        after_weights = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert after_weights.components is not None
        assert after_weights.components.entries[WEIGHTS].artifact_id == trained.artifact_id
        # The weights' trainer stamps the artifact that its step started from.
        assert dict(after_weights.component(WEIGHTS).metadata) == {
            "runtime_load_id": "inc:1",
            "training_starts": [base_weights],
        }
        assert components.read_files(after_weights) == {"AGENTS.md": "evolved"}
        wait_for_serving(dispatcher, "agent")
        assert runtime.activated_ids[0] == base_weights
        assert set(runtime.activated_ids[1:]) == {trained.artifact_id}
        # The weights' trainer made that record, and the tree did not change: no new harness head.
        assert harness_manifest(dispatcher, "agent")["artifact_id"] == after_harness.component(HARNESS).artifact_id
        assert [row["artifact_id"] for row in harness_artifacts(dispatcher, "agent")["artifacts"]] == [
            base.component(HARNESS).artifact_id,
            after_harness.component(HARNESS).artifact_id,
        ]

        scenario.training_commits.commit(TrainingCommit(state={}, metrics={"selected": False}), component=HARNESS)
        steps = scenario.commit_number
        # The first harness artifact serves already: activating it changes nothing.
        assert scenario.artifact_changes.activate(evolved.artifact_id, HARNESS).artifact_id == evolved.artifact_id
        assert scenario.commit_number == steps
        rows = scenario.artifact_catalog.harness_rows()
        assert next(row["artifact_id"] for row in rows if row["active"]) == evolved.artifact_id
        assert all("release_id" not in row and "snapshot" not in row for row in rows)
        # Newest first: the rejected step's row (named by the first harness artifact), that snapshot, the creation.
        assert [row["operation"] for row in rows] == ["training", "training", "creation"]

        assert scenario.repository.require_checkpoint_artifact() == after_weights.ref
        wait_for_serving(dispatcher, "agent")
        assert components.read_files(
            scenario.repository.materialize(scenario.repository.require_current_artifact())
        ) == {"AGENTS.md": "evolved"}

        # A publication naming no component replaces the committing trainer's own; unknown names are refused.
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=Artifact.local(tree(tmp_path / "h2", {"AGENTS.md": "x"}))),
            component=HARNESS,
        )
        assert components.read_files(
            scenario.repository.materialize(scenario.repository.require_current_artifact())
        ) == {"AGENTS.md": "x"}
        with pytest.raises(ReefError, match="serves no component"):
            scenario.training_commits.commit(TrainingCommit(state={}, artifact=evolved, component="config"))

        # Activating the harness-only step's harness binds it to the weights served now: no weights reload.
        served_before = len(runtime.activated_ids)
        tip = scenario.repository.checkpoint_artifact
        assert tip is not None
        activated = scenario.artifact_changes.activate(evolved.artifact_id, HARNESS)
        assert activated.artifact_id == evolved.artifact_id
        served = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert served.component(HARNESS).artifact_id == activated.artifact_id
        assert served.components is not None
        assert served.components.entries[WEIGHTS].artifact_id == trained.artifact_id
        assert components.read_files(served) == {"AGENTS.md": "evolved"}
        wait_for_serving(dispatcher, "agent")
        assert runtime.activated_ids[served_before:] == []
        assert harness_manifest(dispatcher, "agent")["artifact_id"] == after_harness.component(HARNESS).artifact_id

        # Activating the root's weights loads them and keeps the served harness; the chain tip stays. The root
        # snapshot made its artifacts, so their artifact_id is the root snapshot's.
        base_weights_id = base.components.artifact_ids(base.ref.revision)[WEIGHTS]
        assert base_weights_id == base.component(WEIGHTS).artifact_id
        assert base_weights_id != scenario.repository.start_artifact.revision
        trained_weights = scenario.artifact_status()[WEIGHTS]["training_start"]
        scenario.artifact_changes.activate(base_weights_id, WEIGHTS)
        # The activation moves the weights' active artifact; their training start stays on the trained weights.
        assert scenario.artifact_status()[WEIGHTS] == {"active": base_weights_id, "training_start": trained_weights}
        assert trained_weights != base_weights_id
        served = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert served.components is not None
        assert served.components.entries[WEIGHTS].artifact_id == base_weights
        assert components.read_files(served) == {"AGENTS.md": "evolved"}
        wait_for_serving(dispatcher, "agent")
        assert runtime.activated_ids[served_before:] == [base_weights]
        assert scenario.repository.checkpoint_artifact == tip

        # A harness step that waits for a person is made on the chain tip; activating its harness binds it to the weights
        # served now.
        held = Artifact.local(tree(tmp_path / "h3", {"AGENTS.md": "held"}))
        commit_inactive(scenario, held, HARNESS)
        assert components.read_files(
            scenario.repository.materialize(scenario.repository.require_current_artifact())
        ) == {"AGENTS.md": "evolved"}
        held_record = scenario.store.history()[-1]
        held_ref = held_record.snapshot
        assert held_ref.parent_revision == tip.revision
        # The held artifact is the chain tip, the parent of the next publication, but does not serve.
        assert scenario.repository.checkpoint_artifact == held_ref and not held_record.activated
        scenario.artifact_changes.activate(held.artifact_id, HARNESS)
        served = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert served.components is not None
        assert served.components.entries[WEIGHTS].artifact_id == base_weights
        assert components.read_files(served) == {"AGENTS.md": "held"}
        assert harness_manifest(dispatcher, "agent")["artifact_id"] == held.artifact_id

        # Weights that wait for a person are activated as weights, under the tree served by then.
        held_weights = Artifact.local(
            tree(tmp_path / "w3", {"adapter_config.json": '{"r": 32}'}), metadata={"runtime_load_id": "inc:3"}
        )
        commit_inactive(scenario, held_weights, WEIGHTS)
        held_weights_snapshot = scenario.store.history()[-1].snapshot.revision
        newest = Artifact.local(tree(tmp_path / "h4", {"AGENTS.md": "newest"}))
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=newest, component=HARNESS), component=HARNESS
        )
        scenario.artifact_changes.activate(held_weights.artifact_id, WEIGHTS)
        served = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert served.components is not None
        assert served.components.entries[WEIGHTS].artifact_id == held_weights.artifact_id
        assert components.read_files(served) == {"AGENTS.md": "newest"}
        wait_for_serving(dispatcher, "agent")
        assert runtime.activated_ids[-1] == held_weights.artifact_id
        # That activation changed no tree: the harness head and catalog stay at the newest harness step.
        assert harness_manifest(dispatcher, "agent")["artifact_id"] == newest.artifact_id
        catalog = harness_artifacts(dispatcher, "agent")["artifacts"]
        assert catalog[-1]["artifact_id"] == newest.artifact_id
        assert f"{held_weights_snapshot}:{HARNESS}" not in {row["artifact_id"] for row in catalog}
        # The artifact listing marks each component's active artifact.
        active = {
            row["component"]: row["artifact_id"] for row in scenario.artifact_catalog.artifacts() if row["active"]
        }
        assert active == {WEIGHTS: held_weights.artifact_id, HARNESS: newest.artifact_id}
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_checkpoint_rebuilds_the_selection_after_repeated_loss_of_history_and_refused_restores(
    tmp_path: Path, monkeypatch: Any
) -> None:
    repositories = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with closing(SQLiteScenarioStorage(tmp_path / "store")) as storage:
        factory = ScenarioFactory(
            repositories,
            live=two_component_live(),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=storage,
            experiment_tracker=NullExperimentTracker(),
        )
        with closing(factory.load_or_create("agent")) as scenario:
            initial = {name: state["active"] for name, state in scenario.artifact_status().items()}
            scenario.training_commits.commit(
                TrainingCommit(
                    state={}, artifact=Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "one"})), component=HARNESS
                ),
                component=HARNESS,
            )
            after_first = {name: state["active"] for name, state in scenario.artifact_status().items()}
            scenario.training_commits.commit(
                TrainingCommit(
                    state={},
                    artifact=Artifact.local(tree(tmp_path / "w1", {"adapter_config.json": '{"r":8}'})),
                    component=WEIGHTS,
                ),
                component=WEIGHTS,
            )
            weights_id = scenario.artifact_status()[WEIGHTS]["active"]
            commit_inactive(scenario, Artifact.local(tree(tmp_path / "h2", {"AGENTS.md": "held"})), HARNESS)
            starts = {name: state["training_start"] for name, state in scenario.artifact_status().items()}
            checkpoint = scenario.repository.require_checkpoint_artifact()
            artifacts = {row["artifact_id"] for row in scenario.artifact_catalog.artifacts()}

            def refuse_publication(*args: Any, **kwargs: Any) -> None:
                pytest.fail("selecting existing artifacts must not publish storage")

            publish = scenario.repository.backend.publish
            monkeypatch.setattr(scenario.repository.backend, "publish", refuse_publication)
            original_harness, first_harness = initial[HARNESS], after_first[HARNESS]
            assert original_harness is not None and first_harness is not None
            scenario.artifact_changes.activate(original_harness, HARNESS)
            assert scenario.artifact_status()[WEIGHTS]["active"] == weights_id
            scenario.artifact_changes.serve(first_harness, HARNESS)
            assert scenario.artifact_changes.restore(1) == after_first
            assert {name: state["training_start"] for name, state in scenario.artifact_status().items()} == starts
            assert {row["artifact_id"] for row in scenario.artifact_catalog.artifacts()} == artifacts
            assert scenario.repository.require_checkpoint_artifact() == checkpoint
            scenario.training_commits.commit(TrainingCommit(state={}))
            active = scenario.repository.require_current_artifact()
            assert active.selection_view

        # The next process has no materialized views. Only operation records and original artifact bytes survive.
        shutil.rmtree(tmp_path / "staged")
        with closing(factory.load_or_create("agent")) as recovered:
            assert recovered.repository.require_current_artifact() == active
            assert recovered.repository.require_checkpoint_artifact() == checkpoint
            assert {name: state["active"] for name, state in recovered.artifact_status().items()} == after_first
            assert {name: state["training_start"] for name, state in recovered.artifact_status().items()} == starts
            served = recovered.artifact_catalog.served_beside()[first_harness]
            beside = recovered.repository.select(served.selection)
            assert beside.component(WEIGHTS).artifact_id == weights_id
            assert beside.component(HARNESS).artifact_id == after_first[HARNESS]
            assert [record.operation for record in recovered.store.history()][-4:] == [
                "activate",
                "serve",
                "restore",
                "training",
            ]
            # A later held checkpoint stores the current selection independently of the operation history.
            monkeypatch.setattr(recovered.repository.backend, "publish", publish)
            commit_inactive(recovered, Artifact.local(tree(tmp_path / "h3", {"AGENTS.md": "also held"})), HARNESS)
            recovered_checkpoint = recovered.repository.require_checkpoint_artifact()
        shutil.rmtree(tmp_path / "staged")
        for restart in range(2):
            with closing(SQLiteScenarioStorage(tmp_path / f"empty-store-{restart}")) as empty_storage:
                checkpoint_factory = ScenarioFactory(
                    repositories,
                    live=two_component_live(),
                    scenario_storage=empty_storage,
                    experiment_tracker=NullExperimentTracker(),
                )
                with closing(checkpoint_factory.load_or_create("agent")) as recovered:
                    assert recovered.repository.require_current_artifact() == active
                    assert {
                        name: state["active"] for name, state in recovered.artifact_status().items()
                    } == after_first
                    view = recovered.repository.materialize(active)
                    assert view.component(WEIGHTS).artifact_id == after_first[WEIGHTS]
                    assert view.component(HARNESS).artifact_id == after_first[HARNESS]
                    before = recovered.commit_number
                    with pytest.raises(ValueError, match="earlier operation history is unavailable"):
                        recovered.artifact_changes.restore(recovered.commit_number)
                    assert recovered.commit_number == before
                    assert recovered.repository.require_current_artifact() == active
                    assert recovered.repository.require_checkpoint_artifact() == recovered_checkpoint
                    # The creation remains a known selection even when the intervening operations were lost.
                    if restart:
                        assert recovered.artifact_changes.restore(0) == initial
                        assert {key: value["active"] for key, value in recovered.artifact_status().items()} == initial


@pytest.mark.integration
@pytest.mark.parametrize("count", [2, 6])
def test_all_readers_reuse_one_recomposed_snapshot_while_the_head_moves(
    count: int, tmp_path: Path, monkeypatch: Any
) -> None:
    root = compose_snapshot(
        {
            WEIGHTS: Artifact.local(tree(tmp_path / "weights", {"adapter_config.json": "{}"})),
            HARNESS: Artifact.local(tree(tmp_path / "harness", {"AGENTS.md": "seed"})),
        },
        directory=tmp_path / "composed",
    )
    backend = InMemoryRepositoryBackend("agent", directory=tmp_path / "repository")
    initial = backend.register(root, metadata=root.metadata)
    repository = Repository(backend, initial, current_artifact=initial)
    selection = repository.selection(initial, (WEIGHTS, HARNESS))
    reference = repository.select(selection).ref
    recovered = Repository(backend, initial, current_artifact=initial)
    recovered.remember_selection(reference, selection)
    entered, duplicate, resume = (threading.Event() for _ in range(3))
    ready = threading.Barrier(count, timeout=60)

    def compose_once(components: Mapping[str, Artifact], *, directory: Path) -> Artifact:
        if entered.is_set():
            duplicate.set()
        entered.set()
        if not resume.wait(timeout=60):
            raise TimeoutError("test did not release composition")
        return compose_snapshot(components, directory=directory)

    def reader() -> Artifact:
        ready.wait()
        return recovered.materialize(reference)

    monkeypatch.setattr("reef.artifact.repository.compose_snapshot", compose_once)
    with ThreadPoolExecutor(max_workers=count) as readers:
        first = readers.submit(recovered.materialize, reference)
        try:
            assert entered.wait(timeout=60)
            others = [readers.submit(reader) for _ in range(count - 1)]
            ready.wait()
            # Head compare-and-swap is independent of a reader's blocked filesystem work.
            recovered.activate(initial, expected=initial)
        finally:
            resume.set()
        view = first.result(timeout=60)
        assert all(other.result(timeout=60) is view for other in others)
    assert recovered.materialize(reference) is view
    assert not duplicate.is_set()
    assert view.ref == reference
    assert TextFileTree().read_files(view.component(HARNESS)) == {"AGENTS.md": "seed"}
    assert TextFileTree().read_files(view.component(WEIGHTS)) == {"adapter_config.json": "{}"}


@pytest.mark.integration
def test_held_and_seed_artifacts_can_be_selected_repeatedly_without_readmission(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class TrainedWeights(ArtifactValidator):
        """A training admission check that refuses the scenario's default seed."""

        def validate(self, artifact: Artifact) -> None:
            if TextFileTree().read_files(artifact.materialize()) == {"adapter_config.json": "{}"}:
                raise ReefError("default weights are not a trained candidate")

    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=two_component_live(weights=ComponentSpec(validator=TrainedWeights())),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "store"),
        coordination=memory_coordination(),
    ).start()
    try:
        scenario, _ = dispatcher.lifecycle.create_scenario("agent")
        initial = scenario.artifact_status()
        for step in (1, 2):
            scenario.training_commits.commit(
                TrainingCommit(
                    state={},
                    component=HARNESS,
                    artifact=Artifact.local(tree(tmp_path / f"h{step}", {"AGENTS.md": f"harness {step}"})),
                ),
                component=HARNESS,
            )
        held = Artifact.local(tree(tmp_path / "held", {"AGENTS.md": "held"}))
        commit_inactive(scenario, held, HARNESS)

        def refuse(self: ArtifactValidator, artifact: Artifact) -> None:
            raise ReefError("refused by the validator")

        monkeypatch.setattr(AcceptAnyArtifact, "validate", refuse)
        for _ in range(2):
            scenario.artifact_changes.activate(held.artifact_id, HARNESS)
            assert scenario.artifact_status()[HARNESS]["active"] == held.artifact_id
            selected = scenario.artifact_changes.restore(1)
            view = scenario.repository.materialize(scenario.repository.require_current_artifact())
            assert TextFileTree().read_files(view.component(HARNESS)) == {"AGENTS.md": "harness 1"}
            assert selected[WEIGHTS] == scenario.artifact_status()[WEIGHTS]["active"] == initial[WEIGHTS]["active"]
            scenario.artifact_changes.restore(0)
            assert scenario.artifact_status()[HARNESS]["active"] == initial[HARNESS]["active"] != held.artifact_id
        wait_for_serving(dispatcher, "agent")
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_replaying_an_interrupted_activation_moves_the_head_exactly_once_across_restarts(
    tmp_path: Path, monkeypatch: Any
) -> None:
    repositories = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with closing(SQLiteScenarioStorage(tmp_path / "store")) as storage:
        factory = ScenarioFactory(
            repositories,
            live=two_component_live(),
            scenario_storage=storage,
            experiment_tracker=NullExperimentTracker(),
        )
        with closing(factory.load_or_create("agent")) as scenario:
            commit_inactive(scenario, Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "held"})), HARNESS)
            checkpoint = scenario.repository.require_checkpoint_artifact()
            selected_id = scenario.repository.materialize(checkpoint).component(HARNESS).artifact_id
            previous = scenario.repository.require_current_artifact()

            def interrupted(*args: Any, **kwargs: Any) -> None:
                raise RuntimeError("process stopped after append")

            monkeypatch.setattr(scenario.repository, "activate", interrupted)
            with pytest.raises(RuntimeError, match="process stopped"):
                scenario.artifact_changes.activate(selected_id, HARNESS)
            assert scenario.repository.require_current_artifact() == previous
            assert scenario.store.history()[-1].selection is not None
            recorded = scenario.store.history()
        for _ in range(3):
            with closing(factory.load_or_create("agent")) as recovered:
                assert recovered.commit_number == 2
                assert recovered.artifact_status()[HARNESS]["active"] == selected_id
                assert recovered.repository.require_checkpoint_artifact() == checkpoint
                assert (
                    recovered.repository.materialize(recovered.repository.require_current_artifact())
                    .component(HARNESS)
                    .artifact_id
                    == selected_id
                )

                assert recovered.store.history() == recorded
                assert recovered.artifact_changes.activate(selected_id, HARNESS).artifact_id == selected_id
                assert recovered.commit_number == 2
                assert recovered.store.history() == recorded


@pytest.mark.integration
def test_a_held_harness_serves_with_the_latest_weights_after_its_parent_is_removed(tmp_path: Path) -> None:
    """An activation reads the active selection and the artifact's snapshot only: the creation's bytes may be gone."""
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=two_component_live(),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "store"),
        coordination=memory_coordination(),
    ).start()
    try:
        scenario, _ = dispatcher.lifecycle.create_scenario("agent")
        wait_for_serving(dispatcher, "agent")
        components = scenario.components
        assert components.files_component is not None
        creation = scenario.repository.materialize(scenario.repository.require_current_artifact())
        held = Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "held"}))
        commit_inactive(scenario, held, HARNESS)
        later = Artifact.local(
            tree(tmp_path / "w1", {"adapter_config.json": '{"r": 8}'}), metadata={"runtime_load_id": "inc:1"}
        )
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=later, component=WEIGHTS), component=WEIGHTS
        )
        wait_for_serving(dispatcher, "agent")
        assert creation.local_path is not None
        # Retire the parent in one operation. A recursive removal can race a serving reader
        # creating a component directory. Pytest removes the retired tree after dispatcher shutdown.
        creation.local_path.rename(tmp_path / "retired-parent")
        assert not creation.local_path.exists()
        scenario.artifact_changes.activate(held.artifact_id, HARNESS)
        wait_for_serving(dispatcher, "agent")
        served = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert served.components is not None
        assert served.components.entries[WEIGHTS].artifact_id == later.artifact_id
        assert components.read_files(served) == {"AGENTS.md": "held"}
        assert served.component(HARNESS).artifact_id == held.artifact_id
        assert TextFileTree().read_files(served.component(WEIGHTS)) == {"adapter_config.json": '{"r": 8}'}
        # An identical request reuses this selection without another commit or a parent read.
        assert scenario.artifact_changes.activate(held.artifact_id, HARNESS).artifact_id == held.artifact_id
        assert not creation.local_path.exists()
        assert scenario.commit_number == 3
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize("count", [2, 6])
def test_racing_readers_create_one_seedless_leaf_and_preserve_its_sibling(
    count: int, tmp_path: Path, monkeypatch: Any
) -> None:
    snapshot = tmp_path / "snapshot"
    tree(snapshot / HARNESS, {"AGENTS.md": "seed"})
    manifest = SnapshotComponents({HARNESS: ComponentEntry("h1"), WEIGHTS: ComponentEntry("w1")})
    artifact = Artifact(
        SnapshotRef("rel-1", None),
        None,
        local_path=snapshot,
        metadata={COMPONENTS_METADATA_KEY: manifest.to_dict()},
    )
    barrier = threading.Barrier(count)
    mkdir = Path.mkdir

    def paced(path: Path, *args: Any, **kwargs: Any) -> None:
        if path == snapshot / WEIGHTS:
            # All readers are past the existence check when they get here.
            barrier.wait(timeout=60)
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", paced)
    with ThreadPoolExecutor(max_workers=count) as readers:
        reads = [readers.submit(artifact.component, WEIGHTS) for _ in range(count)]
        assert [read.result(timeout=60).local_path for read in reads] == [snapshot / WEIGHTS] * count
    assert (snapshot / WEIGHTS).is_dir()

    monkeypatch.setattr(Path, "mkdir", mkdir)
    assert all(result.result().artifact_id == "w1" for result in reads)
    (snapshot / WEIGHTS / "trained").write_text("persisted")
    assert TextFileTree().read_files(artifact.component(WEIGHTS)) == {"trained": "persisted"}
    assert TextFileTree().read_files(artifact.component(HARNESS)) == {"AGENTS.md": "seed"}


def test_stored_snapshot_contract() -> None:
    from reef.artifact.git_lfs_contents import manifest_metadata, manifest_parent, manifest_text
    from reef.core.snapshot import decode_snapshot_ref

    assert decode_snapshot_ref({"kind": "snapshot", "revision": "abc"}) == SnapshotRef("abc", None)
    assert manifest_parent({}) is None
    assert manifest_metadata({"source": {}}) == {}
    assert manifest_text(parent_revision=None, source={}, metadata={"artifact_id": "old"}) == (
        '{\n  "metadata": {\n    "artifact_id": "old"\n  },\n  "parent_revision": null,\n  "source": {}\n}\n'
    )
    with pytest.raises(ValueError, match="metadata"):
        manifest_metadata({"metadata": None})
    with pytest.raises(TypeError, match="parent_revision"):
        manifest_parent({"parent_revision": 1})
