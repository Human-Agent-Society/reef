"""Multi-component snapshots: the manifest, component views, per-component specs, and commits."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime
from tests.support.serving import wait_for_serving

from reef.artifact.artifact import Artifact, ArtifactNotFoundError, ArtifactPublicationError, ArtifactValidator
from reef.artifact.backend import DefaultStart, StoredFiles
from reef.artifact.components import AcceptAnyArtifact, ComponentSpec, ScenarioComponents, TextFileTree
from reef.artifact.composite import compose_snapshot
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.control.assembly import assemble_dispatcher
from reef.control.operations.harness import harness_artifacts, harness_manifest
from reef.control.recipe.base import Recipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.scenario.binding import activate_snapshot
from reef.control.scenario.factory import ScenarioFactory
from reef.control.scenario.live_objects import LiveObjects
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import COMPONENTS_METADATA_KEY, ComponentEntry, SnapshotComponents, snapshot_components
from reef.core.snapshot import SnapshotRef
from reef.evaluation.activation import activation_reference
from reef.observability.base import NullExperimentTracker
from reef.protocol.base import ReefError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.types.results import TrainingCommit

WEIGHTS = "weights"
HARNESS = "harness"
#: The changed kinds of a step held for review: the test recipe's activation rule does not activate it.
HELD = frozenset({"held"})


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


@pytest.mark.unit
def test_manifest_preserves_component_ids_without_a_combination_identity() -> None:
    single = SnapshotComponents({WEIGHTS: ComponentEntry("w1")})
    assert single.single
    assert single.artifact_ids("snapshot") == {WEIGHTS: "w1"}
    assert single.relative_path(WEIGHTS) == Path(".")

    both = SnapshotComponents({WEIGHTS: ComponentEntry("w1"), HARNESS: ComponentEntry("h1", {"note": "seed"})})
    assert not both.single
    assert both.names == (WEIGHTS, HARNESS)
    assert both.artifact_ids("snapshot") == {WEIGHTS: "w1", HARNESS: "h1"}
    reordered = SnapshotComponents({HARNESS: ComponentEntry("h1"), WEIGHTS: ComponentEntry("w1")})
    assert reordered.artifact_ids("other-snapshot") == both.artifact_ids("snapshot")
    assert both.relative_path(HARNESS) == Path(HARNESS)
    assert SnapshotComponents.from_dict(both.to_dict()) == both
    assert snapshot_components({COMPONENTS_METADATA_KEY: both.to_dict()}) == both
    assert snapshot_components(None) is None
    assert snapshot_components({"runtime_load_id": "inc:1"}) is None

    with pytest.raises(KeyError):
        both.relative_path("config")
    with pytest.raises(ValueError, match="directory name"):
        SnapshotComponents({"../escape": ComponentEntry("x")})
    with pytest.raises(ValueError, match="at least one"):
        SnapshotComponents({})


@pytest.mark.unit
def test_component_views_of_a_composed_snapshot(tmp_path: Path) -> None:
    weights = Artifact.local(
        tree(tmp_path / "w", {"adapter_config.json": "{}"}), metadata={"runtime_load_id": "inc:3"}
    )
    harness = Artifact.local(tree(tmp_path / "h", {"AGENTS.md": "rules"}))
    composed = compose_snapshot({WEIGHTS: weights, HARNESS: harness}, directory=tmp_path / "snapshot")

    assert composed.components is not None
    assert composed.components.names == (WEIGHTS, HARNESS)
    with pytest.raises(ArtifactNotFoundError, match="holds components"):
        _ = composed.artifact_id
    view = composed.component(WEIGHTS)
    assert view.local_path == tmp_path / "snapshot" / WEIGHTS
    assert view.artifact_id == weights.artifact_id
    assert view.ref.revision == composed.ref.revision
    assert dict(view.metadata) == {"runtime_load_id": "inc:3"}
    assert TextFileTree().read_files(composed.component(HARNESS)) == {"AGENTS.md": "rules"}
    with pytest.raises(ArtifactNotFoundError):
        composed.component("config")

    # A snapshot without a manifest is its own only component, whatever the caller names.
    assert harness.component(HARNESS) is harness
    with pytest.raises(ArtifactPublicationError, match="at least two"):
        compose_snapshot({HARNESS: harness}, directory=tmp_path / "single")


@pytest.mark.unit
def test_materialized_snapshots_keep_their_manifest_and_composed_staging_carries_components(tmp_path: Path) -> None:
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
    published = repository.publish(staged, expected_parent=root_ref, metadata=staged.metadata)
    again = repository.materialize(published)
    assert again.components == staged_manifest
    assert TextFileTree().read_files(again.component(HARNESS)) == {"AGENTS.md": "evolved"}
    assert TextFileTree().read_files(again.component(WEIGHTS)) == {"adapter_config.json": "{}"}


@pytest.mark.unit
def test_a_view_of_a_selection_has_no_file_until_it_is_read_and_a_discard_removes_what_a_reader_made(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    tree(root / WEIGHTS, {"adapter_config.json": "{}"})
    tree(root / HARNESS, {"AGENTS.md": "seed"})
    backend = InMemoryRepositoryBackend("agent", directory=tmp_path / "repository")
    manifest = SnapshotComponents({WEIGHTS: ComponentEntry("w0"), HARNESS: ComponentEntry("h0")})
    root_ref = backend.register(Artifact.local(root), metadata={COMPONENTS_METADATA_KEY: manifest.to_dict()})
    backend.contents.store("h1", tree(tmp_path / "h1", {"AGENTS.md": "evolved"}))
    backend.publish_stored(
        {WEIGHTS: StoredFiles(artifact_id="w0"), HARNESS: StoredFiles(content="h1")},
        metadata={
            COMPONENTS_METADATA_KEY: SnapshotComponents(
                {WEIGHTS: ComponentEntry("w0"), HARNESS: ComponentEntry("h1")}
            ).to_dict()
        },
        expected_parent=root_ref,
        advance_head=False,
    )
    repository = Repository(
        backend, root_ref, current_artifact=root_ref, checkpoint_artifact=root_ref, local_dir=tmp_path / "local"
    )

    # Selecting is a metadata operation: the view names its artifacts and has no file.
    view = repository.select(ArtifactSelection({WEIGHTS: "w0", HARNESS: "h1"}))
    assert view.local_path is None and not any((tmp_path / "local").rglob("*.md"))
    assert view.components is not None and view.components.artifact_ids(view.ref.revision) == {
        WEIGHTS: "w0",
        HARNESS: "h1",
    }
    assert TextFileTree().read_files(view.component(HARNESS)) == {"AGENTS.md": "evolved"}
    assert not any((tmp_path / "local").rglob("*.md"))
    # A reader of the whole view, such as a check of the snapshot, composes it under the repository's directory.
    composed = repository.materialize(view.ref)
    assert composed is not view and (composed.local_path / HARNESS / "AGENTS.md").read_text() == "evolved"
    # A refused selection is discarded by the view that ``select`` returned, whichever object a reader registered.
    repository.discard(view)
    assert not composed.local_path.exists()
    assert view.ref.revision not in repository.selections


@pytest.mark.unit
def test_components_route_each_capability_to_its_component(tmp_path: Path) -> None:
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

    weights = Artifact.local(tree(tmp_path / "w", {"adapter_config.json": "{}"}))
    harness = Artifact.local(tree(tmp_path / "h", {"AGENTS.md": "rules"}))
    first = compose_snapshot({WEIGHTS: weights, HARNESS: harness}, directory=tmp_path / "r1")
    assert components.files_component is not None
    assert components.read_files(first) == {"AGENTS.md": "rules"}

    # Each component is checked alone, on its own files.
    components.validate(weights.local_path, WEIGHTS)
    components.validate(harness.local_path, HARNESS)
    assert validator.seen == [weights.local_path]
    with pytest.raises(ValueError, match="name the component"):
        components.validate(first.local_path)
    activate_snapshot(components, first, runtime, "agent")
    assert runtime.activated_ids == [weights.artifact_id]


@pytest.mark.unit
def test_components_reject_ambiguous_component_sets() -> None:
    with pytest.raises(ValueError, match="at most one component loads"):
        ScenarioComponents(components={"a": ComponentSpec(kind="model"), "b": ComponentSpec(kind="model_adapter")})
    with pytest.raises(ValueError, match="file tree"):
        ScenarioComponents(
            components={"a": ComponentSpec(files=TextFileTree()), "b": ComponentSpec(files=TextFileTree())}
        )
    with pytest.raises(ValueError, match="directory name"):
        ScenarioComponents(components={"a/b": ComponentSpec()})
    # No process holds the files of a combination, so a snapshot of several components has no check of its own.
    with pytest.raises(ValueError, match="no check of its own"):
        ScenarioComponents(components={"a": ComponentSpec(), "b": ComponentSpec()}, validator=_RecordingValidator())


def two_component_recipe() -> CompositeRecipe:
    """A composite whose scenario serves the weights and the harness of the deployment (``two_component_live``).
    Each component has one trainer that only reads records. The activation rule holds a step that changes a
    ``held`` kind for review."""
    return CompositeRecipe(
        components={WEIGHTS: Recipe(), HARNESS: Recipe()},
        activation=activation_reference({"module": "always", "config": {"review_kinds": sorted(HELD)}}),
    )


def two_component_live(
    runtime: StubInferenceRuntime | None = None, weights: ComponentSpec | None = None
) -> LiveObjects:
    """The live objects of a deployment that declares weights and a harness tree, which no job trains: ``runtime``
    (by default a stub that answers from each artifact) serves the weights. ``weights`` declares the weights component; None is an adapter with no
    check. The weights start from an adapter config, and the harness from ``AGENTS.md``."""
    if runtime is None:
        runtime = StubInferenceRuntime()
        # The tests read and select artifacts beside the active selection, as a runtime that answers from each does.
        runtime.answers_each_artifact = True
    return LiveObjects(
        runtime=runtime,
        training=DeclaredFacts(
            ComponentSpec() if weights is None else weights,
            DefaultStart(files={"adapter_config.json": "{}"}),
            name="weights",
        ),
        harness=DeclaredFacts(
            ComponentSpec(files=TextFileTree()), DefaultStart(files={"AGENTS.md": "seed"}), name="harness"
        ),
    )


@pytest.mark.unit
def test_multi_component_scenario_commits_one_component_and_carries_the_rest(tmp_path: Path) -> None:
    runtime = StubInferenceRuntime()
    recipe = two_component_recipe()
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=two_component_live(runtime),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "store"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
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

        # A harness step held for review is made on the chain tip; activating its harness binds it to the weights
        # served now.
        held = Artifact.local(tree(tmp_path / "h3", {"AGENTS.md": "held"}))
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=held, component=HARNESS, changed_kinds=HELD), component=HARNESS
        )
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

        # Weights held for review are activated as weights, under the tree served by then.
        held_weights = Artifact.local(
            tree(tmp_path / "w3", {"adapter_config.json": '{"r": 32}'}), metadata={"runtime_load_id": "inc:3"}
        )
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=held_weights, component=WEIGHTS, changed_kinds=HELD), component=WEIGHTS
        )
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


@pytest.mark.unit
def test_selections_restore_and_recover_without_publishing_artifacts(tmp_path: Path, monkeypatch: Any) -> None:
    repositories = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with closing(SQLiteScenarioStorage(tmp_path / "store")) as storage:
        factory = ScenarioFactory(
            repositories,
            live=two_component_live(),
            local_artifact_dir=tmp_path / "staged",
            scenario_storage=storage,
            experiment_tracker=NullExperimentTracker(),
            recipes=FixedRecipe(two_component_recipe()),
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
            scenario.training_commits.commit(
                TrainingCommit(
                    state={},
                    artifact=Artifact.local(tree(tmp_path / "h2", {"AGENTS.md": "held"})),
                    component=HARNESS,
                    changed_kinds=HELD,
                ),
                component=HARNESS,
            )
            starts = {name: state["training_start"] for name, state in scenario.artifact_status().items()}
            checkpoint = scenario.repository.require_checkpoint_artifact()
            artifacts = {row["artifact_id"] for row in scenario.artifact_catalog.artifacts()}

            def refuse_publication(*args: Any, **kwargs: Any) -> None:
                pytest.fail("selecting existing artifacts must not publish storage")

            publish = scenario.repository.backend.publish
            monkeypatch.setattr(scenario.repository.backend, "publish", refuse_publication)
            scenario.artifact_changes.activate(initial[HARNESS], HARNESS)
            assert scenario.artifact_status()[WEIGHTS]["active"] == weights_id
            scenario.artifact_changes.serve(after_first[HARNESS], HARNESS)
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
            served = recovered.artifact_catalog.served_beside()[after_first[HARNESS]]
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
            recovered.training_commits.commit(
                TrainingCommit(
                    state={},
                    artifact=Artifact.local(tree(tmp_path / "h3", {"AGENTS.md": "also held"})),
                    component=HARNESS,
                    changed_kinds=HELD,
                ),
                component=HARNESS,
            )
        shutil.rmtree(tmp_path / "staged")
        with closing(SQLiteScenarioStorage(tmp_path / "empty-store")) as empty_storage:
            checkpoint_factory = ScenarioFactory(
                repositories,
                live=two_component_live(),
                scenario_storage=empty_storage,
                experiment_tracker=NullExperimentTracker(),
                recipes=FixedRecipe(two_component_recipe()),
            )
            with closing(checkpoint_factory.load_or_create("agent")) as recovered:
                assert recovered.repository.require_current_artifact() == active
                assert {name: state["active"] for name, state in recovered.artifact_status().items()} == after_first
                view = recovered.repository.materialize(active)
                assert view.component(WEIGHTS).artifact_id == after_first[WEIGHTS]
                assert view.component(HARNESS).artifact_id == after_first[HARNESS]
                with pytest.raises(ValueError, match="earlier operation history is unavailable"):
                    recovered.artifact_changes.restore(recovered.commit_number)
                # The creation remains a known selection even when the intervening operations were lost.
                assert recovered.artifact_changes.restore(0) == initial


@pytest.mark.unit
def test_concurrent_first_readers_share_one_selection_view(tmp_path: Path, monkeypatch: Any) -> None:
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
    entered, duplicate, resume, second_started = (threading.Event() for _ in range(4))

    def compose_once(components: Mapping[str, Artifact], *, directory: Path) -> Artifact:
        if entered.is_set():
            duplicate.set()
        entered.set()
        if not resume.wait(timeout=5):
            raise TimeoutError("test did not release composition")
        return compose_snapshot(components, directory=directory)

    def second_reader() -> Artifact:
        second_started.set()
        return recovered.materialize(reference)

    monkeypatch.setattr("reef.artifact.repository.compose_snapshot", compose_once)
    with ThreadPoolExecutor(max_workers=2) as readers:
        first = readers.submit(recovered.materialize, reference)
        try:
            assert entered.wait(timeout=5)
            second = readers.submit(second_reader)
            assert second_started.wait(timeout=5)
            assert not duplicate.wait(timeout=0.05)
            # Head compare-and-swap is independent of a reader's blocked filesystem work.
            recovered.activate(initial, expected=initial)
        finally:
            resume.set()
        first_view, second_view = first.result(timeout=5), second.result(timeout=5)
    assert first_view is second_view
    assert first_view.component(HARNESS).local_path.joinpath("AGENTS.md").read_text() == "seed"


@pytest.mark.unit
def test_restoring_a_selection_does_not_readmit_unchanged_component_artifacts(tmp_path: Path) -> None:
    class TrainedWeights(ArtifactValidator):
        """A training admission check that refuses the scenario's default seed."""

        def validate(self, artifact: Artifact) -> None:
            if artifact.materialize().local_path.joinpath("adapter_config.json").read_text() == "{}":
                raise ReefError("default weights are not a trained candidate")

    with closing(SQLiteScenarioStorage(tmp_path / "store")) as storage:
        factory = ScenarioFactory(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=two_component_live(weights=ComponentSpec(validator=TrainedWeights())),
            scenario_storage=storage,
            experiment_tracker=NullExperimentTracker(),
            recipes=FixedRecipe(two_component_recipe()),
        )
        with closing(factory.load_or_create("agent")) as scenario:
            for step in (1, 2):
                scenario.training_commits.commit(
                    TrainingCommit(
                        state={},
                        component=HARNESS,
                        artifact=Artifact.local(tree(tmp_path / f"h{step}", {"AGENTS.md": f"harness {step}"})),
                    ),
                    component=HARNESS,
                )
            selected = scenario.artifact_changes.restore(1)
            view = scenario.repository.materialize(scenario.repository.require_current_artifact())
            assert view.component(HARNESS).local_path.joinpath("AGENTS.md").read_text() == "harness 1"
            assert selected[WEIGHTS] == scenario.artifact_status()[WEIGHTS]["active"]


@pytest.mark.unit
def test_selection_recovers_after_record_append_before_head_movement(tmp_path: Path, monkeypatch: Any) -> None:
    repositories = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with closing(SQLiteScenarioStorage(tmp_path / "store")) as storage:
        factory = ScenarioFactory(
            repositories,
            live=two_component_live(),
            scenario_storage=storage,
            experiment_tracker=NullExperimentTracker(),
            recipes=FixedRecipe(two_component_recipe()),
        )
        with closing(factory.load_or_create("agent")) as scenario:
            scenario.training_commits.commit(
                TrainingCommit(
                    state={},
                    artifact=Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "held"})),
                    component=HARNESS,
                    changed_kinds=HELD,
                ),
                component=HARNESS,
            )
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


@pytest.mark.unit
def test_a_held_artifact_activates_without_the_manifest_of_its_parent(tmp_path: Path) -> None:
    """An activation reads the active selection and the artifact's snapshot only: the creation's bytes may be gone."""
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=two_component_live(),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "store"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(two_component_recipe()),
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        components = scenario.components
        assert components.files_component is not None
        creation = scenario.repository.materialize(scenario.repository.require_current_artifact())
        held = Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "held"}))
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=held, component=HARNESS, changed_kinds=HELD), component=HARNESS
        )
        later = Artifact.local(
            tree(tmp_path / "w1", {"adapter_config.json": '{"r": 8}'}), metadata={"runtime_load_id": "inc:1"}
        )
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=later, component=WEIGHTS), component=WEIGHTS
        )
        assert creation.local_path is not None
        shutil.rmtree(creation.local_path)
        scenario.artifact_changes.activate(held.artifact_id, HARNESS)
        served = scenario.repository.materialize(scenario.repository.require_current_artifact())
        assert served.components is not None
        assert served.components.entries[WEIGHTS].artifact_id == later.artifact_id
        assert components.read_files(served) == {"AGENTS.md": "held"}
        assert scenario.commit_number == 3
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_an_activation_after_a_rejected_harness_step_adds_no_harness_artifact(tmp_path: Path) -> None:
    """The tree a rejected step served is the last one named; activating the served artifact changes nothing."""
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=two_component_live(),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "store"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(two_component_recipe()),
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        scenario.training_commits.commit(
            TrainingCommit(
                state={}, artifact=Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "one"})), component=HARNESS
            ),
            component=HARNESS,
        )
        first_harness_id = (
            scenario.repository.materialize(scenario.repository.require_current_artifact())
            .component(HARNESS)
            .artifact_id
        )
        weights = Artifact.local(
            tree(tmp_path / "w1", {"adapter_config.json": '{"r": 8}'}), metadata={"runtime_load_id": "inc:1"}
        )
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=weights, component=WEIGHTS), component=WEIGHTS
        )
        scenario.training_commits.commit(TrainingCommit(state={}, metrics={"selected": False}), component=HARNESS)
        steps = scenario.commit_number
        # The first harness artifact serves already: activating it changes nothing.
        assert scenario.artifact_changes.activate(first_harness_id, HARNESS).artifact_id == first_harness_id
        assert scenario.commit_number == steps
        rows = scenario.artifact_catalog.harness_rows()
        assert next(row["artifact_id"] for row in rows if row["active"]) == first_harness_id
        assert all("release_id" not in row and "snapshot" not in row for row in rows)
        # Newest first: the rejected step's row (named by the first harness artifact), that snapshot, the creation.
        assert [row["operation"] for row in rows] == ["training", "training", "creation"]
    finally:
        dispatcher.close()


@pytest.mark.unit
def test_an_activation_and_a_restore_run_no_check(tmp_path: Path, monkeypatch: Any) -> None:
    """A stored artifact was admitted when it was stored and does not change, so selecting it checks nothing: no
    process fetches files to check them again."""
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=two_component_live(),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "store"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(two_component_recipe()),
    ).start()
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        held = Artifact.local(tree(tmp_path / "h1", {"AGENTS.md": "held"}))
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=held, component=HARNESS, changed_kinds=HELD), component=HARNESS
        )

        def refuse(self: ArtifactValidator, artifact: Artifact) -> None:
            raise ReefError("refused by the validator")

        monkeypatch.setattr(AcceptAnyArtifact, "validate", refuse)
        scenario.artifact_changes.activate(held.artifact_id, HARNESS)
        assert scenario.artifact_status()[HARNESS]["active"] == held.artifact_id
        scenario.artifact_changes.restore(0)
        assert scenario.artifact_status()[HARNESS]["active"] != held.artifact_id
    finally:
        dispatcher.close()


def seedless_snapshot(tmp_path: Path) -> Artifact:
    snapshot_dir = tmp_path / "snapshot"
    (snapshot_dir / "harness").mkdir(parents=True)
    (snapshot_dir / "harness" / "AGENTS.md").write_text("seed", encoding="utf-8")
    manifest = {
        "harness": {"artifact_id": "artifact:harness", "metadata": {}},
        "weights": {"artifact_id": "artifact:weights", "metadata": {}},
    }
    return Artifact(
        SnapshotRef("rel-1", None),
        None,
        local_path=snapshot_dir,
        metadata={COMPONENTS_METADATA_KEY: manifest},
    )


@pytest.mark.unit
def test_two_readers_of_a_seedless_component_both_get_its_directory(tmp_path: Path, monkeypatch: Any) -> None:
    """Two inference threads read one snapshot after a harness commit: both find the weights leaf missing and
    the second must not fail on the directory the first made."""
    artifact = seedless_snapshot(tmp_path)
    barrier = threading.Barrier(2)
    original = Path.mkdir

    def paced(self: Path, *args: Any, **kwargs: Any) -> None:
        # Both threads are past the existence check when they get here.
        barrier.wait(timeout=5)
        original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", paced)
    errors: list[BaseException] = []

    def read() -> None:
        try:
            artifact.component("weights")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert [repr(error) for error in errors] == []
    assert artifact.component("weights").local_path == tmp_path / "snapshot" / "weights"


def test_stored_snapshot_contract() -> None:
    from reef.artifact.git_lfs_contents import manifest_metadata, manifest_parent, manifest_text
    from reef.core.snapshot import SnapshotRef, decode_snapshot_ref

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
