"""Activation, new training starts and inference admission in a scenario that trains its weights, which load into a
runtime, and its harness."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.components import ArtifactLayout, ComponentSpec, TextFileTree
from reef.artifact.files import ArtifactFiles
from reef.artifact.sources import REFERENCE_FILE, DirectorySource, HuggingFaceRevision
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.scenario import Scenario
from reef.control.training_errors import local_error_source
from reef.core.errors import TrainingStartRefusedError
from reef.evaluation.activation import NeverActivate
from reef.protocol.base import ReefError
from tests.support.component_trainers import (
    HARNESS,
    WEIGHTS,
    ComponentJobs,
    component_files,
    component_id,
    finish_job,
    train,
    wait_for_job_check,
)
from tests.support.component_trainers import _dispatcher as two_trainer_dispatcher
from tests.support.component_trainers import _scenario as two_trainer_scenario
from tests.support.request_training import queue_request
from tests.support.runtime_stubs import StubInferenceRuntime
from tests.support.serving import wait_for_serving


class RefusingImports(ComponentJobs):
    """A training component that cannot start a job from the weights of a published snapshot."""

    def check_import_start(self, artifact_dir: Path) -> None:
        raise ValueError("cannot train from these weights")


def _dispatcher(
    tmp_path: Path,
    backends: Mapping[str, ComponentJobs] | None = None,
    harness_spec: ComponentSpec | None = None,
) -> Dispatcher:
    """A dispatcher of a weights and a harness trainer, whose weights load into a stub runtime; the inference worker serves each selection. ``backends`` replace the components' ``ComponentJobs``, and
    ``harness_spec`` is the deployment's harness component."""
    dispatcher, _ = two_trainer_dispatcher(
        tmp_path,
        backends=backends,
        harness_spec=harness_spec,
        # Loading a scenario wakes its workers: held, they leave every step to the test.
        hold_local_cycles=True,
    )
    return dispatcher


def _runtime(dispatcher: Dispatcher) -> StubInferenceRuntime:
    """The stub runtime of the dispatcher's deployment."""
    runtime = dispatcher.live.runtime
    assert isinstance(runtime, StubInferenceRuntime)
    return runtime


def _scenario(dispatcher: Dispatcher) -> Scenario:
    """Scenario ``agent``, created, once its start artifact serves."""
    scenario = two_trainer_scenario(dispatcher)
    wait_for_serving(dispatcher, "agent")
    return scenario


def _step(scenario: Scenario, component: str) -> str:
    """Train ``component`` on a request; the snapshot revision that is active then."""
    train(scenario, component)
    return scenario.repository.require_current_artifact().revision


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.lists(st.sampled_from([HARNESS, WEIGHTS]), min_size=1, max_size=4))
@example([HARNESS, HARNESS, WEIGHTS])
@example([WEIGHTS, WEIGHTS, HARNESS])
def test_each_completed_component_cycle_clears_only_its_own_error(cycles: list[str]) -> None:
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(root)
        dispatcher = _dispatcher(tmp_path)
        # The test runs each cycle itself; a wake starts no competing worker.
        monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
        dispatcher.open_local_cycles()
        try:
            scenario = _scenario(dispatcher)
            failures = {WEIGHTS: "RuntimeError: training job away", HARNESS: "harness away"}
            for name, message in failures.items():
                dispatcher.lifecycle.errors.record("agent", message, local_error_source(name))
            pending = set(failures)
            for step, component in enumerate(cycles, start=1):
                queue_request(scenario, component=component)
                wait_for_job_check(scenario, component)
                assert dispatcher.lifecycle.local_workers.process_step("agent", component) is True
                pending.discard(component)
                assert sorted(dispatcher.training_status.training_errors()) == sorted(
                    "agent: " + failures[key] for key in pending
                )
                finish_job(scenario, component)
                assert scenario.commit_number == step * 3
                dispatcher.lifecycle.errors.record("agent", failures[component], local_error_source(component))
                pending.add(component)
                assert sorted(dispatcher.training_status.training_errors()) == sorted(
                    "agent: " + msg for msg in failures.values()
                )
            for key in pending:
                dispatcher.lifecycle.errors.clear("agent", local_error_source(key))
            assert dispatcher.training_status.training_errors() == []
        finally:
            dispatcher.close()


@pytest.mark.integration
def test_harness_activation_and_side_serving_do_not_reopen_admission_or_reload_weights(tmp_path, monkeypatch) -> None:
    harness = ComponentJobs(HARNESS, tmp_path / "candidates")
    dispatcher = _dispatcher(tmp_path, backends={HARNESS: harness})
    runtime = _runtime(dispatcher)
    try:
        scenario = _scenario(dispatcher)
        scenario.set_activation_rule(NeverActivate())
        _step(scenario, HARNESS)
        held = next(row for row in scenario.artifact_catalog.artifacts() if row["operation"] == "training")
        assert held["component"] == HARNESS and not held["active"]
        runtime.close_admission()
        runtime.served = "before"
        activated = scenario.artifact_changes.activate(held["artifact_id"], HARNESS)
        assert activated.artifact_id == held["artifact_id"]
        # The activation records a selection of existing artifacts and materializes it locally.
        assert scenario.store.history()[-1].selection is not None
        assert not scenario.store.history()[-1].made_artifact
        assert component_files(scenario, scenario.repository.require_current_artifact()) == {
            WEIGHTS: "weights seed",
            HARNESS: "harness step 1",
        }
        # The inference worker serves the new selection: the weights that serve stay loaded.
        wait_for_serving(dispatcher, "agent")
        assert not runtime.inference_admission_status["open"]
        assert runtime.served == "before"
        _step(scenario, HARNESS)
        next_row = next(row for row in scenario.artifact_catalog.artifacts() if row["operation"] == "training")
        scenario.artifact_changes.activate(next_row["artifact_id"], HARNESS)
        wait_for_serving(dispatcher, "agent")
        active = scenario.repository.require_current_artifact()
        tip = scenario.repository.checkpoint_artifact
        artifact_id = held["artifact_id"]
        with pytest.raises(ReefError, match="answers only from the snapshot it has loaded"):
            scenario.artifact_changes.serve(artifact_id, HARNESS)
        # A runtime that keeps two artifacts loaded loads weights only, so it cannot answer for the weights that the
        # harness artifact binds once other weights are active.
        with monkeypatch.context() as two_places:
            two_places.setattr(StubInferenceRuntime, "served_artifact_capacity", property(lambda self: 2))
            with pytest.raises(ReefError, match=f"only from the artifacts of component {WEIGHTS!r}"):
                scenario.artifact_changes.serve(artifact_id, HARNESS)

        runtime.answers_each_artifact = True
        served = scenario.artifact_changes.serve(artifact_id, HARNESS)
        assert served.artifact_id == artifact_id
        selection = scenario.artifact_catalog.served_beside()[artifact_id].selection
        ref = scenario.repository.select(selection).ref
        assert component_files(scenario, ref) == {WEIGHTS: "weights seed", HARNESS: "harness step 1"}
        assert scenario.repository.require_current_artifact() == active
        assert scenario.repository.checkpoint_artifact == tip
        record = scenario.store.history()[-1]
        assert record.components is not None
        assert (record.operation, record.component, record.components[HARNESS]) == ("serve", HARNESS, artifact_id)

        stopped = scenario.artifact_changes.stop_serving(artifact_id)
        assert stopped.selection == selection
        assert scenario.store.history()[-1].components == record.components
        assert artifact_id not in scenario.artifact_catalog.served_beside()
        assert not runtime.inference_admission_status["open"] and runtime.served == "before"
        assert scenario.repository.require_current_artifact() == active
        assert scenario.repository.checkpoint_artifact == tip
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_rejected_training_then_failed_weight_activation_changes_only_the_successful_retry(
    tmp_path, monkeypatch
) -> None:
    dispatcher = _dispatcher(tmp_path, backends={WEIGHTS: RefusingImports(WEIGHTS, tmp_path / "candidates")})
    try:
        scenario = _scenario(dispatcher)
        base = scenario.repository.require_current_artifact().revision
        _step(scenario, WEIGHTS)
        served = scenario.repository.require_current_artifact().revision
        steps = scenario.commit_number
        assert served != base
        with pytest.raises(TrainingStartRefusedError, match="cannot train from these weights"):
            scenario.artifact_changes.train_from(
                component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
            )
        with pytest.raises(ValueError, match="name the component"):
            scenario.artifact_changes.train_from(base)
        assert scenario.repository.require_current_artifact().revision == served
        assert scenario.commit_number == steps
        assert dispatcher.live.runtime is not None
        assert dispatcher.live.runtime.inference_admission_status["open"]
        runtime = _runtime(dispatcher)
        append_commit = scenario.store.append_commit

        def store_away(**keywords):
            raise OSError("commit storage away")

        monkeypatch.setattr(scenario.store, "append_commit", store_away)
        with pytest.raises(OSError, match="commit storage away"):
            scenario.artifact_changes.activate(
                component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
            )
        assert scenario.repository.require_current_artifact().revision == served
        assert scenario.store.history()[-1].operation == "training"
        monkeypatch.setattr(scenario.store, "append_commit", append_commit)

        activated = scenario.artifact_changes.activate(
            component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
        )
        assert scenario.artifact_status()[WEIGHTS]["active"] == activated.artifact_id
        assert component_files(scenario, scenario.repository.require_current_artifact())[WEIGHTS] == "weights seed"
        record = scenario.store.history()[-1]
        assert (record.operation, record.component, record.checkpoint) == ("activate", WEIGHTS, False)
        assert record.components is not None and WEIGHTS in record.components
        assert runtime.inference_admission_status["open"]
        assert scenario.commit_number == steps + 1
        tip = scenario.repository.checkpoint_artifact
        assert tip is not None and tip.revision == served
    finally:
        dispatcher.close()


def store(tmp_path: Path) -> Path:
    """A new empty directory for an import to store into."""
    stores = tmp_path / "stores"
    stores.mkdir(exist_ok=True)
    directory = stores / str(len(list(stores.iterdir())))
    directory.mkdir()
    return directory


class HarnessText(ArtifactLayout):
    """A harness layout of one ``harness.txt``."""

    def check(self, files: ArtifactFiles) -> None:
        if files.paths() != (f"{HARNESS}.txt",):
            raise ValueError(f"a harness artifact holds only {HARNESS}.txt")


#: The harness component of a deployment whose harness takes imports in the layout ``HarnessText``; its weights
#: take none.
IMPORTING_HARNESS = ComponentSpec(files=TextFileTree(), layout=HarnessText())


class PinnedSource(DirectorySource):
    """A directory whose source keeps it fixed, as a Hugging Face commit does: it offers a reference."""

    @property
    def reference(self):
        return {REFERENCE_FILE: json.dumps(HuggingFaceRevision("org/harness", "0" * 40).to_dict()).encode()}


# Fixes: d7bede585
@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.text("abc漢字. 9", min_size=1, max_size=32), st.booleans())
@example("harness imported", False)
@example("second", True)
def test_a_stored_harness_binds_the_weights_at_activation_even_if_training_advances(contents, advance):
    with TemporaryDirectory() as directory:
        check_imported_component(Path(directory), contents, advance)


def check_imported_component(tmp_path: Path, contents: str, advance: bool):
    dispatcher = _dispatcher(tmp_path, harness_spec=IMPORTING_HARNESS)
    imported_dir = tmp_path / "imported"
    imported_dir.mkdir()
    (imported_dir / f"{HARNESS}.txt").write_text(contents, encoding="utf-8")
    try:
        scenario = _scenario(dispatcher)
        _step(scenario, WEIGHTS)
        served = scenario.repository.require_current_artifact()
        tip = scenario.repository.checkpoint_artifact

        source = {"uri": f"hf://org/harness@{'0' * 40}", "version": "0" * 40}
        # The harness's readers read its files, so the import stores them, not the reference that the source offers.
        imported = dispatcher.artifacts.import_artifact(
            scenario.name,
            PinnedSource(imported_dir, source_version="0" * 40, link=False),
            HARNESS,
            source=source,
            directory=store(tmp_path),
        )

        assert scenario.repository.require_current_artifact() == served
        assert scenario.repository.checkpoint_artifact == tip
        record = scenario.store.history()[-1]
        assert (record.operation, record.component, record.checkpoint) == ("import", HARNESS, True)
        weights_id = scenario.artifact_status()[WEIGHTS]["active"]
        assert record.components == {HARNESS: imported.artifact_id, WEIGHTS: weights_id}
        rows = [row for row in scenario.artifact_catalog.artifacts() if row["operation"] == "import"]
        assert [(row["artifact_id"], row["component"], row["active"]) for row in rows] == [
            (imported.artifact_id, HARNESS, False)
        ]
        with pytest.raises(ValueError, match="name the component"):
            dispatcher.artifacts.import_artifact(
                scenario.name,
                DirectorySource(imported_dir, source_version="", link=False),
                None,
                source=source,
                directory=store(tmp_path),
            )
        with pytest.raises(ValueError, match="takes no imported snapshots"):
            dispatcher.artifacts.import_artifact(
                scenario.name,
                DirectorySource(imported_dir, source_version="", link=False),
                WEIGHTS,
                source=source,
                directory=store(tmp_path),
            )
        (imported_dir / "extra.txt").write_text("x", encoding="utf-8")
        with pytest.raises(ValueError, match="holds only"):
            dispatcher.artifacts.import_artifact(
                scenario.name,
                DirectorySource(imported_dir, source_version="", link=False),
                HARNESS,
                source=source,
                directory=store(tmp_path),
            )

        # Removing the source proves that this component can read the imported copy independently.
        (imported_dir / f"{HARNESS}.txt").unlink()
        assert scenario.store.history()[-1] == record
        if advance:
            _step(scenario, WEIGHTS)
        current = scenario.artifact_status()[WEIGHTS]["active"]
        # Activating it binds the imported harness to the weights that serve now.
        scenario.artifact_changes.activate(imported.artifact_id, HARNESS)
        assert component_files(scenario, scenario.repository.require_current_artifact()) == {
            WEIGHTS: "weights step 2" if advance else "weights step 1",
            HARNESS: contents,
        }
        assert scenario.artifact_status()[WEIGHTS]["active"] == current
        assert (current != weights_id) == advance
        steps = scenario.commit_number
        scenario.artifact_changes.activate(imported.artifact_id, HARNESS)
        assert scenario.commit_number == steps
    finally:
        dispatcher.close()
