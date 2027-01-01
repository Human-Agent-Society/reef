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
from tests.support.component_trainers import HARNESS, WEIGHTS, ComponentJobs
from tests.support.component_trainers import _dispatcher as two_trainer_dispatcher
from tests.support.component_trainers import _scenario as two_trainer_scenario
from tests.support.component_trainers import component_files, component_id, finish_job, train, wait_for_job_check
from tests.support.request_training import queue_request
from tests.support.runtime_stubs import StubInferenceRuntime
from tests.support.serving import wait_for_serving

from reef.artifact.components import ArtifactLayout, ComponentSpec, TextFileTree
from reef.artifact.files import ArtifactFiles
from reef.artifact.sources import REFERENCE_FILE, DirectorySource, HuggingFaceRevision
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.scenario import Scenario
from reef.control.training_errors import local_error_source
from reef.core.errors import TrainingStartRefusedError
from reef.evaluation.activation import NeverActivate
from reef.protocol.base import ReefError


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


@pytest.mark.integration
def test_a_local_cycle_clears_only_the_errors_it_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The weights worker's failure stays in the status while a harness cycle runs after the wake."""
    dispatcher = _dispatcher(tmp_path)
    # The test runs each cycle itself; a wake starts no competing worker.
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "start", lambda scenario, component=None: None)
    dispatcher.open_local_cycles()
    try:
        scenario = _scenario(dispatcher)
        queue_request(scenario, component=HARNESS)
        # The training service checks the harness job first; the cycle below then commits the job's submission.
        wait_for_job_check(scenario, HARNESS)
        dispatcher.lifecycle.errors.record("agent", "RuntimeError: training job away", local_error_source(WEIGHTS))
        assert dispatcher.lifecycle.local_workers.process_step("agent", HARNESS) is True
        assert dispatcher.training_status.training_errors() == ["agent: RuntimeError: training job away"]
        dispatcher.lifecycle.errors.record("agent", "harness away", local_error_source(HARNESS))
        assert sorted(dispatcher.training_status.training_errors()) == [
            "agent: RuntimeError: training job away",
            "agent: harness away",
        ]
        finish_job(scenario, HARNESS)
        queue_request(scenario, component=HARNESS)
        wait_for_job_check(scenario, HARNESS)
        # The harness cycle clears its own error; the weights worker's stays until that worker clears it.
        assert dispatcher.lifecycle.local_workers.process_step("agent", HARNESS) is True
        assert dispatcher.training_status.training_errors() == ["agent: RuntimeError: training job away"]
        dispatcher.lifecycle.errors.clear("agent", local_error_source(WEIGHTS))
        assert dispatcher.training_status.training_errors() == []
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_activating_a_held_harness_artifact_leaves_held_admission_closed(tmp_path: Path) -> None:
    """The activation binds the held harness to the weights that serve now, so it loads nothing."""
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
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_failed_activation_record_leaves_the_active_artifact_and_a_retry_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The weights load first; an append that fails leaves the log, and so the active artifact, as they were."""
    dispatcher = _dispatcher(tmp_path)
    runtime = _runtime(dispatcher)
    try:
        scenario = _scenario(dispatcher)
        trained = _step(scenario, WEIGHTS)
        append_commit = scenario.store.append_commit

        def store_away(**keywords):
            raise OSError("commit storage away")

        monkeypatch.setattr(scenario.store, "append_commit", store_away)
        with pytest.raises(OSError, match="commit storage away"):
            scenario.artifact_changes.activate(
                component_id(scenario, scenario.repository.start_artifact.revision, WEIGHTS), WEIGHTS
            )
        assert scenario.repository.require_current_artifact().revision == trained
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
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_weights_start_the_training_component_refuses_is_refused_before_anything_changes(tmp_path: Path) -> None:
    """The training component imports the snapshot as the next job's start; one it cannot train from refuses the
    new start before any record lands, and serving stays as it was."""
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
@given(st.text("abc漢字. 9", min_size=1, max_size=32))
@example("harness imported")
def test_an_import_binds_one_component_on_the_active_selection_and_activates_nothing(contents):
    with TemporaryDirectory() as directory:
        check_imported_component(Path(directory), contents)


def check_imported_component(tmp_path: Path, contents: str):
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

        assert imported.artifact_id in scenario.store.history()[-1].components.values()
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
        # Activating it binds the imported harness to the weights that serve now.
        scenario.artifact_changes.activate(imported.artifact_id, HARNESS)
        assert component_files(scenario, scenario.repository.require_current_artifact()) == {
            WEIGHTS: "weights step 1",
            HARNESS: contents,
        }
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_served_harness_binds_the_weights_served_now_and_leaves_the_active_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A serve records its component selection without publishing artifacts or moving a head."""
    dispatcher = _dispatcher(tmp_path)
    runtime = _runtime(dispatcher)
    try:
        scenario = _scenario(dispatcher)
        first = _step(scenario, HARNESS)
        _step(scenario, HARNESS)
        active = scenario.repository.require_current_artifact()
        tip = scenario.repository.checkpoint_artifact
        artifact_id = component_id(scenario, first, HARNESS)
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
        assert (record.operation, record.component, record.components[HARNESS]) == ("serve", HARNESS, artifact_id)

        stopped = scenario.artifact_changes.stop_serving(artifact_id)
        assert stopped.selection == selection
        assert scenario.store.history()[-1].components == record.components
        assert artifact_id not in scenario.artifact_catalog.served_beside()
    finally:
        dispatcher.close()
