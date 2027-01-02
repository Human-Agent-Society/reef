"""The serving runtimes: the control plane loads each published snapshot into the serving engines."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.sources import REFERENCE_FILE, DownloadedSnapshot, HuggingFaceRevision, HuggingFaceSource
from reef.core.http.remote import ENGINE_GROUP_NAME
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.weight_layout import ADAPTER_DIR, ArtifactWeights, WeightFiles
from reef.inference.contracts import ArtifactServingConfigurer, InferenceHandler
from reef.inference.deployment import InferenceService
from reef.inference.engine_groups import (
    AdapterGroupsRuntime,
    EngineGroupLauncher,
    EngineGroupsRuntime,
    engine_group_model,
    engine_group_name,
)
from reef.inference.lifecycle import RuntimeLifecycle
from reef.inference.residency import (
    AdapterCapacityExhaustedError,
    AdapterResidencyError,
    adapter_name,
    parse_adapter_name,
)
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime, OpenedEngines, ServingEngines
from reef.inference.types import InferenceOwnerLostError, RuntimeContractError, full_weight_name
from reef.protocol.base import ReefError
from tests.support.runtime_stubs import RunningEngines, StubInferenceRuntime
from tests.support.serving import Engines


def full(number: int) -> str:
    """The name of the full-weight engine group ``number`` of the test model."""
    return engine_group_name("full", number, "test-model")


class ServiceEngines(RunningEngines):
    """Running engines that ``service`` owns and watches."""

    def __init__(self, backend, service) -> None:
        super().__init__(backend)
        self.service = service

    def check_health(self) -> None:
        self.service.check_health()

    def close(self) -> None:
        self.service.close()


def opened(runtime):
    """``runtime`` after control opened it."""
    runtime.open()
    return runtime


class Handler(InferenceHandler):
    async def inference(self, artifact, path, payload):
        raise AssertionError("unused")


class Service(InferenceService):
    """The service that owns the engines; only ``close`` is reached."""

    def __init__(self) -> None:
        self.closed = 0

    @classmethod
    def from_config(cls, config):
        raise AssertionError("unused")

    def start(self, resources):
        raise AssertionError("unused")

    def backend(self, connection):
        raise AssertionError("unused")

    def check_health(self):
        raise AssertionError("unused")

    def poll(self):
        raise AssertionError("unused")

    def close(self):
        self.closed += 1


def saved_adapter(path: Path) -> Path:
    (path / ADAPTER_DIR).mkdir(parents=True)
    (path / ADAPTER_DIR / "adapter_config.json").write_text(json.dumps({"r": 16}))
    (path / "tinker-checkpoint.json").write_text("{}")
    return path


def saved_full_weights(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    return path


def saved_base_root(path: Path, model: str = "Qwen/Qwen3-8B") -> Path:
    """A base root: the base file alone, which names the default start of ``model``."""
    path.mkdir(parents=True)
    (path / BASE_FILE).write_text(BaseRoot({"model": model, "lora_rank": "16"}).to_text())
    return path


def published_snapshot(path: Path, artifact_id: str) -> Artifact:
    return Artifact(SnapshotRef(artifact_id, None), None, artifact_id=artifact_id, local_path=path)


@pytest.fixture
def engines():
    return Engines()


@pytest.fixture
def serving(engines):
    return opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))


def test_the_engines_start_serving_the_base_model_under_a_fresh_version(serving, engines):
    [(_, version), resumed] = engines.events
    assert (engines.events[0][0], resumed) == ("initialize", "resume")
    assert version == serving.base_version
    assert serving.serving_adapter_runtime_load_id("math") is None
    assert serving.base_url == "http://component.example"
    assert serving.per_scenario_adapters and serving.shared_by_training_scenarios
    assert serving.served_weight_kind == "model_adapter"


def test_each_artifact_loads_under_a_new_version_and_the_same_artifact_loads_nothing(serving, engines, tmp_path):
    checkpoint = saved_adapter(tmp_path / "job-1")
    # Before its activation, an artifact has no binding and so no route.
    assert serving.served_artifact("c1", "math") is None
    version = serving.activate_checkpoint(published_snapshot(checkpoint, "c1"), scenario="math")
    assert engines.events[2:] == [
        "pause",
        ("recover", 0),
        ("load", "adapter", adapter_name("math", version), version, checkpoint / ADAPTER_DIR),
        "resume",
    ]
    assert serving.serving_adapter_runtime_load_id("math") == version
    # The route names the activated artifact's resident adapter; no other artifact or scenario has one.
    route = serving.served_artifact("c1", "math")
    assert route == ServedArtifact("c1", "http://component.example", adapter_name("math", version))
    assert serving.served_artifact("c2", "math") is None and serving.served_artifact("c1", "code") is None
    # Repeating the same artifact does not reload the adapter.
    calls = len(engines.events)
    assert serving.activate_checkpoint(published_snapshot(checkpoint, "c1"), scenario="math") == version
    assert len(engines.events) == calls
    newer = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "job-2"), "c2"), scenario="math")
    assert newer != version and serving.serving_adapter_runtime_load_id("math") == newer
    # No engine died, so the first adapter does not load again.
    assert [event if isinstance(event, str) else event[0] for event in engines.events[calls:]] == [
        "pause",
        "recover",
        "load",
        "resume",
    ]


def test_a_base_root_serves_the_base_model_and_loads_no_adapter(engines, tmp_path):
    serving = opened(
        AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2, model_path="Qwen/Qwen3-8B")
    )
    base = published_snapshot(saved_base_root(tmp_path / "base"), "base")
    # The route of the base root names the base model's load, which the receiver admits; no other artifact has it.
    base_route = ServedArtifact(
        "base", "http://component.example", full_weight_name("Qwen/Qwen3-8B", serving.base_version)
    )
    calls = len(engines.events)
    # Before any adapter: the engines serve the base model already, and nothing changes in them.
    assert serving.activate_checkpoint(base, scenario="math") == serving.base_version
    assert engines.events[calls:] == []
    assert serving.served_artifact("base", "math") == base_route
    assert serving.served_artifact("base", "code") is None

    trained = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "job-1"), "j1"), scenario="math")
    assert serving.served_artifact("base", "math") is None
    other = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "code"), "c1"), scenario="code")
    route = serving.served_artifact("j1", "math")
    calls = len(engines.events)
    # After an adapter: the scenario serves no adapter again. The requests that still name the adapter finish on
    # it, so nothing unloads until its route stops, but no route names the adapter's artifact any more.
    assert serving.activate_checkpoint(base, scenario="math") == serving.base_version
    assert engines.events[calls:] == []
    assert serving.serving_adapter_runtime_load_id("math") is None
    assert serving.served_model_name("math") == base_route.model_name
    assert serving.served_artifact("j1", "math") is None and serving.served_artifact("base", "math") == base_route
    assert serving.serving_adapter_runtime_load_id("code") == other
    serving.stop_serving(route)
    assert engines.events[-1] == ("unload", adapter_name("math", trained))
    # A recovery that replaces the engines loads the other scenario's adapter again and keeps the base root bound.
    engines.dead = 1
    serving.recover_engines()
    assert engines.loads()[-1][2] == adapter_name("code", other)
    assert serving.served_artifact("base", "math") == base_route
    # The adapter loads again under a new version when the scenario selects it again.
    again = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "job-1b"), "j1"), scenario="math")
    assert again not in (trained, serving.base_version) and serving.served_model_name("math") == adapter_name(
        "math", again
    )

    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / BASE_FILE).write_text("{}")
    with pytest.raises(ReefError, match="no readable base file"):
        serving.activate_checkpoint(published_snapshot(tmp_path / "broken", "broken"), scenario="math")
    assert serving.serving_adapter_runtime_load_id("math") == again


def test_only_a_saved_adapter_of_a_named_scenario_is_served(serving, tmp_path):
    with pytest.raises(ReefError, match="named scenario"):
        serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "a"), "a"))
    manifest_only = tmp_path / "manifest-only"
    manifest_only.mkdir()
    (manifest_only / "tinker-checkpoint.json").write_text("{}")
    with pytest.raises(ReefError, match="holds no PEFT adapter"):
        serving.activate_checkpoint(published_snapshot(manifest_only, "m"), scenario="math")
    assert serving.serving_adapter_runtime_load_id("math") is None


def test_a_scenario_replaces_its_own_adapter_but_never_evicts_another_scenarios(engines, tmp_path):
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=1))
    first = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m1"), "m1"), scenario="math")
    # Generation is paused during the load, so the scenario's current adapter makes room for its next one.
    second = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m2"), "m2"), scenario="math")
    assert ("unload", adapter_name("math", first)) in engines.events
    with pytest.raises(AdapterCapacityExhaustedError, match="raise --max-loaded-loras"):
        serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "c1"), "c1"), scenario="code")
    assert engines.events[-1] == "resume"
    assert serving.serving_adapter_runtime_load_id("math") == second
    assert serving.serving_adapter_runtime_load_id("code") is None


def test_engines_that_report_another_version_after_an_adapter_load_fail_the_activation(serving, engines, tmp_path):
    engines.misreport = "stale:1"
    with pytest.raises(AdapterResidencyError, match="could not load") as raised:
        serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "a"), "a"), scenario="math")
    assert isinstance(raised.value.__cause__, RuntimeContractError)
    assert "after loading" in str(raised.value.__cause__)
    # The failed load is dropped and the scenario serves nothing. Generation stays paused until recovery.
    assert engines.events[-1] == ("unload", adapter_name("math", engines.loads()[-1][3]))
    assert serving.recovery_pending
    assert serving.serving_adapter_runtime_load_id("math") is None
    assert serving.adapter_residency_status()["resident"] == 0


def test_a_failed_load_that_took_the_scenarios_own_slot_serves_nothing_until_recovery_restores_it(engines, tmp_path):
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=1))
    first = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m1"), "m1"), scenario="math")
    engines.misreport = "stale:1"
    with pytest.raises(AdapterResidencyError, match="could not load"):
        serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m2"), "m2"), scenario="math")
    # The new adapter evicted the first one, so neither artifact may publish a route to the base model.
    assert ("unload", adapter_name("math", first)) in engines.events
    assert serving.serving_adapter_runtime_load_id("math") is None
    assert serving.served_artifact("m1", "math") is None
    assert serving.served_artifact("m2", "math") is None
    assert engines.events[-1] != "resume" and serving.recovery_pending
    # The next activation first restores the adapter that served before the failure, under its version.
    engines.misreport = None
    again = serving.activate_checkpoint(published_snapshot(tmp_path / "m1", "m1"), scenario="math")
    assert again == first and serving.served_artifact("m1", "math") is not None
    assert engines.events[-1] == "resume"


def test_a_base_root_stays_bound_until_the_scenarios_adapter_serves(engines, tmp_path, monkeypatch):
    serving = opened(
        AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2, model_path="Qwen/Qwen3-8B")
    )
    serving.activate_checkpoint(published_snapshot(saved_base_root(tmp_path / "base"), "base"), scenario="math")
    base_route = serving.served_artifact("base", "math")
    assert base_route is not None
    trained = published_snapshot(saved_adapter(tmp_path / "job-1"), "j1")

    def refuse_resume():
        raise RuntimeError("the engines did not resume")

    with monkeypatch.context() as patched:
        patched.setattr(engines, "resume", refuse_resume)
        with pytest.raises(RuntimeError, match="did not resume"):
            serving.activate_checkpoint(trained, scenario="math")
    # The adapter loaded, but generation stays paused, so no artifact has a route until recovery.
    assert serving.recovery_pending
    assert serving.served_artifact("base", "math") is None and serving.served_artifact("j1", "math") is None
    # Recovery restores what served before the activation: the base root, and not the adapter that never served.
    serving.recover_engines()
    assert serving.served_artifact("base", "math") == base_route
    assert serving.served_artifact("j1", "math") is None and serving.serving_adapter_runtime_load_id("math") is None
    # A second activation of the adapter serves it, which ends the binding of the base root.
    version = serving.activate_checkpoint(trained, scenario="math")
    assert serving.served_artifact("j1", "math") == ServedArtifact(
        "j1", "http://component.example", adapter_name("math", version)
    )
    assert serving.served_artifact("base", "math") is None and serving.base_artifact_ids == {}


def test_full_weights_load_under_a_new_version_and_the_same_artifact_loads_nothing(engines, tmp_path):
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler(), model_path="Qwen/Qwen3-8B"))
    initial = serving.base_version
    assert not serving.per_scenario_adapters and not serving.shared_by_training_scenarios
    assert serving.served_weight_kind == "model"
    # It serves only the checkpoint that it has loaded.
    assert not serving.serves_any_artifact and serving.served_artifact_capacity == 1
    weights = saved_full_weights(tmp_path / "step-1")
    # The engines start with the base model, which binds no artifact: no route before the first activation.
    assert serving.served_artifact("w1", "math") is None
    # The load first replaces the dead engines, while generation is paused.
    engines.dead = 1
    version = serving.activate_checkpoint(published_snapshot(weights, "w1"))
    assert version != initial
    assert engines.events[-4:] == ["pause", ("recover", 1), ("load", "full", None, version, weights), "resume"]
    # The route names this load, so the receiver can refuse it once the engines serve another one.
    assert serving.served_artifact("w1", "math") == ServedArtifact(
        "w1", "http://component.example", full_weight_name("Qwen/Qwen3-8B", version)
    )
    calls = len(engines.events)
    assert serving.activate_checkpoint(published_snapshot(weights, "w1")) == version
    assert len(engines.events) == calls
    rolled_back = serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "step-0"), "w0"))
    assert rolled_back not in (initial, version)
    # Only the last activation has a route.
    assert serving.served_artifact("w1", "math") is None and serving.served_artifact("w0", "math") is not None


def test_a_base_root_loads_the_base_models_directory_as_full_weights(engines, tmp_path):
    model = saved_full_weights(tmp_path / "model")
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler(), model_path=str(model)))
    trained = serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "step-1"), "w1"))
    base = published_snapshot(saved_base_root(tmp_path / "base", str(model)), "base")
    version = serving.activate_checkpoint(base)
    assert version not in (trained, serving.base_version)
    assert engines.events[-4:] == ["pause", ("recover", 0), ("load", "full", None, version, model), "resume"]
    calls = len(engines.events)
    assert serving.activate_checkpoint(base) == version
    assert len(engines.events) == calls
    # Recovery loads the base model again under the same version.
    engines.dead = 1
    serving.recover_engines()
    assert engines.loads()[-1] == ("load", "full", None, version, model)

    # A model that is no directory on this host and no Hugging Face repository cannot be loaded again: the activation
    # fails and changes nothing.
    gone = str(tmp_path / "gone")
    hub = opened(FullWeightServingRuntime(RunningEngines(Engines()), Handler(), model_path=gone))
    with pytest.raises(ReefError, match="is no directory on this host"):
        hub.activate_checkpoint(base)
    assert hub.served_artifact_id is None


@pytest.mark.parametrize("adapter", [False, True])
def test_weight_load_reuse_follows_artifact_identity_across_storage_snapshots(engines, tmp_path, adapter):
    if adapter:
        serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))
        path = saved_adapter(tmp_path / "weights")
    else:
        serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler()))
        path = saved_full_weights(tmp_path / "weights")
    first = Artifact(SnapshotRef("snapshot:one", None), None, local_path=path, artifact_id="a")
    same = Artifact(SnapshotRef("snapshot:two", None), None, local_path=path, artifact_id="a")
    other = Artifact(SnapshotRef("snapshot:three", None), None, local_path=path, artifact_id="b")
    try:
        version = serving.activate_checkpoint(first, scenario="math")
        calls = len(engines.events)
        assert serving.activate_checkpoint(same, scenario="math") == version
        assert len(engines.events) == calls
        assert serving.activate_checkpoint(other, scenario="math") != version
        assert len(engines.events) > calls
    finally:
        serving.shutdown()


@pytest.mark.skipif(os.name == "nt", reason="cross-process checkout locks use flock")
@pytest.mark.parametrize("adapter", [False, True])
def test_recovery_keeps_the_checkout_even_when_a_plugin_copies_the_path(engines, tmp_path, adapter):
    from reef.artifact.git_lfs_cache import forget_checkout, pin_checkout

    class RebuiltPaths(ArtifactWeights):
        def weight_files(self, artifact_dir, layout):
            return WeightFiles(Path(artifact_dir) / (ADAPTER_DIR if adapter else ""), layout)

    running = RunningEngines(engines)
    if adapter:
        serving = opened(AdapterServingRuntime(running, Handler(), adapter_capacity=1, weights=RebuiltPaths()))
        save = saved_adapter
    else:
        serving = opened(FullWeightServingRuntime(running, Handler(), weights=RebuiltPaths()))
        save = saved_full_weights
    first = save(tmp_path / ("a" * 40))
    candidate = published_snapshot(save(tmp_path / "candidate"), "next")
    try:
        version = serving.activate_checkpoint(published_snapshot(pin_checkout(first), "first"), scenario="math")
        engines.misreport = "stale:1"
        with pytest.raises((AdapterResidencyError, RuntimeContractError)):
            serving.activate_checkpoint(candidate, scenario="math")
        engines.misreport = None
        forget_checkout(first)
        for _ in range(2):
            engines.dead = 1
            serving.recover_engines()
            assert engines.loads()[-1][3] == version
            assert engines.loads()[-1][4].is_dir()
        serving.activate_checkpoint(candidate, scenario="math")
        assert not first.exists()
    finally:
        serving.shutdown()


def test_a_snapshot_that_refers_to_a_revision_loads_the_revisions_snapshot(engines, tmp_path, monkeypatch):
    revision = HuggingFaceRevision("org/model", "0123456789abcdef0123456789abcdef01234567")
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / REFERENCE_FILE).write_text(json.dumps(revision.to_dict()))
    snapshot = saved_full_weights(tmp_path / "snapshots" / revision.commit)
    downloaded = []

    def download(source):
        downloaded.append(source)
        return DownloadedSnapshot(snapshot, revision.commit)

    monkeypatch.setattr("reef.inference.serving.download_huggingface_snapshot", download)
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler()))
    version = serving.activate_checkpoint(published_snapshot(reference, "hf"))
    assert engines.events[-2] == ("load", "full", None, version, snapshot)
    assert downloaded == [HuggingFaceSource(revision.repo, revision.commit)]
    (reference / REFERENCE_FILE).write_text("{}")
    with pytest.raises(ReefError, match="no readable reference"):
        serving.activate_checkpoint(published_snapshot(reference, "bad"))


class PartialFullWeightEngines(Engines):
    """Two replicas whose first weight replacement can succeed before the load raises.

    ``weights`` has one checkpoint path or None for each replica. ``paused`` prevents generation;
    ``fail_load`` makes a load replace only the first replica while retaining both previous load IDs.
    ``resumed`` is set after each resume, so a test can wait for background recovery.
    Tests generate the resident paths to distinguish their contents from the reported load IDs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.weights: tuple[Path | None, Path | None] = (None, None)
        self.paused = False
        self.fail_load = False
        self.resumed = threading.Event()

    def initialize_version(self, runtime_load_id):
        super().initialize_version(runtime_load_id)
        self.versions *= 2

    def load_weight_files(self, files, *, adapter_name, runtime_load_id):
        self.weights = (files.path, self.weights[1])
        if self.fail_load:
            raise RuntimeError("one replica changed weights before the load failed")
        self.weights = (files.path, files.path)
        super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)
        self.versions *= 2

    def pause(self):
        super().pause()
        self.paused = True

    def resume(self):
        super().resume()
        self.paused = False
        self.resumed.set()

    def generate(self):
        if self.paused:
            raise RuntimeError("generation is paused")
        return self.weights


@pytest.mark.parametrize("failure", ["partial_load", "wrong_load_id"])
@pytest.mark.parametrize("recovery", ["previous_artifact", "new_artifact", "explicit_recovery"])
def test_full_weight_failure_blocks_generation_until_a_verified_reload(tmp_path, failure, recovery):
    engines = PartialFullWeightEngines()
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler(), model_path="test-model"))
    previous = published_snapshot(saved_full_weights(tmp_path / "previous"), "previous")
    candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
    serving.activate_checkpoint(previous)
    assert engines.generate() == (previous.local_path, previous.local_path)
    assert serving.served_artifact("previous", "math") is not None
    assert serving.served_artifact("candidate", "math") is None

    engines.fail_load = failure == "partial_load"
    engines.misreport = "stale:1" if failure == "wrong_load_id" else None
    with pytest.raises((RuntimeError, RuntimeContractError), match=r"one replica changed|after loading"):
        serving.activate_checkpoint(candidate)
    with pytest.raises(RuntimeError, match="generation is paused"):
        engines.generate()
    assert serving.served_artifact("previous", "math") is None
    assert serving.served_artifact("candidate", "math") is None

    engines.fail_load = False
    engines.misreport = None
    if recovery == "previous_artifact":
        serving.activate_checkpoint(previous)
        expected = previous.local_path
    elif recovery == "new_artifact":
        serving.activate_checkpoint(candidate)
        expected = candidate.local_path
    else:
        # Both engines are alive and can report the old ID after a partial load.
        # A health retry must restore the contents even when recover() replaces none.
        serving.recover_engines()
        expected = previous.local_path
    assert engines.generate() == (expected, expected)
    expected_artifact = "candidate" if recovery == "new_artifact" else "previous"
    assert serving.served_artifact(expected_artifact, "math") is not None


def test_failed_full_weight_recovery_retries_even_when_all_engines_are_alive(tmp_path):
    engines = PartialFullWeightEngines()
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler()))
    previous = published_snapshot(saved_full_weights(tmp_path / "previous"), "previous")
    serving.activate_checkpoint(previous)
    engines.dead = 1
    engines.fail_load = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.recover_engines()
    assert engines.dead == 0
    with pytest.raises(RuntimeError, match="generation is paused"):
        engines.generate()
    # The replacement survived, but its restoration did not. Retry the load, not just liveness.
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.recover_engines()
    engines.fail_load = False
    serving.recover_engines()
    assert engines.generate() == (previous.local_path, previous.local_path)


def test_failed_first_full_weight_load_requires_an_explicit_activation(tmp_path):
    engines = PartialFullWeightEngines()
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler()))
    candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
    engines.fail_load = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.activate_checkpoint(candidate)
    engines.fail_load = False
    with pytest.raises(ReefError, match="no verified full-weight artifact"):
        serving.recover_engines()
    with pytest.raises(RuntimeError, match="generation is paused"):
        engines.generate()
    serving.activate_checkpoint(candidate)
    assert engines.generate() == (candidate.local_path, candidate.local_path)


def test_a_released_checkpoint_leaves_paused_engines_that_load_another_checkpoint(tmp_path):
    engines = PartialFullWeightEngines()
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler(), model_path="test-model"))
    first = published_snapshot(saved_full_weights(tmp_path / "first"), "first")
    second = published_snapshot(saved_full_weights(tmp_path / "second"), "second")
    version = serving.activate_checkpoint(first)
    calls = len(engines.events)
    serving.release_checkpoint()
    # The release only pauses. The engines keep the weights that they hold, and no route names them.
    assert engines.events[calls:] == ["pause"]
    assert serving.served_artifact_id is None and serving.awaits_first_activation and serving.recovery_pending
    assert serving.served_artifact("first", "math") is None
    with pytest.raises(RuntimeError, match="generation is paused"):
        engines.generate()
    # Nothing is left to restore, and a second release keeps the engines paused.
    with pytest.raises(ReefError, match="no verified full-weight artifact"):
        serving.recover_engines()
    serving.release_checkpoint()
    assert len(engines.loads()) == 1 and "resume" not in engines.events[calls:] and engines.paused
    reused = serving.activate_checkpoint(second)
    assert reused not in (serving.base_version, version)
    load = ("load", "full", None, reused, second.local_path)
    assert engines.events[-4:] == ["pause", ("recover", 0), load, "resume"]
    assert engines.generate() == (second.local_path, second.local_path)
    assert serving.served_artifact("first", "math") is None
    assert serving.served_artifact("second", "math") == ServedArtifact(
        "second", "http://component.example", full_weight_name("test-model", reused)
    )


def test_a_release_whose_pause_fails_keeps_the_checkpoint_as_the_recovery_target(tmp_path, monkeypatch):
    engines = PartialFullWeightEngines()
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler(), model_path="test-model"))
    served = published_snapshot(saved_full_weights(tmp_path / "served"), "served")
    serving.activate_checkpoint(served)
    route = serving.served_artifact("served", "math")

    def refuse_pause():
        raise RuntimeError("the engines did not pause")

    with monkeypatch.context() as patched:
        patched.setattr(engines, "pause", refuse_pause)
        with pytest.raises(RuntimeError, match="did not pause"):
            serving.release_checkpoint()
    # The pause is unconfirmed, so the route is withheld until recovery loads the same checkpoint again.
    assert serving.served_artifact_id == "served" and not serving.awaits_first_activation
    assert serving.recovery_pending and serving.served_artifact("served", "math") is None
    serving.recover_engines()
    assert engines.generate() == (served.local_path, served.local_path)
    assert route is not None and serving.served_artifact("served", "math") == route


GROUPS_URL = "http://components.example"


class GroupEngines(RunningEngines):
    """The engines of the engine group at ``url``, which a test observes.

    ``backend`` is a ``PartialFullWeightEngines``, so a test can make a load fail.
    """

    def __init__(self, url: str) -> None:
        super().__init__(PartialFullWeightEngines())
        self.url = url

    @property
    def base_url(self) -> str:
        return self.url


class GroupLauncher(EngineGroupLauncher):
    """Engine groups of ``test-model`` at ``GROUPS_URL/groups/<name>``, of which ``capacity`` run at once.

    ``engines`` maps the name of each group that started to its engines, and ``stopped`` lists the names of the
    groups that stopped, in order. ``stops_of_all`` counts the calls of ``stop_all``. ``refuse_start`` makes a start
    raise before it reaches an engine, and ``fail_loads`` makes every load of a group that starts later fail. ``fail_stops``
    makes a stop raise before it reaches the engines.
    """

    def __init__(self, capacity: int = 2) -> None:
        self._capacity = capacity
        self.engines: dict[str, GroupEngines] = {}
        self.stopped: list[str] = []
        self.stops_of_all = 0
        self.owner_sequence: int | None = None
        self.refuse_start = False
        self.fail_loads = False
        self.fail_stops = False
        self.handlers: dict[str, Handler] = {}

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def model_path(self) -> str:
        return "test-model"

    @property
    def inference_timeout_s(self) -> float:
        return 300.0

    @property
    def base_url(self) -> str:
        return GROUPS_URL

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.handlers.setdefault(GROUPS_URL, Handler())

    def handler_for(self, url: str) -> InferenceHandler | None:
        if not url.startswith(f"{GROUPS_URL}/groups/"):
            return None
        return self.handlers.setdefault(url, Handler())

    def set_owner_sequence(self, sequence: int) -> None:
        self.owner_sequence = sequence

    def stop_all(self) -> None:
        self.stops_of_all += 1

    def start_group(self, name: str, model: str) -> FullWeightServingRuntime:
        if self.refuse_start:
            raise ReefError("no GPUs are free")
        url = f"{GROUPS_URL}/groups/{name}"
        self.engines[name] = GroupEngines(url)
        self.engines[name].backend.fail_load = self.fail_loads
        group = FullWeightServingRuntime(self.engines[name], self.handler_for(url), model_path=model)
        group.open()
        return group

    def stop_group(self, name: str, group: FullWeightServingRuntime) -> None:
        if self.fail_stops:
            raise OSError("the component does not answer")
        self.stopped.append(name)
        group.shutdown()


def checkpoints(path: Path) -> list[Artifact]:
    """The saved full-weight snapshots ``a``, ``b`` and ``c``."""
    return [published_snapshot(saved_full_weights(path / name), name) for name in "abc"]


def group_route(name: str, artifact_id: str, version: str) -> ServedArtifact:
    return ServedArtifact(artifact_id, f"{GROUPS_URL}/groups/{name}", full_weight_name("test-model", version))


def test_an_engine_group_name_carries_the_model_of_its_engines():
    for model in ("toy", "Qwen/Qwen3-8B", "/models/qwen 3", "a" * 150):
        name = engine_group_name("adapter", 12, model)
        # The name is one URL path segment that the component accepts.
        assert ENGINE_GROUP_NAME.fullmatch(name) and engine_group_model(name) == model
    for name in ("default", "full-1", "full-x-dG95", "other-1-dG95", "full-1-!!", "full-01-dG95"):
        assert engine_group_model(name) is None
    for kind, number in (("shared", 1), ("full", 0), ("full", True)):
        with pytest.raises(ValueError, match="kind full or adapter and a positive number"):
            engine_group_name(kind, number, "toy")
    with pytest.raises(ValueError, match="too long"):
        engine_group_name("full", 1, "m" * 200)


def test_engine_groups_start_each_checkpoint_on_engines_of_its_scenarios_model(tmp_path):
    launcher = GroupLauncher()
    serving = EngineGroupsRuntime(launcher)
    a, b, _ = checkpoints(tmp_path)
    serving.set_owner_sequence(7)
    serving.open()
    assert serving.serves_scenario_models
    serving.set_scenario_model("code", "org/coder")
    loaded_a = serving.activate_checkpoint(a, scenario="math")
    loaded_b = serving.activate_checkpoint(b, scenario="code")
    coder = engine_group_name("full", 2, "org/coder")
    # The group's name carries its model, and the route names the load of that model.
    assert list(serving.groups) == [full(1), coder]
    assert serving.groups[coder].model_path == "org/coder"
    assert serving.served_artifact("b", "code") == ServedArtifact(
        "b", f"{GROUPS_URL}/groups/{coder}", full_weight_name("org/coder", loaded_b)
    )
    assert serving.served_artifact("a", "math") == group_route(full(1), "a", loaded_a)
    # A scenario without a checkpoint answers with its model's name.
    serving.set_scenario_model("chat", "org/chat")
    assert serving.served_model_name("chat") == "org/chat" and serving.served_model_name("idle") == "test-model"
    # A scenario that names no model any more uses the deployment's model again for its next group.
    serving.set_scenario_model("chat", None)
    assert serving.model_of("chat") == "test-model"
    serving.shutdown()


def test_engine_groups_serve_each_scenario_in_groups_of_its_own(tmp_path):
    launcher = GroupLauncher()
    serving = EngineGroupsRuntime(launcher)
    a, b, c = checkpoints(tmp_path)
    # A process that opens nothing finds a handler for each group's URL. Building the runtime touched no engine.
    assert serving.handler_for(f"{GROUPS_URL}/groups/{full(1)}") is not None
    assert serving.handler_for(f"http://other.example/groups/{full(1)}") is None
    assert (serving.served_artifact_capacity, serving.serving_slots) == (2, 1)
    assert serving.binds_per_scenario and serving.shared_by_training_scenarios and not serving.serves_any_artifact
    with pytest.raises(ReefError, match="not open"):
        serving.activate_checkpoint(a, scenario="math")
    serving.set_owner_sequence(7)
    serving.open()
    assert (launcher.stops_of_all, launcher.owner_sequence, launcher.engines) == (1, 7, {})
    with pytest.raises(ReefError, match="names its scenario"):
        serving.activate_checkpoint(a)

    # Two scenarios serve their checkpoints in two groups, each on its own engines.
    loaded_a = serving.activate_checkpoint(a, scenario="math")
    loaded_b = serving.activate_checkpoint(b, scenario="code")
    route_a, route_b = group_route(full(1), "a", loaded_a), group_route(full(2), "b", loaded_b)
    assert serving.served_artifact("a", "math") == route_a and serving.served_artifact("b", "code") == route_b
    assert serving.served_artifact("a", "code") is None
    assert (
        serving.served_model_name("math") == route_a.model_name and serving.served_model_name("other") == "test-model"
    )
    assert launcher.engines[full(1)].backend.generate() == (a.local_path, a.local_path)
    assert launcher.engines[full(2)].backend.generate() == (b.local_path, b.local_path)
    # The GPUs hold two groups, so a third checkpoint gets none, and no group changes.
    with pytest.raises(
        ReefError, match=r"each of the 2 engine groups .* artifact 'c' of scenario 'math' has no group"
    ):
        serving.serve_artifact(c, scenario="math", serving_config={})
    assert list(launcher.engines) == [full(1), full(2)] and launcher.stopped == []

    # A new checkpoint of a scenario loads into its group in place; selecting it again loads nothing.
    loaded_c = serving.activate_checkpoint(c, scenario="math")
    loads = len(launcher.engines[full(1)].backend.loads())
    assert serving.activate_checkpoint(c, scenario="math") == loaded_c
    assert len(launcher.engines[full(1)].backend.loads()) == loads and list(launcher.engines) == [full(1), full(2)]
    route_c = group_route(full(1), "c", loaded_c)
    assert serving.served_artifact("c", "math") == route_c and serving.served_artifact("a", "math") is None
    # Only the route of a group's last verified load releases the group: the route of the replaced load does nothing.
    serving.stop_serving(route_a)
    assert serving.idle == {} and serving.served_artifact("c", "math") == route_c

    # A released group is idle: the active checkpoint of its scenario is gone, and its engines run paused.
    released = launcher.engines[full(2)].backend
    serving.stop_serving(route_b)
    assert list(serving.idle) == [full(2)] and serving.served_model_name("code") == "test-model"
    with pytest.raises(RuntimeError, match="paused"):
        released.generate()
    # The next checkpoint of the model loads into the idle group, under a new load ID and without an engine start.
    route_beside = serving.serve_artifact(b, scenario="math", serving_config={})
    assert route_beside is not None and route_beside.url == route_b.url
    assert route_beside.model_name != route_b.model_name and released.generate() == (b.local_path, b.local_path)
    assert serving.idle == {} and launcher.stopped == [] and list(launcher.engines) == [full(1), full(2)]
    assert serving.served_model_name("math") == route_c.model_name


def test_engine_groups_give_the_next_artifact_only_to_the_group_that_loads_it(tmp_path, monkeypatch):
    applied: list[tuple[str, str]] = []

    class ConfigurableGroup(FullWeightServingRuntime, ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            applied.append((self.base_url.rsplit("/", 1)[1], artifact.artifact_id))

        def apply_serving_config(self, scenario, override):
            raise AssertionError("a group that takes the artifact gets no call without it")

    class ConfigurableLauncher(GroupLauncher):
        group_type: type[FullWeightServingRuntime] = ConfigurableGroup

        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            return opened(self.group_type(GroupEngines(url), self.handler_for(url), model_path=model))

    launcher = ConfigurableLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, c = checkpoints(tmp_path)
    # No group runs yet, so the one that starts for the activation gets the override.
    serving.apply_artifact_serving_config("math", a, {"target": 1})
    assert applied == []
    serving.activate_checkpoint(a, scenario="math")
    serving.serve_artifact(b, scenario="math", serving_config={})
    assert applied == [(full(1), "a"), (full(2), "b")]
    applied.clear()
    # ``c`` loads in place of the active checkpoint. ``b`` has a group already, so the group of ``a`` gets no call.
    for artifact in (a, c, b):
        serving.apply_artifact_serving_config("math", artifact, {"target": 1})
    assert applied == [(full(1), "a"), (full(1), "c"), (full(2), "b")]
    serving.apply_artifact_serving_config("code", a, {"target": 1})
    assert len(applied) == 3
    # A checkpoint that serves beside the active one already gets the new override with its own artifact.
    serving.serve_artifact(b, scenario="math", serving_config={"target": 2})
    assert applied[3:] == [(full(2), "b")]
    serving.shutdown()

    # A group that takes no artifact gets the call without one.
    plain: list[tuple[str, dict]] = []
    launcher.group_type = FullWeightServingRuntime
    other = opened(EngineGroupsRuntime(launcher))
    other.activate_checkpoint(a, scenario="math")
    monkeypatch.setattr(
        other.groups[full(1)], "apply_serving_config", lambda scenario, override: plain.append((scenario, override))
    )
    other.apply_artifact_serving_config("math", b, {"target": 1})
    other.serve_artifact(b, scenario="math", serving_config={"target": 2})
    assert plain == [("math", {"target": 1}), ("math", {"target": 2})]
    other.shutdown()


@settings(max_examples=12, deadline=None)
@given(takes_artifact=st.lists(st.booleans(), min_size=1, max_size=3), data=st.data())
@example(takes_artifact=[True, True], data=None)
def test_a_checkpoint_that_serves_beside_gets_an_override_with_its_own_artifact(takes_artifact, data):
    calls: list[tuple[str, str | None]] = []

    class PlainGroup(FullWeightServingRuntime):
        def apply_serving_config(self, scenario, override):
            calls.append((self.base_url.rsplit("/", 1)[1], None))

    class ConfigurableGroup(PlainGroup, ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            calls.append((self.base_url.rsplit("/", 1)[1], artifact.artifact_id))

    class MixedLauncher(GroupLauncher):
        def start_group(self, name, model):
            group_type = ConfigurableGroup if takes_artifact[int(name.split("-")[1]) - 1] else PlainGroup
            url = f"{GROUPS_URL}/groups/{name}"
            return opened(group_type(GroupEngines(url), self.handler_for(url), model_path=model))

    target = 1 if data is None else data.draw(st.integers(0, len(takes_artifact) - 1))
    serving = opened(EngineGroupsRuntime(MixedLauncher(capacity=len(takes_artifact))))
    with TemporaryDirectory() as directory:
        served = checkpoints(Path(directory))[: len(takes_artifact)]
        try:
            serving.activate_checkpoint(served[0], scenario="math")
            for artifact in served[1:]:
                serving.serve_artifact(artifact, scenario="math", serving_config={})
            calls.clear()
            serving.serve_artifact(served[target], scenario="math", serving_config={"target": 1})
        finally:
            serving.shutdown()
    # A group that takes the artifact gets only its own one, and every other group keeps the plain call.
    expected: list[tuple[str, str | None]] = []
    for index, takes in enumerate(takes_artifact):
        if not takes:
            expected.append((full(index + 1), None))
        elif index == target:
            expected.append((full(index + 1), served[index].artifact_id))
    assert calls == expected


@settings(max_examples=12, deadline=None)
@given(target=st.integers(0, 200), limit=st.integers(0, 200), beside=st.booleans(), adapters=st.booleans())
@example(target=96, limit=64, beside=False, adapters=False)
@example(target=96, limit=64, beside=False, adapters=True)
@example(target=64, limit=64, beside=True, adapters=False)
def test_a_group_that_starts_for_an_artifact_checks_the_override_before_it_loads(target, limit, beside, adapters):
    events: list[tuple[str, str]] = []

    class LimitedGroup(ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            if override["target"] > limit:
                raise ValueError(f"target must be at most {limit}")
            events.append(("config", artifact.artifact_id))

    class FullGroup(LimitedGroup, FullWeightServingRuntime):
        def activate_checkpoint(self, artifact, *, scenario=None):
            events.append(("load", artifact.artifact_id))
            return super().activate_checkpoint(artifact, scenario=scenario)

    class AdapterGroup(LimitedGroup, AdapterServingRuntime):
        def activate_checkpoint(self, artifact, *, scenario=None):
            events.append(("load", artifact.artifact_id))
            return super().activate_checkpoint(artifact, scenario=scenario)

    class LimitedLauncher(GroupLauncher):
        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            if adapters:
                return opened(
                    AdapterGroup(
                        RunningEngines(Engines()), self.handler_for(url), model_path=model, adapter_capacity=1
                    )
                )
            return opened(FullGroup(GroupEngines(url), self.handler_for(url), model_path=model))

    override = {"target": target}
    serving = opened((AdapterGroupsRuntime if adapters else EngineGroupsRuntime)(LimitedLauncher()))

    def start(artifact: Artifact) -> None:
        # Adapter groups deploy no artifact beside the active one.
        if beside and not adapters:
            serving.serve_artifact(artifact, scenario="math", serving_config=override)
        else:
            serving.apply_artifact_serving_config("math", artifact, override)
            serving.activate_checkpoint(artifact, scenario="math")

    with TemporaryDirectory() as directory:
        save = saved_adapter if adapters else saved_full_weights
        artifact = published_snapshot(save(Path(directory) / "a"), "a")
        try:
            if target > limit:
                with pytest.raises(ValueError, match="at most"):
                    start(artifact)
                assert events == [] and serving.served_artifact("a", "math") is None
            else:
                start(artifact)
                assert events == [("config", "a"), ("load", "a")]
                assert serving.served_artifact("a", "math") is not None
        finally:
            serving.shutdown()


@settings(max_examples=12, deadline=None)
@given(adapters=st.booleans(), failed_stops=st.integers(0, 2))
@example(adapters=True, failed_stops=0)
@example(adapters=True, failed_stops=1)
@example(adapters=False, failed_stops=1)
def test_a_new_group_that_refuses_its_override_gives_its_gpus_back(adapters, failed_stops):
    stops: list[str] = []

    class RefusingGroup(ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            if override["refused"]:
                raise ValueError("refused")

    class FullGroup(RefusingGroup, FullWeightServingRuntime):
        pass

    class AdapterGroup(RefusingGroup, AdapterServingRuntime):
        pass

    class OneGroupLauncher(GroupLauncher):
        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            handler = self.handler_for(url)
            if adapters:
                return opened(AdapterGroup(RunningEngines(Engines()), handler, model_path=model, adapter_capacity=1))
            return opened(FullGroup(GroupEngines(url), handler, model_path=model))

        def stop_group(self, name, group):
            stops.append(name)
            if len(stops) <= failed_stops:
                raise ReefError("the component did not answer")
            group.shutdown()

    serving = opened((AdapterGroupsRuntime if adapters else EngineGroupsRuntime)(OneGroupLauncher(capacity=1)))
    serving.set_scenario_model("code", "other-model")
    with TemporaryDirectory() as directory:
        save = saved_adapter if adapters else saved_full_weights
        artifact = published_snapshot(save(Path(directory) / "a"), "a")
        try:
            serving.apply_artifact_serving_config("math", artifact, {"refused": True})
            with pytest.raises(ValueError, match="refused"):
                serving.activate_checkpoint(artifact, scenario="math")
            # The refused start stopped the group once. Each later start stops it again until a stop succeeds.
            for _ in range(failed_stops - 1):
                with pytest.raises(ReefError, match="did not stop"):
                    serving.activate_checkpoint(artifact, scenario="code")
            serving.activate_checkpoint(artifact, scenario="code")
            assert serving.served_artifact("a", "code") is not None
            assert len(stops) == failed_stops + 1 and len(set(stops)) == 1
            assert len(serving.named_groups()) == 1
        finally:
            serving.shutdown()


def test_an_idle_group_stops_only_when_a_group_of_another_model_needs_its_gpus(tmp_path):
    launcher = GroupLauncher(capacity=3)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, c = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    for artifact in (a, b):
        serving.serve_artifact(artifact, scenario="math", serving_config={})
    serving.release_unreferenced_artifacts([])
    assert list(serving.idle) == [full(1), full(2)] and serving.groups == {}
    # The GPUs have room for a third group, so both idle groups stay.
    serving.activate_checkpoint(a, scenario="code")
    assert launcher.stopped == [] and list(serving.groups) == [engine_group_name("full", 3, "org/coder")]
    # Then the group that is idle for the longest time stops for the next one of the other model.
    serving.serve_artifact(b, scenario="code", serving_config={})
    assert launcher.stopped == [full(1)] and list(serving.idle) == [full(2)]
    # The last idle group serves its model again, and a further checkpoint has no group.
    serving.activate_checkpoint(c, scenario="math")
    assert launcher.stopped == [full(1)] and serving.idle == {} and serving.active["math"] == full(2)
    with pytest.raises(ReefError, match="each of the 3 engine groups"):
        serving.serve_artifact(a, scenario="math", serving_config={})


def test_a_group_that_did_not_stop_keeps_its_gpus_until_a_later_stop_succeeds(tmp_path):
    launcher = GroupLauncher(capacity=1)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    serving.stop_serving(group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math")))
    launcher.fail_stops = True
    for _ in range(2):
        with pytest.raises(ReefError, match="did not stop"):
            serving.activate_checkpoint(b, scenario="code")
    # The group serves no checkpoint again, also not one of its own model.
    with pytest.raises(ReefError, match="did not stop"):
        serving.activate_checkpoint(a, scenario="math")
    assert list(serving.retiring) == [full(1)] and serving.idle == {} and list(launcher.engines) == [full(1)]
    launcher.fail_stops = False
    serving.activate_checkpoint(b, scenario="code")
    assert launcher.stopped == [full(1)] and serving.retiring == {}
    assert list(serving.groups) == [engine_group_name("full", 2, "org/coder")]


def test_a_stop_that_finds_another_owner_raises_and_keeps_the_group(tmp_path, monkeypatch):
    launcher = GroupLauncher(capacity=1)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    serving.stop_serving(group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math")))

    def superseded(name, group):
        raise InferenceOwnerLostError("another owner took the engines")

    monkeypatch.setattr(launcher, "stop_group", superseded)
    # The serving worker must see the loss to stop serving, so no other error replaces it.
    with pytest.raises(InferenceOwnerLostError):
        serving.activate_checkpoint(b, scenario="code")
    assert list(serving.retiring) == [full(1)] and serving.idle == {}


def test_a_release_that_finds_another_owner_raises_also_when_no_stop_reaches_the_engines(tmp_path, monkeypatch):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, _, _ = checkpoints(tmp_path)
    route = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    launcher.fail_stops = True

    def superseded():
        raise InferenceOwnerLostError("another owner took the engines")

    monkeypatch.setattr(launcher.engines[full(1)].backend, "pause", superseded)
    with pytest.raises(InferenceOwnerLostError):
        serving.stop_serving(route)
    assert list(serving.retiring) == [full(1)] and serving.idle == {} and serving.bindings == {}


def test_a_release_that_reaches_no_engines_raises_and_blocks_no_other_group(tmp_path, monkeypatch):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    route = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    launcher.fail_stops = True

    def unreachable():
        raise OSError("the component does not answer")

    monkeypatch.setattr(launcher.engines[full(1)].backend, "pause", unreachable)
    with pytest.raises(ReefError, match="neither paused nor stopped"):
        serving.release_unreferenced_artifacts(())
    # The next round of the worker goes on, and the other GPUs serve.
    serving.release_unreferenced_artifacts(())
    serving.activate_checkpoint(b, scenario="code")
    assert list(serving.retiring) == [full(1)] and list(serving.groups) == [full(2)]
    # A stop of the route that may still answer gives no success before the group stopped.
    with pytest.raises(ReefError, match="may still answer"):
        serving.stop_serving(route)
    launcher.fail_stops = False
    serving.stop_serving(route)
    assert not serving.retiring and not serving.unconfirmed and launcher.stopped == [full(1)]
    serving.stop_serving(route)


class FailedStartLauncher(GroupLauncher):
    """A launcher with ``failed_starts`` groups whose start and stop failed. A cleanup stops them all, and
    ``cleanups`` counts the cleanups."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self.failed_starts = 1
        self.cleanups = 0

    @property
    def unstarted_group_count(self) -> int:
        return self.failed_starts

    def stop_unstarted(self) -> None:
        self.cleanups += 1
        self.failed_starts = 0


@pytest.mark.parametrize(
    ("capacity", "released", "cleanups", "stopped"),
    [
        pytest.param(3, True, 0, [], id="free-gpus"),
        pytest.param(2, True, 0, [full(1)], id="an-idle-group-stops"),
        pytest.param(2, False, 1, [], id="no-idle-group"),
    ],
)
def test_a_load_waits_for_the_cleanup_of_a_failed_start_only_when_nothing_else_frees_gpus(
    tmp_path, capacity, released, cleanups, stopped
):
    launcher = FailedStartLauncher(capacity)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.set_scenario_model("code", "org/coder")
    route = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    if released:
        serving.stop_serving(route)
    serving.activate_checkpoint(b, scenario="code")
    assert (launcher.cleanups, launcher.stopped) == (cleanups, stopped)


def test_a_group_that_fails_its_release_or_its_next_load_stops(tmp_path, monkeypatch):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    route_a = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    serving.stop_serving(route_a)
    launcher.engines[full(1)].backend.fail_load = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.activate_checkpoint(b, scenario="math")
    assert launcher.stopped == [full(1)] and serving.named_groups() == () and serving.active == {}
    # The retry starts new engines.
    route_b = group_route(full(2), "b", serving.activate_checkpoint(b, scenario="math"))

    def refused_pause():
        raise RuntimeError("the engines did not pause")

    monkeypatch.setattr(launcher.engines[full(2)].backend, "pause", refused_pause)
    serving.stop_serving(route_b)
    assert launcher.stopped == [full(1), full(2)] and serving.named_groups() == () and serving.bindings == {}


def test_a_load_that_fails_in_a_new_group_stops_the_group_and_binds_nothing(tmp_path):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    launcher.refuse_start = True
    with pytest.raises(ReefError, match="no GPUs are free"):
        serving.activate_checkpoint(a, scenario="math")
    assert serving.groups == {} and serving.active == {}
    launcher.refuse_start = False
    serving.activate_checkpoint(a, scenario="math")
    active = serving.active["math"]
    # Each start takes a new name, also one that failed.
    assert active == full(2)
    launcher.fail_loads = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.serve_artifact(b, scenario="math", serving_config={})
    # The failed group stopped, and the active checkpoint keeps its group.
    assert launcher.stopped == [full(3)] and list(serving.groups) == [active]
    assert serving.served_artifact("b", "math") is None and serving.served_artifact("a", "math") is not None


def test_an_in_place_load_that_fails_keeps_the_last_verified_route_as_the_group_s_binding(tmp_path):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    route_a = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    launcher.engines[full(1)].backend.fail_load = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        serving.activate_checkpoint(b, scenario="math")
    # The group must restore a, so it gives no route, and a stays its active checkpoint and recovery target.
    assert serving.served_artifact("a", "math") is None and serving.served_artifact("b", "math") is None
    assert serving.bindings[full(1)].route == route_a and serving.active == {"math": full(1)}
    serving.stop_serving(route_a)
    assert list(serving.idle) == [full(1)] and serving.active == {}


def test_engine_groups_release_only_the_groups_that_no_retained_route_uses(tmp_path):
    launcher = GroupLauncher(capacity=3)
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, c = checkpoints(tmp_path)
    route_a = group_route(full(1), "a", serving.activate_checkpoint(a, scenario="math"))
    route_b = serving.serve_artifact(b, scenario="math", serving_config={})
    route_c = group_route(full(3), "c", serving.activate_checkpoint(c, scenario="code"))
    assert route_b is not None
    # A route uses a group through its URL and model name, whatever artifact it names.
    serving.release_unreferenced_artifacts([ServedArtifact("alias", route_a.url, route_a.model_name), route_c])
    assert list(serving.idle) == [full(2)] and serving.served_artifact("b", "math") is None
    assert serving.served_artifact("a", "math") == route_a and serving.served_artifact("c", "code") == route_c


def test_a_shutdown_shuts_every_group_down_and_starts_no_group_after_it(tmp_path):
    launcher = GroupLauncher()
    serving = opened(EngineGroupsRuntime(launcher))
    a, b, _ = checkpoints(tmp_path)
    serving.activate_checkpoint(a, scenario="math")
    serving.stop_serving(group_route(full(2), "b", serving.activate_checkpoint(b, scenario="code")))
    serving.shutdown()
    serving.shutdown()
    # The groups shut down, also the idle one, and their engines keep running until the next owner stops them
    # (``stop_all``).
    assert launcher.stopped == [] and list(serving.idle) == [full(2)]
    assert all(group.stopping.is_set() for _, group in serving.named_groups())
    with pytest.raises(ReefError, match="shut down"):
        serving.activate_checkpoint(a, scenario="other")
    with pytest.raises(ReefError, match="shut down"):
        serving.open()


def test_shutdown_retries_only_groups_that_failed_to_close(tmp_path, monkeypatch):
    serving = opened(EngineGroupsRuntime(GroupLauncher()))
    a, b, _ = checkpoints(tmp_path)
    serving.activate_checkpoint(a, scenario="math")
    serving.activate_checkpoint(b, scenario="code")
    first, second = serving.groups.values()
    attempts = []

    def interrupted():
        attempts.append("first")
        if attempts.count("first") == 1:
            raise OSError("close interrupted")

    monkeypatch.setattr(first.engines, "close", interrupted)
    monkeypatch.setattr(second.engines, "close", lambda: attempts.append("second"))
    with pytest.raises(OSError, match="close interrupted"):
        serving.shutdown()
    assert attempts == ["first", "second"]
    serving.shutdown()
    assert attempts == ["first", "second", "first"]


def test_only_a_runtime_that_answers_from_any_artifact_has_unlimited_artifact_capacity():
    runtime = StubInferenceRuntime()
    assert runtime.served_artifact_capacity == 1
    runtime.answers_each_artifact = True
    assert runtime.served_artifact_capacity is None


def test_a_new_full_weight_owner_does_not_resume_an_unverified_attached_group(tmp_path):
    class AttachedEngines(RunningEngines):
        """The test's existing backend, which ``open`` reports as attached engines and starts no new ones. A new
        owner finds the engines so after a failed full-weight load, and must adopt no route and resume nothing."""

        def open(self):
            return OpenedEngines(self.backend, attached=True)

    engines = PartialFullWeightEngines()
    previous = published_snapshot(saved_full_weights(tmp_path / "previous"), "previous")
    candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
    first = opened(FullWeightServingRuntime(RunningEngines(engines), Handler(), model_path="test-model"))
    first.activate_checkpoint(previous)
    served = first.served_artifact("previous", "math")
    assert served is not None
    old_ids = engines.runtime_load_ids()
    engines.fail_load = True
    with pytest.raises(RuntimeError, match="one replica changed"):
        first.activate_checkpoint(candidate)
    assert engines.runtime_load_ids() == old_ids
    first.shutdown()

    restarted = opened(FullWeightServingRuntime(AttachedEngines(engines), Handler(), model_path="test-model"))
    assert not restarted.adopt(served)
    with pytest.raises(RuntimeError, match="generation is paused"):
        engines.generate()
    assert restarted.served_artifact("previous", "math") is None
    engines.fail_load = False
    restarted.activate_checkpoint(previous)
    assert engines.generate() == (previous.local_path, previous.local_path)
    assert restarted.served_artifact("previous", "math") is not None


def test_replaced_engines_reload_each_scenarios_adapter_without_a_second_restart(engines, tmp_path):
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3))
    math = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m1"), "m1"), scenario="math")
    engines.dead = 1
    code = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "c1"), "c1"), scenario="code")
    loads = [(adapter, version) for _, _, adapter, version, _ in engines.loads()]
    # Recovery replaces every engine or none, so the runtime loads math's current adapter again before code's new one.
    assert loads == [
        (adapter_name("math", math), math),
        (adapter_name("math", math), math),
        (adapter_name("code", code), code),
    ]
    assert "abort" not in engines.events
    assert serving.adapter_residency_status()["resident"] == 2
    assert serving.serving_adapter_runtime_load_id("math") == math


def test_a_restart_that_cannot_load_one_scenarios_adapter_still_loads_the_others(tmp_path):
    class FailingMath(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if parse_adapter_name(adapter_name)[0] == "math" and "abort" in self.events:
                raise RuntimeError("the engine refused the adapter")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = FailingMath()
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3))
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m1"), "m1"), scenario="math")
    code = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "c1"), "c1"), scenario="code")
    with pytest.raises(AdapterResidencyError, match=r"scenarios \['math'\]"):
        serving.restart_engines()
    assert serving.serving_adapter_runtime_load_id("math") is None
    assert serving.serving_adapter_runtime_load_id("code") == code


class RestartingEngines(Engines):
    """Engines that a component restart can lose; ``recovered`` is set when they resume after a recovery."""

    def __init__(self) -> None:
        super().__init__()
        self.recovered = threading.Event()
        self.replaced = 0

    def recover(self):
        replaced = super().recover()
        self.replaced += replaced
        return replaced

    def resume(self):
        super().resume()
        if self.replaced:
            self.recovered.set()


class WatchedService(Service):
    """The engines' service: ``restart`` makes the next health check fail as after a component restart."""

    def __init__(self, engines: Engines, *, lost: int) -> None:
        super().__init__()
        self.engines = engines
        self.lost = lost
        self.restarted = threading.Event()

    def check_health(self):
        if self.restarted.is_set():
            self.restarted.clear()
            self.engines.dead, self.engines.versions = self.lost, ["restarted"]
            raise RuntimeError("the component restarted")

    def restart(self) -> None:
        self.restarted.set()


def test_health_watcher_restores_an_unfinished_full_load_even_when_the_service_is_healthy(tmp_path):
    engines = PartialFullWeightEngines()
    service = WatchedService(engines, lost=0)
    serving = opened(FullWeightServingRuntime(ServiceEngines(engines, service), Handler(), health_interval_s=0.01))
    try:
        previous = published_snapshot(saved_full_weights(tmp_path / "previous"), "previous")
        candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
        serving.activate_checkpoint(previous)
        engines.resumed.clear()
        engines.fail_load = True
        with pytest.raises(RuntimeError, match="one replica changed"):
            serving.activate_checkpoint(candidate)
        assert not engines.resumed.is_set()
        engines.fail_load = False
        assert engines.resumed.wait(timeout=60)
        assert engines.generate() == (previous.local_path, previous.local_path)
    finally:
        serving.shutdown()


class CountedService(WatchedService):
    """A watched service that counts its health checks, so that a test can wait for the watcher without a sleep.

    ``checks`` is the number of health checks that have started. It starts at zero and never decreases.
    ``checked`` is the condition that protects ``checks`` and notifies its waiters at each check.
    The count lets a test wait until the watcher has finished a whole cycle: one check and the recovery after it.
    ``restart`` and the failing check keep the ``WatchedService`` behavior.
    """

    def __init__(self, engines: Engines, *, lost: int) -> None:
        super().__init__(engines, lost=lost)
        self.checks = 0
        self.checked = threading.Condition()

    def check_health(self) -> None:
        with self.checked:
            self.checks += 1
            self.checked.notify_all()
        super().check_health()

    def wait_for_a_whole_check(self) -> None:
        """Return once the watcher has finished a check that began after this call, and the recovery that follows it.

        The watcher begins a check only after it finished the one before, so two later checks show it.
        """
        with self.checked:
            target = self.checks + 2
            assert self.checked.wait_for(lambda: self.checks >= target, timeout=60)


@settings(deadline=None)
@given(full_weights=st.booleans(), failure=st.sampled_from(["version", "prepare", "watcher"]), retry=st.booleans())
def test_failed_engine_start_can_close_or_retry_with_a_working_health_watcher(full_weights, failure, retry):
    backend = Engines()
    service = CountedService(backend, lost=1)
    engines = ServiceEngines(backend, service)
    runtime = (
        FullWeightServingRuntime(engines, Handler(), health_interval_s=0.01)
        if full_weights
        else AdapterServingRuntime(engines, Handler(), adapter_capacity=1, health_interval_s=0.01)
    )
    owner = RuntimeLifecycle(runtime)
    stopped, lost = threading.Event(), threading.Event()

    def unavailable(*args):
        raise OSError("startup interrupted")

    try:
        with pytest.MonkeyPatch.context() as patch:
            if failure == "watcher":
                patch.setattr(threading.Thread, "start", unavailable)
            elif failure == "version":
                patch.setattr(backend, "initialize_version", unavailable)
            else:
                patch.setattr(backend, "pause" if full_weights else "resume", unavailable)
            with pytest.raises(OSError, match="startup interrupted"):
                owner.open(1, stopped, lost)
        with pytest.raises(ReefError, match="not open"):
            _ = runtime.backend
        if retry:
            assert owner.open(1, stopped, lost)
            service.wait_for_a_whole_check()
            assert not owner.open(1, stopped, lost)
    finally:
        owner.shutdown(1)
        runtime.shutdown()
    assert service.closed == 1
    with pytest.raises(ReefError, match="shut down"):
        runtime.open()


@pytest.mark.parametrize(
    "state", ["new_engines", "failed_first_activation", "released_checkpoint", "lost_engine", "lost_after_release"]
)
def test_the_health_watcher_restores_nothing_before_the_first_verified_full_weight_activation(tmp_path, caplog, state):
    engines = PartialFullWeightEngines()
    service = CountedService(engines, lost=1)
    watched = ServiceEngines(engines, service)
    serving = opened(FullWeightServingRuntime(watched, Handler(), model_path="test-model", health_interval_s=0.01))
    candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
    try:
        if state == "failed_first_activation":
            engines.fail_load = True
            with pytest.raises(RuntimeError, match="one replica changed"):
                serving.activate_checkpoint(candidate)
            engines.fail_load = False
        elif state in ("released_checkpoint", "lost_after_release"):
            # A released checkpoint is no recovery target: the runtime is as before its first activation.
            serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "released"), "released"))
            serving.release_checkpoint()
        calls = len(engines.events)
        if state in ("lost_engine", "lost_after_release"):
            service.restart()
        service.wait_for_a_whole_check()
        # No verified artifact exists. Healthy engines get no call; a lost engine is replaced, and nothing loads. After
        # a release nothing starts engines, so a shutdown that needs the GPUs does not wait for a start.
        assert engines.events[calls:] == (["pause", ("recover", 1)] if state == "lost_engine" else [])
        # The log reports the failed health check only, and no failed recovery.
        logged = [record.levelno for record in caplog.records if record.name == "reef.inference.serving"]
        assert logged == ([logging.WARNING] if state in ("lost_engine", "lost_after_release") else [])
        # Admission stays closed until a later explicit activation, which serves as usual.
        assert serving.recovery_pending and serving.served_artifact("candidate", "math") is None
        with pytest.raises(RuntimeError, match="generation is paused"):
            engines.generate()
        serving.activate_checkpoint(candidate)
        assert engines.generate() == (candidate.local_path, candidate.local_path)
        assert serving.served_artifact("candidate", "math") is not None
        # The load itself replaced the engines that were lost after the release.
        assert (("recover", 1) in engines.events) == (state in ("lost_engine", "lost_after_release"))
    finally:
        serving.shutdown()


@pytest.mark.parametrize("shutdown_during_load", [False, True])
def test_waiting_health_tick_does_not_run_after_activation_or_shutdown(tmp_path, shutdown_during_load):
    class SlowLoadEngines(Engines):
        """A load of ``blocked_path`` waits for ``release_load`` after setting ``entered_load``.

        The shutdown case fails that load after mutation; other loads and operations record their calls normally.
        """

        def __init__(self, blocked_path):
            super().__init__()
            self.blocked_path = blocked_path
            self.entered_load = threading.Event()
            self.release_load = threading.Event()

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if files.path == self.blocked_path:
                self.entered_load.set()
                if not self.release_load.wait(60):
                    raise TimeoutError("the test did not release the load")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)
            if files.path == self.blocked_path and shutdown_during_load:
                raise RuntimeError("load failed during shutdown")

    class ObservedService(Service):
        """Healthy checks wait for the blocked load, then signal ``during_load`` and ``next_tick`` in order."""

        def __init__(self, engines):
            super().__init__()
            self.engines = engines
            self.during_load = threading.Event()
            self.next_tick = threading.Event()

        def check_health(self):
            self.engines.entered_load.wait(60)
            if self.engines.entered_load.is_set():
                if self.during_load.is_set():
                    self.next_tick.set()
                else:
                    self.during_load.set()

    engines = SlowLoadEngines(tmp_path / "candidate")
    service = ObservedService(engines)
    serving = opened(FullWeightServingRuntime(ServiceEngines(engines, service), Handler(), health_interval_s=0.01))
    try:
        serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "previous"), "previous"))
        engines.events.clear()
        with ThreadPoolExecutor(max_workers=2) as executor:
            candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
            loaded = executor.submit(serving.activate_checkpoint, candidate)
            stopped = None
            try:
                assert engines.entered_load.wait(60)
                assert service.during_load.wait(60)
                if shutdown_during_load:
                    stopped = executor.submit(serving.shutdown)
                    assert serving.stopping.wait(60)
            finally:
                engines.release_load.set()
            if shutdown_during_load:
                with pytest.raises(RuntimeError, match="load failed during shutdown"):
                    loaded.result(timeout=60)
                stopped.result(timeout=60)
            else:
                loaded.result(timeout=60)
                assert service.next_tick.wait(60)
        assert engines.events.count("pause") == 1
        assert len(engines.loads()) == 1
    finally:
        serving.shutdown()


def test_a_failed_health_check_restarts_the_engines_and_loads_each_scenarios_adapter_again(tmp_path):
    engines = RestartingEngines()
    service = WatchedService(engines, lost=2)
    serving = opened(
        AdapterServingRuntime(ServiceEngines(engines, service), Handler(), adapter_capacity=2, health_interval_s=0.01)
    )
    try:
        math = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "math"), "m"), scenario="math")
        code = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "code"), "c"), scenario="code")
        loaded = len(engines.loads())
        service.restart()
        assert engines.recovered.wait(timeout=60)
        reloaded = [(adapter, version) for _, _, adapter, version, _ in engines.loads()[loaded:]]
        assert reloaded == [(adapter_name("math", math), math), (adapter_name("code", code), code)]
        assert engines.events[-1] == "resume" and "abort" not in engines.events
        assert serving.serving_adapter_runtime_load_id("math") == math
    finally:
        serving.shutdown()
    assert service.closed == 1 and serving.inference_admission_status["open"] is False


def test_a_failed_health_check_loads_the_served_full_weights_again_under_their_version(tmp_path):
    engines = RestartingEngines()
    service = WatchedService(engines, lost=1)
    serving = opened(FullWeightServingRuntime(ServiceEngines(engines, service), Handler(), health_interval_s=0.01))
    try:
        weights = saved_full_weights(tmp_path / "step-1")
        version = serving.activate_checkpoint(published_snapshot(weights, "w1"))
        calls = len(engines.events)
        service.restart()
        assert engines.recovered.wait(timeout=60)
        assert engines.events[calls:] == ["pause", ("recover", 1), ("load", "full", None, version, weights), "resume"]
        assert engines.runtime_load_ids() == [version]
    finally:
        serving.shutdown()


def test_recovery_that_replaces_no_engine_loads_nothing(engines, tmp_path):
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler()))
    serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "step-1"), "w1"))
    calls = len(engines.events)
    serving.recover_engines()
    assert engines.events[calls:] == ["pause", ("recover", 0), "resume"]


def test_a_new_adapter_runtime_takes_over_no_adapter_and_stops_a_replaced_one(engines, tmp_path):
    first = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))
    artifact = published_snapshot(saved_adapter(tmp_path / "math"), "artifact-m")
    first.activate_checkpoint(artifact, scenario="math")
    served = first.served_artifact("artifact-m", "math")
    assert served is not None

    # The engines' load IDs do not prove which adapters are resident, so a new runtime loads the artifact again.
    restarted = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))
    assert not restarted.adopt(served)
    loads = len(engines.loads())
    version = restarted.activate_checkpoint(artifact, scenario="math")
    assert len(engines.loads()) == loads + 1
    current = restarted.served_artifact("artifact-m", "math")
    assert current is not None and current.model_name == adapter_name("math", version) != served.model_name

    # A newer snapshot replaces it; when its stop is due, the engines unload the old adapter.
    newer = published_snapshot(saved_adapter(tmp_path / "newer"), "n")
    restarted.activate_checkpoint(newer, scenario="math")
    restarted.stop_serving(current)
    assert ("unload", current.model_name) in engines.events
    # Stopping an unreferenced current adapter unloads it and frees the slot.
    assert restarted.served_artifact("wrong-artifact", "math") is None
    newer_served = restarted.served_artifact(newer.artifact_id, "math")
    assert newer_served is not None
    restarted.stop_serving(newer_served)
    assert ("unload", newer_served.model_name) in engines.events
    assert restarted.served_artifact(newer.artifact_id, "math") is None
    assert restarted.adapter_residency_status()["resident"] == 0


@pytest.mark.parametrize(
    "build",
    [
        lambda engines: AdapterServingRuntime(engines, Handler(), adapter_capacity=1),
        lambda engines: FullWeightServingRuntime(engines, Handler()),
    ],
    ids=["adapter", "full"],
)
def test_saved_weight_serving_refuses_engines_that_declare_no_request_protection(build):
    class PlainEngines(ServingEngines):
        """Engines of an integration that leaves ``request_pinning`` at its default."""

        base_url = "http://component.example"

        def open(self):
            raise AssertionError("unused")

        def check_health(self):
            raise AssertionError("unused")

    with pytest.raises(RuntimeContractError, match="request_pinning"):
        build(PlainEngines())


def test_a_runtime_that_control_did_not_open_changes_no_engine(engines, tmp_path):
    # A process that runs no control builds the same runtime to send requests, and must leave the engines alone.
    serving = AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=1)
    assert engines.events == []
    with pytest.raises(ReefError, match="not open"):
        serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "math"), "m"), scenario="math")
    serving.shutdown()
    assert engines.events == []


def test_a_shutdown_while_the_weights_are_sent_leaves_the_engines_alone(tmp_path, monkeypatch):
    engines = Engines()
    runtime = opened(FullWeightServingRuntime(RunningEngines(engines), Handler()))
    stage = engines.stage_weight_files

    def shut_down_meanwhile(files, *, runtime_load_id):
        staged = stage(files, runtime_load_id=runtime_load_id)
        runtime.shutdown()
        return staged

    monkeypatch.setattr(engines, "stage_weight_files", shut_down_meanwhile)
    calls = len(engines.events)
    with pytest.raises(ReefError, match="shut down while the weights were sent"):
        runtime.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "w1"), "w1"), scenario="math")
    assert engines.events[calls:] == []
    assert runtime.served_artifact("w1", "math") is None


class SignallingLock:
    """A lock that sets ``contended`` when a caller asks for it while another one holds it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.contended = threading.Event()

    def __enter__(self) -> None:
        if not self.lock.acquire(blocking=False):
            self.contended.set()
            self.lock.acquire()

    def __exit__(self, *error: object) -> None:
        self.lock.release()


@pytest.mark.parametrize("later", ["activate the served artifact", "release"])
def test_the_later_call_decides_what_serves_while_an_activation_sends_its_files(tmp_path, monkeypatch, later):
    engines = Engines()
    runtime = opened(FullWeightServingRuntime(RunningEngines(engines), Handler(), model_path="toy"))
    first = published_snapshot(saved_full_weights(tmp_path / "w1"), "w1")
    second = published_snapshot(saved_full_weights(tmp_path / "w2"), "w2")
    runtime.activate_checkpoint(first, scenario="math")
    lock = runtime.activation_lock = SignallingLock()
    stage = engines.stage_weight_files
    sending, release = threading.Event(), threading.Event()

    def held_stage(files, *, runtime_load_id):
        sending.set()
        assert release.wait(120)
        return stage(files, runtime_load_id=runtime_load_id)

    monkeypatch.setattr(engines, "stage_weight_files", held_stage)
    try:
        with ThreadPoolExecutor(3) as pool:
            newer = pool.submit(runtime.activate_checkpoint, second, scenario="math")
            try:
                assert sending.wait(60)
                last = pool.submit(runtime.activate_checkpoint, first, scenario="math")
                assert lock.contended.wait(60)
                assert not last.done()
                if later == "release":
                    # The release pauses the engines at once and does not wait for the files.
                    pool.submit(runtime.release_checkpoint).result(timeout=60)
                    assert not newer.done() and engines.events[-1] == "pause"
            finally:
                release.set()
            if later == "release":
                for ended in (newer, last):
                    with pytest.raises(ReefError, match="a release of the checkpoint ended this activation"):
                        ended.result(timeout=60)
            else:
                newer.result(timeout=60)
                last.result(timeout=60)
        assert runtime.served_artifact("w2", "math") is None
        assert (runtime.served_artifact("w1", "math") is None) is (later == "release")
        assert engines.events[-1] == ("pause" if later == "release" else "resume")
        if later == "release":
            runtime.activate_checkpoint(second, scenario="math")
            assert runtime.served_artifact("w2", "math") is not None
            assert engines.events[-1] == "resume"
    finally:
        runtime.shutdown()


def test_stop_serving_frees_current_adapter_slot_and_drops_restore_target(tmp_path):
    class RefusingUnload(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.fail_unload = False

        def unload_adapter(self, name):
            if self.fail_unload:
                raise RuntimeError(f"engine kept {name}")
            super().unload_adapter(name)

    engines = RefusingUnload()
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=1))
    old_ver = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "old"), "old"), scenario="old")
    old_served = serving.served_artifact("old", "old")
    assert old_served is not None
    serving.restore_adapters = serving.residency.current_adapters()
    serving.stop_serving(old_served)
    assert ("unload", old_served.model_name) in engines.events
    assert serving.adapter_residency_status()["resident"] == 0
    assert old_ver not in serving.loaded_artifact_ids
    assert serving.restore_adapters == ()
    serving.restore_adapters = None

    new_ver = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "new"), "new"), scenario="new")
    new_served = serving.served_artifact("new", "new")
    assert new_served is not None
    serving.restore_adapters = serving.residency.current_adapters()
    engines.fail_unload = True
    serving.stop_serving(new_served)
    assert new_ver not in serving.loaded_artifact_ids
    assert serving.restore_adapters == ()
    assert serving.served_artifact("new", "new") is None
    assert serving.adapter_residency_status()["leaked"] == 1
    assert serving.adapter_residency_status()["protected"] == 0
    engines.fail_unload = False
    serving.restore_adapters = None
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "next"), "next"), scenario="next")
    assert serving.serving_adapter_runtime_load_id("next") is not None


def test_adapter_groups_stop_serving_frees_current_adapter_slot(tmp_path):
    engines = Engines()

    class OneAdapterGroupLauncher(EngineGroupLauncher):
        """Launches a single ``AdapterServingRuntime`` group with capacity 1."""

        capacity = 1
        model_path = "test-model"
        inference_timeout_s = 30.0
        base_url = GROUPS_URL
        inference_handler = Handler()

        def handler_for(self, url):
            return self.inference_handler

        def set_owner_sequence(self, sequence):
            return

        def stop_all(self):
            return

        def start_group(self, name, model):
            return opened(AdapterServingRuntime(RunningEngines(engines), self.inference_handler, adapter_capacity=1))

        def stop_group(self, name, group):
            group.shutdown()

    runtime = AdapterGroupsRuntime(OneAdapterGroupLauncher())
    runtime.open()
    try:
        runtime.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "old"), "old"), scenario="old")
        served = runtime.served_artifact("old", "old")
        assert served is not None
        runtime.stop_serving(served)
        assert runtime.served_artifact("old", "old") is None
        assert runtime.adapter_residency_status()["test-model"]["resident"] == 0
        runtime.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "new"), "new"), scenario="new")
        assert runtime.served_artifact("new", "new") is not None
    finally:
        runtime.shutdown()


def test_adapter_groups_give_the_next_artifact_to_the_group_of_the_scenarios_model(tmp_path):
    applied: list[tuple[str, str, str]] = []

    class ConfigurableGroup(AdapterServingRuntime, ArtifactServingConfigurer):
        def apply_artifact_serving_config(self, scenario, artifact, override):
            applied.append((self.model_path, scenario, artifact.artifact_id))

    class ConfigurableLauncher(GroupLauncher):
        def start_group(self, name, model):
            url = f"{GROUPS_URL}/groups/{name}"
            return opened(
                ConfigurableGroup(
                    RunningEngines(Engines()), self.handler_for(url), model_path=model, adapter_capacity=1
                )
            )

    runtime = opened(AdapterGroupsRuntime(ConfigurableLauncher()))
    adapter = published_snapshot(saved_adapter(tmp_path / "adapter"), "adapter")
    runtime.activate_checkpoint(adapter, scenario="math")
    runtime.apply_artifact_serving_config("math", adapter, {"target": 1})
    runtime.set_scenario_model("code", "org/coder")
    runtime.apply_artifact_serving_config("code", adapter, {"target": 1})
    assert applied == [("test-model", "math", "adapter")]
    # The group that starts for the activation gets the override before it loads.
    runtime.activate_checkpoint(adapter, scenario="code")
    assert applied[1:] == [("org/coder", "code", "adapter")]
    runtime.apply_artifact_serving_config("code", adapter, {"target": 1})
    assert applied[2:] == [("org/coder", "code", "adapter")]
    runtime.shutdown()


def test_recover_engines_drops_missing_adapter_and_resumes_in_one_restart(tmp_path):
    class CheckingFilesEngines(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = CheckingFilesEngines()
    service = CountedService(engines, lost=1)
    serving = opened(
        AdapterServingRuntime(ServiceEngines(engines, service), Handler(), adapter_capacity=3, health_interval_s=0.01)
    )
    try:
        old_dir = saved_adapter(tmp_path / "old")
        old_ver = serving.activate_checkpoint(published_snapshot(old_dir, "old"), scenario="old")
        live_ver = serving.activate_checkpoint(
            published_snapshot(saved_adapter(tmp_path / "live"), "live"), scenario="live"
        )
        shutil.rmtree(old_dir)
        seen = len(engines.events)
        service.restart()
        service.wait_for_a_whole_check()
        service.wait_for_a_whole_check()
        events = engines.events[seen:]
        assert not serving.recovery_pending
        assert serving.restore_adapters is None
        assert serving.serving_adapter_runtime_load_id("old") is None
        assert serving.served_artifact("old", "old") is None
        assert old_ver not in serving.loaded_artifact_ids
        assert serving.serving_adapter_runtime_load_id("live") == live_ver
        assert serving.served_artifact("live", "live") is not None
        assert events.count("abort") == 0
        assert sum(1 for event in events if isinstance(event, tuple) and event[0] == "recover") == 1
        assert events.count("resume") == 1
    finally:
        serving.shutdown()


def test_recover_engines_retries_transient_refusal_once_then_drops_persistent_refusal(tmp_path):
    class FailingBad(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.refuse_bad = False

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if self.refuse_bad and parse_adapter_name(adapter_name)[0] == "bad":
                raise RuntimeError("engine refused bad adapter")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = FailingBad()
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3))
    bad_ver = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "bad"), "bad"), scenario="bad")
    good_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "good"), "good"), scenario="good"
    )
    engines.refuse_bad = True
    engines.dead = 1
    with pytest.raises(AdapterResidencyError, match=r"scenarios \['bad'\]"):
        serving.recover_engines()
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert serving.served_artifact("good", "good") is None

    serving.recover_engines()
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("bad") is None
    assert bad_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("good") == good_ver
    assert serving.served_artifact("good", "good") is not None
    aborts = engines.events.count("abort")
    serving.recover_engines()
    assert engines.events.count("abort") == aborts


def test_recover_engines_keeps_retrying_when_engines_die_mid_restore(tmp_path):
    class DiesMidRestoreEngines(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.die_on_second = False

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if self.die_on_second and parse_adapter_name(adapter_name)[0] == "second":
                self.die_on_second = False
                self.dead = 1
                raise RuntimeError("engine died mid-restore")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    class HealthCheckedEngines(RunningEngines):
        def check_health(self) -> None:
            if self.backend.dead:
                raise RuntimeError("engine is dead")

    engines = DiesMidRestoreEngines()
    serving = opened(AdapterServingRuntime(HealthCheckedEngines(engines), Handler(), adapter_capacity=3))
    first = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "first"), "first"), scenario="first"
    )
    second = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "second"), "second"), scenario="second"
    )
    engines.dead = 1
    engines.die_on_second = True
    with pytest.raises(AdapterResidencyError, match="engines are unhealthy"):
        serving.recover_engines()
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["first", "second"]
    assert serving.served_artifact("first", "first") is None
    assert serving.served_artifact("second", "second") is None

    serving.recover_engines()
    assert not serving.recovery_pending
    assert serving.serving_adapter_runtime_load_id("first") == first
    assert serving.serving_adapter_runtime_load_id("second") == second


def test_recover_engines_propagates_owner_lost_during_restore(tmp_path):
    fence = InferenceOwnerLostError("superseded")

    class FencedHealthEngines(RunningEngines):
        def __init__(self, backend) -> None:
            super().__init__(backend)
            self.fence_health = False

        def check_health(self) -> None:
            if self.fence_health:
                raise fence

    class FencedLoadEngines(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.fail_math = False
            self.fence_math = False

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if parse_adapter_name(adapter_name)[0] == "math":
                if self.fence_math:
                    raise fence
                if self.fail_math:
                    raise RuntimeError("math refused")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = FencedLoadEngines()
    wrapped = FencedHealthEngines(engines)
    serving = opened(AdapterServingRuntime(wrapped, Handler(), adapter_capacity=2))
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "math"), "math"), scenario="math")

    engines.dead = 1
    engines.fence_math = True
    with pytest.raises(InferenceOwnerLostError) as caught:
        serving.recover_engines()
    assert caught.value is fence

    engines.fence_math = False
    engines.fail_math = True
    engines.dead = 1
    wrapped.fence_health = True
    with pytest.raises(InferenceOwnerLostError) as caught_health:
        serving.recover_engines()
    assert caught_health.value is fence


def test_activate_checkpoint_proceeds_when_missing_peer_adapter_cannot_reload(tmp_path):
    class CheckingFilesEngines(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = CheckingFilesEngines()
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))
    old_dir = saved_adapter(tmp_path / "old")
    old_ver = serving.activate_checkpoint(published_snapshot(old_dir, "old"), scenario="old")
    live_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "live"), "live"), scenario="live"
    )
    shutil.rmtree(old_dir)
    engines.dead = 1
    third_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "third"), "third"), scenario="third"
    )
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("old") is None
    assert old_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("live") == live_ver
    assert serving.serving_adapter_runtime_load_id("third") == third_ver
    assert serving.served_artifact("live", "live") is not None
    assert serving.served_artifact("third", "third") is not None
    assert engines.events[-1] == "resume"


def test_recover_engines_skips_missing_adapter_before_activate_and_unload(tmp_path):
    class QuarantineOnUnknownUnload(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.quarantined = False
            self.loaded_names: list[str] = []
            self.unloaded_names: list[str] = []

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            self.loaded_names.append(adapter_name)
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

        def unload_adapter(self, name):
            self.unloaded_names.append(name)
            self.quarantined = True
            raise RuntimeError(f"unknown adapter {name}")

        def binding_uncertain(self) -> bool:
            return self.quarantined

    class QuarantineCheckedEngines(RunningEngines):
        def check_health(self) -> None:
            if self.backend.quarantined:
                raise RuntimeError("the inference component needs binding recovery")

    engines = QuarantineOnUnknownUnload()
    serving = opened(AdapterServingRuntime(QuarantineCheckedEngines(engines), Handler(), adapter_capacity=3))
    old_dir = saved_adapter(tmp_path / "old")
    old_ver = serving.activate_checkpoint(published_snapshot(old_dir, "old"), scenario="old")
    old_name = adapter_name("old", old_ver)
    live_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "live"), "live"), scenario="live"
    )
    shutil.rmtree(old_dir)
    engines.loaded_names.clear()
    engines.unloaded_names.clear()
    engines.dead = 1
    serving.recover_engines()
    assert old_name not in engines.loaded_names
    assert old_name not in engines.unloaded_names
    assert not engines.quarantined
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("old") is None
    assert old_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("live") == live_ver
    assert serving.served_artifact("live", "live") is not None
    assert engines.events[-1] == "resume"


def remote_quarantining_runtime(tmp_path: Path, *, engines_healthy_on_refusal: bool):
    from reef.core.http import remote
    from reef.inference.remote.config import RemoteComponent, RemoteInferenceSettings
    from reef.inference.remote.runtime import ComponentEngines
    from reef.inference.remote.service import RemoteInferenceService

    class FakeRemoteControl:
        def __init__(self) -> None:
            self.url = "http://remote.test/groups/default"
            self.owner_sequence: int | None = None
            self.instance = "comp-1"
            self.engines_running = False
            self.uncertain = False
            self.engines_healthy = True
            self.refuse_bad = False
            self.load_ids: list[str] = []
            self.attempted_loads: list[str] = []
            self.events: list[object] = []

        def call(self, method, route, *, payload=None, upload_stream=None, query=None, timeout_s=0):
            if (method, route) == remote.START:
                self.engines_running = True
                self.uncertain = False
                self.engines_healthy = True
                self.load_ids = []
                self.events.append("start")
                return {"ok": True, "instance": self.instance, "request_pinning": True}
            if (method, route) == remote.STOP:
                self.engines_running = False
                self.uncertain = False
                self.engines_healthy = True
                self.load_ids = []
                self.events.append("stop")
                return {"ok": True}
            if (method, route) == remote.HEALTH:
                return remote.health_report(
                    self.instance,
                    engines=self.engines_running,
                    pinned=True,
                    uncertain=self.uncertain,
                    engines_healthy=self.engines_healthy,
                )
            if (method, route) == remote.INITIALIZE:
                self.load_ids = [payload["runtime_load_id"]]
                self.events.append(("init", payload["runtime_load_id"]))
                return {"ok": True}
            if (method, route) == remote.LOAD_IDS:
                return {"runtime_load_ids": list(self.load_ids)}
            if (method, route) == remote.PAUSE:
                self.events.append("pause")
                return {"ok": True}
            if (method, route) == remote.RESUME:
                if self.uncertain:
                    raise RuntimeError("remote inference POST resume returned 503: engine recovery is required")
                self.events.append("resume")
                return {"ok": True}
            if (method, route) == remote.RECOVER:
                self.events.append("recover")
                return {"ok": True, "replaced": 0}
            if (method, route) == remote.WEIGHTS:
                name = query["adapter_name"]
                self.attempted_loads.append(name)
                if self.uncertain:
                    raise RuntimeError(
                        "remote inference PUT weights returned 409: "
                        "pause and drain before loading weights; recover uncertain engines"
                    )
                if self.refuse_bad and parse_adapter_name(name)[0] == "bad":
                    self.uncertain = True
                    self.engines_healthy = engines_healthy_on_refusal
                    raise RuntimeError(f"remote inference PUT weights returned 500: engine refused {name}")
                self.load_ids = [query["runtime_load_id"]]
                self.events.append(("load", name))
                return {"ok": True}
            if method == "DELETE" and route.startswith("adapters/"):
                if self.uncertain:
                    raise RuntimeError(
                        "remote inference DELETE adapters returned 503: recover uncertain engines before unloading"
                    )
                self.events.append(("unload", route))
                return {"ok": True}
            raise AssertionError(f"unexpected remote call: {method} {route}")

        def close(self) -> None:
            return

    settings = RemoteInferenceSettings(components=(RemoteComponent("http://remote.test"),))
    service = RemoteInferenceService(
        settings,
        engine="sglang",
        engine_config={"model_path": "test-model"},
        num_gpus=1,
        control_token="token",
        request_pinning=True,
        weight_layout="adapter",
    )
    fake = FakeRemoteControl()
    service.control = fake
    service.set_owner_sequence(1)
    serving = opened(AdapterServingRuntime(ComponentEngines(service), Handler(), adapter_capacity=3))
    bad_ver = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "bad"), "bad"), scenario="bad")
    good_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "good"), "good"), scenario="good"
    )
    fake.attempted_loads.clear()
    return serving, service, fake, bad_ver, good_ver


def test_recover_engines_isolates_quarantining_adapter_refusal_without_blaming_healthy_peer(tmp_path):
    serving, service, fake, bad_ver, good_ver = remote_quarantining_runtime(tmp_path, engines_healthy_on_refusal=True)
    good_name = adapter_name("good", good_ver)
    fake.refuse_bad = True
    fake.engines_running = False

    with pytest.raises(AdapterResidencyError, match=r"scenarios \['bad'\]"):
        serving.recover_engines()
    assert fake.uncertain is True
    with pytest.raises(RuntimeError, match="binding recovery"):
        service.check_health()
    service.check_engines_health()
    assert good_name not in fake.attempted_loads
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["bad", "good"]
    assert serving.failed_restore_names == {adapter_name("bad", bad_ver)}

    fake.attempted_loads.clear()
    with pytest.raises(AdapterResidencyError, match="quarantined its bindings"):
        serving.recover_engines()
    assert good_name not in fake.attempted_loads
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["good"]
    assert serving.failed_restore_names == set()

    fake.attempted_loads.clear()
    serving.recover_engines()
    assert fake.attempted_loads == [good_name]
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("bad") is None
    assert bad_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("good") == good_ver
    assert serving.served_artifact("good", "good") is not None


def test_recover_engines_keeps_restore_targets_when_quarantined_engines_are_unhealthy(tmp_path):
    serving, service, fake, bad_ver, good_ver = remote_quarantining_runtime(tmp_path, engines_healthy_on_refusal=False)
    good_name = adapter_name("good", good_ver)
    fake.refuse_bad = True
    fake.engines_running = False

    with pytest.raises(AdapterResidencyError, match="engines are unhealthy"):
        serving.recover_engines()
    assert fake.uncertain is True
    with pytest.raises(RuntimeError, match="engines are unhealthy"):
        service.check_engines_health()
    assert good_name not in fake.attempted_loads
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["bad", "good"]
    assert serving.failed_restore_names == set()

    fake.refuse_bad = False
    serving.recover_engines()
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("bad") == bad_ver
    assert serving.serving_adapter_runtime_load_id("good") == good_ver


def test_dropped_scenarios_track_generations_and_clear_on_ack_or_reactivation(tmp_path):
    class CheckingFilesEngines(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = CheckingFilesEngines()
    serving = opened(
        AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3, model_path="Qwen/Qwen3-8B")
    )
    bad_dir_1 = saved_adapter(tmp_path / "bad-1")
    serving.activate_checkpoint(published_snapshot(bad_dir_1, "bad-1"), scenario="bad")
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "good"), "good"), scenario="good")

    # First permanent drop records generation 1 and leaves healthy peers absent.
    shutil.rmtree(bad_dir_1)
    engines.dead = 1
    serving.recover_engines()
    assert serving.dropped_scenarios() == {"bad": 1}

    # Acknowledging a stale generation preserves the current drop; matching generation clears it.
    serving.acknowledge_dropped_scenarios({"bad": 0})
    assert serving.dropped_scenarios() == {"bad": 1}
    serving.acknowledge_dropped_scenarios({"bad": 1})
    assert serving.dropped_scenarios() == {}

    # A second permanent drop advances the generation monotonically, and adapter reactivation clears it.
    bad_dir_2 = saved_adapter(tmp_path / "bad-2")
    serving.activate_checkpoint(published_snapshot(bad_dir_2, "bad-2"), scenario="bad")
    shutil.rmtree(bad_dir_2)
    engines.dead = 1
    serving.recover_engines()
    assert serving.dropped_scenarios() == {"bad": 2}
    serving.acknowledge_dropped_scenarios({"bad": 1})
    assert serving.dropped_scenarios() == {"bad": 2}
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "bad-3"), "bad-3"), scenario="bad")
    assert serving.dropped_scenarios() == {}

    # Base-root reactivation also clears a pending drop for that scenario.
    bad_dir_4 = saved_adapter(tmp_path / "bad-4")
    serving.activate_checkpoint(published_snapshot(bad_dir_4, "bad-4"), scenario="bad")
    shutil.rmtree(bad_dir_4)
    engines.dead = 1
    serving.recover_engines()
    assert serving.dropped_scenarios() == {"bad": 3}
    serving.activate_checkpoint(published_snapshot(saved_base_root(tmp_path / "base"), "base"), scenario="bad")
    assert serving.dropped_scenarios() == {}


def test_adapter_groups_runtime_forwards_dropped_scenarios(tmp_path):
    class MultiModelAdapterGroupLauncher(EngineGroupLauncher):
        capacity = 2
        model_path = "model-a"
        inference_timeout_s = 30.0
        base_url = GROUPS_URL
        inference_handler = Handler()

        def __init__(self) -> None:
            self.engines_by_model: dict[str, Engines] = {}

        def handler_for(self, url):
            return self.inference_handler

        def set_owner_sequence(self, sequence):
            return

        def stop_all(self):
            return

        def start_group(self, name, model):
            group_engines = Engines()
            self.engines_by_model[model] = group_engines
            return opened(
                AdapterServingRuntime(RunningEngines(group_engines), self.inference_handler, adapter_capacity=2)
            )

        def stop_group(self, name, group):
            group.shutdown()

    launcher = MultiModelAdapterGroupLauncher()
    runtime = AdapterGroupsRuntime(launcher)
    runtime.open()
    try:
        runtime.set_scenario_model("alpha", "model-a")
        runtime.set_scenario_model("beta", "model-b")
        alpha_dir = saved_adapter(tmp_path / "alpha")
        beta_dir = saved_adapter(tmp_path / "beta")
        runtime.activate_checkpoint(published_snapshot(alpha_dir, "alpha-1"), scenario="alpha")
        runtime.activate_checkpoint(published_snapshot(beta_dir, "beta-1"), scenario="beta")
        shutil.rmtree(alpha_dir)
        shutil.rmtree(beta_dir)
        launcher.engines_by_model["model-a"].dead = 1
        launcher.engines_by_model["model-b"].dead = 1
        runtime.group_of("alpha").recover_engines()
        runtime.group_of("beta").recover_engines()
        assert runtime.dropped_scenarios() == {"alpha": 1, "beta": 1}

        runtime.acknowledge_dropped_scenarios({"alpha": 0, "beta": 1})
        assert runtime.dropped_scenarios() == {"alpha": 1}
        runtime.acknowledge_dropped_scenarios({"alpha": 1})
        assert runtime.dropped_scenarios() == {}
    finally:
        runtime.shutdown()
