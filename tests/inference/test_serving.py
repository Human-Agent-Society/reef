"""The serving runtimes: the control plane loads each published snapshot into the serving engines."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE
from reef.artifact.sources import REFERENCE_FILE, DownloadedSnapshot, HuggingFaceRevision, HuggingFaceSource
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.weight_layout import ADAPTER_DIR, ArtifactWeights, WeightFiles
from reef.inference.residency import (
    AdapterCapacityExhaustedError,
    AdapterResidencyError,
    adapter_name,
)
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime, OpenedEngines, ServingEngines
from reef.inference.types import RuntimeContractError, full_weight_name
from reef.protocol.base import ReefError
from tests.support.runtime_stubs import RunningEngines, StubInferenceRuntime
from tests.support.serving import Engines
from tests.support.serving_runtimes import (
    Handler,
    PartialFullWeightEngines,
    Service,
    ServiceEngines,
    opened,
    published_snapshot,
    saved_adapter,
    saved_base_root,
    saved_full_weights,
)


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


def test_shutdown_closes_engines_after_version_initialization_fails(engines, monkeypatch):
    service = Service()
    serving = AdapterServingRuntime(ServiceEngines(engines, service), Handler(), adapter_capacity=1)

    def fail_version(version):
        raise OSError("version unavailable")

    monkeypatch.setattr(engines, "initialize_version", fail_version)
    with pytest.raises(OSError, match="version unavailable"):
        serving.open()
    serving.shutdown()
    serving.shutdown()
    assert service.closed == 1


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
