"""CPU contract tests for Tinker's training component, its sampler runtime and their deployment."""

from __future__ import annotations

import asyncio
import json
import runpy
import sys
import threading
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import DirectoryFiles
from reef.cli import main
from reef.control.api.app import create_app
from reef.control.recipe.sources import DirectorySources
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.job_loop import JobLoopState
from reef.core.errors import RuntimeConfigError, UpstreamStatusError
from reef.core.evaluation.policy import PolicyModel
from reef.core.plugins import class_reference
from reef.core.serving import ServedArtifact
from reef.core.snapshot import RootSource
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.deploy import orchestrator
from reef.deploy.training import local_model_required
from reef.inference.engine_clients import DeploymentEngineClients
from reef.inference.tinker import (
    TINKER_ROUTE_PREFIX,
    TINKER_URL,
    TinkerInferenceRuntime,
    parse_tinker_route_name,
    tinker_route_name,
)
from reef.integration.tinker.checkpoint import MANIFEST
from reef.integration.tinker.sampling import chat_request
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot, SnapshotStart, TrainingArtifactLayout
from reef.train.entropic_advantages import adaptive_entropic_advantages
from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState
from reef.train.local_jobs import CHECKPOINTS_FILE, RESULT_FILE
from reef.train.objectives import TrainingSignal
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.checkpoints import FreshStart, TinkerCheckpoint
from reef.train.tinker_backend.client import SingleModelClients
from reef.train.tinker_backend.component import TinkerTrainingComponent
from reef.train.tinker_backend.launch import TinkerDeployment, component_factory
from reef.train.tinker_backend.objectives.base import TokenRow
from reef.train.tinker_backend.objectives.losses import CrossEntropyLoss, ImportanceSamplingLoss
from reef.train.tinker_backend.objectives.tttd import TttdTinkerAlgorithm
from reef.train.tinker_backend.parameters import TinkerJobParameters
from reef.train.tinker_backend.preparation import prepare_tinker_job
from reef.train.tinker_backend.settings import TinkerSettings
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.job_data import content_job_id, job_data_ref
from tests.support.local_rounds import run_rounds
from tests.support.round_scripts import TOKEN
from tests.support.served_app import Served
from tests.support.serving import wait_for_serving
from tests.support.tinker_client import MODEL, UNTRAINED, ModelClients, ModelSamplers, RemoteClient, SameSampler
from tests.support.trajectory_uploads import dispatcher_for


class SampleObjective(ImportanceSamplingLoss):
    """An algorithm on importance sampling whose advantage of the ``i``-th sample is ``i + 1``."""

    name = "tinker-test-objective"
    action = "train"

    def prepare_job(self, batch, state):
        return TrainingSignal(
            self.action,
            {"steps": state.get("steps", 0) + 1},
            advantages=tuple(float(i + 1) for i in range(len(batch.samples))),
        )


class TttdLossObjective(TttdTinkerAlgorithm):
    """The sample algorithm's job preparation on TTTD's Tinker loss instead of importance sampling."""

    name = "tinker-test-tttd-objective"
    action = "train"
    prepare_job = SampleObjective.prepare_job


class SkippingObjective(SampleObjective):
    """The sample algorithm that skips every job's data."""

    name = "tinker-test-skipping-objective"
    action = "skip"


class GroupedEpochsObjective(SampleObjective):
    """The sample algorithm that keeps comparison sets together and trains more than one epoch."""

    name = "tinker-test-grouped-epochs-objective"
    supports_multiple_epochs = True
    rollout_unit = "comparison_set"


def reference(algorithm: object) -> str:
    """The job ``objective`` that names the class of ``algorithm``: its ``package.module:Name`` reference."""
    return class_reference(type(algorithm))


WARMUP = LearningRateSchedule("warmup", 1e-4, warmup_steps=4)
POLICY = LearningRateSchedule("policy", 1e-5, warmup_steps=2)


@pytest.fixture
def objective():
    return SampleObjective()


@pytest.fixture
def second_objective():
    return TttdLossObjective()


@pytest.fixture
def client():
    return RemoteClient()


@pytest.fixture
def config(tmp_path):
    return TinkerSettings(state_dir=str(tmp_path / "state"))


@pytest.fixture
def component(config, client):
    value = TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, client))
    value.start_jobs()
    value.start_jobs()
    yield value
    value.close()


@pytest.fixture
def inference(client):
    value = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL)
    yield value
    value.shutdown()


def item(version="v", group="g", token=20):
    return TrajectorySample(
        {
            "schema_version": "ATIF-v1.6",
            "agent": {"name": "test"},
            "steps": [{"step_id": 1}],
            "extra": {
                "reef": {
                    "training": {
                        "tokens": [10, 11, token, 21],
                        "loss_mask": [1, 0],
                        "rollout_log_probs": [-0.2, -0.4],
                        "artifact_id": version,
                    }
                }
            },
        },
        group_id=group,
    )


def batch(rows=1, name="batch"):
    """``rows`` distinct samples; with one sample per optimizer step, a job of ``rows`` optimizer steps."""
    return JobData(name, tuple(item(group=str(index), token=20 + index) for index in range(rows)))


def wait(component, job_id):
    deadline = time.monotonic() + 60
    while (status := component.status(job_id)).state == "running":
        assert time.monotonic() < deadline, status
        time.sleep(0.01)
    return status


def submit(component, data, objective_name, *, start=None, schedule=None, **parameters):
    """Submit one job as a job loop does and return its ID."""
    parameters = {
        "objective": objective_name,
        "learning_rate_schedule": None if schedule is None else schedule.to_dict(),
        **parameters,
    }
    start = component.base_start if start is None else start
    job_id = content_job_id(component.facts.name, start, data.to_dict()["samples"], parameters)
    component.submit(TrainingJob(job_id, component.facts.name, start, job_data_ref(data), parameters, scenario="s"))
    return job_id


def train(component, data, objective_name, **options):
    """Run one job to its end and return its status."""
    return wait(component, submit(component, data, objective_name, **options))


#: What a job from the default start of a seeded component trains: a new LoRA of the model.
FRESH = FreshStart(MODEL)


def started_from(client):
    """What each ``train`` call of ``client`` started from: ``FRESH``, or a checkpoint's state path."""
    return [call[0] if isinstance(call[0], FreshStart) else call[0].state_path for call in client.calls]


def empty_artifact(tmp_path):
    """The root of a scenario that an older Reef made: the untrained adapter's checkpoint manifest."""
    directory = tmp_path / "empty"
    directory.mkdir(exist_ok=True)
    UNTRAINED.write(directory)
    return Artifact.local(directory)


# -- The training component


def test_a_job_saves_one_checkpoint_and_the_next_job_continues_from_it(component, client, objective):
    # The recipe decides which samples are too stale; the component trains what it receives.
    first = train(component, JobData("older", (item("old:0"),)), reference(objective))
    assert first.state == "finished" and first.metrics["optimizer_steps"] == 1
    (checkpoint,) = first.checkpoints
    assert checkpoint.step == 1 and checkpoint.path == checkpoint.artifact_path
    assert Path(checkpoint.path) == component.state_dir / "jobs" / first.job_id / "1"
    # The weights stay on the service: engines that serve a snapshot download its adapter (TinkerSamplerWeights).
    assert [path.name for path in Path(checkpoint.path).iterdir()] == [MANIFEST]
    assert checkpoint.metrics["loss"] == -1.25
    manifest = TinkerCheckpoint.read(Path(checkpoint.path))
    assert manifest.state_path == "tinker://update-1/state" and manifest.algorithm_state == {"steps": 1}
    assert manifest.objective == reference(objective)
    # Submitting the same job again trains nothing.
    assert submit(component, JobData("older", (item("old:0"),)), reference(objective)) == first.job_id
    second = train(component, batch(name="next"), reference(objective), start=checkpoint.path)
    assert second.state == "finished"
    assert started_from(client) == [FRESH, "tinker://update-1/state"]
    assert TinkerCheckpoint.read(Path(second.checkpoints[0].path)).algorithm_state == {"steps": 2}


def test_a_failed_job_reports_its_error_and_saves_no_checkpoint(component, client, objective):
    client.fail = True
    failed = train(component, batch(), reference(objective))
    assert failed.state == "failed" and "uncertain remote optimizer result" in failed.error
    assert failed.checkpoints == () and failed.metrics == {"trained_steps": 0}
    client.fail = False
    retried = train(component, batch(name="retry", rows=2), reference(objective))
    assert retried.state == "finished"
    assert started_from(client) == [FRESH, FRESH]


def test_save_interval_saves_a_checkpoint_every_interval_and_at_the_end(component, client, objective):
    status = train(component, batch(5), reference(objective), schedule=WARMUP, save_interval=2)
    assert [checkpoint.step for checkpoint in status.checkpoints] == [2, 4, 5]
    assert [len(call[1]) for call in client.calls] == [2, 2, 1]
    # Each chunk continues from the previous chunk's checkpoint with the schedule's next rates.
    assert started_from(client) == [
        FRESH,
        "tinker://update-1/state",
        "tinker://update-2/state",
    ]
    rates = [rate for chunk in client.learning_rates for rate in chunk]
    assert rates == pytest.approx([0.0, 2.5e-5, 5e-5, 7.5e-5, 1e-4])
    assert [row.tokens[2] for chunk in client.calls for rows in chunk[1] for row in rows] == [20, 21, 22, 23, 24]
    assert [checkpoint.metrics["learning_rate_schedule"]["completed_steps"] for checkpoint in status.checkpoints] == [
        2,
        4,
        5,
    ]
    assert TinkerCheckpoint.read(Path(status.checkpoints[-1].path)).learning_rate_schedule_state == (
        LearningRateScheduleState(WARMUP, 5)
    )
    # Only the last checkpoint has trained all the data that the objective's next state is for.
    manifests = [TinkerCheckpoint.read(Path(checkpoint.path)) for checkpoint in status.checkpoints]
    assert [manifest.algorithm_state for manifest in manifests] == [{}, {}, {"steps": 1}]
    assert [checkpoint.metrics["checkpoint_optimizer_steps"] for checkpoint in status.checkpoints] == [2, 2, 1]
    assert status.metrics["optimizer_steps"] == 5


def test_job_parameters_fill_the_configured_defaults_and_jobs_of_several_scenarios_share_the_component(
    component, config, objective
):
    method = {"objective": reference(objective)}
    parameters = component.job_parameters({**method, "kl_coef": 0.2})
    assert parameters == TinkerJobParameters(
        reference(objective), None, StepScheduling(), config.batch_size, config.learning_rate, 0.2, None, None
    )
    # An empty algorithm_options asks for nothing that Tinker cannot apply.
    assert component.job_parameters({**method, "kl_coef": 0.2, "algorithm_options": {}}) == parameters
    assert component.facts.shares_scenarios is True


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"lora_rank": 8}, r"accept no parameters \['lora_rank'\]"),
        ({"method": "sft"}, r"accept no parameters \['method'\]"),
        ({"harbor": {"rollouts_per_task": 2}}, r"accept no parameters \['harbor'\]"),
        ({"algorithm_options": {"beta": 0.1}}, r"take no algorithm_options: .* remove them from the job"),
        ({"objective": ""}, "needs the objective parameter"),
        ({"objective": "slime_dataset"}, "unknown Tinker objective"),
        ({"learning_rate_schedule": {"name": "s"}}, "unknown or missing fields"),
        ({"scheduling": None}, "scheduling parameter must be an object"),
        ({"scheduling": {"epochs": 2}}, "does not support 2 epochs per job"),
        ({"save_interval": 0}, "save_interval must be a positive int"),
        ({"save_interval": True}, "save_interval must be a positive int"),
        ({"save_interval": 1.5}, "save_interval must be a positive int"),
        ({"batch_size": 0}, "batch_size must be a positive int"),
        ({"learning_rate": "fast"}, "learning_rate must be a finite number"),
        ({"learning_rate": -1e-4}, "learning_rate must be positive"),
        ({"kl_coef": -0.1}, "kl_coef non-negative"),
    ],
)
def test_a_job_with_parameters_tinker_does_not_take_is_refused_and_records_nothing(
    component, client, objective, overrides, message
):
    parameters = {"objective": reference(objective), **overrides}
    with pytest.raises(ValueError, match=message):
        component.submit(
            TrainingJob(
                "refused", component.facts.name, component.base_start, job_data_ref(batch()), parameters, scenario="s"
            )
        )
    with pytest.raises(KeyError):
        component.status("refused")
    assert client.calls == []


def test_a_job_that_fails_after_a_checkpoint_reports_the_steps_that_it_saved(
    component, client, objective, monkeypatch
):
    def fail_after_the_second_save(checkpoint, directory):
        client.fail = directory.name == "4"

    monkeypatch.setattr(component, "complete_artifact", fail_after_the_second_save)
    failed = train(component, batch(6), reference(objective), save_interval=2)
    assert failed.state == "failed" and "uncertain remote optimizer result" in failed.error
    assert [checkpoint.step for checkpoint in failed.checkpoints] == [2, 4]
    assert failed.metrics == {"trained_steps": 4}


def test_a_restarted_component_resumes_a_job_after_its_last_checkpoint(config, client, objective):
    component = TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, client))
    component.start_jobs()
    job_id = submit(component, batch(3), reference(objective), save_interval=1)
    first = wait(component, job_id).checkpoints[0]
    component.close()
    # As a process that stopped after the first checkpoint left the job: one checkpoint and no end.
    directory = component.state_dir / "jobs" / job_id
    (directory / RESULT_FILE).unlink()
    saved = json.loads((directory / CHECKPOINTS_FILE).read_text())
    (directory / CHECKPOINTS_FILE).write_text(json.dumps({"checkpoints": saved["checkpoints"][:1]}))
    trained = len(client.calls)

    restarted = TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, client))
    restarted.start_jobs()
    try:
        status = wait(restarted, job_id)
        assert status.state == "finished"
        assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2, 3]
        resumed = client.calls[trained:]
        assert [len(call[1]) for call in resumed] == [1, 1]
        assert resumed[0][0].state_path == TinkerCheckpoint.read(Path(first.path)).state_path
        assert [row.tokens[2] for call in resumed for rows in call[1] for row in rows] == [21, 22]
        assert client.initializations == 0
    finally:
        restarted.close()


def test_a_component_refuses_checkpoints_that_another_tinker_service_holds(config, client, tmp_path):
    UNTRAINED.write(tmp_path / "hosted")
    spindle = TinkerTrainingComponent(
        MODEL, replace(config, base_url="https://spindle.example"), SingleModelClients(MODEL, client)
    )
    with pytest.raises(ValueError, match="held by hosted Tinker, not by the configured service https://spindle"):
        spindle.start_at(tmp_path / "hosted")
    with pytest.raises(ValueError, match="held by hosted Tinker, not by the configured service https://spindle"):
        spindle.import_start(tmp_path / "hosted")
    # Its base start follows its own configuration, and a base root of the hosted service is refused.
    assert spindle.start_at(Path(spindle.base_start)) == FRESH
    hosted_root = tmp_path / "hosted-root"
    hosted_root.mkdir()
    TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, client)).facts.default_start().write(hosted_root)
    with pytest.raises(ValueError, match=r"service: None, not 'https://spindle\.example'"):
        spindle.import_start(hosted_root)
    spindle.close()

    held = TinkerCheckpoint(MODEL, 32, "tinker://s/state", "tinker://s/sampler", service="https://spindle.example")
    assert TinkerCheckpoint.from_dict(held.to_dict()) == held
    assert "service" not in TinkerCheckpoint(MODEL, 32, "tinker://s/state", "tinker://s/sampler").to_dict()
    held.check_compatible(MODEL, service="https://spindle.example")
    with pytest.raises(ValueError, match="not by the configured service hosted Tinker"):
        held.check_compatible(MODEL, service=None)


def test_the_default_start_is_a_base_root_that_the_facts_write_without_the_service(
    config, client, objective, tmp_path
):
    component = TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, client))
    assert not (component.state_dir / "base").exists()
    default = component.facts.default_start()
    inputs = {"model": MODEL, "lora_rank": "32"}
    assert (dict(default.files), dict(default.inputs)) == ({BASE_FILE: BaseRoot(inputs).to_text()}, inputs)
    root = tmp_path / "root"
    root.mkdir()
    default.write(root)
    TrainingArtifactLayout(component).check(DirectoryFiles(root))
    # A trainer's first job starts from the base start, which holds the same file and no manifest.
    start = component.root_start(ScenarioRoot(Artifact.local(root), RootSource("default", inputs=inputs)))
    assert start == component.base_start == str(component.state_dir / "base")
    assert [path.name for path in Path(start).iterdir()] == [BASE_FILE]
    assert component.start_at(Path(start)) == FRESH
    component.start_jobs()
    try:
        status = train(component, batch(), reference(objective))
        assert status.state == "finished" and started_from(client) == [FRESH]
        # Neither the root, nor the check of the job, nor the job itself saved an untrained adapter.
        assert client.initializations == 0
        # A trained artifact still imports by its manifest.
        artifact_dir = tmp_path / "artifact"
        artifact_dir.mkdir()
        (artifact_dir / MANIFEST).write_text((Path(status.checkpoints[0].artifact_path) / MANIFEST).read_text())
        imported = component.import_start(artifact_dir)
        assert Path(imported).parent == component.state_dir / "imported"
        assert TinkerCheckpoint.read(Path(imported)) == TinkerCheckpoint.read(artifact_dir)
        assert component.import_start(artifact_dir) == imported
    finally:
        component.close()


def test_a_root_of_an_older_reef_that_holds_the_untrained_adapter_starts_from_that_checkpoint(
    component, client, objective, tmp_path
):
    old_root = empty_artifact(tmp_path)
    TrainingArtifactLayout(component).check(DirectoryFiles(old_root.local_path))
    start = component.root_start(
        ScenarioRoot(old_root, RootSource("default", inputs=component.facts.default_start_inputs))
    )
    assert Path(start).parent == component.state_dir / "imported"
    assert train(component, batch(), reference(objective), start=start).state == "finished"
    assert started_from(client) == [UNTRAINED.state_path]


def test_a_component_without_a_seed_pins_one_untrained_adapter_for_its_jobs_from_the_default_start(config, objective):
    """The service chooses the initial adapter of a LoRA without a seed, so the jobs from the default start restore
    one saved adapter, as they did when the root held its manifest."""
    unseeded = replace(config, seed=None)
    control_client = RemoteClient()
    control = TinkerTrainingComponent(MODEL, unseeded, SingleModelClients(MODEL, control_client))
    start = control.base_start
    data = batch()
    parameters = {"objective": reference(objective), "learning_rate_schedule": None}
    job = TrainingJob("first", control.facts.name, start, job_data_ref(data), parameters, scenario="s")
    # A process that only checks the job, as control does, calls no service.
    control.check_job(job)
    assert control.start_at(Path(start)) == FRESH and control_client.initializations == 0
    control.close()

    client = RemoteClient()
    component = TinkerTrainingComponent(MODEL, unseeded, SingleModelClients(MODEL, client))
    component.start_jobs()
    try:
        assert client.initializations == 0
        assert train(component, data, reference(objective)).state == "finished"
        assert train(component, batch(2, "second"), reference(objective)).state == "finished"
        assert started_from(client) == [UNTRAINED.state_path, UNTRAINED.state_path]
        assert client.initializations == 1
        assert TinkerCheckpoint.read(component.state_dir / "base") == UNTRAINED
        assert component.start_at(Path(component.base_start)) == FRESH
    finally:
        component.close()
    # Another process that shares state_dir restores the same adapter and saves none.
    other_client = RemoteClient()
    other = TinkerTrainingComponent(MODEL, unseeded, SingleModelClients(MODEL, other_client))
    other.start_jobs()
    try:
        assert train(other, batch(3, "third"), reference(objective)).state == "finished"
        assert started_from(other_client) == [UNTRAINED.state_path] and other_client.initializations == 0
    finally:
        other.close()


def test_import_completes_a_directory_left_without_its_manifest(component, tmp_path):
    snapshot = tmp_path / "snapshot"
    UNTRAINED.write(snapshot)
    start = Path(component.import_start(snapshot))
    # An interrupted import can leave the directory without the atomic write's final rename.
    (start / MANIFEST).unlink()
    assert Path(component.import_start(snapshot)) == start
    assert component.start_at(start) == UNTRAINED


def test_an_imported_artifact_is_a_manifest_whose_paths_resolve_on_the_service(component, client, tmp_path):
    artifact_dir = tmp_path / "artifact"
    with pytest.raises(ValueError, match=r"holds tinker-checkpoint\.json"):
        TrainingArtifactLayout(component).check(DirectoryFiles(artifact_dir))
    UNTRAINED.write(artifact_dir)
    TrainingArtifactLayout(component).check(DirectoryFiles(artifact_dir))
    client.missing = {UNTRAINED.state_path}
    with pytest.raises(ValueError, match=f"{UNTRAINED.state_path} does not resolve"):
        TrainingArtifactLayout(component).check(DirectoryFiles(artifact_dir))
    TinkerCheckpoint(MODEL, 8, "tinker://r8/state", "tinker://r8/sampler").write(artifact_dir)
    with pytest.raises(ValueError, match=r"no rank 32 LoRA of .*: its rank is 8"):
        TrainingArtifactLayout(component).check(DirectoryFiles(artifact_dir))
    (artifact_dir / MANIFEST).write_text(json.dumps({**UNTRAINED.to_dict(), "unknown": 1}))
    with pytest.raises(ValueError, match="is no Tinker checkpoint manifest"):
        TrainingArtifactLayout(component).check(DirectoryFiles(artifact_dir))


def base_root(directory: Path, inputs: dict[str, str]) -> Artifact:
    """A base root in the new directory ``directory``: the base file of ``inputs`` alone."""
    directory.mkdir()
    (directory / BASE_FILE).write_text(BaseRoot(inputs).to_text())
    return Artifact.local(directory)


def test_a_base_root_of_the_model_rank_and_service_is_admitted_and_samples_the_base_model(
    component, client, inference, objective, tmp_path
):
    base = base_root(tmp_path / "base", {"model": MODEL, "lora_rank": "32"})
    # Admission compares the inputs with the component's default start.
    TrainingArtifactLayout(component).check(DirectoryFiles(base.local_path))
    for name, inputs, message in (
        ("rank", {"model": MODEL, "lora_rank": "8"}, "lora_rank: '8', not '32'"),
        ("service", {"model": MODEL, "lora_rank": "32", "service": "http://spindle"}, "service: 'http://spindle'"),
    ):
        other = base_root(tmp_path / name, inputs)
        with pytest.raises(ValueError, match=message):
            TrainingArtifactLayout(component).check(DirectoryFiles(other.local_path))
    UNTRAINED.write(base.local_path)
    with pytest.raises(ValueError, match=r"holds base\.json alone"):
        TrainingArtifactLayout(component).check(DirectoryFiles(base.local_path))
    (base.local_path / MANIFEST).unlink()

    # The runtime samples the base model for it, before and after a trained snapshot.
    first = inference.activate_checkpoint(base)
    assert inference.served_model_name("s") == tinker_route_name(MODEL, None)
    assert inference.artifact_model(base) == PolicyModel(MODEL, None)
    assert inference.serve_artifact(base, scenario="s", serving_config={}).model_name == tinker_route_name(MODEL, None)
    (checkpoint,) = train(component, batch(), reference(objective)).checkpoints
    trained = inference.activate_checkpoint(Artifact.local(Path(checkpoint.artifact_path)))
    assert trained != first and inference.served_model_name("s") == tinker_route_name(
        MODEL, "tinker://update-1/sampler"
    )
    again = inference.activate_checkpoint(base)
    assert again not in (first, trained) and inference.served_model_name("s") == tinker_route_name(MODEL, None)
    assert inference.sampler_load(MODEL) == (MODEL, None, again)
    with pytest.raises(ValueError, match="stands for org/other on hosted Tinker, not for"):
        inference.activate_checkpoint(base_root(tmp_path / "foreign", {"model": "org/other", "lora_rank": "32"}))
    with pytest.raises(ValueError, match="on http://spindle, not for"):
        inference.activate_checkpoint(
            base_root(tmp_path / "elsewhere", {"model": MODEL, "lora_rank": "32", "service": "http://spindle"})
        )
    assert inference.served_model_name("s") == tinker_route_name(MODEL, None)
    # Training starts from it too: the base start, which is a new LoRA of the model.
    assert component.import_start(base.local_path) == component.base_start
    assert component.start_at(Path(component.base_start)) == FRESH
    # A base root of another model is that model's base start: a new LoRA of that model.
    another = base_root(tmp_path / "another", {"model": "org/other", "lora_rank": "32"})
    TrainingArtifactLayout(component).check(DirectoryFiles(another.local_path))
    start = component.import_start(another.local_path)
    assert start == component.model_base_start("org/other") != component.base_start
    assert component.start_at(Path(start)) == FreshStart("org/other")


def test_exclusive_state_dir_and_model_validation(component, config, inference, tmp_path):
    assert inference.served_weight_kind == "model_adapter", "a Tinker sampler serves a LoRA adapter"
    # Another process may use the state directory, as control does, but only one runs its jobs.
    other_process = TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, RemoteClient()))
    with pytest.raises(ValueError, match="already owned"):
        other_process.start_jobs()
    other_process.close()
    other = TinkerCheckpoint("other/model", 32, "tinker://other/state", "tinker://other/sampler")
    other.write(tmp_path / "other")
    with pytest.raises(ValueError, match="base model"):
        inference.activate_checkpoint(Artifact.local(tmp_path / "other"))
    # The component trains a LoRA of any model: a job from it uses the clients of its model.
    assert component.start_at(Path(component.import_start(tmp_path / "other"))) == other
    (tmp_path / "other" / MANIFEST).unlink()
    (tmp_path / "other" / "weights.bin").write_bytes(b"not a manifest")
    with pytest.raises(ValueError, match="missing"):
        inference.artifact_sampler(Artifact.local(tmp_path / "other"))
    with pytest.raises(ValueError, match="missing"):
        component.import_start(tmp_path / "other")


def test_skip_and_an_algorithm_of_another_backend_do_not_mutate_remote(component, client):
    skipped = train(component, batch(), reference(SkippingObjective()))
    assert skipped.state == "finished" and skipped.checkpoints == ()
    assert skipped.metrics["trained_steps"] == 0
    with pytest.raises(ValueError, match="must name a class that inherits TinkerAlgorithm"):
        train(component, batch(2), "reef.train.slime_backend.objectives.sao.algorithm:SaoAlgorithm")
    assert not client.calls


def test_a_method_whose_loss_has_no_kl_penalty_is_refused_before_training(
    component, client, objective, second_objective
):
    # Importance sampling has no KL penalty to train, so the job is refused before it reaches Tinker.
    refused = train(component, batch(), reference(objective), kl_coef=0.1)
    assert refused.state == "failed" and "importance_sampling does not implement a KL penalty" in refused.error
    assert client.calls == []
    # TTTD's loss trains the job's KL penalty, not the component's default of 0.
    assert train(component, batch(), reference(second_objective), kl_coef=0.2).state == "finished"
    assert client.kl_coefs == [0.2]
    # The job's algorithm is its loss.
    assert isinstance(client.calls[-1][2], TttdLossObjective)


def test_a_schedule_counts_optimizer_steps_across_jobs_and_restarts(config, client, objective):
    component = TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, client))
    component.start_jobs()
    first = train(component, batch(3), reference(objective), schedule=WARMUP).checkpoints[-1]
    assert client.learning_rates[-1] == pytest.approx((0.0, 2.5e-5, 5e-5))
    assert first.metrics["learning_rate"] == pytest.approx(5e-5)
    assert first.metrics["learning_rate_schedule"] == {"name": "warmup", "completed_steps": 3}
    assert TinkerCheckpoint.read(Path(first.path)).learning_rate_schedule_state == LearningRateScheduleState(WARMUP, 3)
    component.close()

    # A restart continues from the last checkpoint: the warmup continues instead of starting over.
    restarted = TinkerTrainingComponent(MODEL, config, SingleModelClients(MODEL, client))
    restarted.start_jobs()
    try:
        continued = train(restarted, batch(3, "b1"), reference(objective), start=first.path, schedule=WARMUP)
        assert client.learning_rates[-1] == pytest.approx((7.5e-5, 1e-4, 1e-4))
        # A job that selects no schedule keeps the active one.
        start = continued.checkpoints[-1].path
        kept = train(restarted, batch(3, "b2"), reference(objective), start=start).checkpoints[-1]
        assert client.learning_rates[-1] == pytest.approx((1e-4, 1e-4, 1e-4))
        assert kept.metrics["learning_rate_schedule"]["completed_steps"] == 9
        # Another schedule starts at its step 0 from the same optimizer state.
        switched = train(restarted, batch(3, "b3"), reference(objective), start=kept.path, schedule=POLICY)
        assert client.learning_rates[-1] == pytest.approx((0.0, 5e-6, 1e-5))
        assert client.calls[-1][0].state_path == TinkerCheckpoint.read(Path(kept.path)).state_path
        assert switched.checkpoints[-1].metrics["learning_rate_schedule"] == {"name": "policy", "completed_steps": 3}
        assert client.initializations == 0
    finally:
        restarted.close()


def test_without_a_selected_schedule_every_step_uses_the_configured_rate(component, client, config, objective):
    (checkpoint,) = train(component, batch(3), reference(objective)).checkpoints
    assert client.learning_rates[-1] == (config.learning_rate,) * 3
    assert checkpoint.metrics["learning_rate"] == config.learning_rate
    assert "learning_rate_schedule" not in checkpoint.metrics
    # A checkpoint without a schedule keeps its manifest in the earlier shape.
    assert "learning_rate_schedule_state" not in json.loads((Path(checkpoint.path) / MANIFEST).read_text())
    train(component, batch(name="rate"), reference(objective), learning_rate=3e-5)
    assert client.learning_rates[-1] == (3e-5,)


def test_each_job_trains_the_loss_of_its_selected_objective(component, client, objective, second_objective):
    first = train(component, batch(), reference(objective))
    second = train(component, batch(), reference(second_objective), start=first.checkpoints[0].path)
    assert isinstance(client.calls[0][2], ImportanceSamplingLoss)
    assert isinstance(client.calls[1][2], TttdTinkerAlgorithm)
    # The second objective continues the first one's weights and optimizer state, not its objective state.
    assert client.calls[1][0].state_path == "tinker://update-1/state"
    assert second.job_id != first.job_id
    manifest = TinkerCheckpoint.read(Path(second.checkpoints[0].path))
    assert (manifest.objective, manifest.algorithm_state) == (reference(second_objective), {"steps": 1})


def test_a_saved_tinker_state_names_its_objective(objective):
    with pytest.raises(ValueError, match="objective of a non-empty state, and only of one"):
        TinkerCheckpoint(MODEL, 32, "tinker://s", "tinker://p", algorithm_state={"steps": 1})
    with pytest.raises(ValueError, match="objective of a non-empty state, and only of one"):
        TinkerCheckpoint(MODEL, 32, "tinker://s", "tinker://p", objective=reference(objective))


# -- Preparation and losses


def test_schedule_keeps_comparison_sets_and_handles_epochs():
    objective = GroupedEpochsObjective()
    scheduling = StepScheduling(epochs=2, remainder="partial")
    data = JobData("schedule", tuple(item("v", group) for group in ("a", "a", "b", "c")))
    step = prepare_tinker_job(
        data, reference(objective), {}, scheduling, batch_size=2, kl_coef=0.0, score_centering=None
    )
    assert [len(rows) for rows in step.steps] == [3, 1, 3, 1]
    assert step.metrics["optimizer_steps"] == 4
    assert step.next_algorithm_state == {"steps": 1}
    with pytest.raises(ValueError, match="do not form complete optimizer steps of 2"):
        prepare_tinker_job(
            data,
            reference(objective),
            {},
            StepScheduling(remainder="error"),
            batch_size=2,
            kl_coef=0.0,
            score_centering=None,
        )


@pytest.mark.integration
def test_context_shrink_skips_a_job_and_later_expansion_accepts_the_boundary(component, client, objective):
    # Tinker refuses a whole step for one row whose targets exceed the model's context window, and a long multi-turn
    # rollout can have such a row.
    longer = item(group="long")
    training = longer.trajectory["extra"]["reef"]["training"]
    training.update(
        tokens=[10, 11, 20, 21, 22, 23], loss_mask=[1, 0, 1, 0], rollout_log_probs=[-0.2, -0.4, -0.1, -0.3]
    )
    data = JobData("long", (item(group="short"), longer))
    client.window = 4
    status = train(component, data, reference(objective), batch_size=2)
    assert status.state == "finished" and status.metrics["unrenderable_samples"] == 1, status.error
    ((_, steps, _),) = client.calls
    assert [[row.tokens for row in rows] for rows in steps] == [[(10, 11, 20, 21)]]

    client.window = 2
    status = train(
        component, JobData("too-long", (item(group="short", token=25), longer)), reference(objective), batch_size=2
    )
    assert status.state == "finished" and status.metrics["unrenderable_samples"] == 2, status.error
    assert len(client.calls) == 1, "a job whose every sample is too long trains nothing"
    assert not status.checkpoints
    client.window = 5
    boundary = train(component, JobData("fits", (longer,)), reference(objective), batch_size=2)
    assert boundary.state == "finished" and len(boundary.checkpoints) == 1
    assert [[row.tokens for row in step] for step in client.calls[-1][1]] == [[(10, 11, 20, 21, 22, 23)]]


def rewarded_sample(
    group: str, reward: float, *, token: int = 20, oversized: bool = False, segment: dict[str, int] | None = None
) -> TrajectorySample:
    """A trajectory sample with a finite reward, optional segment mark, and optional over-window tokens."""
    sample = item(group=group, token=token)
    sample.trajectory["extra"]["reef"]["reward"] = reward
    if oversized:
        sample.trajectory["extra"]["reef"]["training"].update(
            tokens=[10, 11, token, 21, 22, 23],
            loss_mask=[1, 0, 1, 0],
            rollout_log_probs=[-0.2, -0.4, -0.1, -0.3],
        )
    return sample if segment is None else sample.with_training(segment=segment)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(2, 6), st.integers(0, 5), st.integers(3, 4))
@example(2, 0, 4)
@example(2, 1, 4)
@example(6, 5, 3)
def test_context_filter_discards_the_whole_attempt_before_both_group_objectives(count, position, window):
    partial = tuple(
        rewarded_sample(
            "partial", 1.0, token=40 + i, oversized=i == position % count, segment={"index": i, "count": count}
        )
        for i in range(count)
    )
    client = RemoteClient()
    client.window = window
    with (
        TemporaryDirectory() as directory,
        closing(
            TinkerTrainingComponent(MODEL, TinkerSettings(state_dir=directory), SingleModelClients(MODEL, client))
        ) as component,
    ):
        component.start_jobs()
        only = train(component, JobData("only-partial", partial), "group_mean_baseline", batch_size=2)
        assert only.state == "finished" and only.metrics["unrenderable_samples"] == count
        assert not client.calls and not only.checkpoints

        def train_groups(objective, metric, survivors, rewards, expected):
            rows = tuple(
                rewarded_sample("partial" if i < survivors else "valid", r, token=22 + i)
                for i, r in enumerate(rewards)
            )
            status = train(component, JobData(objective, (*partial, *rows)), objective, batch_size=3)
            assert status.state == "finished" and len(status.checkpoints) == 1, status.error
            assert status.metrics["unrenderable_samples"] == count and status.metrics[metric] == 1
            trained = [row for step in client.calls[-1][1] for row in step]
            assert [row.tokens for row in trained] == [(10, 11, 22 + i, 21) for i in range(len(rows))]
            assert [row.advantage for row in trained] == pytest.approx(expected)

        train_groups("group_mean_baseline", "constant_groups", 1, [1.0, 1.0, 0.0], [0.0, 0.5, -0.5])
        signal, _ = adaptive_entropic_advantages([0.0, 0.5, 1.0])
        train_groups("tttd", "small_groups", 2, [1.0, 0.0, 0.0, 0.5, 1.0], [0.0, 0.0, *signal])
        assert len(client.calls) == 2


def test_loss_alignment_mask_and_ttdd_centered_kl():
    rows = [TokenRow((10, 11, 20, 21), (1, 0), (-0.2, -0.4), 2.0), TokenRow((10, 30), (1,), (-0.6,), -1.0)]
    inputs = ImportanceSamplingLoss().inputs(rows, [], kl_coef=0)
    assert inputs[0] == {"target_tokens": [11, 20, 21], "logprobs": [0, -0.2, -0.4], "advantages": [0, 2, 0]}
    assert inputs[1]["advantages"] == [-1]
    with pytest.raises(ValueError, match="every response token"):
        rows[0].inputs([2.0])
    # Differences are .3 and .1 on selected tokens, mean .2.
    inputs = TttdTinkerAlgorithm().inputs(rows, [[-0.5, -0.8], [-0.7]], kl_coef=0.1)
    assert inputs[0]["advantages"] == pytest.approx([0, 1.99, 2.0])
    assert inputs[1]["advantages"] == pytest.approx([-0.99])


@pytest.mark.parametrize(
    "field,value",
    [("tokens", [1, 2]), ("loss_mask", [0, 0]), ("rollout_log_probs", [float("nan"), 0]), ("tokens", [True, 1, 2, 3])],
)
def test_malformed_training_rows_are_rejected(field, value):
    with pytest.raises(ValueError):
        TokenRow.from_item(item("v").with_training(**{field: value}), 1.0)


# -- The sampler runtime


class HeldClient(RemoteClient):
    """A sampler double that holds each sample until ``release`` is set, and counts the samples in flight."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()
        self.count_lock = threading.Lock()
        self.in_flight = 0
        self.most_in_flight = 0

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        with self.count_lock:
            self.in_flight += 1
            self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            self.release.wait(timeout=120)
            return super().sample(sampler_path, prompt, params, topk_logprobs=topk_logprobs)
        finally:
            with self.count_lock:
                self.in_flight -= 1


def test_samples_wait_in_their_own_threads_up_to_the_configured_count(tmp_path):
    """Waiting samples do not take the default executor, which the service's routing reads also use."""
    client = HeldClient()
    runtime = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL, max_concurrent_samples=40)
    try:
        artifact = empty_artifact(tmp_path)
        runtime.activate_checkpoint(artifact)
        handler = runtime.inference_handler
        request = handler.address_model(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}, runtime.served_model_name("s")
        )

        async def check() -> None:
            calls = [
                asyncio.ensure_future(handler.inference(artifact, "/v1/chat/completions", request)) for _ in range(50)
            ]
            deadline = time.monotonic() + 60
            while client.most_in_flight < 40 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            # A routing read runs on the default executor while every sample thread waits.
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "read"), timeout=60) == "read"
            client.release.set()
            await asyncio.gather(*calls)

        asyncio.run(check())
        assert client.most_in_flight == 40
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("count", [0, True])
def test_a_runtime_refuses_a_sample_count_that_is_not_a_positive_integer(count):
    with pytest.raises(ValueError, match="max_concurrent_samples"):
        TinkerInferenceRuntime(SameSampler(RemoteClient()), base_model=MODEL, max_concurrent_samples=count)


@given(st.lists(st.text(min_size=1, max_size=8), max_size=4), st.none() | st.integers(1, 4096))
@example([], 7)
@example([], None)
def test_tinker_chat_omits_unset_sampling_options(stops, limit):
    messages = [{"role": "user", "content": "hi"}]
    payload = {"messages": messages, "stop": stops, "max_tokens": limit, "max_completion_tokens": None, "n": None}
    expected = {}
    if stops:
        expected["stop"] = stops
    if limit is not None:
        expected["max_tokens"] = limit
    assert chat_request({**payload, "temperature": None}) == (messages, expected)
    assert chat_request({**payload, "temperature": 0}) == (messages, {**expected, "temperature": 0})


def test_exact_chat_tokens_and_buffered_sse(inference, client, tmp_path):
    artifact = empty_artifact(tmp_path)
    # A scenario serves its active artifact once the runtime activated it, at its start.
    inference.activate_checkpoint(artifact)
    request = {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    handler = inference.inference_handler
    # The inference service addresses each request to the row's model name: the active sampler.
    request = handler.address_model(request, inference.served_model_name("s"))
    response = asyncio.run(handler.inference(artifact, "/v1/chat/completions", request))
    assert response["training"]["tokens"] == [101, 102, 201, 202]
    assert response["training"]["rollout_log_probs"] == [-0.2, -0.3]
    assert response["training"]["runtime_load_id"] == inference.sampler_load(inference.served_model_name("s"))[2]
    assert response["usage"]["total_tokens"] == 4
    assert client.rendered[1] == {"enable_thinking": False}

    async def read_stream():
        stream = await handler.inference_stream(artifact, "/v1/chat/completions", {**request, "stream": True})
        body = b"".join([chunk async for chunk in stream.chunks])
        assert stream.record_response["training"]["tokens"] == [101, 102, 201, 202]
        assert b"training" not in body
        assert b"data: [DONE]" in body
        await stream.close()

    asyncio.run(read_stream())


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": []},
        {"n": 2},
        {"temperature": float("nan")},
        {"top_p": 0},
        {"top_k": 0},
        {"max_tokens": 0},
        {"stream_options": []},
        {"messages": [{"role": "tool", "content": "x"}]},
    ],
)
def test_unsupported_chat_options_fail_explicitly(inference, client, tmp_path, extra):
    with pytest.raises(UpstreamStatusError):
        asyncio.run(
            inference.inference_handler.inference(
                empty_artifact(tmp_path),
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], **extra},
            )
        )
    assert not client.sampled


def test_activation_serves_the_new_sampler_and_freezes_older_snapshots(component, inference, objective, tmp_path):
    base = empty_artifact(tmp_path)
    first = inference.activate_checkpoint(base)
    assert inference.served_artifact(base.artifact_id, "s") == ServedArtifact(
        base.artifact_id, TINKER_URL, tinker_route_name(MODEL, "tinker://base/sampler")
    )
    assert inference.served_artifact("unbound-artifact", "s") is None
    (checkpoint,) = train(component, batch(), reference(objective)).checkpoints
    published = Artifact.local(Path(checkpoint.artifact_path))
    selected = inference.activate_checkpoint(published)
    assert selected != first
    assert inference.served_artifact(base.artifact_id, "s") is None
    assert inference.served_artifact(published.artifact_id, "s") == ServedArtifact(
        published.artifact_id, TINKER_URL, tinker_route_name(MODEL, "tinker://update-1/sampler")
    )
    # The served row names the active sampler; a request under an older sampler's name keeps that sampler's load.
    assert inference.served_model_name("s") == tinker_route_name(MODEL, "tinker://update-1/sampler")
    assert inference.sampler_load("tinker://base/sampler") == (MODEL, "tinker://base/sampler", first)
    assert inference.sampler_load("tinker://update-1/sampler") == (MODEL, "tinker://update-1/sampler", selected)
    # Each snapshot's model is the base with that snapshot's sampler, whichever snapshot is served.
    assert inference.artifact_model(published) == PolicyModel(MODEL, "tinker://update-1/sampler")
    assert inference.artifact_model(base) == PolicyModel(MODEL, "tinker://base/sampler")
    rollback = Artifact.local(base.local_path)
    latest = inference.activate_checkpoint(rollback)
    assert int(first.split(":")[-1]) < int(selected.split(":")[-1]) < int(latest.split(":")[-1])
    assert inference.sampler_load("tinker://base/sampler")[2] == latest
    assert inference.sampler_load("tinker://update-1/sampler")[2] == selected
    assert inference.activate_checkpoint(rollback) == latest


# -- Deployment


def test_serve_skips_the_model_download_for_a_hosted_backend(tmp_path, monkeypatch):
    path = tmp_path / "serve.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "reef": {"run-dir": str(tmp_path / "stack")},
                "training": {"backend": "tinker", "options": {"state-dir": str(tmp_path / "state")}},
            }
        )
    )
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    started = []

    class Stack:
        def __init__(self, config, *args, **kwargs):
            started.append(config)
            self._stopping = threading.Event()
            self.exit_code = 0

        def start(self):
            return None

        def block(self):
            return None

        def shutdown(self):
            return None

    monkeypatch.setattr(orchestrator, "resolve_model_paths", lambda config: pytest.fail("downloaded remote model"))
    monkeypatch.setattr(orchestrator, "_Stack", Stack)
    with pytest.raises(SystemExit) as result:
        main(["serve", "-c", str(path)])
    assert result.value.code == 0
    assert not started[0]["reef"].get("model_path")
    assert local_model_required({"reef": {"training_backend": "slime"}})
    assert local_model_required({"reef": {}})


@pytest.mark.parametrize(
    "options",
    [
        {"lora_rank": 0},
        {"learning_rate": 0},
        {"kl_coef": -1},
        {"base_url": "spindle.example"},
        {"unknown": True},
    ],
)
def test_bad_runtime_configuration_fails_without_api_key(tmp_path, options):
    with pytest.raises(RuntimeConfigError):
        component_factory.parse_config({"state_dir": str(tmp_path), **options}, {})


# -- Through the dispatcher and the Reef server


def test_tinker_serves_its_snapshots_with_the_training_options_as_cli_text_gives_them():
    options = {
        "state-dir": "state",
        "batch-size": "4",
        "inference-timeout-s": "30",
        "project-id": "p",
        "base-url": "https://spindle.example",
    }
    assert TinkerDeployment.default_serving == "trainer"
    assert TinkerDeployment().trainer_serving_config({"training_backend_options": options}) == {
        "type": "tinker",
        "api_key_env": "TINKER_API_KEY",
        "project_id": "p",
        "base_url": "https://spindle.example",
        "timeout_s": 30.0,
    }


def test_scenario_commits_recovers_activates_and_trains_from_remote_checkpoint(dispatcher_stack, tmp_path, objective):
    from reef.artifact.memory import InMemoryRepositoryBackend
    from reef.control.assembly import assemble_dispatcher
    from reef.protocol.records import AgentRecord, RequestType
    from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
    from reef.storage.data.items import NewItem
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
    from tests.support.request_training import request_body, scenario_samples

    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    settings = TinkerSettings(state_dir=str(tmp_path / "runtime"))

    def build(client):
        component = TinkerTrainingComponent(MODEL, settings, SingleModelClients(MODEL, client))
        component.start_jobs()
        inference = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL)
        dispatcher = dispatcher_stack.enter_context(
            assemble_dispatcher(
                factory,
                live=LiveObjects(runtime=inference, training=component),
                local_artifact_dir=tmp_path / "staged",
                scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
                coordination=memory_coordination(),
            ).start()
        )
        return dispatcher, component, inference

    def loop_state(scenario):
        return JobLoopState.from_dict(scenario.trainer.state)

    first, component, inference = build(RemoteClient())
    try:
        scenario = first.lifecycle.registry.get_or_create("math")
        wait_for_serving(first)
        base = scenario.repository.require_current_artifact().revision
        handler = inference.inference_handler
        # As the inference service does: the request names the row's model, the sampler that serves now.
        response = asyncio.run(
            handler.inference(
                scenario.repository.materialize(scenario.snapshot_queries.find_snapshot(base)[0]),
                "/v1/chat/completions",
                handler.address_model(
                    {"messages": [{"role": "user", "content": "hello"}]}, inference.served_model_name("math")
                ),
            )
        )
        # As the inference service records it: the payload names the artifact that answered.
        record = AgentRecord.create(
            scenario="math",
            request_type=RequestType.INFERENCE,
            payload={"artifact_id": scenario.serving_artifact_id(), "response": response},
            agent_record_id="i1",
        )
        # The request trains the answered call, with its score, from a trajectory set.
        scored = SampleAssembly(SampleAssemblySettings()).single_sample(record, 1.0)
        samples = scenario_samples(first, "math")
        metadata = {"kind": "trajectory", "scenarios": {"math": "train"}, "trajectory_sets": ["scored"]}
        samples.data.create(samples.owner, [NewItem("t1", scored.trajectory, metadata)])
        first.records.accept_request(
            "math", request_body("scored", parameters={"objective": reference(objective)}), request_id="r1"
        )
        # Control, the jobs queue and the training worker each take a turn: wait longer.
        deadline = time.monotonic() + 120
        # Submission, the checkpoint's publication and the job's end each commit a step.
        while (loop_state(scenario).finished_jobs < 1) and time.monotonic() < deadline:
            time.sleep(0.01)
        state = loop_state(scenario)
        assert state.finished_jobs == 1 and state.jobs == (), first.training_status.build()
        published = scenario.repository.require_current_artifact()
        assert published.revision != base
        wait_for_serving(first)
        assert inference.served_model_name("math") == tinker_route_name(MODEL, "tinker://update-1/sampler")
        assert TinkerCheckpoint.read(Path(state.start)).state_path == "tinker://update-1/state"
        step = scenario.commit_number
    finally:
        first.close()
        component.close()
        inference.shutdown()

    second, component, inference = build(RemoteClient())
    try:
        scenario = second.lifecycle.registry.get_or_create("math")
        assert scenario.commit_number == step
        assert loop_state(scenario) == state
        # The creation is the scenario's root snapshot: its artifact_id is the root's revision.
        base_artifact = scenario.repository.materialize(scenario.snapshot_queries.find_snapshot(base)[0]).artifact_id
        assert base_artifact == scenario.repository.materialize(scenario.repository.start_artifact).artifact_id
        assert scenario.repository.start_artifact.revision == base
        scenario.artifact_changes.activate(base_artifact)
        scenario.artifact_changes.train_from(base_artifact)
        assert scenario.commit_number == step + 2
        assert scenario.repository.require_current_artifact().revision == base
        wait_for_serving(second)
        # The root is a base root: serving samples the base model, and the next job starts a new LoRA of it.
        assert inference.served_model_name("math") == tinker_route_name(MODEL, None)
        # The training start names the root snapshot; the training service imports it when a job starts from it.
        named = SnapshotStart.from_text(loop_state(scenario).start)
        assert named == SnapshotStart(base)
        root_files = scenario.repository.materialize(scenario.repository.start_artifact)
        assert component.snapshot_start(root_files) == component.base_start
        assert component.start_at(Path(component.base_start)) == FRESH
        assert component.clients.client(MODEL).initializations == 0
    finally:
        second.close()
        component.close()
        inference.shutdown()


def test_documented_smoke_runs_the_tttd_recipe_directory_over_http(tmp_path, monkeypatch, capsys):
    initial = tmp_path / "initial"
    initial.mkdir()
    UNTRAINED.write(initial)
    remote = RemoteClient()
    # A job and a batch size of the whole grid train it as one optimizer step.
    component = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "runtime"), batch_size=4), SingleModelClients(MODEL, remote)
    )
    component.start_jobs()
    inference = TinkerInferenceRuntime(SameSampler(remote), base_model=MODEL)
    sources = DirectorySources(tmp_path / "recipe-sources")
    # A run starts only with an address of Reef for its rounds. ``run_rounds`` gives them the real one.
    live = LiveObjects(
        runtime=inference, training=component, recipe_sources=sources, recipe_api_url="http://reef.test"
    )
    dispatcher = dispatcher_for(tmp_path, live=live)
    served = Served(create_app(dispatcher, tokens=TOKEN))
    url = f"http://127.0.0.1:{served.port}"
    run_rounds(dispatcher, url, tmp_path / "rounds")
    script = Path(__file__).resolve().parents[2] / "tutorials" / "tinker" / "smoke.py"
    monkeypatch.setenv("REEF_TOKEN", TOKEN)
    monkeypatch.setattr(sys, "argv", [str(script), "--url", url, "--timeout", "60"])
    try:
        runpy.run_path(str(script), run_name="__main__")
        assert "Committed one Tinker update" in capsys.readouterr().out
        ((_, batches, algorithm),) = remote.calls
        assert len(batches[0]) == 4
        assert max(abs(row.advantage) for row in batches[0]) < 100
        assert isinstance(algorithm, TttdTinkerAlgorithm)
    finally:
        served.close()
        dispatcher.close()
        component.close()
        inference.shutdown()


def sft_item(name: str) -> TrajectorySample:
    """A supervised sample: three prompt tokens, two target tokens and no rollout log probabilities."""
    return TrajectorySample(
        {
            "schema_version": "ATIF-v1.6",
            "agent": {"name": name},
            "steps": [{"step_id": 1}],
            "extra": {"reef": {"training": {"tokens": [10, 11, 12, 30, 31], "loss_mask": [1, 1]}}},
        }
    )


def test_sft_trains_tinker_cross_entropy_on_the_target_tokens_without_rollout_log_probs():
    data = JobData("sft", (sft_item("a"), sft_item("b")))
    step = prepare_tinker_job(data, "sft", {}, StepScheduling(), batch_size=2, kl_coef=0.0, score_centering=None)

    loss = step.loss
    assert isinstance(loss, CrossEntropyLoss)
    (rows,) = step.steps
    assert loss.loss_fn == "cross_entropy"
    # Position i predicts token i+1: the two prompt positions before the target weigh 0.
    assert loss.inputs(rows, [], kl_coef=0.0)[0] == {
        "target_tokens": [11, 12, 30, 31],
        "weights": [0.0, 0.0, 1.0, 1.0],
    }
    with pytest.raises(ValueError, match="sft trains no KL penalty"):
        prepare_tinker_job(
            data,
            "sft",
            {},
            StepScheduling(),
            batch_size=2,
            kl_coef=0.1,
            score_centering=None,
        )


def test_an_sft_job_trains_cross_entropy_on_the_component_and_saves_its_checkpoint(component, client):
    status = train(component, JobData("sft", (sft_item("a"), sft_item("b"))), "sft")
    assert status.state == "finished" and len(status.checkpoints) == 1, status.error
    ((_, batches, loss),) = client.calls
    assert loss.loss_fn == "cross_entropy" and sum(len(rows) for rows in batches) == 2


def recorded_trajectory(answer: str, group: str = "g") -> TrajectorySample:
    """A trajectory as serving records it: steps and a reward, no tokens."""
    steps = [{"step_id": 1, "source": "user", "message": "q"}, {"step_id": 2, "source": "agent", "message": answer}]
    return TrajectorySample(
        {"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": steps, "extra": {"reef": {"reward": 1.0}}},
        group_id=group,
    )


def test_a_recorded_trajectory_renders_with_the_models_chat_template(component, client, objective):
    unrenderable = TrajectorySample(
        {
            "schema_version": "ATIF-v1.7",
            "agent": {"name": "a"},
            "steps": [{"step_id": 1, "source": "agent", "message": "x"}],
        }
    )
    status = train(component, JobData("recorded", (recorded_trajectory("ab"), unrenderable)), reference(objective))
    assert status.state == "finished" and status.metrics["unrenderable_samples"] == 1
    ((row,),) = client.calls[0][1]
    # user q | assistant ab in CharTemplate; the client computes the log probabilities from the start's weights.
    assert (row.tokens, row.mask, row.logprobs) == ((2, 213, 9, 197, 198), (1, 1), ())


def test_a_deployment_without_a_model_trains_a_lora_of_each_scenarios_model(tmp_path, objective):
    clients = ModelClients()
    component = TinkerTrainingComponent(None, TinkerSettings(state_dir=str(tmp_path / "state")), clients)
    component.start_jobs()
    try:
        assert component.facts.trains_scenario_models and "model" not in component.facts.default_start_inputs
        with pytest.raises(ValueError, match="names no model"):
            component.facts.default_start()
        starts = {}
        for model in ("org/a", "org/b"):
            root = tmp_path / model.replace("/", "-")
            component.facts.model_start(model).write(root)
            # A scenario's root is the base root of its model: the base start of that model in this state_dir.
            starts[model] = component.import_start(root)
            assert component.start_at(Path(starts[model])) == FreshStart(model)
            assert train(component, batch(), reference(objective), start=starts[model]).state == "finished"
        assert starts["org/a"] != starts["org/b"]
        # Each model trains with its own clients, from a new LoRA of that model.
        assert {model: started_from(client) for model, client in clients.made.items()} == {
            "org/a": [FreshStart("org/a")],
            "org/b": [FreshStart("org/b")],
        }
    finally:
        component.close()


def test_a_runtime_without_a_model_serves_each_scenario_the_model_that_it_names(tmp_path):
    samplers = ModelSamplers()
    runtime = TinkerInferenceRuntime(samplers, base_model=None)
    try:
        assert runtime.serves_scenario_models and runtime.binds_per_scenario and runtime.shared_by_training_scenarios
        assert runtime.model_path == ""
        with pytest.raises(ValueError, match="names no model"):
            runtime.served_model_name("a")
        runtime.set_scenario_model("a", "org/a")
        runtime.set_scenario_model("b", "org/b")
        assert (runtime.served_model_name("a"), runtime.served_model_name("b")) == (
            tinker_route_name("org/a", None),
            tinker_route_name("org/b", None),
        )
        base_a = base_root(tmp_path / "a", {"model": "org/a", "lora_rank": "32"})
        runtime.activate_checkpoint(base_a, scenario="a")
        with pytest.raises(ValueError, match="stands for org/a on hosted Tinker, not for org/b"):
            runtime.activate_checkpoint(base_a, scenario="b")
        TinkerCheckpoint("org/b", 32, "tinker://b/state", "tinker://b/sampler").write(tmp_path / "b")
        runtime.activate_checkpoint(Artifact.local(tmp_path / "b"), scenario="b")
        assert (runtime.served_model_name("a"), runtime.served_model_name("b")) == (
            tinker_route_name("org/a", None),
            tinker_route_name("org/b", "tinker://b/sampler"),
        )
        assert runtime.artifact_model(Artifact.local(tmp_path / "b")) == PolicyModel("org/b", "tinker://b/sampler")
        # Each request samples with the sampler of the model that its name stands for, and returns a clean model name.
        handler = runtime.inference_handler
        request = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        assert handler.sample({**request, "model": runtime.served_model_name("a")})["model"] == "org/a"
        assert handler.sample({**request, "model": runtime.served_model_name("b")})["model"] == "tinker://b/sampler"
        assert [sampled[0] for sampled in samplers.made["org/a"].sampled] == [None]
        assert [sampled[0] for sampled in samplers.made["org/b"].sampled] == ["tinker://b/sampler"]
        with pytest.raises(UpstreamStatusError, match="no Tinker model serves"):
            handler.sample({**request, "model": "tinker://unknown/sampler"})
    finally:
        runtime.shutdown()


def fake_tinker_sdk(*, close_error: Exception | None = None):
    """Record optimizer steps, durable saves and session closes, optionally failing ``Service.close``."""
    from types import SimpleNamespace

    events: list[tuple[object, ...]] = []

    class Future:
        def __init__(self, value: object, error: Exception | None = None) -> None:
            self.value = value
            self.error = error

        def result(self, timeout: float | None = None) -> object:
            if self.error is not None:
                raise self.error
            return self.value

    class Trainer:
        def forward_backward(self, data, loss_fn, loss_fn_config=None):
            return Future(SimpleNamespace(metrics={"loss:sum": -1.0}))

        def optim_step(self, adam_params):
            events.append(("step",))
            return Future(None)

        def save_state(self, name, ttl_seconds):
            path = f"tinker://{name}/state"
            events.append(("state", path, ttl_seconds))
            return Future(SimpleNamespace(path=path))

        def save_weights_for_sampler(self, name, ttl_seconds):
            path = f"tinker://{name}/sampler"
            events.append(("sampler", path, ttl_seconds))
            return Future(SimpleNamespace(path=path))

    class Service:
        role = "control"

        def create_rest_client(self):
            return self

        def get_server_capabilities(self):
            return SimpleNamespace(supported_models=[SimpleNamespace(model_name=MODEL, max_context_length=40960)])

        def get_weights_info_by_tinker_path(self, path):
            return Future(SimpleNamespace(base_model=MODEL, is_lora=True, lora_rank=32))

        def create_training_client_from_state_with_optimizer(self, path):
            self.role = "training"
            return Trainer()

        def create_lora_training_client(self, *, base_model, rank, seed):
            self.role = "training"
            return Trainer()

        def close(self, status):
            events.append(("close", self.role, status))
            return Future(None, error=close_error)

    class FakeModelInput:
        @staticmethod
        def from_ints(tokens):
            return tuple(tokens)

    return SimpleNamespace(
        TinkerError=RuntimeError,
        NotFoundError=LookupError,
        BadRequestError=ValueError,
        ModelInput=FakeModelInput,
        Datum=SimpleNamespace,
        TensorData=SimpleNamespace,
        AdamParams=SimpleNamespace,
        SamplingParams=SimpleNamespace,
        events=events,
        ServiceClient=lambda **kwargs: Service(),
    )


@pytest.mark.integration
@pytest.mark.parametrize(("save_interval", "steps"), [(None, [3]), (1, [1, 2, 3]), (2, [2, 3])])
@pytest.mark.parametrize("close_fails", [False, True])
def test_a_job_closes_its_session_after_the_last_durable_checkpoint(
    tmp_path, monkeypatch, caplog, save_interval, steps, close_fails
):
    from reef.train.tinker_backend.client import TinkerSDKClient

    message = "the session finish did not answer"
    sdk = fake_tinker_sdk(close_error=TimeoutError(message) if close_fails else None)
    monkeypatch.setattr("reef.train.tinker_backend.client.tinker_sdk", lambda: sdk)
    monkeypatch.setattr("reef.integration.tinker.sampling.tinker_sdk", lambda: sdk)
    monkeypatch.setattr("reef.integration.tinker.service.tinker_sdk", lambda: sdk)
    settings = TinkerSettings(state_dir=str(tmp_path / "state"), train_timeout_s=10)
    sdk_client = TinkerSDKClient(MODEL, settings, "test-only", lora_rank=32, seed=0)
    component = TinkerTrainingComponent(MODEL, settings, SingleModelClients(MODEL, sdk_client))
    component.start_jobs()
    try:
        with caplog.at_level("WARNING", logger="reef.integration.tinker.service"):
            status = train(component, batch(3), reference(SampleObjective()), save_interval=save_interval)
        assert status.state == "finished", status.error
        assert [item.step for item in status.checkpoints] == steps
        assert (message in caplog.text) is close_fails

        # The job's manifests must describe exactly what the SDK saved before releasing the training session.
        expected = []
        previous = 0
        for item in status.checkpoints:
            saved = TinkerCheckpoint.read(Path(item.path))
            assert saved.sampler_path == saved.state_path.removesuffix("/state") + "/sampler"
            expected.extend([("step",)] * (item.step - previous))
            expected.extend([("state", saved.state_path, None), ("sampler", saved.sampler_path, None)])
            previous = item.step
        expected.append(("close", "training", "success"))
        assert sdk.events == expected
    finally:
        component.close()
    assert sdk.events == [*expected, ("close", "control", "success")]


@pytest.mark.integration
def test_served_tinker_preserves_upstream_errors_and_recovers_on_the_same_route(tmp_path):
    import httpx

    class FailingSampler(RemoteClient):
        def __init__(self) -> None:
            super().__init__()
            self.error: Exception | None = None

        def sample(self, sampler_path, prompt, params, *, topk_logprobs):
            if self.error is not None:
                raise self.error
            return super().sample(sampler_path, prompt, params, topk_logprobs=topk_logprobs)

    remote = FailingSampler()
    training = TinkerTrainingComponent(
        MODEL, TinkerSettings(state_dir=str(tmp_path / "state")), SingleModelClients(MODEL, RemoteClient())
    )
    runtime = TinkerInferenceRuntime(SameSampler(remote), base_model=MODEL)
    dispatcher = dispatcher_for(tmp_path, live=LiveObjects(runtime=runtime, training=training))
    served = Served(create_app(dispatcher, tokens=TOKEN))
    try:
        dispatcher.lifecycle.registry.get_or_create("math")
        wait_for_serving(dispatcher)
        headers = {"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": "math"}
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        url = f"http://127.0.0.1:{served.port}/v1/chat/completions"
        for status, expected, message, retry_after in (
            (402, 402, "billing required", None),
            (403, 403, "forbidden key", None),
            (429, 429, "slow down", 7.0),
            (503, 502, "backend down", None),
            (504, 502, "upstream timed out", None),
        ):
            remote.error = UpstreamStatusError(message, status=status, retry_after_seconds=retry_after)
            answer = httpx.post(url, json=chat, headers=headers, timeout=30)
            assert answer.status_code == expected
            assert message in answer.text
            if retry_after is not None:
                assert answer.headers["Retry-After"] == "7"
            remote.error = None
            recovered = httpx.post(url, json=chat, headers=headers, timeout=30)
            assert recovered.status_code == 200 and "Retry-After" not in recovered.headers
            assert recovered.json()["choices"][0]["message"]["content"] == "hello"
        assert len(remote.sampled) == 5
    finally:
        served.close()
        dispatcher.close()
        training.close()
        runtime.shutdown()


@pytest.mark.parametrize(
    ("base_model", "sampler_path"),
    [
        ("Qwen/Qwen3-8B", None),
        ("Qwen/Qwen3-8B", "tinker://demo/sampler"),
        ("org/model.with-dots_and/slashes", "tinker://run.1/sampler_weights/4"),
        (f"{TINKER_ROUTE_PREFIX}literal", None),
        ("org/héllo-model", "tinker://run/sampler"),
    ],
)
def test_tinker_route_name_round_trips(base_model, sampler_path):
    route = tinker_route_name(base_model, sampler_path)
    assert route.startswith(TINKER_ROUTE_PREFIX)
    assert parse_tinker_route_name(route) == (base_model, sampler_path)


def test_tinker_route_name_validation_and_sampler_load_fallbacks():
    assert parse_tinker_route_name("Qwen/Qwen3-8B") is None
    assert parse_tinker_route_name("tinker://run/sampler") is None
    for base_model, sampler_path in [("", None), ("", "tinker://run/sampler"), ("org/m", "")]:
        with pytest.raises(ValueError):
            tinker_route_name(base_model, sampler_path)
    for bad in [
        TINKER_ROUTE_PREFIX,
        f"{TINKER_ROUTE_PREFIX}missing-dot",
        f"{TINKER_ROUTE_PREFIX}.",
        f"{TINKER_ROUTE_PREFIX}.tinker://run/sampler",
        f"{TINKER_ROUTE_PREFIX}!!!.tinker://run/sampler",
        f"{TINKER_ROUTE_PREFIX}YWJj=.",
        f"{TINKER_ROUTE_PREFIX}YWJ.",
        f"{TINKER_ROUTE_PREFIX}_w.",
    ]:
        with pytest.raises(ValueError, match="invalid Tinker route name"):
            parse_tinker_route_name(bad)

    unconfigured = TinkerInferenceRuntime(ModelSamplers(), base_model=None)
    configured = TinkerInferenceRuntime(ModelSamplers(), base_model="org/default")
    try:
        for bad in ["", f"{TINKER_ROUTE_PREFIX}missing-dot", f"{TINKER_ROUTE_PREFIX}YWJ.", "tinker://unknown/sampler"]:
            with pytest.raises(UpstreamStatusError) as exc:
                unconfigured.sampler_load(bad)
            assert exc.value.status == 400
        # Unencoded base models remain readable during rolling upgrades even without a deployment model.
        model, sampler_path, _ = unconfigured.sampler_load("Qwen/Qwen3-8B")
        assert (model, sampler_path) == ("Qwen/Qwen3-8B", None)
        # An unknown raw sampler path falls back to the deployment's base model when configured.
        model, sampler_path, _ = configured.sampler_load("tinker://unknown/sampler")
        assert (model, sampler_path) == ("org/default", "tinker://unknown/sampler")
        with pytest.raises(UpstreamStatusError) as exc:
            configured.sampler_load("")
        assert exc.value.status == 400
    finally:
        unconfigured.shutdown()
        configured.shutdown()


def sse_models(text: str) -> list[str]:
    """The ``model`` field of every JSON event in an SSE response body."""
    events = [
        json.loads(line.removeprefix("data: "))
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert events
    return [event["model"] for event in events]


def test_every_tinker_inference_replica_answers_base_and_trained_checkpoints(tmp_path):
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    lease = coordination.control_lease.acquire("control-1").number
    owner_samplers = ModelSamplers()
    replica_samplers = ModelSamplers()
    owner = TinkerInferenceRuntime(owner_samplers, base_model=None)
    replica = TinkerInferenceRuntime(replica_samplers, base_model=None)
    try:
        base_a = base_root(tmp_path / "base-a", {"model": MODEL, "lora_rank": "32"})
        owner.activate_checkpoint(base_a, scenario="demo")
        served_base = owner.served_artifact(base_a.artifact_id, "demo")
        assert served_base is not None
        assert served_base.model_name == tinker_route_name(MODEL, None)
        coordination.served_models.write(ScenarioModel("demo", ACTIVE), served_base, control_lease_number=lease)

        TinkerCheckpoint(MODEL, 32, "tinker://demo/state", "tinker://demo/sampler").write(tmp_path / "ckpt-demo")
        ckpt_demo = Artifact.local(tmp_path / "ckpt-demo")
        TinkerCheckpoint("org/other", 32, "tinker://other/state", "tinker://other/sampler").write(
            tmp_path / "ckpt-other"
        )
        ckpt_other = Artifact.local(tmp_path / "ckpt-other")

        def build_client(runtime: TinkerInferenceRuntime) -> TestClient:
            app = build_inference_app(
                coordination,
                storage,
                DeploymentEngineClients(runtime, provider_key=None, timeout_seconds=30.0),
                tokens=None,
            )
            return TestClient(TestServer(app))

        async def check() -> None:
            async with build_client(owner) as first, build_client(replica) as second:
                chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
                # 1. Base model served on both replicas (buffered and streaming), with clean response["model"].
                for client in (first, second):
                    reply = await client.post("/v1/chat/completions", headers={"x-reef-scenario": "demo"}, json=chat)
                    assert reply.status == 200, await reply.text()
                    assert (await reply.json())["model"] == MODEL
                    stream = await client.post(
                        "/v1/chat/completions", headers={"x-reef-scenario": "demo"}, json={**chat, "stream": True}
                    )
                    assert stream.status == 200
                    text = await stream.text()
                    assert TINKER_ROUTE_PREFIX not in text and set(sse_models(text)) == {MODEL}
                assert [row[0] for row in owner_samplers.made[MODEL].sampled] == [None, None]
                assert [row[0] for row in replica_samplers.made[MODEL].sampled] == [None, None]

                # 2. Trained checkpoints on two different base models via served_artifact and serve_artifact.
                owner.activate_checkpoint(ckpt_demo, scenario="demo")
                served_demo = owner.served_artifact(ckpt_demo.artifact_id, "demo")
                served_other = owner.serve_artifact(ckpt_other, scenario="other", serving_config={})
                assert served_demo is not None and served_other is not None
                coordination.served_models.write(
                    ScenarioModel("demo", ACTIVE), served_demo, control_lease_number=lease
                )
                coordination.served_models.write(
                    ScenarioModel("other", ACTIVE), served_other, control_lease_number=lease
                )

                for scenario, base_model, sampler_path in (
                    ("demo", MODEL, "tinker://demo/sampler"),
                    ("other", "org/other", "tinker://other/sampler"),
                ):
                    for client in (first, second):
                        reply = await client.post(
                            "/v1/chat/completions", headers={"x-reef-scenario": scenario}, json=chat
                        )
                        assert reply.status == 200, await reply.text()
                        assert (await reply.json())["model"] == sampler_path
                        stream = await client.post(
                            "/v1/chat/completions",
                            headers={"x-reef-scenario": scenario},
                            json={**chat, "stream": True},
                        )
                        assert stream.status == 200
                        text = await stream.text()
                        assert TINKER_ROUTE_PREFIX not in text and set(sse_models(text)) == {sampler_path}
                    assert [row[0] for row in replica_samplers.made[base_model].sampled][-2:] == [sampler_path] * 2

                # 3. Unencoded base-model row written before an upgrade still answers on the non-owner replica.
                coordination.served_models.write(
                    ScenarioModel("legacy", ACTIVE),
                    ServedArtifact("legacy-id", TINKER_URL, "org/legacy"),
                    control_lease_number=lease,
                )
                legacy = await second.post("/v1/chat/completions", headers={"x-reef-scenario": "legacy"}, json=chat)
                assert legacy.status == 200, await legacy.text()
                assert (await legacy.json())["model"] == "org/legacy"
                assert [row[0] for row in replica_samplers.made["org/legacy"].sampled] == [None]

        asyncio.run(check())
    finally:
        owner.shutdown()
        replica.shutdown()


def test_non_owner_replica_uses_scenario_model_instead_of_default_base_model(tmp_path):
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    lease = coordination.control_lease.acquire("control-1").number
    owner_samplers = ModelSamplers()
    replica_samplers = ModelSamplers()
    owner = TinkerInferenceRuntime(owner_samplers, base_model="org/default")
    replica = TinkerInferenceRuntime(replica_samplers, base_model="org/default")
    try:
        owner.set_scenario_model("other", "org/other")
        base_other = base_root(tmp_path / "base-other", {"model": "org/other", "lora_rank": "32"})
        owner.activate_checkpoint(base_other, scenario="other")
        served_base = owner.served_artifact(base_other.artifact_id, "other")
        assert served_base is not None
        TinkerCheckpoint("org/other", 32, "tinker://other/state", "tinker://other/sampler").write(tmp_path / "ckpt")
        ckpt = Artifact.local(tmp_path / "ckpt")
        served_ckpt = owner.serve_artifact(ckpt, scenario="other", serving_config={})
        assert served_ckpt is not None

        def build_client(runtime: TinkerInferenceRuntime) -> TestClient:
            app = build_inference_app(
                coordination,
                storage,
                DeploymentEngineClients(runtime, provider_key=None, timeout_seconds=30.0),
                tokens=None,
            )
            return TestClient(TestServer(app))

        async def check() -> None:
            async with build_client(replica) as second:
                chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
                for served, expected_model in (
                    (served_base, "org/other"),
                    (served_ckpt, "tinker://other/sampler"),
                ):
                    coordination.served_models.write(
                        ScenarioModel("other", ACTIVE), served, control_lease_number=lease
                    )
                    reply = await second.post("/v1/chat/completions", headers={"x-reef-scenario": "other"}, json=chat)
                    assert reply.status == 200, await reply.text()
                    assert (await reply.json())["model"] == expected_model
                assert "org/default" not in replica_samplers.made
                assert [row[0] for row in replica_samplers.made["org/other"].sampled] == [
                    None,
                    "tinker://other/sampler",
                ]

        asyncio.run(check())
    finally:
        owner.shutdown()
        replica.shutdown()
