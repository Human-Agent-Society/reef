"""The Slime component runs its jobs in driver processes, and one driver trains the jobs that continue each other."""

from __future__ import annotations

import errno
import importlib.util
import io
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from argparse import Namespace
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support.coordination import memory_coordination
from tests.support.grouped_pg import PgAlgorithm
from tests.support.job_data import job_data_ref
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.polling import wait_until
from tests.support.slime_component import finished, install_slime_parser_stubs
from tests.support.slime_driver import (
    HELD_RAY,
    REUSABLE_DRIVER,
    SETTINGS,
    ScriptedComponent,
    new_service,
    ran,
    sft_job,
    stub_slime_parser,
)
from tests.support.slime_stack import batch_for, parameters, worker_args

from reef.artifact.artifact import Artifact, ArtifactSourceError
from reef.artifact.components import ComponentChecks, ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.live_objects import DeploymentChecks
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOB_KIND_CONTRACT, JOBS_QUEUE, job_kind
from reef.execution.workers import ItemDeferredError
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import LocalJobData
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train import local_jobs
from reef.train.component import JobFailedWithMetricsError
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE, RESULT_FILE, JobPublicationError
from reef.train.service.worker import TrainingJobWorker
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import disposal, driver
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.arguments import (
    NO_ROLLOUT_ENGINES,
    STARTUP_JOB_ARGUMENTS,
    slime_arguments,
    with_reference_model,
)
from reef.train.slime_backend.checkpoints import (
    PUBLISHED_START,
    ROOT_ID_FILE,
    SlimeRound,
    SlimeStart,
    ensure_root_id,
    resolve_published_start,
    write_published_start,
    write_rollout_start,
)
from reef.train.slime_backend.component import (
    ARCHIVED_SCENARIO_ROOTS,
    DRIVER_LOCK_FILE,
    DRIVER_REQUEST_FILE,
    SCENARIO_FILE,
    SCENARIO_ROOTS,
    SERVING_LOG,
    SlimeTrainingComponent,
    scenario_save_root,
)
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    DRIVER_FILE,
    DRIVER_LOG,
    DRIVER_REFUSAL_FILE,
    DRIVER_RESULT_FILE,
    RELEASE_FAILED_EXIT_STATUS,
    ROLE_CONFIG_FILE,
    ROLLOUT_FILE,
    UNRELEASED_DRIVER_FILE,
    continued_rollout_id,
    objective_loss_family,
)
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.preflight import configure_critic_args_hook
from reef.train.slime_backend.reef_adapters.train_groups import role_arguments
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.settings import SlimeSettings, settings_to_json
from reef.train.task_rollouts import TooManyRolloutsFailedError

#: A driver that records one checkpoint of rollout 0 and the job's metrics, as ``SlimeJobRunner`` does, in the save
#: root of the last ``--save-hf`` and ``--save`` of its arguments, as Slime's parser takes them. A relative path is
#: relative to the driver's own working directory, the job's directory.
SAVING_DRIVER = """
import json, sys
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.slime_backend.dataset import save_root
directory = Path(sys.argv[1])
settings = json.loads((directory / "driver.json").read_text())
paths = dict(a[2:].split("=", 1) for a in settings["arguments"] if a.startswith("--save"))
start = save_root(paths["save-hf"]) / "reef-starts" / "rollout_0"
start.mkdir(parents=True)
(start / "start.json").write_text(json.dumps(
    {"rollout_id": 0, "objective": None, "algorithm_state": {}, "schedule_state": None}))
megatron = Path(paths["save"]).resolve()
(megatron / "iter_0000000").mkdir(parents=True)
(megatron / "latest_checkpointed_iteration.txt").write_text("0")
# The component reads both files while the driver runs, so the driver replaces them whole, as LocalJobComponent.save_checkpoint does.
write_json(directory / "checkpoints.json", {"checkpoints": [
    {"step": 2, "path": str(start), "artifact_path": str(start), "metrics": {"train/loss": 0.5}, "changed_kinds": []}]})
write_json(directory / "driver-result.json", {"metrics": {"arguments": settings["arguments"]}})
"""
#: A driver that writes ``started`` in the job's directory and then trains until SIGTERM, which it takes as
#: ``driver.main`` does: the component starts it with SIGTERM blocked.
WAITING_DRIVER = """
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(signum))
signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGTERM,))
(Path(sys.argv[1]) / "started").touch()
time.sleep(600)
"""


class Component(ScriptedComponent):
    """The component with a driver that saves one checkpoint."""

    script = SAVING_DRIVER


@pytest.fixture
def parsed(tmp_path, monkeypatch):
    """The calls of ``stub_slime_parser``."""
    return stub_slime_parser(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def exit_calls(monkeypatch) -> list[tuple[Any, ...]]:
    """What ``driver.main`` leaves to call at the exit of its process: each function with its arguments.

    Some tests run ``driver.main`` in their own process, whose exit status it must not change.
    """
    calls: list[tuple[Any, ...]] = []

    def _unregister(function: Callable[..., object]) -> None:
        calls[:] = [call for call in calls if call[0] != function]

    registry = types.SimpleNamespace(register=lambda *call: calls.append(call), unregister=_unregister)
    monkeypatch.setattr(driver, "atexit", registry)
    return calls


@pytest.mark.unit
def test_the_component_parses_the_arguments_at_deployment_and_starts_nothing(tmp_path, parsed):
    component = Component(SETTINGS)
    component.start_jobs()
    try:
        # One parse, as a job that starts no rollout engines, with stand-ins for the flags that each job sets; a
        # malformed option fails here.
        assert parsed == [(*STARTUP_JOB_ARGUMENTS, *SETTINGS.arguments, NO_ROLLOUT_ENGINES)]
    finally:
        component.close()


@pytest.mark.unit
def test_a_jobs_driver_reports_its_checkpoints_and_the_next_job_continues_them(tmp_path, parsed):
    component = Component(SETTINGS)
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        assert [(checkpoint.step, checkpoint.metrics) for checkpoint in status.checkpoints] == [
            (2, {"train/loss": 0.5})
        ]
        # The driver started from the deployment's settings, with the checkpoint paths of the scenario's save root.
        driver_settings = component.save_root_settings(scenario_save_root(component.root, "s"))
        assert driver_settings.arguments[: len(SETTINGS.arguments)] == SETTINGS.arguments
        assert status.metrics == {"arguments": list(driver_settings.arguments), "driver_started": 1}
        directory = component.job_directory("job-0")
        assert read_json(directory / DRIVER_FILE) == settings_to_json(driver_settings)
        # The next job continues the rollout that the driver saved; the startup weights load only on a first start.
        with pytest.raises(ValueError, match="only before the first saved rollout"):
            component.submit(sft_job(component, "job-1"))
        # The checkpoint's record does not say that it holds the optimizer state, so a job cannot ask for it.
        asking = sft_job(component, "job-1", status.checkpoints[0].path)
        asking = replace(asking, parameters={**asking.parameters, "load_optimizer_state": True})
        with pytest.raises(ValueError, match="does not say that it holds one"):
            component.submit(asking)
        component.submit(sft_job(component, "job-1", status.checkpoints[0].path))
    finally:
        component.close()


@pytest.mark.unit
def test_relative_checkpoint_paths_name_the_same_save_root_in_the_service_and_in_each_driver(
    tmp_path, parsed, monkeypatch
):
    # The deployment's relative paths resolve against the Reef process's working directory; each driver runs in
    # its job's directory.
    served = tmp_path / "served"
    served.mkdir()
    monkeypatch.chdir(served)
    options = {
        "hf-checkpoint": "/models/test",
        "save": "work/checkpoints/megatron",
        "save-hf": "work/checkpoints/hf/{rollout_id}",
    }
    arguments = slime_arguments({"training_backend_options": options})
    component = Component(replace(SETTINGS, arguments=tuple(arguments)))
    component.start_jobs()
    try:
        assert component.root == served / "work" / "checkpoints"
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        # The next job continues the rollout that the driver saved in the scenario's save root, under the component's.
        scenario_root = scenario_save_root(component.root, "s")
        assert Path(status.checkpoints[0].path) == scenario_root / "reef-starts" / "rollout_0"
        assert (scenario_root / "megatron" / "iter_0000000").is_dir()
        component.submit(sft_job(component, "job-1", status.checkpoints[0].path))
    finally:
        component.close()


@pytest.mark.unit
def test_each_scenario_trains_in_a_save_root_of_its_own(tmp_path, parsed):
    options = {
        "hf-checkpoint": "/models/test",
        "save": str(tmp_path / "megatron"),
        "save-hf": str(tmp_path / "hf/{rollout_id}"),
    }
    component = Component(replace(SETTINGS, arguments=tuple(slime_arguments({"training_backend_options": options}))))
    component.start_jobs()

    def trained(scenario: str, job_id: str) -> str:
        component.submit(replace(sft_job(component, job_id), scenario=scenario))
        status = finished(component, job_id)
        assert status.state == "finished", status.error
        return status.checkpoints[0].path

    try:
        assert component.facts.shares_scenarios and not component.facts.concurrent_jobs
        roots = {scenario: scenario_save_root(component.root, scenario) for scenario in ("math", "code/v2")}
        assert roots["code/v2"].parent == component.root / SCENARIO_ROOTS and roots["code/v2"].name.startswith(
            "code-v2-"
        )
        # Both scenarios start from the startup weights, each in its own save root, with its own rollout 0.
        math, code = trained("math", "job-0"), trained("code/v2", "job-1")
        for scenario, checkpoint in (("math", math), ("code/v2", code)):
            assert Path(checkpoint) == roots[scenario] / "reef-starts" / "rollout_0"
            assert read_json(roots[scenario] / SCENARIO_FILE) == {"scenario": scenario}
        arguments = read_json(component.job_directory("job-1") / DRIVER_FILE)["arguments"]
        assert arguments[-2:] == [
            f"--save={roots['code/v2'] / 'megatron'}",
            f"--save-hf={roots['code/v2'] / 'hf/{rollout_id}'}",
        ]
        # Each scenario continues its own checkpoints only, and the startup weights only before its first rollout.
        with pytest.raises(ValueError, match="is a checkpoint of scenario 'math'"):
            component.check_job(replace(sft_job(component, "job-2", math), scenario="code/v2"))
        with pytest.raises(ValueError, match="only before the first saved rollout"):
            component.check_job(replace(sft_job(component, "job-2"), scenario="math"))
        component.check_job(replace(sft_job(component, "job-2", math), scenario="math"))
        outside = tmp_path / "elsewhere" / "reef-starts" / "rollout_0"
        SlimeStart(0, None, {}, None).write(outside)
        with pytest.raises(ValueError, match="in no save root"):
            component.check_job(replace(sft_job(component, "job-2", str(outside)), scenario="math"))
        # A deleted scenario's save root moves aside, so a new scenario of that name starts from the startup weights.
        component.archive_scenario("math")
        assert not roots["math"].exists() and len(list((component.root / ARCHIVED_SCENARIO_ROOTS).iterdir())) == 1
        component.check_job(replace(sft_job(component, "job-2"), scenario="math"))
    finally:
        component.close()


def save_root_options(root: Path) -> dict[str, str]:
    """The deployment's Slime options, with the checkpoint roots under ``root``."""
    return {"hf-checkpoint": "/models/test", "save": str(root / "megatron"), "save-hf": str(root / "hf/{rollout_id}")}


@pytest.mark.unit
def test_a_scenario_of_another_model_trains_that_model_in_its_save_root(tmp_path, parsed):
    model = tmp_path / "coder"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}')
    arguments = tuple(slime_arguments({"training_backend_options": save_root_options(tmp_path)}))
    component = Component(replace(SETTINGS, arguments=arguments))
    component.start_jobs()
    try:
        # The scenario starts from the startup weights of its model, which name the model.
        start = component.model_base_start(str(model))
        assert component.model_base_start(str(model)) == start and component.is_base_start(start)
        component.submit(replace(sft_job(component, "job-0", str(start)), scenario="code"))
        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        # Its save root records the model, and its driver loads the model's local directory.
        root = scenario_save_root(component.root, "code")
        assert read_json(root / SCENARIO_FILE) == {"scenario": "code", "model": str(model)}
        driver_arguments = read_json(component.job_directory("job-0") / DRIVER_FILE)["arguments"]
        assert driver_arguments[-1] == f"--hf-checkpoint={model.resolve()}"
        # The next job continues the scenario's rollout, of the same model.
        following = replace(sft_job(component, "job-1", status.checkpoints[0].path), scenario="code")
        assert component.model_of(following) == str(model) and component.model_of(sft_job(component)) is None
        component.check_job(following)
        # Reef derives no layout of another model type, so a job of such a model fails before its driver starts.
        unknown = tmp_path / "unknown"
        unknown.mkdir()
        (unknown / "config.json").write_text('{"text_config": {"model_type": "gpt_oss"}}')
        component.submit(
            replace(sft_job(component, "job-2", str(component.model_base_start(str(unknown)))), scenario="chat")
        )
        status = finished(component, "job-2")
        assert status.state == "failed" and "of the type 'gpt_oss'" in status.error
        assert not (component.job_directory("job-2") / DRIVER_FILE).exists()
    finally:
        component.close()

    # Flags that describe the deployment's model do not describe another model, so its jobs are refused.
    written = Component(
        replace(
            SETTINGS,
            arguments=(
                *slime_arguments({"training_backend_options": save_root_options(tmp_path / "written")}),
                "--num-layers=28",
            ),
        )
    )
    written.start_jobs()
    try:
        other = replace(sft_job(written, "job-2", str(written.model_base_start("org/other"))), scenario="chat")
        with pytest.raises(ValueError, match="sets --num-layers for the deployment's model"):
            written.check_job(other)
        written.check_job(sft_job(written, "job-3"))
    finally:
        written.close()


@pytest.mark.unit
def test_a_deployment_without_a_model_keeps_its_architecture_flags_for_each_scenarios_model(tmp_path, parsed):
    options = save_root_options(tmp_path)
    options.pop("hf-checkpoint")
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "config.json").write_text('{"text_config": {"model_type": "gpt_oss"}}')
    # The flags that the options write describe each scenario's model: here also the layout of a type that Reef does
    # not derive.
    arguments = (
        *slime_arguments({"training_backend_options": options}),
        "--num-layers=28",
        "--swiglu",
        "--normalization=RMSNorm",
    )
    component = Component(replace(SETTINGS, arguments=arguments))
    component.start_jobs()
    try:
        job = replace(sft_job(component, "job-0", str(component.model_base_start(str(unknown)))), scenario="chat")
        component.check_job(job)
        component.submit(job)
        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        driver_arguments = read_json(component.job_directory("job-0") / DRIVER_FILE)["arguments"]
        assert "--num-layers=28" in driver_arguments and driver_arguments[-1] == f"--hf-checkpoint={unknown.resolve()}"
    finally:
        component.close()


@pytest.mark.unit
def test_a_kl_term_takes_the_jobs_model_as_its_reference_unless_the_options_name_one() -> None:
    model = "--hf-checkpoint=/models/a"
    assert with_reference_model([model, "--kl-coef=0.01"]) == [model, "--kl-coef=0.01", "--ref-load=/models/a"]
    assert with_reference_model([model, "--use-kl-loss"])[-1] == "--ref-load=/models/a"
    # No KL term, a reference that the options name, or no model: the arguments stay.
    for arguments in (
        [model, "--kl-coef=0"],
        [model],
        [model, "--kl-coef=0.01", "--ref-load=/models/ref"],
        ["--kl-coef=0.01"],
    ):
        assert with_reference_model(arguments) == arguments


@pytest.mark.unit
def test_a_job_may_continue_an_earlier_rollout_until_retention_deletes_it(tmp_path, parsed):
    component = Component(SETTINGS)
    megatron = tmp_path / "megatron"
    for rollout_id in (3, 5):
        (megatron / f"iter_{rollout_id:07d}").mkdir(parents=True)
        SlimeStart(rollout_id, None, {}, None).write(tmp_path / "reef-starts" / f"rollout_{rollout_id}")
    (megatron / "latest_checkpointed_iteration.txt").write_text("5")
    component.start_jobs()
    try:
        earlier = str(tmp_path / "reef-starts" / "rollout_3")
        component.check_job(sft_job(component, "branch", earlier))
        (megatron / "iter_0000003").rmdir()
        with pytest.raises(ValueError, match="checkpoint retention deleted it"):
            component.check_job(sft_job(component, "branch", earlier))
    finally:
        component.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ending", "exit_status", "is_released"),
    [("sys.exit(1)", 1, True), ("os.kill(os.getpid(), signal.SIGKILL)", -signal.SIGKILL, False)],
)
def test_a_failed_driver_fails_its_job_with_the_end_of_its_output(
    stepped, monkeypatch, ending, exit_status, is_released
):
    output = "Megatron could not load the checkpoint"
    with monkeypatch.context() as patch:
        patch.setattr(stepped, "script", f"import os, signal, sys; print({output!r}, flush=True); {ending}")
        failed = ran(stepped, sft_job(stepped))
    assert failed.state == "failed"
    assert f"exited with {exit_status};" in failed.error and output in failed.error

    # A killed driver leaves workers that can still run, also without a result. Only a confirmed release lets another
    # driver start.
    following = ran(stepped, sft_job(stepped, "job-1"))
    if is_released:
        assert following.state == "finished", following.error
    else:
        assert following.state == "failed"
        assert "driver of job job-0 did not confirm the release" in following.error and output not in following.error
        assert not (stepped.root / "driver-events").exists()


@pytest.mark.unit
def test_a_cancel_stops_the_driver_and_a_close_leaves_the_job_to_resume(tmp_path, parsed):
    component = Component(SETTINGS)
    component.start_jobs()
    component.script = WAITING_DRIVER
    try:
        component.submit(sft_job(component))
        directory = component.job_directory("job-0")
        wait_until((directory / "started").exists)
        component.cancel("job-0")
        status = finished(component, "job-0")
        assert (status.state, status.error) == ("failed", "cancelled")
    finally:
        component.close()
    # A job whose driver a close stopped has not ended: a restarted component runs its driver again.
    component = Component(SETTINGS)
    component.start_jobs()
    component.script = WAITING_DRIVER
    try:
        component.submit(sft_job(component, "job-1"))
        directory = component.job_directory("job-1")
        wait_until((directory / "started").exists)
    finally:
        component.close()
    assert component.status("job-1").state == "running"
    component = Component(SETTINGS)
    component.start_jobs()
    try:
        assert finished(component, "job-1").state == "finished"
    finally:
        component.close()


@pytest.fixture
def stepped(tmp_path, parsed):
    """The component of ``new_service``. A test runs each job (``ran``)."""
    component = new_service()
    yield component
    # A test whose driver did not release its workers leaves the failure, which this close would raise.
    component.release_failure = None
    component.close()


@pytest.fixture
def reusing(stepped):
    """The ``stepped`` component with its job thread, which runs each submitted job."""
    stepped.start_jobs()
    return stepped


def ended(component: SlimeTrainingComponent, job: TrainingJob) -> JobStatus:
    """Submit ``job`` and return its status once it ended."""
    component.submit(job)
    wait_until(lambda: component.status(job.job_id).state != "running")
    return component.status(job.job_id)


def continuing_job(component: SlimeTrainingComponent, previous: str, job_id: str) -> TrainingJob:
    """The job that continues the last checkpoint of the job ``previous``, as Reef submits it."""
    start = component.status(previous).checkpoints[-1].path
    return replace(sft_job(component, job_id, start), previous_job_id=previous)


def driver_events(component: SlimeTrainingComponent) -> list[tuple[str, str]]:
    """What the drivers did so far, in order: each event with the ID of its process."""
    lines = (component.root / "driver-events").read_text().splitlines()
    return [(process_id, event) for process_id, _, event in (line.partition(" ") for line in lines)]


def confirm_release(root: Path, job: TrainingJob, failure: str) -> None:
    """Delete the record of the driver that did not release its workers, as an operator does after a check.

    Before that, each restart of the service on the save root ``root`` refuses ``job`` and the archive of its scenario
    with ``failure``, and leaves the record and the scenario's files.
    """
    record, save_root = root / UNRELEASED_DRIVER_FILE, scenario_save_root(root, job.scenario)
    files = {path: path.read_bytes() for path in (record, root / "driver-events")}
    save_root_files = sorted(save_root.rglob("*"))
    for number, call in enumerate(("job", "archive", "job")):
        restarted = new_service()
        if call == "job":
            refused = ran(restarted, replace(job, job_id=f"refused-{number}"))
            assert refused.state == "failed" and failure in refused.error
            assert "its Ray workers and its own Ray placement group are gone" in refused.error
            assert f"delete {record} if it exists, and only then restart each training service" in refused.error
        else:
            with pytest.raises(RuntimeError, match=failure):
                restarted.archive_scenario(job.scenario)
        with pytest.raises(RuntimeError, match=failure):
            restarted.close()
        assert {path: path.read_bytes() for path in files} == files
        assert sorted(save_root.rglob("*")) == save_root_files
    record.unlink()


@pytest.mark.unit
def test_a_continuing_job_trains_in_the_idle_driver_and_another_scenarios_job_replaces_it(reusing):
    first = ended(reusing, sft_job(reusing))
    # The pipe must preserve the complete job ID, including whitespace.
    second = ended(reusing, continuing_job(reusing, "job-0", " job-1"))

    # One process trained both jobs, and each job has its own metrics, checkpoint and log.
    process_id = driver_events(reusing)[0][0]
    assert driver_events(reusing) == [(process_id, "start"), (process_id, "train job-0"), (process_id, "train  job-1")]
    for number, status in enumerate((first, second)):
        assert status.state == "finished", status.error
        assert Path(status.checkpoints[-1].path).name == f"rollout_{number}"
        log = (reusing.job_directory(status.job_id) / DRIVER_LOG).read_text()
        assert f"training {status.job_id}" in log and f"job-{1 - number}" not in log
    # Only the first job reports a new driver, and the driver's uptime grows from job to job.
    first_uptime, second_uptime = (status.metrics.pop("driver_uptime_s") for status in (first, second))
    assert 0 <= first_uptime < second_uptime
    assert (first.metrics, second.metrics) == ({"rollout_id": 0, "driver_started": 1}, {"rollout_id": 1})

    # Another scenario's job needs other workers: the idle driver releases its own before the next driver starts.
    assert ended(reusing, replace(sft_job(reusing, "job-2"), scenario="other")).state == "finished"
    events = driver_events(reusing)[3:]
    other_id = events[-1][0]
    assert events == [(process_id, "close"), (other_id, "start"), (other_id, "train job-2")] and other_id != process_id

    # The deletion of a scenario stops the driver that trained it, and no other.
    reusing.archive_scenario("s")
    assert reusing.idle_driver is not None and reusing.idle_driver.job.job_id == "job-2"
    reusing.archive_scenario("other")
    assert reusing.idle_driver is None and driver_events(reusing)[-1] == (other_id, "close")


@pytest.mark.unit
def test_the_idle_driver_of_a_dataset_job_trains_the_next_dataset(reusing):
    def dataset_job(job: TrainingJob, path: str) -> TrainingJob:
        chosen = {**parameters("slime_dataset"), "dataset": {"path": path}}
        return replace(job, data=job_data_ref(JobData(job.job_id)), parameters=chosen)

    first = ended(reusing, dataset_job(sft_job(reusing), "/data/a.jsonl"))
    second = ended(reusing, dataset_job(continuing_job(reusing, "job-0", "job-1"), "/data/b.jsonl"))

    assert (first.state, second.state) == ("finished", "finished"), (first.error, second.error)
    process_id = driver_events(reusing)[0][0]
    assert driver_events(reusing) == [(process_id, "start"), (process_id, "train job-0"), (process_id, "train job-1")]


@pytest.mark.unit
def test_a_restart_trains_an_unfinished_job_whose_parameters_a_new_job_cannot_have(stepped, monkeypatch):
    harbor = {"step_deadline_seconds": 30}
    job = replace(sft_job(stepped), parameters={**parameters("slime_dataset"), "harbor": harbor})
    with pytest.raises(ValueError, match=r"takes no .*step_deadline_seconds"):
        stepped.submit(job)
    with monkeypatch.context() as patch:
        # An earlier Reef accepted the job.
        patch.setattr(stepped, "check_job", lambda job: None)
        stepped.submit(job)

    # The job thread finds the job in its directory, as after a restart.
    stepped.start_jobs()
    wait_until(lambda: stepped.status("job-0").state != "running")

    status = stepped.status("job-0")
    assert status.state == "finished", status.error
    # Its driver can stay for the next job.
    assert stepped.idle_driver.job.job_id == "job-0"
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0"]


@pytest.mark.unit
@pytest.mark.parametrize("cause", ["lost worker", "SIGTERM"])
def test_a_new_driver_trains_the_job_when_the_idle_one_ended_and_released_its_workers(reusing, cause):
    ended(reusing, sft_job(reusing))
    job, process = continuing_job(reusing, "job-0", "job-1"), reusing.idle_driver.process
    if cause == "lost worker":
        # The driver checks its workers when it gets the job.
        reusing.job_directory("job-1").mkdir()
        (reusing.job_directory("job-1") / "lost-worker").touch()
    else:
        process.terminate()
        process.wait()
    status = ended(reusing, job)
    assert status.state == "finished", status.error
    assert (status.metrics["rollout_id"], status.metrics["driver_started"]) == (1, 1)
    events = driver_events(reusing)
    assert [event for _, event in events] == ["start", "train job-0", "close", "start", "train job-1"]
    assert events[0][0] != events[3][0] and reusing.idle_driver.job.job_id == "job-1"


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["before the request", "at the request"])
def test_no_driver_replaces_a_killed_idle_one_until_an_operator_confirms_the_release(reusing, moment):
    ended(reusing, sft_job(reusing))
    process = reusing.idle_driver.process

    def end_during_write(request):
        # The driver's input is closed, but its exit status can still be missing.
        process.kill()
        raise BrokenPipeError

    if moment == "at the request":
        requests = types.SimpleNamespace(closed=False, write=end_during_write)
        reusing.idle_driver = replace(reusing.idle_driver, requests=requests)
    else:
        process.kill()
        process.wait()

    # The workers can still hold the GPUs, so the job does not train, and neither does its retry.
    failure = f"driver of job job-0 did not confirm the release of its workers (exit status {-signal.SIGKILL};"
    for job_id in ("job-1", "job-2"):
        refused = ended(reusing, continuing_job(reusing, "job-0", job_id))
        assert refused.state == "failed" and failure in refused.error
    with pytest.raises(RuntimeError, match="did not confirm the release"):
        reusing.archive_scenario("s")
    assert scenario_save_root(reusing.root, "s").is_dir() and reusing.idle_driver is None
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0"]

    following = continuing_job(reusing, "job-0", "job-3")
    confirm_release(reusing.root, following, "driver of job job-0 did not confirm the release of its workers")
    # The checkpoint of the first job is still the start.
    restarted = new_service()
    try:
        status = ran(restarted, following)
    finally:
        restarted.close()
    assert status.state == "finished" and status.metrics["rollout_id"] == 1, status.error


@pytest.mark.unit
def test_a_signal_after_handoff_cannot_launch_another_driver(reusing):
    ended(reusing, sft_job(reusing))
    process = reusing.idle_driver.process

    def accept_then_die(request):
        # The write succeeds, but the process dies before it can acknowledge any work or release.
        process.kill()
        process.wait()
        return len(request)

    requests = types.SimpleNamespace(closed=False, write=accept_then_die)
    reusing.idle_driver = replace(reusing.idle_driver, requests=requests)
    failed = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
    assert failed.state == "failed" and f"exited with {-signal.SIGKILL}" in failed.error
    retry = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
    assert retry.state == "failed" and "did not confirm the release" in retry.error
    with pytest.raises(RuntimeError, match="did not confirm the release"):
        reusing.archive_scenario("s")
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("marker", "trainings", "state", "error"),
    [
        ("failing", ["train job-0", "train job-1"], "failed", "the training step failed"),
        ("hanging", ["train job-0", "train job-1"], "failed", "cancelled"),
        ("skipping", ["train job-0"], "finished", ""),
    ],
)
def test_a_continuing_job_that_ends_without_its_checkpoint_ends_its_driver_and_trains_once(
    reusing, marker, trainings, state, error
):
    ended(reusing, sft_job(reusing))
    job = continuing_job(reusing, "job-0", "job-1")
    reusing.job_directory("job-1").mkdir()
    (reusing.job_directory("job-1") / marker).touch()
    reusing.submit(job)
    if marker == "hanging":
        wait_until(lambda: driver_events(reusing)[-1][1] == "train job-1")
        reusing.cancel("job-1")
    wait_until(lambda: reusing.status("job-1").state != "running" and driver_events(reusing)[-1][1] == "close")

    status = reusing.status("job-1")
    assert status.state == state and error in (status.error or "") and not status.checkpoints
    events = driver_events(reusing)
    # The driver of both jobs closed, and no other one started.
    assert [event for _, event in events] == ["start", *trainings, "close"]
    assert len({process_id for process_id, _ in events}) == 1 and reusing.idle_driver is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("previous", "marker"),
    [
        # The job ends with its metrics and without a checkpoint.
        (None, "skipping"),
        ("job-0", "skipping"),
        # The job trained nothing, but the old workers can still hold the GPUs that a new driver needs.
        ("job-0", "lost-worker"),
    ],
)
def test_no_driver_starts_after_a_failed_release_until_an_operator_confirms_it(reusing, previous, marker):
    if previous is not None:
        ended(reusing, sft_job(reusing))

    def next_job(job_id: str) -> TrainingJob:
        return sft_job(reusing, job_id) if previous is None else continuing_job(reusing, previous, job_id)

    directory = reusing.job_directory("job-1")
    directory.mkdir()
    for name in (marker, "failing-close"):
        (directory / name).touch()
    failed = ended(reusing, next_job("job-1"))

    assert failed.state == "failed" and "the workers did not end" in failed.error
    assert f"exited with {RELEASE_FAILED_EXIT_STATUS};" in failed.error
    assert ("a training worker died" in failed.error) is (marker == "lost-worker")
    assert (directory / DRIVER_RESULT_FILE).exists() is (marker == "skipping")
    events = ["start", *([] if previous is None else ["train job-0"]), "close"]
    assert [event for _, event in driver_events(reusing)] == events

    # The failure stays for each retry, without the log of the driver, which can hold another scenario's samples.
    failure = "driver of job job-1 did not confirm the release of its workers"
    for job_id in ("job-2", "job-3"):
        refused = ended(reusing, next_job(job_id))
        assert refused.state == "failed" and failure in refused.error
        assert "the workers did not end" not in refused.error
    for _ in range(2):
        with pytest.raises(RuntimeError, match=failure):
            reusing.archive_scenario("s")
    with pytest.raises(RuntimeError, match=failure):
        reusing.close()
    assert scenario_save_root(reusing.root, "s").is_dir()
    assert [event for _, event in driver_events(reusing)] == events

    confirm_release(reusing.root, next_job("job-4"), failure)
    restarted = new_service()
    try:
        assert ran(restarted, next_job("job-4")).state == "finished"
    finally:
        restarted.close()
    assert [event for _, event in driver_events(reusing)] == [*events, "start", "train job-4", "close"]


#: The process of a training service on the save root of its first argument. It runs ``job-0`` with ``REUSABLE_DRIVER``
#: and, with a second argument ``job-1``, that job, which continues ``job-0``. Then it waits until a signal kills it.
SERVICE = """
import signal, sys
from dataclasses import replace
from pathlib import Path
import pytest
from tests.support import slime_driver
slime_driver.stub_slime_parser(Path(sys.argv[1]), pytest.MonkeyPatch())
component = slime_driver.new_service()
first = slime_driver.ran(component, slime_driver.sft_job(component))
if sys.argv[2:] == ["job-1"]:
    job = slime_driver.sft_job(component, "job-1", first.checkpoints[-1].path)
    slime_driver.ran(component, replace(job, previous_job_id="job-0"))
signal.pause()
"""


def kill_service_at(is_reached: Callable[[], bool], script: str, root: Path, *arguments: str) -> None:
    """Run the training service ``script`` on the save root ``root`` with ``arguments``, and kill its process once
    ``is_reached`` returns true. ``root`` also gets the temporary files, which a killed service cannot delete."""
    service = subprocess.Popen(
        [sys.executable, "-c", script, str(root), *arguments],
        cwd=Path(__file__).parents[2],
        env={**os.environ, "TMPDIR": str(root)},
    )

    def is_reached_alive() -> bool:
        assert service.poll() is None, "the service ended before the test killed it"
        return is_reached()

    try:
        # The new processes import the training stack first.
        wait_until(is_reached_alive, timeout_seconds=120)
    finally:
        service.kill()
        service.wait()


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["the driver starts", "the driver trains", "the driver is idle"])
def test_a_new_service_waits_until_the_driver_of_a_killed_one_released_its_workers(
    tmp_path, parsed, monkeypatch, caplog, moment
):
    # The driver ends only when the test lets it, so an archive has nothing to wait for.
    monkeypatch.setattr(slime_component, "ARCHIVE_WAIT_S", 0)
    directory, events = tmp_path / "reef-jobs" / "job-0", tmp_path / "driver-events"
    directory.mkdir(parents=True)
    held_start, hanging, held_close = (directory / name for name in ("held-start", "hanging", "held-close"))
    held_close.touch()
    if moment != "the driver is idle":
        hanging.touch()
    if moment == "the driver starts":
        held_start.touch()

    def is_training() -> bool:
        return events.exists() and "train job-0" in events.read_text()

    def is_reached() -> bool:
        if moment == "the driver starts":
            return (directory / "starting").exists()
        return is_training() if moment == "the driver trains" else (directory / RESULT_FILE).exists()

    kill_service_at(is_reached, SERVICE, tmp_path)
    component = new_service()
    save_root = scenario_save_root(component.root, "s")
    try:
        if moment == "the driver is idle":
            job_id = "job-1"
            component.submit(continuing_job(component, "job-0", job_id))
        else:
            # The killed service left the job unfinished, so the new one resumes it.
            job_id = "job-0"
        component.start_jobs()
        wait_until(lambda: f"job {job_id} waits" in caplog.text)
        with pytest.raises(ItemDeferredError, match="another training service still runs"):
            component.archive_scenario("s")

        if moment != "the driver is idle":
            # A driver that was starting takes its workers now, after the service ended. An operator then stops it.
            held_start.unlink(missing_ok=True)
            wait_until(is_training)
            os.kill(int(driver_events(component)[0][0]), signal.SIGTERM)
        # The end of its input stops an idle driver. The release began, and the driver still has the workers.
        wait_until(lambda: driver_events(component)[-1][1] == "closing")
        with pytest.raises(ItemDeferredError, match="another training service still runs"):
            component.archive_scenario("s")
        assert save_root.is_dir()
        assert [event for _, event in driver_events(component)] == ["start", "train job-0", "closing"]

        hanging.unlink(missing_ok=True)
        held_close.unlink()
        wait_until(lambda: component.status(job_id).state != "running")
        assert component.status(job_id).state == "finished", component.status(job_id).error
        released = ["start", "train job-0", "closing", "close"]
        assert [event for _, event in driver_events(component)] == [*released, "start", f"train {job_id}"]
        component.archive_scenario("s")
        assert not save_root.exists()
    finally:
        for marker in (held_start, hanging, held_close):
            marker.unlink(missing_ok=True)
        component.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("job_id", "trained"),
    [("job-0", ["start", "train job-0"]), ("job-1", ["start", "train job-0", "train job-1"])],
)
def test_a_checkpoint_that_the_driver_of_a_killed_service_saves_later_belongs_to_the_resumed_job(
    tmp_path, parsed, caplog, job_id, trained
):
    component = new_service()
    directory, events = component.job_directory(job_id), component.root / "driver-events"
    directory.mkdir()
    hanging = directory / "hanging"
    hanging.touch()
    try:
        # One driver trains both jobs, so it still has the lock while it trains the second one.
        kill_service_at(lambda: events.exists() and f"train {job_id}" in events.read_text(), SERVICE, tmp_path, job_id)
        component.start_jobs()
        wait_until(lambda: f"job {job_id} waits" in caplog.text)
        # The user guide quotes this part of the message.
        assert "the Slime driver of an earlier component still trains it" in caplog.text
        assert [event for _, event in driver_events(component)] == trained
        assert not component.status(job_id).checkpoints

        # The first driver finishes the job. The driver of the resumed job then saves no checkpoint of its own.
        (directory / "skipping").touch()
        hanging.unlink()
        wait_until(lambda: component.status(job_id).state != "running")
        status = component.status(job_id)
        assert status.state == "finished" and status.metrics["driver_started"] == 1, status.error
        assert [Path(checkpoint.path).name for checkpoint in status.checkpoints] == [f"rollout_{job_id[-1]}"]
        # The second driver started only after the first one released its workers.
        assert [event for _, event in driver_events(component)] == [*trained, "close", "start"]
    finally:
        hanging.unlink(missing_ok=True)
        component.close()


def lose_service(component: SlimeTrainingComponent) -> subprocess.Popen[bytes]:
    """Close what the kernel closes when the process of ``component`` ends: the input of its idle driver, and its own
    descriptor of the lock. Return the driver, which the component no longer knows."""
    idle = component.idle_driver
    idle.requests.close()
    component.idle_driver = None
    component.drop_driver_lock()
    return idle.process


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["failed release", "SIGKILL"])
def test_a_waiting_service_trains_nothing_after_a_driver_that_did_not_release_its_workers(stepped, caplog, ending):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    held_close = stepped.job_directory("job-0") / "held-close"
    held_close.touch()
    (stepped.job_directory("job-0") / "failing-close").touch()
    orphan = lose_service(stepped)

    waiting = new_service()
    waiting.start_jobs()
    failure = "driver of job job-0 did not confirm the release of its workers"
    try:
        waiting.submit(continuing_job(waiting, "job-0", "job-1"))
        wait_until(lambda: "job job-1 waits" in caplog.text and driver_events(waiting)[-1][1] == "closing")
        if ending == "SIGKILL":
            orphan.kill()
        else:
            held_close.unlink()
        wait_until(lambda: waiting.status("job-1").state != "running")
        refused = waiting.status("job-1")
        assert refused.state == "failed" and failure in refused.error
        with pytest.raises(RuntimeError, match=failure) as raised:
            waiting.archive_scenario("s")
        # No wait ends this failure, so the archive must not wait in the queue.
        assert not isinstance(raised.value, ItemDeferredError)
        with pytest.raises(RuntimeError, match=failure):
            waiting.close()
    finally:
        held_close.unlink(missing_ok=True)
        orphan.wait()
        waiting.release_failure = None
        waiting.close()
    events = ["start", "train job-0", "closing", *([] if ending == "SIGKILL" else ["close"])]
    assert [event for _, event in driver_events(stepped)] == events

    # A service that starts after the end of the driver finds only its record.
    following = continuing_job(stepped, "job-0", "job-2")
    confirm_release(stepped.root, following, failure)
    restarted = new_service()
    try:
        assert ran(restarted, following).state == "finished"
    finally:
        restarted.close()


@pytest.mark.unit
def test_a_cancel_ends_a_waiting_job_and_a_close_leaves_it_to_resume(stepped, caplog):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    held_close = stepped.job_directory("job-0") / "held-close"
    held_close.touch()
    orphan = lose_service(stepped)

    waiting = new_service()
    waiting.start_jobs()
    try:
        waiting.submit(continuing_job(waiting, "job-0", "job-1"))
        wait_until(lambda: "job job-1 waits" in caplog.text)
        waiting.cancel("job-1")
        # The job thread leaves the cancelled job and goes on to the next one.
        waiting.submit(continuing_job(waiting, "job-0", "job-2"))
        wait_until(lambda: "job job-2 waits" in caplog.text and driver_events(stepped)[-1][1] == "closing")
        waiting.close()
        assert orphan.poll() is None and waiting.driver_lock is None and waiting.driver_request is None
    finally:
        held_close.unlink()
        orphan.wait()
        waiting.close()
    assert waiting.status("job-1").error == "cancelled" and waiting.status("job-2").state == "running"

    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-2").state != "running")
    finally:
        restarted.close()
    assert restarted.status("job-2").state == "finished", restarted.status("job-2").error
    events = ["start", "train job-0", "closing", "close", "start", "train job-2", "close"]
    assert [event for _, event in driver_events(stepped)] == events


@pytest.mark.unit
def test_a_waiting_job_that_is_cancelled_just_before_the_lock_is_free_starts_no_driver(stepped, monkeypatch):
    lock = slime_component.locked_file(stepped.root / DRIVER_LOCK_FILE)

    def cancel_then_release(seconds):
        stepped.cancel("job-0")
        os.close(lock)

    with monkeypatch.context() as patch:
        # Between two looks at the lock, the component sleeps.
        patch.setattr(slime_component, "time", types.SimpleNamespace(sleep=cancel_then_release))
        cancelled = ran(stepped, sft_job(stepped))
    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    assert not (stepped.job_directory("job-0") / DRIVER_LOG).exists()
    assert stepped.driver_lock is None and stepped.driver_request is None


def stop_at(
    component: SlimeTrainingComponent, monkeypatch: pytest.MonkeyPatch, step: str, stop: Callable[[], None]
) -> None:
    """Let ``component`` call ``stop`` in each job: before ``run``, when ``run_job`` already looked for a cancel, or
    after another method ``step``."""
    call = getattr(component, step)

    def call_and_stop(*arguments):
        if step == "run":
            stop()
            return call(*arguments)
        result = call(*arguments)
        stop()
        return result

    monkeypatch.setattr(component, step, call_and_stop)


@pytest.mark.unit
@pytest.mark.parametrize("step", ["run", "prepare_driver_files", "take_driver_lock", "wait_for_archive"])
def test_a_job_that_is_cancelled_before_it_has_a_driver_writes_nothing_and_keeps_no_lock(stepped, monkeypatch, step):
    prepare_driver_files, prepared = stepped.prepare_driver_files, []

    def record_then_prepare(job):
        prepared.append(job.job_id)
        return prepare_driver_files(job)

    monkeypatch.setattr(stepped, "prepare_driver_files", record_then_prepare)
    stop_at(stepped, monkeypatch, step, lambda: stepped.cancel("job-0"))
    cancelled = ran(stepped, sft_job(stepped))
    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    # A job that already stopped downloads no model.
    assert prepared == ([] if step == "run" else ["job-0"])
    assert not (stepped.job_directory("job-0") / DRIVER_LOG).exists()
    assert not scenario_save_root(stepped.root, "s").exists() and not (stepped.root / "driver-events").exists()
    assert stepped.driver_lock is None and stepped.driver_request is None
    assert not is_driver_lock_taken(stepped.root) and not is_lock_taken(stepped.root / DRIVER_REQUEST_FILE)


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["cancel", "close"])
@pytest.mark.parametrize(
    ("step", "scenario", "is_launched"),
    [
        # A job of another scenario would replace the idle driver, and a job of its scenario would train in it.
        ("run", "other", False),
        ("prepare_driver_files", "other", False),
        ("write_driver_files", "s", False),
        ("continued_driver", "other", False),
        ("write_driver_files", "other", False),
        # The process of the new driver runs, and it has no workers yet.
        ("take_driver_lock", "other", True),
        ("wait_for_archive", "other", True),
        ("check_launch", "other", True),
        # Only this step takes the idle driver.
        ("stop_idle_driver", "other", True),
    ],
)
def test_a_job_that_stops_before_it_has_a_driver_starts_none(
    reusing, monkeypatch, step, scenario, is_launched, ending
):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    job = continuing_job(reusing, "job-0", "job-1")
    if scenario == "other":
        job = replace(sft_job(reusing, "job-1"), scenario=scenario)
    driver_command, launched = reusing.driver_command, []
    closes: list[threading.Thread] = []

    def record_launch(directory):
        # A driver that a stop ends during its imports leaves no event.
        launched.append(directory.name)
        return driver_command(directory)

    def stop() -> None:
        if ending == "cancel":
            reusing.cancel("job-1")
        elif not closes:
            # The close waits for the job thread, which runs this function.
            close = threading.Thread(target=reusing.close)
            close.start()
            closes.append(close)
            wait_until(lambda: reusing.closed)

    monkeypatch.setattr(reusing, "driver_command", record_launch)
    stop_at(reusing, monkeypatch, step, stop)
    reusing.submit(job)
    if ending == "cancel":
        wait_until(lambda: reusing.status("job-1").state != "running")
        following = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert following.state == "finished" and reusing.status("job-1").error == "cancelled", following.error
        events = ["close", "start", "train job-2"] if step == "stop_idle_driver" else ["train job-2"]
    else:
        wait_until(lambda: bool(closes))
        closes[0].join()
        assert reusing.status("job-1").state == "running" and not is_driver_lock_taken(reusing.root)
        events = ["close"]
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", *events]
    assert launched == [*(["job-1"] if is_launched else []), *(["job-2"] if "start" in events else [])]
    # The job writes to its save root only after the last wait.
    assert scenario_save_root(reusing.root, "other").exists() is (step in ("check_launch", "stop_idle_driver"))


@pytest.mark.unit
@pytest.mark.parametrize("is_local", [True, False], ids=["same service", "another service"])
@pytest.mark.parametrize(
    ("moment", "error"),
    [
        ("the files cannot be written", "no space left on device"),
        ("a cancel after the files", "cancelled"),
        ("the process cannot be launched", "FileNotFoundError"),
        ("the process fails during its imports", "a library is missing"),
        ("a cancel during the imports", "cancelled"),
        ("a cancel once the process is ready", "cancelled"),
    ],
)
def test_a_job_whose_driver_does_not_start_keeps_the_idle_one(reusing, monkeypatch, moment, error, is_local):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    idle, service = reusing.idle_driver, reusing if is_local else new_service()
    directory = service.job_directory("job-1")
    directory.mkdir()
    is_ready = slime_component.StandbyDriver.is_ready

    def cancel() -> None:
        service.cancel("job-1")

    def refuse_files(job, directory, files):
        raise OSError("no space left on device")

    def cancel_once_ready(standby, timeout_s):
        if not is_ready(standby, timeout_s):
            return False
        cancel()
        return True

    try:
        with monkeypatch.context() as patch:
            if moment == "the files cannot be written":
                patch.setattr(service, "write_driver_files", refuse_files)
            elif moment == "a cancel after the files":
                stop_at(service, patch, "write_driver_files", cancel)
            elif moment == "the process cannot be launched":
                # The operating system refuses the launch, as with a wrong REEF_PYTHON.
                patch.setattr(service, "driver_command", lambda directory: [str(directory / "missing-python")])
            elif moment == "the process fails during its imports":
                (directory / "failing-import").touch()
            elif moment == "a cancel during the imports":
                (directory / "held-import").touch()
            else:
                patch.setattr(slime_component.StandbyDriver, "is_ready", cancel_once_ready)
            service.start_jobs()
            service.submit(replace(sft_job(service, "job-1"), scenario="other"))
            if moment == "a cancel during the imports":
                wait_until((directory / "importing").exists)
                cancel()
            # A cancelled job has its result before its run ends.
            wait_until(lambda: service.status("job-1").state != "running" and service.reusable_job is None)
        status = service.status("job-1")
        assert status.state == "failed" and error in status.error
        # The failed job left no request, and the driver trains on with the state that only its workers have.
        reusing.hand_over_idle_driver()
        assert reusing.idle_driver is idle and idle.process.poll() is None
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        if not is_local:
            service.close()
    process_id = str(idle.process.pid)
    assert driver_events(reusing) == [(process_id, event) for event in ("start", "train job-0", "train job-2")]
    # Another driver could train the job or its scenario meanwhile, so the job wrote nothing of theirs.
    assert not list(directory.glob("driver*")) and not scenario_save_root(reusing.root, "other").exists()


@pytest.mark.unit
@pytest.mark.parametrize("is_local", [True, False], ids=["same service", "another service"])
def test_an_idle_driver_stops_only_once_the_process_of_the_next_driver_is_ready(reusing, is_local):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    idle, service, trained = reusing.idle_driver, reusing if is_local else new_service(), ["start", "train job-0"]
    service.start_jobs()
    directory = service.job_directory("job-1")
    held_import = directory / "held-import"
    directory.mkdir()
    held_import.touch()
    try:
        service.submit(replace(sft_job(service, "job-1"), scenario="other"))
        wait_until((directory / "importing").exists)
        reusing.hand_over_idle_driver()
        assert reusing.idle_driver is idle and idle.process.poll() is None
        if not is_local:
            # The first service still trains on the workers.
            reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
            assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
            trained.append("train job-2")
        assert [event for _, event in driver_events(reusing)] == trained

        held_import.unlink()
        wait_until(lambda: service.status("job-1").state != "running")
        status = service.status("job-1")
        assert status.state == "finished" and status.metrics["driver_started"] == 1, status.error
        assert [event for _, event in driver_events(reusing)] == [*trained, "close", "start", "train job-1"]
        # The job's log also has what the process wrote before its start.
        log = (directory / DRIVER_LOG).read_text()
        assert 0 <= log.find("the imports ended") < log.find("training job-1")
        assert not list(directory.glob("driver-files-*"))
    finally:
        held_import.unlink(missing_ok=True)
        if not is_local:
            service.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("the storage is full", "no space for the next checkpoint"),
        ("another service trained the scenario", "only before the first saved rollout"),
    ],
)
def test_a_job_that_its_driver_would_refuse_keeps_the_idle_driver(reusing, monkeypatch, change, error):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    megatron = scenario_save_root(reusing.root, "other") / "megatron"

    def refuse_storage(args, retention, jobs_root=None, reconcile=False):
        raise RuntimeError("no space for the next checkpoint")

    def save_rollout() -> None:
        megatron.mkdir(parents=True)
        (megatron / "latest_checkpointed_iteration.txt").write_text("0")

    with monkeypatch.context() as patch:
        if change == "the storage is full":
            patch.setattr(slime_component, "prepare_checkpoint_storage", refuse_storage)
        else:
            stop_at(reusing, patch, "prepare_driver_files", save_rollout)
        refused = ended(reusing, replace(sft_job(reusing, "job-1"), scenario="other"))
    assert refused.state == "failed" and error in refused.error and refused.metrics == {"trained_steps": 0}
    reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
    assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-2"]


#: The process of a training service on the save root of its first argument. It runs ``job-1`` of the scenario
#: ``other``, which needs a driver of its own.
TAKING_SERVICE = """
import sys
from dataclasses import replace
from pathlib import Path
import pytest
from tests.support import slime_driver
slime_driver.stub_slime_parser(Path(sys.argv[1]), pytest.MonkeyPatch())
component = slime_driver.new_service()
slime_driver.ran(component, replace(slime_driver.sft_job(component, "job-1"), scenario="other"))
"""


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["during the imports", "while the ready process waits for the lock"])
def test_a_service_that_is_killed_before_its_driver_starts_leaves_no_process_and_no_request(reusing, moment):
    directory, request = reusing.job_directory("job-1"), reusing.root / DRIVER_REQUEST_FILE
    held_import, hanging = directory / "held-import", reusing.job_directory("job-0") / "hanging"
    directory.mkdir()
    hanging.parent.mkdir()
    try:
        if moment == "during the imports":
            held_import.touch()
            assert ended(reusing, sft_job(reusing)).state == "finished"
            kill_service_at((directory / "importing").exists, TAKING_SERVICE, reusing.root)
        else:
            # The first service keeps the lock while its job trains, and no thread of it looks for requests yet.
            hanging.touch()
            reusing.submit(sft_job(reusing))
            wait_until((hanging.parent / ROLLOUT_FILE).exists)
            kill_service_at(lambda: is_lock_taken(request), TAKING_SERVICE, reusing.root)
        held_import.unlink(missing_ok=True)
        # The process sees the end of its service, and ends without a start.
        wait_until((directory / "ended").exists)
        hanging.unlink(missing_ok=True)
        wait_until(lambda: reusing.status("job-0").state != "running")
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        held_import.unlink(missing_ok=True)
        hanging.unlink(missing_ok=True)
    trained = ["start", "train job-0", "train job-2"]
    assert [event for _, event in driver_events(reusing)] == trained
    assert not any((directory / name).exists() for name in (DRIVER_FILE, DRIVER_LOG))
    assert not scenario_save_root(reusing.root, "other").exists()

    # The next start of that service resumes the job, which now takes the idle driver.
    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-1").state != "running")
        assert restarted.status("job-1").state == "finished", restarted.status("job-1").error
    finally:
        restarted.close()
    assert [event for _, event in driver_events(reusing)] == [*trained, "close", "start", "train job-1", "close"]


@pytest.mark.unit
def test_a_process_that_a_driver_left_does_not_keep_the_lock_of_the_drivers(stepped):
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "leaving-child").touch()
    assert ran(stepped, sft_job(stepped)).state == "finished"
    [child] = [int(event.removeprefix("child ")) for _, event in driver_events(stepped) if event.startswith("child ")]
    try:
        # The archive stops the driver, and then it needs the lock.
        stepped.archive_scenario("s")
        os.kill(child, 0)
    finally:
        os.kill(child, signal.SIGKILL)
    assert not scenario_save_root(stepped.root, "s").exists() and stepped.driver_lock is None


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["while the driver is idle", "while the job trains"])
def test_a_service_hands_its_idle_driver_over_to_the_job_of_another_one(reusing, caplog, moment):
    events, hanging = reusing.root / "driver-events", reusing.job_directory("job-0") / "hanging"
    hanging.parent.mkdir()
    if moment == "while the job trains":
        hanging.touch()
    other = new_service()
    other.start_jobs()
    try:
        reusing.submit(sft_job(reusing))
        wait_until(lambda: events.exists() and "train job-0" in events.read_text())
        if moment == "while the driver is idle":
            wait_until(lambda: reusing.status("job-0").state != "running")
        # A job of another scenario, which cannot train on the workers of the first service.
        other.submit(replace(sft_job(other, "job-1"), scenario="other"))
        if moment == "while the job trains":
            wait_until(lambda: "job job-1 waits" in caplog.text)
            # The first service can see the request from here on, and its driver trains on.
            reusing.hand_over_idle_driver()
            assert reusing.status("job-0").state == "running"
            assert [event for _, event in driver_events(reusing)] == ["start", "train job-0"]
            hanging.unlink()
        wait_until(lambda: other.status("job-1").state != "running")
        first, second = reusing.status("job-0"), other.status("job-1")
        assert (first.state, second.state) == ("finished", "finished"), (first.error, second.error)
        assert len(first.checkpoints) == 1 and reusing.idle_driver is None

        # The first service gets the lock back in the same way. Then no service waits, and it keeps its driver.
        assert ended(reusing, continuing_job(reusing, "job-0", "job-2")).state == "finished"
        reused = ended(reusing, continuing_job(reusing, "job-2", "job-3"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        hanging.unlink(missing_ok=True)
        other.close()
    trained = [["train job-0"], ["train job-1"], ["train job-2", "train job-3"]]
    expected = [event for trainings in trained for event in ("start", *trainings, "close")]
    # The last driver is still idle.
    assert [event for _, event in driver_events(reusing)] == expected[:-1]


def take_request(component: SlimeTrainingComponent) -> int:
    """Take the lock of ``DRIVER_REQUEST_FILE`` as another service on the save root of ``component`` does for its job
    ``waiting``, which has no result. The caller closes the descriptor."""
    request = slime_component.locked_file(component.root / DRIVER_REQUEST_FILE)
    assert request is not None
    os.write(request, b"waiting")
    return request


@pytest.mark.unit
def test_a_started_job_keeps_the_idle_driver_and_its_end_hands_the_driver_over(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    write_driver_files, requests = stepped.write_driver_files, []

    def wait_then_write(job, directory, files):
        # Another service starts to wait after this job was ready and before the job took the idle driver.
        with stepped.idle_driver_lock:
            requests.append(take_request(stepped))
        stepped.hand_over_idle_driver()
        write_driver_files(job, directory, files)

    monkeypatch.setattr(stepped, "write_driver_files", wait_then_write)
    try:
        status = ran(stepped, continuing_job(stepped, "job-0", "job-1"))
        assert status.state == "finished" and "driver_started" not in status.metrics, status.error
        # The next job of this service cannot come first.
        assert stepped.idle_driver is None and stepped.driver_lock is None
    finally:
        for request in requests:
            os.close(request)
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "train job-1", "close"]


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["cancel", "close"])
def test_a_job_that_no_longer_waits_takes_no_driver_from_another_service(reusing, caplog, ending):
    events, hanging = reusing.root / "driver-events", reusing.job_directory("job-0") / "hanging"
    hanging.parent.mkdir()
    hanging.touch()
    other = new_service()
    other.start_jobs()
    try:
        reusing.submit(sft_job(reusing))
        wait_until(lambda: events.exists() and "train job-0" in events.read_text())
        other.submit(replace(sft_job(other, "job-1"), scenario="other"))
        wait_until(lambda: "job job-1 waits" in caplog.text)
        assert other.driver_request is not None
        if ending == "cancel":
            other.cancel("job-1")
        else:
            other.close()
        wait_until(lambda: other.driver_request is None)
        hanging.unlink()
        wait_until(lambda: reusing.status("job-0").state != "running")
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        hanging.unlink(missing_ok=True)
        other.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-2"]
    # The thread that looks for requests ends with the idle driver.
    reusing.close()
    wait_until(lambda: not reusing.is_idle_driver_watched)


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["as soon as it has the request", "while it waits"])
def test_a_cancel_withdraws_the_request_before_its_service_looks_again(reusing, monkeypatch, moment):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    idle, other, request = reusing.idle_driver, new_service(), reusing.root / DRIVER_REQUEST_FILE
    take_driver_lock, can_look_again, kept = other.take_driver_lock, threading.Event(), []

    def cancel_then_hand_over() -> None:
        other.cancel("job-1")
        reusing.hand_over_idle_driver()
        # The other service did not look at its job yet, so it still has the lock of its request.
        assert other.driver_request is not None
        kept.append(reusing.idle_driver is idle and idle.process.poll() is None)

    def take_then_cancel(lock_file):
        lock = take_driver_lock(lock_file)
        # The first service can have the lock of the request for a moment, when it looks for one.
        if other.driver_request is not None:
            with reusing.idle_driver_lock:
                cancel_then_hand_over()
        return lock

    def hold_look(seconds):
        if threading.current_thread() is other.job_thread:
            assert can_look_again.wait(timeout=60)
        else:
            time.sleep(seconds)

    try:
        with monkeypatch.context() as patch:
            other.start_jobs()
            if moment == "as soon as it has the request":
                patch.setattr(other, "take_driver_lock", take_then_cancel)
                other.submit(replace(sft_job(other, "job-1"), scenario="other"))
            else:
                patch.setattr(
                    slime_component, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=hold_look)
                )
                # The thread of the first service that looks for requests needs this lock.
                with reusing.idle_driver_lock:
                    other.submit(replace(sft_job(other, "job-1"), scenario="other"))
                    wait_until(lambda: request.read_text() == "job-1")
                    cancel_then_hand_over()
                can_look_again.set()
            wait_until(lambda: bool(kept) and other.reusable_job is None)
        assert kept == [True] and other.status("job-1").error == "cancelled"
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        can_look_again.set()
        other.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-2"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure",
    [
        "the job cannot be prepared",
        "the files cannot be written",
        "the process cannot be launched",
        "the process fails during its imports",
        "the process ends while it waits",
        # The second service only waits. The end of the job is also the end of its request.
        "none",
    ],
)
def test_a_service_without_a_driver_leaves_the_job_to_the_one_that_trains_it(reusing, monkeypatch, caplog, failure):
    directory, other = reusing.job_directory("job-0"), new_service()
    take_driver_lock, wait_for_driver_lock = other.take_driver_lock, other.wait_for_driver_lock
    hanging = directory / "hanging"
    directory.mkdir()
    hanging.touch()

    def refuse(*arguments):
        raise OSError("no space left on device")

    def wait_without_process(job, directory, standby):
        def take_then_end(lock_file):
            lock = take_driver_lock(lock_file)
            assert other.driver_request is not None
            standby.process.kill()
            return lock

        monkeypatch.setattr(other, "take_driver_lock", take_then_end)
        return wait_for_driver_lock(job, directory, standby)

    try:
        reusing.submit(sft_job(reusing))
        wait_until((directory / ROLLOUT_FILE).exists)
        if failure == "the job cannot be prepared":
            monkeypatch.setattr(other, "prepare_driver_files", refuse)
        elif failure == "the files cannot be written":
            monkeypatch.setattr(other, "write_driver_files", refuse)
        elif failure == "the process cannot be launched":
            monkeypatch.setattr(other, "driver_command", lambda directory: [str(directory / "missing-python")])
        elif failure == "the process fails during its imports":
            (directory / "failing-import").touch()
        elif failure == "the process ends while it waits":
            monkeypatch.setattr(other, "wait_for_driver_lock", wait_without_process)
        # The second service finds the unfinished job of the first one.
        other.start_jobs()
        logged = "job job-0 waits" if failure == "none" else "job job-0 cannot be prepared or launched"
        wait_until(lambda: logged in caplog.text)
        # A result of the second service would cancel the job in the first one.
        assert reusing.status("job-0").state == "running" and (other.driver_request is None) is (failure != "none")
        hanging.unlink()
        wait_until(lambda: reusing.status("job-0").state != "running" and other.reusable_job is None)
        status = reusing.status("job-0")
        assert status.state == "finished" and len(status.checkpoints) == 1, status.error
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        hanging.unlink(missing_ok=True)
        other.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-1"]


@pytest.mark.unit
def test_a_failed_launch_leaves_the_job_to_the_idle_driver_that_accepted_it(stepped, monkeypatch, caplog):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    directory, other = stepped.job_directory("job-1"), new_service()
    held_start = directory / "held-start"
    directory.mkdir()
    held_start.touch()
    monkeypatch.setattr(other, "driver_command", lambda directory: [str(directory / "missing-python")])
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            training = pool.submit(ran, stepped, continuing_job(stepped, "job-0", "job-1"))
            # The driver accepted the job, and did not write its own record of it yet.
            wait_until((directory / "starting").exists)
            other.start_jobs()
            wait_until(lambda: "job job-1 cannot be prepared or launched" in caplog.text)
            assert stepped.status("job-1").state == "running"
            held_start.unlink()
            status = training.result()
        finally:
            held_start.unlink(missing_ok=True)
            other.close()
    assert status.state == "finished" and len(status.checkpoints) == 1, status.error
    assert "driver_started" not in status.metrics
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "train job-1"]


@pytest.mark.unit
def test_an_idle_driver_gets_no_job_whose_failure_another_service_records(stepped, monkeypatch, caplog):
    caplog.set_level("INFO", logger=slime_component.logger.name)
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, other, trainings = stepped.idle_driver, new_service(), []
    monkeypatch.setattr(other, "driver_command", lambda directory: [str(directory / "missing-python")])
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:

            def train_then_write(path, value):
                if path.name == RESULT_FILE and not trainings:
                    # The other service decided that the job failed. It asks for no driver meanwhile.
                    stepped.hand_over_idle_driver()
                    assert stepped.idle_driver is idle
                    trainings.append(pool.submit(stepped.run_job, "job-1"))
                    wait_until(lambda: "job job-1 waits for an archive or a failed job" in caplog.text)
                write_json(path, value)

            patch.setattr(local_jobs, "write_json", train_then_write)
            failed = ran(other, continuing_job(stepped, "job-0", "job-1"))
            for training in trainings:
                training.result()
        assert failed.state == "failed" and "FileNotFoundError" in failed.error
        assert len(trainings) == 1 and stepped.idle_driver is idle
        reused = ran(stepped, continuing_job(stepped, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        other.close()
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "train job-2"]


@pytest.mark.unit
def test_an_idle_driver_that_ended_before_its_next_job_leaves_no_record(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, record, synced = stepped.idle_driver.process, stepped.root / UNRELEASED_DRIVER_FILE, []
    process.terminate()
    process.wait()
    monkeypatch.setattr(slime_component, "fsync_dir", lambda path: synced.append((path, record.exists())))
    # No new driver starts for the job, which could replace the record.
    stop_at(stepped, monkeypatch, "continued_driver", lambda: stepped.cancel("job-1"))
    assert ran(stepped, continuing_job(stepped, "job-0", "job-1")).error == "cancelled"
    # The sync comes after the removal, so a crash of the host cannot bring the record back.
    assert synced == [(stepped.root, False)] and not record.exists() and stepped.release_failure is None
    following = ran(stepped, continuing_job(stepped, "job-0", "job-2"))
    assert following.state == "finished" and following.metrics["driver_started"] == 1, following.error
    # This driver removes its own record, so the component has nothing to sync.
    stepped.stop_idle_driver()
    assert len(synced) == 1 and not record.exists()


@pytest.mark.unit
def test_no_driver_starts_before_the_failure_of_a_launch_is_recorded(stepped, monkeypatch):
    taken = []

    def look_then_write(path, value):
        if path.name == RESULT_FILE:
            taken.append(is_driver_lock_taken(stepped.root))
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(local_jobs, "write_json", look_then_write)
        patch.setattr(stepped, "driver_command", lambda directory: [str(directory / "missing-python")])
        failed = ran(stepped, sft_job(stepped))
    assert failed.state == "failed" and "FileNotFoundError" in failed.error
    # Another service that could train the job since would take the result as a cancel.
    assert taken == [True] and stepped.driver_lock is None and not is_driver_lock_taken(stepped.root)
    assert ran(stepped, sft_job(stepped, "job-1")).state == "finished"


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["while the driver starts", "while the job trains", "while the driver is idle"])
def test_an_archive_leaves_the_driver_of_another_scenario_to_its_service(reusing, monkeypatch, moment):
    # The other service trained the scenario once. Its driver then trains a scenario that stays.
    assert ended(reusing, replace(sft_job(reusing), scenario="other")).state == "finished"
    directory, save_root = reusing.job_directory("job-1"), scenario_save_root(reusing.root, "other")
    held_start, hanging = directory / "held-start", directory / "hanging"
    directory.mkdir()
    (held_start if moment == "while the driver starts" else hanging).touch()
    archiving, archiving_thread, waits = new_service(), threading.get_ident(), []

    def start_driver(seconds):
        if threading.get_ident() != archiving_thread:
            time.sleep(seconds)
            return
        # Nothing tells yet which scenario the driver trains, so the archive waits. It asks no service for its driver.
        waits.append(seconds)
        assert save_root.is_dir() and not is_lock_taken(reusing.root / DRIVER_REQUEST_FILE)
        held_start.unlink()
        wait_until(lambda: driver_events(reusing)[-1][1] == "train job-1")

    try:
        reusing.submit(sft_job(reusing, "job-1"))
        if moment == "while the driver starts":
            wait_until((directory / "starting").exists)
        else:
            wait_until(lambda: driver_events(reusing)[-1][1] == "train job-1")
        if moment == "while the driver is idle":
            hanging.unlink()
            wait_until(lambda: reusing.status("job-1").state != "running")
        with monkeypatch.context() as patch:
            patch.setattr(slime_component, "ARCHIVE_WAIT_S", 60)
            patch.setattr(slime_component, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=start_driver))
            archiving.archive_scenario("other")
        assert len(waits) == (1 if moment == "while the driver starts" else 0) and not save_root.exists()
        assert archiving.driver_lock is None and archiving.driver_request is None

        hanging.unlink(missing_ok=True)
        wait_until(lambda: reusing.status("job-1").state != "running")
        # The driver keeps the optimizer state, which can be only in its memory.
        reused = ended(reusing, continuing_job(reusing, "job-1", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        held_start.unlink(missing_ok=True)
        hanging.unlink(missing_ok=True)
        archiving.close()
    events = ["start", "train job-0", "close", "start", "train job-1", "train job-2"]
    assert [event for _, event in driver_events(reusing)] == events


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["while the job trains", "while the driver is idle"])
def test_an_archive_moves_a_scenario_once_another_service_stopped_its_idle_driver(reusing, monkeypatch, moment):
    monkeypatch.setattr(slime_component, "ARCHIVE_WAIT_S", 60)
    directory, save_root = reusing.job_directory("job-0"), scenario_save_root(reusing.root, "s")
    events, hanging, held_close = reusing.root / "driver-events", directory / "hanging", directory / "held-close"
    directory.mkdir()
    held_close.touch()
    if moment == "while the job trains":
        hanging.touch()
    archiving, scenario_lock = new_service(), slime_component.scenario_lock_file(reusing.root, "s")
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            reusing.submit(sft_job(reusing))
            wait_until(lambda: events.exists() and "train job-0" in events.read_text())
            if moment == "while the driver is idle":
                wait_until(lambda: reusing.status("job-0").state != "running")
            archive = pool.submit(archiving.archive_scenario, "s")
            if moment == "while the job trains":
                wait_until(lambda: is_lock_taken(scenario_lock))
                # The archive interrupts no job, and the end of the job stops the driver.
                reusing.hand_over_idle_driver()
                assert reusing.status("job-0").state == "running" and save_root.is_dir()
                hanging.unlink()
            wait_until(lambda: driver_events(reusing)[-1][1] == "closing")
            # The driver still runs, so it can still write.
            assert save_root.is_dir() and not archive.done()
            held_close.unlink()
            archive.result()
        finally:
            hanging.unlink(missing_ok=True)
            held_close.unlink(missing_ok=True)
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "closing", "close"]
    assert reusing.status("job-0").state == "finished" and reusing.idle_driver is None
    # An archive that comes second has nothing to move, and no call left a lock.
    for service in (reusing, archiving):
        service.archive_scenario("s")
    assert not save_root.exists() and len(list((reusing.root / ARCHIVED_SCENARIO_ROOTS).iterdir())) == 1
    assert not is_driver_lock_taken(reusing.root) and not is_lock_taken(scenario_lock)
    archiving.close()


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["the archive ends", "the job is cancelled"])
def test_a_job_writes_nothing_while_another_service_archives_its_scenario(stepped, monkeypatch, ending):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    save_root, job_thread = scenario_save_root(stepped.root, "other"), threading.get_ident()
    # The archive of the other service began while the driver of the scenario "s" was idle.
    archives = [slime_component.locked_file(slime_component.scenario_lock_file(stepped.root, "other"))]

    def end_wait(seconds):
        if threading.get_ident() != job_thread or not archives:
            time.sleep(seconds)
            return
        assert not save_root.exists()
        if ending == "the job is cancelled":
            stepped.cancel("job-1")
        else:
            os.close(archives.pop())

    try:
        with monkeypatch.context() as patch:
            patch.setattr(slime_component, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=end_wait))
            status = ran(stepped, replace(sft_job(stepped, "job-1"), scenario="other"))
    finally:
        is_waiting_over = not archives
        for archive in archives:
            os.close(archive)
    if ending == "the job is cancelled":
        # The job never needed the workers of the idle driver.
        assert status.error == "cancelled" and not save_root.exists()
        assert stepped.idle_driver.job.job_id == "job-0"
    else:
        assert status.state == "finished" and is_waiting_over and save_root.is_dir(), status.error


@pytest.mark.unit
@pytest.mark.parametrize("record", ["missing", "unreadable", "of an unknown job"])
def test_an_archive_moves_nothing_while_a_driver_of_an_unknown_scenario_runs(stepped, monkeypatch, record):
    monkeypatch.setattr(slime_component, "ARCHIVE_WAIT_S", 0)
    save_root, path = scenario_save_root(stepped.root, "s"), stepped.root / UNRELEASED_DRIVER_FILE
    save_root.mkdir(parents=True)
    if record != "missing":
        write_json(path, {"job": "job-9"})
    if record == "unreadable":
        path.chmod(0)
    driver_lock = slime_component.locked_file(stepped.root / DRIVER_LOCK_FILE)
    try:
        with pytest.raises(ItemDeferredError, match="another training service still runs"):
            stepped.archive_scenario("s")
    finally:
        os.close(driver_lock)
    assert save_root.is_dir() and stepped.release_failure is None
    assert not is_lock_taken(slime_component.scenario_lock_file(stepped.root, "s"))


@pytest.mark.unit
@pytest.mark.parametrize("is_service_lost", [False, True])
def test_no_archive_moves_files_that_the_workers_of_a_killed_driver_can_write(stepped, monkeypatch, is_service_lost):
    monkeypatch.setattr(slime_component, "ARCHIVE_WAIT_S", 60)
    assert ran(stepped, replace(sft_job(stepped), scenario="other")).state == "finished"
    assert ran(stepped, sft_job(stepped, "job-1")).state == "finished"
    process = stepped.idle_driver.process
    process.kill()
    process.wait()
    if is_service_lost:
        lose_service(stepped)
    # The service of the driver learns of its end when the archive asks for the driver. Without that service, the
    # record of the driver refuses each archive.
    for scenario in ("s", "other"):
        with pytest.raises(RuntimeError, match="driver of job job-1 did not confirm the release of its workers"):
            new_service().archive_scenario(scenario)
        assert scenario_save_root(stepped.root, scenario).is_dir()
    assert (stepped.release_failure is None) is is_service_lost


@pytest.mark.unit
def test_a_driver_that_does_not_release_its_workers_for_another_service_has_no_successor(reusing):
    reusing.job_directory("job-0").mkdir()
    (reusing.job_directory("job-0") / "failing-close").touch()
    assert ended(reusing, sft_job(reusing)).state == "finished"
    other = new_service()
    other.start_jobs()
    failure = "driver of job job-0 did not confirm the release of its workers"
    try:
        refused = ended(other, replace(sft_job(other, "job-1"), scenario="other"))
        assert refused.state == "failed" and failure in refused.error
        for service in (reusing, other):
            with pytest.raises(RuntimeError, match=failure):
                service.archive_scenario("s")
    finally:
        other.release_failure = None
        other.close()
    assert (reusing.root / UNRELEASED_DRIVER_FILE).exists() and scenario_save_root(reusing.root, "s").is_dir()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "close"]


@pytest.mark.unit
@pytest.mark.parametrize(("mask", "mode"), [(0o000, 0o660), (0o002, 0o660), (0o022, 0o640), (0o077, 0o600)])
def test_the_umask_decides_who_can_open_a_new_lock_file_and_an_existing_one_stays(stepped, mask, mode):
    paths = [stepped.root / name for name in (DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE)]

    def files() -> list[tuple[int, int]]:
        return [(path.stat().st_ino, path.stat().st_mode & 0o777) for path in paths]

    def take_and_drop() -> None:
        lock_file = slime_component.open_lock_file(stepped.root / DRIVER_LOCK_FILE)
        try:
            assert stepped.take_driver_lock(lock_file) is not None
        finally:
            os.close(lock_file)
        assert is_driver_lock_taken(stepped.root)
        stepped.drop_driver_lock()

    previous = os.umask(mask)
    try:
        take_and_drop()
        created = files()
        assert [file_mode for _, file_mode in created] == [mode, mode]

        # The mode that an administrator gives an existing file stays, and so does the file.
        for path in paths:
            path.chmod(0o640)
        take_and_drop()
        assert files() == [(inode, 0o640) for inode, _ in created]
    finally:
        os.umask(previous)


@pytest.mark.unit
@pytest.mark.skipif(os.geteuid() == 0, reason="root opens every file")
@pytest.mark.parametrize("name", [DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE, "the lock of the scenario"])
def test_a_service_that_cannot_open_a_lock_file_starts_no_driver_and_leaves_the_file(stepped, name):
    is_scenario_lock, save_root = name == "the lock of the scenario", scenario_save_root(stepped.root, "s")
    path = slime_component.scenario_lock_file(stepped.root, "s") if is_scenario_lock else stepped.root / name
    save_root.mkdir(parents=True)
    path.touch()
    path.chmod(0o444)
    created = path.stat()
    try:
        refused = ran(stepped, sft_job(stepped))
        assert refused.state == "failed" and "PermissionError" in refused.error and str(path) in refused.error
        # An archive opens no request of a job.
        if name != DRIVER_REQUEST_FILE:
            with pytest.raises(PermissionError):
                stepped.archive_scenario("s")
        assert stepped.driver_lock is None and stepped.driver_request is None
        assert (path.stat().st_ino, path.stat().st_mode) == (created.st_ino, created.st_mode)
    finally:
        path.chmod(0o644)
    assert save_root.is_dir() and not (stepped.root / "driver-events").exists()


@pytest.mark.unit
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_a_service_that_cannot_read_the_record_of_a_driver_starts_no_other_one(stepped):
    # Only its owner can read the record, so a service of another user knows no more than that a driver left it.
    record, save_root = stepped.root / UNRELEASED_DRIVER_FILE, scenario_save_root(stepped.root, "s")
    save_root.mkdir(parents=True)
    write_json(record, {"job": "job-9"})
    record.chmod(0)
    failure = "driver of job unknown did not confirm the release of its workers"

    refused = ran(stepped, sft_job(stepped))
    assert refused.state == "failed" and failure in refused.error and f"delete {record}" in refused.error
    restarted = new_service()
    with pytest.raises(RuntimeError, match=failure):
        restarted.archive_scenario("s")
    with pytest.raises(RuntimeError, match=failure):
        restarted.close()
    assert record.exists() and save_root.is_dir() and not (stepped.root / "driver-events").exists()

    record.unlink()
    restarted = new_service()
    try:
        assert ran(restarted, sft_job(restarted, "job-1")).state == "finished"
    finally:
        restarted.close()


@pytest.mark.unit
def test_a_cancel_while_the_driver_starts_leaves_no_failure(stepped, monkeypatch):
    driver_metrics, killpg = stepped.driver_metrics, os.killpg
    held_start, starting = (stepped.job_directory("job-0") / name for name in ("held-start", "starting"))
    held_start.parent.mkdir()
    held_start.touch()

    def signal_then_go_on(process_group, signal_number):
        # The driver blocks SIGTERM, as the component launched it, so it goes on with the signal pending.
        killpg(process_group, signal_number)
        held_start.unlink(missing_ok=True)

    def cancel_then_stop(process, job, directory):
        stepped.cancel(job.job_id)
        try:
            wait_until(starting.exists)
        finally:
            # This sends SIGTERM, also to a process that did not start in time.
            metrics = driver_metrics(process, job, directory)
        return metrics

    with monkeypatch.context() as patch:
        patch.setattr(os, "killpg", signal_then_go_on)
        patch.setattr(stepped, "driver_metrics", cancel_then_stop)
        cancelled = ran(stepped, sft_job(stepped))

    assert starting.exists()
    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    # The driver ended before it started workers, and the next job gets a new one.
    assert not (stepped.root / "driver-events").exists()
    assert ran(stepped, sft_job(stepped, "job-1")).state == "finished"


#: ``driver.main`` over a start that takes workers and fails after Ray replaced the handler of SIGTERM. One SIGTERM
#: arrives just before ``main`` changes the handler, and another one before the next line of ``main``.
TWICE_INTERRUPTED_DRIVER = """
import signal, sys, types

signals, set_handler = [], signal.signal

def interrupt():
    signals.append(signal.SIGTERM)
    signal.raise_signal(signal.SIGTERM)

def interrupt_then_set(signum, handler):
    if not signals:
        interrupt()
    return set_handler(signum, handler)

def interrupt_next_line(frame, event, argument):
    if frame.f_code is not driver.main.__code__:
        return None
    if event == "line" and len(signals) == 1:
        interrupt()
    return interrupt_next_line

class SlimeWorkers:
    is_released = True

    def start(self, settings, job, directory, *, serving):
        self.is_released = False
        set_handler(signal.SIGTERM, lambda signum, frame: sys.exit(signum))
        signal.signal = interrupt_then_set
        raise RuntimeError("the workers did not start")

    def close(self):
        self.is_released = True

runner = types.ModuleType("reef.train.slime_backend.runner")
runner.SlimeWorkers = SlimeWorkers
sys.modules[runner.__name__] = runner
from reef.train.slime_backend import driver
sys.settrace(interrupt_next_line)
driver.main()
"""


@pytest.mark.unit
def test_no_driver_starts_after_repeated_signals_prevented_the_release(stepped, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(stepped, "script", TWICE_INTERRUPTED_DRIVER)
        failed = ran(stepped, sft_job(stepped))
    # Ray's handler gave the status 15, which would claim a release.
    assert failed.state == "failed" and f"exited with {RELEASE_FAILED_EXIT_STATUS};" in failed.error

    refused = ran(stepped, sft_job(stepped, "job-1"))
    assert refused.state == "failed" and "driver of job job-0 did not confirm the release" in refused.error
    assert not (stepped.root / "driver-events").exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("moment", "logged"),
    [("during training", "the workers did not end"), ("after the driver is kept", "did not confirm the release")],
)
def test_a_cancelled_job_stays_cancelled_when_its_driver_does_not_release_its_workers(
    reusing, monkeypatch, caplog, moment, logged
):
    driver_metrics, directory = reusing.driver_metrics, reusing.job_directory("job-0")
    directory.mkdir()
    (directory / "failing-close").touch()

    def keep_then_cancel(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        reusing.cancel(job.job_id)
        return metrics

    with monkeypatch.context() as patch:
        if moment == "during training":
            (directory / "hanging").touch()
            reusing.submit(sft_job(reusing))
            events = reusing.root / "driver-events"
            # The driver records this event after ROLLOUT_FILE, so a cancel at that file could come before it.
            wait_until(lambda: events.exists() and "train job-0" in events.read_text())
            reusing.cancel("job-0")
        else:
            patch.setattr(reusing, "driver_metrics", keep_then_cancel)
            reusing.submit(sft_job(reusing))
        wait_until(lambda: logged in caplog.text)

    status = reusing.status("job-0")
    assert (status.state, status.error) == ("failed", "cancelled") and reusing.idle_driver is None
    # The job thread is alive, and it starts no driver for the next job.
    following = continuing_job(reusing, "job-0", "job-1") if status.checkpoints else sft_job(reusing, "job-1")
    refused = ended(reusing, following)
    assert refused.state == "failed" and "driver of job job-0 did not confirm the release" in refused.error
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "close"]


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["before the driver is kept", "after the driver is kept"])
def test_archiving_a_finishing_job_stops_its_driver_even_if_the_scenario_name_is_reused(stepped, monkeypatch, moment):
    # The scenario that the deletion worker archives while each job ends. No job of the scenario "other" runs.
    archived = {"job-0": "s", "job-1": "other"}
    driver_metrics = stepped.driver_metrics

    def read_then_archive(path):
        value = read_json(path)
        if path.name == DRIVER_RESULT_FILE and value is not None:
            stepped.archive_scenario(archived[path.parent.name])
        return value

    def keep_then_archive(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        assert stepped.idle_driver.process is process
        stepped.archive_scenario(archived[job.job_id])
        return metrics

    if moment == "before the driver is kept":
        # driver_metrics has read the result of the job and takes the lock next.
        monkeypatch.setattr(slime_component, "read_json", read_then_archive)
    else:
        monkeypatch.setattr(stepped, "driver_metrics", keep_then_archive)

    first = ran(stepped, sft_job(stepped))

    # The archive does not fail the job, and its driver released the workers.
    assert first.state == "finished" and first.checkpoints, first.error
    assert stepped.idle_driver is None
    process_id = driver_events(stepped)[0][0]
    assert driver_events(stepped) == [(process_id, "start"), (process_id, "train job-0"), (process_id, "close")]

    # A new scenario of that name trains from the startup weights in a new driver, which stays for its next job.
    second = ran(stepped, sft_job(stepped, "job-1"))
    assert second.state == "finished", second.error
    assert (second.metrics["rollout_id"], second.metrics["driver_started"]) == (0, 1)
    events = driver_events(stepped)[3:]
    new_id = events[0][0]
    assert events == [(new_id, "start"), (new_id, "train job-1")] and new_id != process_id
    assert stepped.idle_driver.job.job_id == "job-1"


@pytest.mark.unit
@pytest.mark.parametrize("moment", ["before the driver is kept", "after the driver is kept"])
def test_cancellation_releases_the_driver_only_if_it_wins_completion(stepped, monkeypatch, moment):
    idle_driver = slime_component.IdleDriver
    driver_metrics = stepped.driver_metrics

    def cancel_then_keep(process, requests, job):
        # The last stopping check passed, but the driver is not yet visible to the component.
        stepped.cancel(job.job_id)
        return idle_driver(process, requests, job)

    def keep_then_cancel(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        # The driver is idle, and run_job has not written the job's result yet.
        assert stepped.idle_driver.process is process
        stepped.cancel(job.job_id)
        return metrics

    with monkeypatch.context() as patch:
        if moment == "before the driver is kept":
            patch.setattr(slime_component, "IdleDriver", cancel_then_keep)
        else:
            patch.setattr(stepped, "driver_metrics", keep_then_cancel)
        cancelled = ran(stepped, sft_job(stepped))

    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    assert stepped.idle_driver is None
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "close"]

    # The next job starts a new driver. A cancel after it finished, and one of a job that never ran, keep that driver.
    assert ran(stepped, continuing_job(stepped, "job-0", "job-1")).state == "finished"
    stepped.cancel("job-1")
    stepped.submit(continuing_job(stepped, "job-1", "job-2"))
    stepped.cancel("job-2")
    stepped.run_job("job-2")
    assert stepped.status("job-1").state == "finished"
    assert ran(stepped, continuing_job(stepped, "job-1", "job-3")).state == "finished"
    events = driver_events(stepped)[3:]
    new_id = events[0][0]
    assert events == [(new_id, "start"), (new_id, "train job-1"), (new_id, "train job-3")]
    assert new_id != driver_events(stepped)[0][0]


@pytest.mark.unit
@pytest.mark.parametrize("released", [True, False])
def test_a_job_whose_result_cannot_be_written_leaves_no_idle_driver(stepped, monkeypatch, released):
    directory = stepped.job_directory("job-0")
    directory.mkdir()
    if not released:
        (directory / "failing-close").touch()

    def refuse_result(path, value):
        if path.name == RESULT_FILE:
            assert stepped.idle_driver.job.job_id == "job-0"
            raise OSError("no space left on device")
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(local_jobs, "write_json", refuse_result)
        # A failed release does not hide the error of the write.
        with pytest.raises(OSError, match="no space left"):
            ran(stepped, sft_job(stepped))

    assert stepped.idle_driver is None and stepped.reusable_job is None
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "close"]
    # The job keeps its checkpoint and has not ended, so a restart resumes it.
    status = stepped.status("job-0")
    assert status.state == "running" and len(status.checkpoints) == 1

    following = ran(stepped, continuing_job(stepped, "job-0", "job-1"))
    events = [event for _, event in driver_events(stepped)][3:]
    if released:
        assert following.state == "finished", following.error
        assert events == ["start", "train job-1"] and stepped.idle_driver.job.job_id == "job-1"
    else:
        assert following.state == "failed" and "driver of job job-0 did not confirm the release" in following.error
        assert events == []


@pytest.mark.unit
@pytest.mark.parametrize("archived", [False, True])
def test_a_job_that_fails_before_it_has_a_driver_keeps_the_idle_one(stepped, tmp_path, monkeypatch, archived):
    # Reef derives no layout of this model type, so a job of the model fails while the component prepares its driver.
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "config.json").write_text('{"model_type": "gpt_oss"}')
    start = str(stepped.model_base_start(str(unknown)))
    model_directory = slime_component.model_directory

    def archive_then_find(model):
        stepped.archive_scenario("other")
        return model_directory(model)

    if archived:
        # The failing job's own scenario is deleted while the component prepares its driver.
        monkeypatch.setattr(slime_component, "model_directory", archive_then_find)

    assert ran(stepped, sft_job(stepped)).state == "finished"
    # A cancelled job never starts, so the driver stays idle.
    stepped.submit(replace(sft_job(stepped, "job-1", start), scenario="other"))
    stepped.cancel("job-1")
    stepped.run_job("job-1")
    assert stepped.idle_driver.job.job_id == "job-0"

    failed = ran(stepped, replace(sft_job(stepped, "job-2", start), scenario="other"))
    assert failed.state == "failed" and "of the type 'gpt_oss'" in failed.error
    assert not scenario_save_root(stepped.root, "other").exists()
    # The next job of the first scenario continues in the same process, with the state of its workers.
    reused = ran(stepped, continuing_job(stepped, "job-0", "job-3"))
    assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "train job-3"]


@pytest.fixture
def held_download(monkeypatch):
    """The download of each job's model, which waits until ``can_finish`` is set and then raises ``error``, if any.
    ``models`` are the models so far, and ``has_started`` is set once there is one."""
    model_directory = slime_component.model_directory
    held = types.SimpleNamespace(models=[], has_started=threading.Event(), can_finish=threading.Event(), error=None)

    def download(name):
        held.models.append(name)
        held.has_started.set()
        assert held.can_finish.wait(timeout=60)
        if held.error is not None:
            raise held.error
        return model_directory(name)

    monkeypatch.setattr(slime_component, "model_directory", download)
    yield held
    # The component closes after this, and waits for its job.
    held.can_finish.set()


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["bad layout", "failed download", "cancel", "close", "valid model"])
def test_a_service_asks_for_the_driver_of_another_one_only_for_a_ready_job(reusing, held_download, tmp_path, ending):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    model = tmp_path / "model"
    write_json(model / "config.json", {"model_type": "gpt_oss" if ending == "bad layout" else "qwen3"})
    if ending == "failed download":
        held_download.error = ArtifactSourceError("the model hub does not answer")
    other = new_service()
    other.start_jobs()
    closing = threading.Thread(target=other.close)
    directory, save_root = other.job_directory("job-1"), scenario_save_root(other.root, "other")
    try:
        other.submit(replace(sft_job(other, "job-1", str(other.model_base_start(str(model)))), scenario="other"))
        assert held_download.has_started.wait(timeout=60)
        # The first service looks for a request, as it does each second, and finds none.
        reusing.hand_over_idle_driver()
        assert reusing.idle_driver is not None and other.driver_request is None
        assert [path.name for path in directory.iterdir()] == [JOB_FILE] and not save_root.exists()
        if ending == "cancel":
            other.cancel("job-1")
        elif ending == "close":
            closing.start()
            wait_until(lambda: other.closed)
        # The component has this reference from the start of the job to its end, also before the job is ready.
        assert other.reusable_job is not None
        held_download.can_finish.set()
        wait_until(lambda: other.reusable_job is None)

        status, trained = other.status("job-1"), ["start", "train job-0"]
        if ending == "valid model":
            assert status.state == "finished" and reusing.idle_driver is None, status.error
            assert read_json(directory / DRIVER_FILE)["arguments"][-1] == f"--hf-checkpoint={model.resolve()}"
            trained += ["close", "start", "train job-1"]
        else:
            errors = {
                "bad layout": "of the type 'gpt_oss'",
                "failed download": "the model hub does not answer",
                "cancel": "cancelled",
            }
            # A closed service leaves the job to its next start.
            assert status.state == ("running" if ending == "close" else "failed")
            assert errors.get(ending, "") in (status.error or "")
            assert not (directory / DRIVER_FILE).exists() and not save_root.exists()
            reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
            assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
            trained.append("train job-2")
        assert [event for _, event in driver_events(reusing)] == trained and held_download.models == [str(model)]
    finally:
        held_download.can_finish.set()
        other.close()


@pytest.mark.unit
def test_a_ready_job_of_another_service_takes_the_idle_driver_during_a_preparation(reusing, held_download, tmp_path):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    write_json(tmp_path / "model" / "config.json", {"model_type": "qwen3"})
    start = str(reusing.model_base_start(str(tmp_path / "model")))
    other = new_service()
    other.start_jobs()
    try:
        reusing.submit(replace(sft_job(reusing, "job-1", start), scenario="other"))
        assert held_download.has_started.wait(timeout=60)
        # The download of the first service does not end before the other service trained.
        ready = ended(other, replace(sft_job(other, "job-2"), scenario="ready"))
        assert ready.state == "finished" and reusing.status("job-1").state == "running", ready.error
        assert (reusing.idle_driver, reusing.driver_lock, reusing.driver_request) == (None, None, None)
        assert [path.name for path in reusing.job_directory("job-1").iterdir()] == [JOB_FILE]
        held_download.can_finish.set()
        wait_until(lambda: reusing.status("job-1").state != "running")
        assert reusing.status("job-1").state == "finished", reusing.status("job-1").error
    finally:
        held_download.can_finish.set()
        other.close()
    trained = [event for job_id in ("job-0", "job-2", "job-1") for event in ("start", f"train {job_id}", "close")]
    # The last driver is still idle.
    assert [event for _, event in driver_events(reusing)] == trained[:-1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("waiting", "scenario", "is_kept"),
    [
        ("a job", "s", False),
        ("an archive", "other", False),
        # The archive would move the checkpoint that the job continues.
        ("an archive", "s", True),
    ],
)
def test_a_job_that_is_not_ready_keeps_the_idle_driver_only_from_an_archive_of_its_scenario(
    stepped, monkeypatch, waiting, scenario, is_kept
):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    job = continuing_job(stepped, "job-0", "job-1")
    if scenario == "other":
        job = replace(sft_job(stepped, "job-1"), scenario=scenario)
    kept = []

    def request():
        # The thread that looks for requests takes the same lock for a moment.
        with stepped.idle_driver_lock:
            if waiting == "a job":
                lock = take_request(stepped)
            else:
                lock = slime_component.locked_file(slime_component.scenario_lock_file(stepped.root, "s"))
            stepped.hand_over_idle_driver()
            kept.append((stepped.idle_driver is not None, stepped.driver_lock is not None))
        os.close(lock)

    stop_at(stepped, monkeypatch, "prepare_driver_files", request)
    status = ran(stepped, job)
    assert status.state == "finished" and kept == [(is_kept, is_kept)], status.error
    assert ("driver_started" in status.metrics) is not is_kept
    assert stepped.idle_driver.job.job_id == "job-1"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("content", "error"), [(None, "FileNotFoundError"), ("megatron: [", "ParserError")], ids=["missing", "malformed"]
)
def test_a_job_with_a_broken_role_config_keeps_the_idle_driver(tmp_path, parsed, monkeypatch, content, error):
    def read_overrides(args, role):
        # As Slime's parser, without Slime: it reads the file that ``args`` names.
        yaml.safe_load(Path(args.megatron_config_path).read_text())
        return args

    monkeypatch.setattr(slime_component, "role_arguments", read_overrides)
    role_config = tmp_path / "roles.yaml"
    role_config.write_text("megatron: []\n")
    arguments = (*SETTINGS.arguments, f"--megatron-config-path={role_config}")
    component = ScriptedComponent(replace(SETTINGS, arguments=arguments))
    try:
        assert ran(component, sft_job(component)).state == "finished"
        if content is None:
            role_config.unlink()
        else:
            role_config.write_text(content)
        failed = ran(component, continuing_job(component, "job-0", "job-1"))
        assert failed.state == "failed" and error in failed.error
        assert not (component.job_directory("job-1") / DRIVER_FILE).exists()

        role_config.write_text("megatron: []\n")
        reused = ran(component, continuing_job(component, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
        assert [event for _, event in driver_events(component)] == ["start", "train job-0", "train job-2"]
    finally:
        component.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("record", "error"),
    [
        ({"scenario": "new"}, "trains scenario 'new', not 's'"),
        ({"scenario": "s", "model": "org/new"}, "changed from None to 'org/new'"),
    ],
)
def test_a_job_whose_save_root_changed_since_its_preparation_writes_nothing(stepped, monkeypatch, record, error):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    path = scenario_save_root(stepped.root, "s") / SCENARIO_FILE
    earlier = read_json(path)
    with monkeypatch.context() as patch:
        stop_at(stepped, patch, "prepare_driver_files", lambda: write_json(path, record))
        failed = ran(stepped, continuing_job(stepped, "job-0", "job-1"))
    assert failed.state == "failed" and error in failed.error and read_json(path) == record
    assert not (stepped.job_directory("job-1") / DRIVER_FILE).exists()

    write_json(path, earlier)
    reused = ran(stepped, continuing_job(stepped, "job-0", "job-2"))
    assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error


class RefusingChecks(ComponentChecks):
    """Refuse every checkpoint."""

    def validate(self, scenario: str, component: str | None, directory: Path) -> None:
        raise ValueError("the checkpoint is refused")


def job_worker(
    component: SlimeTrainingComponent, job: TrainingJob, tmp_path: Path, checks: ComponentChecks
) -> TrainingJobWorker:
    """A worker of ``component`` whose queue holds ``job``."""
    queue = memory_coordination(lease_seconds=300).work_queue
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    (tmp_path / "root-snapshot").mkdir()
    # The worker runs only jobs of a registered scenario.
    backends("s").register(Artifact.local(tmp_path / "root-snapshot"), metadata={})
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    queue.append(NewWork(JOBS_QUEUE, job.job_id, "s", job_kind("slime"), JobPayload.of(job).to_json()))
    return TrainingJobWorker(component, queue, data_store, backends, checks=checks, worker_id="training")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("moment", "state", "idle_job", "events"),
    [
        ("before the job's result", "failed", None, ["start", "train job-0", "close"]),
        ("after the job finished", "finished", None, ["start", "train job-0", "close"]),
        ("before the next job takes the driver", "finished", "job-1", ["start", "train job-0", "train job-1"]),
        ("after the next job took the driver", "finished", "job-1", ["start", "train job-0", "train job-1"]),
    ],
)
def test_a_refused_checkpoint_stops_only_the_driver_that_its_job_left(
    stepped, tmp_path, monkeypatch, moment, state, idle_job, events
):
    refused = sft_job(stepped)
    worker = job_worker(stepped, refused, tmp_path, RefusingChecks())
    driver_metrics, take_abandoned_run = stepped.driver_metrics, worker.take_abandoned_run

    def keep_then_refuse(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        # The driver is idle, and run_job has not written the job's result yet.
        worker.run_once()
        return metrics

    def choose_then_continue(job_id):
        resources = take_abandoned_run(job_id)
        # The worker chose the driver and has not released it yet.
        ran(stepped, continuing_job(stepped, "job-0", "job-1"))
        return resources

    # The worker finds the job that the component already has, so the test chooses when the worker reads it.
    if moment == "before the job's result":
        monkeypatch.setattr(stepped, "driver_metrics", keep_then_refuse)
        ran(stepped, refused)
    else:
        ran(stepped, refused)
        if moment == "before the next job takes the driver":
            monkeypatch.setattr(worker, "take_abandoned_run", choose_then_continue)
        elif moment == "after the next job took the driver":
            ran(stepped, continuing_job(stepped, "job-0", "job-1"))
        worker.run_once()

    item = worker.queue.read(JOBS_QUEUE, "job-0")
    assert item.state == "failed" and "refused checkpoint 2 of job job-0" in item.error
    # The component keeps the result of a job that finished before the refusal.
    assert stepped.status("job-0").state == state
    assert (None if stepped.idle_driver is None else stepped.idle_driver.job.job_id) == idle_job
    assert [event for _, event in driver_events(stepped)] == events


@pytest.mark.unit
@pytest.mark.parametrize("failed_call", ["submit", "finish"])
def test_the_release_of_a_failed_attempt_keeps_the_driver_of_a_retry_with_the_same_job_id(
    reusing, tmp_path, monkeypatch, failed_call
):
    worker = job_worker(reusing, sft_job(reusing), tmp_path, DeploymentChecks(ScenarioComponents()))
    queue = worker.queue
    queue.max_attempts[JOBS_QUEUE] = 1
    # The first attempt fails before the component has the job, or after the job finished and left its driver.
    owner, call = (reusing, reusing.submit) if failed_call == "submit" else (queue, queue.finish)
    take_abandoned_run = worker.take_abandoned_run

    def fail_once(*arguments, **options):
        monkeypatch.setattr(owner, failed_call, call)
        raise OSError(f"no answer to {failed_call}")

    def choose_then_retry(job_id):
        monkeypatch.setattr(worker, "take_abandoned_run", take_abandoned_run)
        resources = take_abandoned_run(job_id)
        # Control retries the job, and the retry ends, before the worker releases what the failed attempt left.
        queue.retry(JOBS_QUEUE, job_id)
        worker.run_once()
        return resources

    monkeypatch.setattr(owner, failed_call, fail_once)
    monkeypatch.setattr(worker, "take_abandoned_run", choose_then_retry)
    # ``run_taken`` holds no slot, so the worker can run the retry while the failed attempt ends.
    worker.run_taken(queue.take(JOBS_QUEUE, "training", [job_kind("slime")], run_scope=reusing.run_scope))

    item = queue.read(JOBS_QUEUE, "job-0")
    assert item.state == "finished", item.error
    idle = reusing.idle_driver
    assert idle is not None and idle.job.job_id == "job-0" and idle.process.poll() is None
    # The idle driver is the only one that started, and it trained the job once.
    process_id = str(idle.process.pid)
    assert driver_events(reusing) == [(process_id, "start"), (process_id, "train job-0")]


def finished_and_continuing_jobs(component: SlimeTrainingComponent) -> tuple[TrainingJob, TrainingJob]:
    """A finished job with one checkpoint, ``job-0``, and the job that directly continues it, ``job-1``, with the files
    of both that the component reads. No driver ran."""
    previous = sft_job(component)
    component.submit(previous)
    start = str(scenario_save_root(component.root, "s") / "reef-starts" / "rollout_0")
    checkpoint = {"step": 2, "path": start, "artifact_path": start, "metrics": {}}
    write_json(component.job_directory("job-0") / CHECKPOINTS_FILE, {"checkpoints": [checkpoint]})
    write_json(component.job_directory("job-0") / RESULT_FILE, {"state": "finished", "metrics": {}})
    for job_id in ("job-0", "job-1"):
        write_json(component.job_directory(job_id) / DRIVER_FILE, settings_to_json(SETTINGS))
    return previous, continuing_job(component, "job-0", "job-1")


@pytest.mark.unit
@pytest.mark.parametrize(
    "changes",
    [
        {"previous_job_id": None},
        {"previous_job_id": "job-9"},
        # The rollout of another save root has the same number.
        {"start": "/elsewhere/reef-starts/rollout_0"},
        {"scenario": "other"},
        {"component": "other"},
        {"parameters": {"objective": "sft", "options": {"lr": 1e-5}}},
    ],
)
def test_a_job_that_does_not_directly_continue_the_last_one_needs_new_workers(tmp_path, parsed, changes):
    component = Component(SETTINGS)
    previous, following = finished_and_continuing_jobs(component)
    assert component.continues_job(previous, following)
    assert not component.continues_job(previous, replace(following, **changes))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("job_id", "file", "value"),
    [
        ("job-0", RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"}),
        # The driver of the last job trained another model.
        ("job-0", DRIVER_FILE, settings_to_json(replace(SETTINGS, arguments=("--hf-checkpoint=/models/other",)))),
        # The next job already started a rollout, before a restart.
        ("job-1", ROLLOUT_FILE, {"rollout_id": 1, "step": 2}),
    ],
)
def test_a_failed_job_other_settings_and_a_started_job_need_new_workers(tmp_path, parsed, job_id, file, value):
    component = Component(SETTINGS)
    previous, following = finished_and_continuing_jobs(component)
    write_json(component.job_directory(job_id) / file, value)
    assert not component.continues_job(previous, following)


@pytest.mark.unit
@pytest.mark.parametrize(("load_optimizer_state", "continues"), [(None, True), (True, True), (False, False)])
def test_a_job_that_starts_adam_again_needs_new_workers(tmp_path, parsed, load_optimizer_state, continues):
    component = Component(SETTINGS)
    chosen = {**parameters("sft"), "load_optimizer_state": load_optimizer_state}
    previous, following = (replace(job, parameters=chosen) for job in finished_and_continuing_jobs(component))
    assert component.continues_job(previous, following) is continues


@pytest.mark.unit
@pytest.mark.parametrize(
    ("previous_dataset", "dataset", "changes", "continues"),
    [
        # The data source reads the file and the epochs of each job.
        ({"path": "/data/a.jsonl"}, {"path": "/data/b.jsonl", "epochs": 2}, {}, True),
        ({"path": "/data/a.jsonl"}, {"path": "/data/a.jsonl"}, {"save_interval": 1}, False),
        ({"path": "/data/a.jsonl"}, {"path": "/data/a.jsonl"}, {"options": {"lr": 1e-5}}, False),
        ({"path": "/data/a.jsonl"}, None, {"harbor": {}}, False),
        (None, {"path": "/data/a.jsonl"}, {}, False),
    ],
)
def test_the_jobs_of_one_driver_can_name_other_datasets_only(
    tmp_path, parsed, previous_dataset, dataset, changes, continues
):
    component = Component(SETTINGS)
    previous, following = finished_and_continuing_jobs(component)

    def dataset_parameters(value: dict[str, Any] | None) -> dict[str, Any]:
        return parameters("slime_dataset") if value is None else {**parameters("slime_dataset"), "dataset": value}

    previous = replace(previous, parameters=dataset_parameters(previous_dataset))
    following = replace(following, parameters={**dataset_parameters(dataset), **changes})
    assert component.continues_job(previous, following) is continues


def keep_weights(actor, rollout_data):
    """A worker function that a deployment provides; no test calls it on a worker."""


class InheritedTeacherAlgorithm(SdftAlgorithm):
    """A provided algorithm that keeps the worker functions of the built-in ``sdft``."""


class ProvidedTeacherAlgorithm(SdftAlgorithm):
    """The built-in ``sdft`` with a provided function before the training."""

    before_train = f"{__name__}:keep_weights"


class ProvidedStartAlgorithm(PgAlgorithm):
    """The test family ``pg`` with a provided function at the worker's start."""

    at_worker_start = f"{__name__}:keep_weights"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("objective", "algorithm_options", "keeps"),
    [
        *((name, {}, True) for name in ("sft", "pg", "sao", "slime_dataset", "sdft", "sdpo", "opsd", "openclawrl")),
        ("opd", {"teacher-checkpoint": "/models/teacher"}, True),
        (f"{__name__}:InheritedTeacherAlgorithm", {}, True),
        # Reef does not know what a provided function keeps in a worker, also when it replaces a built-in one.
        (f"{__name__}:ProvidedTeacherAlgorithm", {}, False),
        (f"{__name__}:ProvidedStartAlgorithm", {}, False),
    ],
)
def test_only_the_worker_functions_that_reef_provides_fit_the_next_job(
    tmp_path, parsed, objective, algorithm_options, keeps
):
    component = Component(SETTINGS)
    chosen = {
        "objective": SLIME_ALGORITHMS.get(objective, objective),
        "algorithm_options": algorithm_options,
    }
    assert component.can_keep_workers(replace(sft_job(component), parameters=chosen)) is keeps


@pytest.mark.unit
def test_a_driver_that_holds_a_serving_session_can_train_the_next_job(tmp_path, parsed):
    component = Component(SETTINGS)
    write_json(component.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
    job = sft_job(component)
    assert component.can_keep_workers(job)
    # A task job and a dataset job, which has no samples, run on the session.
    (tmp_path / "add").mkdir()
    for data in (JobData("tasks", (TaskSample(tmp_path / "add"),)), JobData("dataset")):
        rollout_job = replace(job, data=job_data_ref(data), parameters=parameters("slime_dataset"))
        assert component.can_keep_workers(rollout_job)


@pytest.mark.unit
@pytest.mark.parametrize("option", ["--keep-old-actor", "--ref-update-interval=4"])
def test_a_driver_whose_workers_replace_a_second_copy_of_the_weights_trains_one_job(tmp_path, parsed, option):
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, option)))
    assert not component.can_keep_workers(sft_job(component))


def write_actor_overrides(path: Path, overrides: dict[str, object]) -> None:
    """Write the file of ``--megatron-config-path`` with ``overrides`` for the actor role."""
    path.write_text(yaml.safe_dump({"megatron": [{"name": "actor", "role": "actor", "overrides": overrides}]}))


@pytest.fixture
def role_config(tmp_path, parsed) -> Path:
    """The file of ``--megatron-config-path``, which Slime's own parser reads. It overrides nothing yet."""
    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    path = tmp_path / "megatron.yaml"
    write_actor_overrides(path, {})
    return path


@pytest.mark.unit
def test_a_custom_config_can_replace_the_actor_overrides_after_flag_parsing(role_config, tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text(yaml.safe_dump({"megatron_config_path": str(role_config)}))
    arguments = (*SETTINGS.arguments, f"--megatron-config-path={role_config}", f"--custom-config-path={custom}")
    component = Component(replace(SETTINGS, arguments=arguments))
    job = sft_job(component)
    directory = component.job_directory(job.job_id)
    directory.mkdir(parents=True, exist_ok=True)
    component.write_driver_files(job, directory, component.prepare_driver_files(job))
    write_actor_overrides(role_config, {"no_load_optim": True})
    assert not component.can_keep_workers(job)
    assert not (directory / ROLE_CONFIG_FILE).exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("weights_only", "overrides", "requires_optimizer", "can_reuse"),
    [
        (False, {}, None, True),
        (False, {}, True, True),
        (True, {}, None, True),
        (True, {}, True, False),
        # The checkpoint's record follows the deployment's value, so it is wrong for a role with another one.
        (False, {"actor": True}, None, False),
        (False, {"critic": True}, None, False),
        (True, {"actor": False}, None, False),
        (True, {"critic": False}, None, False),
        (False, {"actor": True}, True, False),
        (False, {"critic": True}, True, False),
        # An override with the deployment's value changes nothing.
        (False, {"actor": False, "critic": False}, True, True),
        (True, {"actor": True, "critic": True}, None, True),
    ],
)
def test_both_roles_must_save_their_optimizer_state_as_the_deployment_does(
    role_config, monkeypatch, weights_only, overrides, requires_optimizer, can_reuse
):
    def configure(args, family, arguments):
        args.use_critic, args.no_save_optim = True, weights_only
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    roles = [
        {"name": role, "role": role, "overrides": {"no_save_optim": overrides[role]} if role in overrides else {}}
        for role in ("actor", "critic")
    ]
    role_config.write_text(yaml.safe_dump({"megatron": roles}))
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    job = replace(sft_job(component), parameters={**parameters("sao"), "load_optimizer_state": requires_optimizer})
    component.write_driver_files(job, component.job_directory(job.job_id), component.prepare_driver_files(job))
    assert component.can_keep_workers(job) is can_reuse


class ProvidedCriticAlgorithm(PgAlgorithm):
    """A provided family that requires optimizer state for its critic."""

    def configure_critic_args(self, critic_args):
        critic_args.reef_load_optimizer_state = True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("objective", "use_critic", "hook", "can_reuse"),
    [
        ("sao", True, None, True),
        (SLIME_ALGORITHMS["pg"], True, None, True),
        (f"{__name__}:ProvidedCriticAlgorithm", True, None, False),
        # The hook can choose what the critic loads. The check does not call it: this module does not exist.
        ("sao", True, "deployment.hooks.configure_critic", False),
        ("sft", False, "deployment.hooks.configure_critic", True),
    ],
)
def test_a_custom_critic_hook_needs_new_workers(parsed, monkeypatch, objective, use_critic, hook, can_reuse):
    def configure(args, family, arguments):
        args.use_critic, args.custom_critic_args_hook_path = use_critic, hook
        # As loss_family_arguments does: Reef's own hook takes the place of the deployment's.
        configure_critic_args_hook(args)
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(SETTINGS)
    assert component.can_keep_workers(replace(sft_job(component), parameters=parameters(objective))) is can_reuse


@pytest.mark.unit
@pytest.mark.parametrize(
    "field",
    [
        # Reef's own hook calls the deployment's.
        "reef_chained_megatron_init_path",
        "reef_chained_before_train_step_hook_path",
        # An algorithm replaces Reef's own hook.
        "custom_megatron_init_path",
        "custom_megatron_before_train_step_hook_path",
        # Slime calls the deployment's hook itself.
        "custom_megatron_before_log_prob_hook_path",
        "rollout_data_postprocess_path",
    ],
)
def test_a_custom_worker_hook_needs_new_workers(parsed, monkeypatch, field):
    component = Component(SETTINGS)
    # Reef's own hooks alone keep the workers.
    assert component.can_keep_workers(sft_job(component))

    def configure(args, family, arguments):
        setattr(args, field, "deployment.hooks.keep_state")
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(SETTINGS)
    assert not component.can_keep_workers(sft_job(component))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "can_reuse"),
    [
        ({"lr": 3e-6}, True),
        ({"reef_load_optimizer_state": True}, False),
        ({"reef_load_optimizer_state": False}, False),
        # What a critic without a checkpoint of its own loads. Slime set the first three for the startup weights.
        ({"no_load_optim": True}, False),
        ({"no_load_rng": True}, False),
        ({"finetune": True}, False),
        ({"load": "/models/critic"}, False),
        ({"ckpt_step": 3}, False),
        ({"no_load_optim": False, "no_load_rng": False, "finetune": False}, True),
        ({"custom_megatron_init_path": "deployment.hooks.initialize"}, False),
        ({"custom_megatron_before_train_step_hook_path": "deployment.hooks.before_step"}, False),
        ({"reef_chained_before_train_step_hook_path": "deployment.hooks.before_step"}, False),
        ({"custom_megatron_before_log_prob_hook_path": "deployment.hooks.before_log_prob"}, False),
    ],
)
def test_a_critics_overrides_can_need_new_workers(role_config, monkeypatch, overrides, can_reuse):
    def configure(args, family, arguments):
        args.use_critic = True
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    roles = [{"name": role, "role": role, "overrides": {}} for role in ("actor", "critic")]
    roles[1]["overrides"] = overrides
    role_config.write_text(yaml.safe_dump({"megatron": roles}))
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    job = replace(sft_job(component), parameters=parameters("sao"))
    component.write_driver_files(job, component.job_directory(job.job_id), component.prepare_driver_files(job))
    assert component.can_keep_workers(job) is can_reuse


@pytest.mark.unit
def test_the_actors_overrides_decide_whether_a_driver_trains_one_job(role_config):
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    job = sft_job(component)
    # One component reads each change of the file, though it parsed the deployment's arguments before.
    for overrides, keeps in (
        ({}, True),
        ({"keep_old_actor": True}, False),
        ({"lr": 1e-6}, True),
        ({"ref_update_interval": 4}, False),
        # What the actor loads. Slime set the first three to the same values itself, for the startup weights.
        ({"no_load_optim": True}, False),
        ({"no_load_rng": True}, False),
        ({"finetune": True}, False),
        ({"load": "/models/megatron"}, False),
        ({"ckpt_step": 3}, False),
        ({"no_load_optim": False, "no_load_rng": False, "finetune": False}, True),
        ({"custom_megatron_init_path": "deployment.hooks.initialize"}, False),
        ({"custom_megatron_before_train_step_hook_path": "deployment.hooks.before_step"}, False),
        ({"reef_chained_before_train_step_hook_path": "deployment.hooks.before_step"}, False),
        ({"custom_megatron_before_log_prob_hook_path": "deployment.hooks.before_log_prob"}, False),
        ({"rollout_data_postprocess_path": "deployment.hooks.postprocess"}, False),
    ):
        write_actor_overrides(role_config, overrides)
        component.write_driver_files(job, component.job_directory(job.job_id), component.prepare_driver_files(job))
        assert component.can_keep_workers(job) is keeps, overrides
    # The deployment's own arguments select neither copy, and they keep what Slime set.
    assert not component.args.keep_old_actor and component.args.ref_update_interval is None
    assert component.args.no_load_optim and component.args.no_load_rng and component.args.finetune


@pytest.mark.unit
def test_an_actors_override_that_changed_in_place_needs_new_workers(role_config):
    settings = replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}"))
    component = Component(settings)
    component.script = REUSABLE_DRIVER
    write_actor_overrides(role_config, {"lr": 1e-6})
    try:
        for number in range(4):
            if number == 2:
                # The path stays the same, and the live workers keep the learning rate that they started with.
                write_actor_overrides(role_config, {"lr": 2e-6})
            previous = f"job-{number - 1}"
            job = continuing_job(component, previous, f"job-{number}") if number else sft_job(component)
            status = ran(component, job)
            assert status.state == "finished", status.error
        assert [event for _, event in driver_events(component)] == [
            "start",
            "train job-0",
            "train job-1",
            "close",
            "start",
            "train job-2",
            "train job-3",
        ]
    finally:
        component.close()


@pytest.mark.unit
def test_a_driver_and_its_reuse_follow_the_overrides_that_its_job_was_prepared_with(role_config, monkeypatch):
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    component.script = REUSABLE_DRIVER
    prepared, later = {"lr": 1e-6}, {"lr": 2e-6, "no_load_optim": True}
    write_actor_overrides(role_config, prepared)
    prepared_text = role_config.read_text()
    driver_command = component.driver_command

    def change_then_start(directory):
        # The deployment's file changes after the component prepared the job and before the driver reads it.
        write_actor_overrides(role_config, later)
        return driver_command(directory)

    monkeypatch.setattr(component, "driver_command", change_then_start)
    try:
        assert ran(component, sft_job(component)).state == "finished"
        assert (component.job_directory("job-0") / "parsed-role-config").read_text() == prepared_text
        # The file changes back, so the live workers have the overrides of the next job.
        write_actor_overrides(role_config, prepared)
        assert ran(component, continuing_job(component, "job-0", "job-1")).state == "finished"
        assert component.idle_driver is not None and component.idle_driver.job.job_id == "job-1"
        # A job that is prepared with the later overrides gets a driver that trains it alone.
        write_actor_overrides(role_config, later)
        assert ran(component, continuing_job(component, "job-1", "job-2")).state == "finished"
        assert (component.job_directory("job-2") / "parsed-role-config").read_text() == role_config.read_text()
        assert [event for _, event in driver_events(component)] == [
            "start",
            "train job-0",
            "train job-1",
            "close",
            "start",
            "train job-2",
            "close",
        ]
    finally:
        component.close()


@pytest.mark.unit
def test_the_actor_and_the_critic_read_the_jobs_copy_of_the_overrides(role_config, tmp_path, monkeypatch):
    def write_rates(actor: float, critic: float) -> str:
        rates = {"actor": actor, "critic": critic}
        roles = [{"name": role, "role": role, "overrides": {"lr": rate}} for role, rate in rates.items()]
        role_config.write_text(yaml.safe_dump({"megatron": roles}))
        return role_config.read_text()

    write_rates(1e-6, 3e-6)
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    job, directory = sft_job(component), component.job_directory("job-0")
    component.submit(job)
    component.write_driver_files(job, directory, component.prepare_driver_files(job))
    changed = write_rates(2e-6, 4e-6)

    calls: dict[str, Any] = {}
    replace_runner(monkeypatch, lambda settings, serving: Runner(settings, calls, serving))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    driver.main([str(directory)])

    # Slime's parser takes the last value of the flag, and Slime reads the file once for each role.
    flag = "--megatron-config-path="
    paths = [argument.removeprefix(flag) for argument in calls["settings"].arguments if argument.startswith(flag)]
    args = worker_args(tmp_path, megatron_config_path=paths[-1])
    assert [role_arguments(args, role).lr for role in ("actor", "critic")] == [1e-6, 3e-6]
    # Reef changes neither the deployment's file nor the path in the job's settings.
    assert role_config.read_text() == changed and paths[0] == str(role_config)
    # The job runs again after a restart without the option, so its driver must not find the copy.
    restarted = Component(SETTINGS)
    restarted.write_driver_files(job, directory, restarted.prepare_driver_files(job))
    assert not (directory / ROLE_CONFIG_FILE).exists()


@dataclass(frozen=True)
class OldActorOptions:
    """The options of ``OldActorAlgorithm``."""

    old_actor: bool = False


class OldActorAlgorithm(PgAlgorithm):
    """The test family ``pg`` with an option that turns on Slime's old actor."""

    settings_type = OldActorOptions

    def configure_backend_args(self, args: Namespace) -> None:
        args.keep_old_actor = args.pg_old_actor


@pytest.mark.unit
@pytest.mark.parametrize("old_actor", [False, True])
def test_a_driver_whose_algorithm_turns_on_slimes_old_actor_trains_one_job(parsed, monkeypatch, old_actor):
    def configure(args, family, arguments):
        options, _ = family.parse_driver_options(arguments)
        family.apply_driver_options(args, options)
        family.configure_backend_args(args)
        return args, None

    # What loss_family_arguments does with the algorithm's options, without its import of Megatron's LoRA stack.
    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(SETTINGS)
    chosen = {"objective": f"{__name__}:OldActorAlgorithm", "algorithm_options": {"old-actor": old_actor}}
    job = replace(sft_job(component), parameters=chosen)
    # The deployment's own arguments leave the old actor off.
    assert not component.args.keep_old_actor
    assert component.can_keep_workers(job) is not old_actor


class SiblingRoleConfigAlgorithm(PgAlgorithm):
    """The test family ``pg`` with its own file of ``--megatron-config-path`` beside the deployment's. No test writes
    the file: only the driver needs it."""

    def configure_backend_args(self, args: Namespace) -> None:
        deployment = Path(args.megatron_config_path or "/models/megatron.yaml")
        args.megatron_config_path = str(deployment.with_name("algorithm.yaml"))


class NoRoleConfigAlgorithm(PgAlgorithm):
    """The test family ``pg`` without the deployment's file of ``--megatron-config-path``."""

    def configure_backend_args(self, args: Namespace) -> None:
        args.megatron_config_path = None


class SameRoleConfigAlgorithm(PgAlgorithm):
    """The test family ``pg`` with a function that could choose another file, and here keeps the deployment's."""

    def configure_backend_args(self, args: Namespace) -> None:
        pass


@pytest.mark.unit
@pytest.mark.parametrize(
    ("algorithm", "deployment_file", "selected"),
    [
        ("SiblingRoleConfigAlgorithm", "none", "/models/algorithm.yaml"),
        ("SiblingRoleConfigAlgorithm", "present", "algorithm.yaml"),
        ("SiblingRoleConfigAlgorithm", "deleted", "algorithm.yaml"),
        ("NoRoleConfigAlgorithm", "deleted", None),
        ("SameRoleConfigAlgorithm", "present", "megatron.yaml"),
    ],
)
def test_an_algorithm_that_can_choose_the_overrides_gets_the_deployments_path(
    role_config, tmp_path, monkeypatch, algorithm, deployment_file, selected
):
    def configure(args, family, arguments):
        family.configure_backend_args(args)
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    settings = SETTINGS
    if deployment_file != "none":
        settings = replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}"))
    component = Component(settings)
    if deployment_file == "deleted":
        role_config.unlink()
    job = replace(sft_job(component), parameters=parameters(f"{__name__}:{algorithm}"))
    directory = component.job_directory(job.job_id)
    directory.mkdir(parents=True)
    # An earlier attempt of the job left a copy, which the driver must not find.
    (directory / ROLE_CONFIG_FILE).write_text("stale")
    try:
        status = ran(component, job)
        assert status.state == "finished", status.error
        assert not component.can_keep_workers(job)
        assert component.idle_driver is None
    finally:
        component.close()

    calls: dict[str, Any] = {}
    replace_runner(monkeypatch, lambda settings, serving: Runner(settings, calls, serving))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    driver.main([str(directory)])
    # The arguments of the workers, as SlimeWorkers.start makes them from the settings that the driver gives it.
    args, _, _ = argument_module.job_slime_arguments(
        calls["settings"],
        objective_loss_family(job.parameters["objective"]),
        SlimeJobParameters.from_parameters(job.parameters),
    )
    assert args.megatron_config_path == (None if selected is None else str(tmp_path / selected))


@pytest.mark.unit
@pytest.mark.parametrize("objective", ["sao", SLIME_ALGORITHMS["pg"]])
def test_built_in_algorithms_and_those_without_backend_settings_train_with_the_jobs_copy(role_config, objective):
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    job = replace(sft_job(component), parameters=parameters(objective))
    directory = component.job_directory(job.job_id)
    component.write_driver_files(job, directory, component.prepare_driver_files(job))
    assert (directory / ROLE_CONFIG_FILE).read_text() == role_config.read_text()
    assert component.can_keep_workers(job)


@pytest.mark.unit
def test_closing_the_component_disposes_the_serving_session_that_a_driver_left(tmp_path, parsed):
    component = Component(SETTINGS)
    component.start_jobs()
    root = component.root
    # No session: closing starts no disposal.
    component.dispose_command = lambda lease: [  # type: ignore[method-assign]
        sys.executable,
        "-c",
        "raise SystemExit(5)",
    ]
    component.close()
    component = Component(SETTINGS)
    component.start_jobs()
    write_json(root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
    component.dispose_command = lambda lease: [  # type: ignore[method-assign]
        sys.executable,
        "-c",
        f"import pathlib; print('disposed'); pathlib.Path({str(root / SERVING_FILE)!r}).unlink()",
    ]
    component.close()
    assert not (root / SERVING_FILE).exists()
    assert "disposed" in (root / SERVING_LOG).read_text()


@pytest.mark.unit
@pytest.mark.parametrize("is_replaced", [False, True])
def test_the_disposal_leaves_a_session_that_started_after_the_components_check(
    tmp_path, parsed, monkeypatch, is_replaced
):
    component = Component(SETTINGS)
    session, lease = component.root / SERVING_FILE, "0" * 32
    newer = {"session": "rollout:abc", "lease": "1" * 32}
    write_json(session, {"session": "rollout:abc", "lease": lease})
    disposed: list[str] = []

    def run_disposal(command, **options):
        # The component read the record, and the disposal process did not yet.
        if is_replaced:
            write_json(session, newer)
        disposal.main(command[3:])

    monkeypatch.setattr(subprocess, "run", run_disposal)
    # The alarm would stay, and end the process of the tests later.
    monkeypatch.setattr(disposal, "set_disposal_deadline", lambda: None)
    monkeypatch.setattr("ray.init", lambda **options: None)
    monkeypatch.setattr("ray.shutdown", lambda: None)
    monkeypatch.setattr(slime_runner, "dispose_serving", lambda name, timeout_s: disposed.append(name))
    monkeypatch.setattr(slime_runner, "retire_lease", lambda retired, nodes: disposed.append(retired))
    component.close()

    assert disposed == ([] if is_replaced else ["rollout:abc", lease])
    assert read_json(session) == (newer if is_replaced else None)


@pytest.mark.unit
@pytest.mark.parametrize("has_earlier_lock", [False, True])
def test_a_serving_session_starts_and_ends_with_only_the_lock_of_the_drivers(stepped, monkeypatch, has_earlier_lock):
    # An earlier version locked a file of its own for the session. A service of another user could leave it, without
    # write access for this one, after its session ended. The lock of the drivers is writable.
    earlier_lock, session = stepped.root / "reef-serving.lock", stepped.root / SERVING_FILE
    if has_earlier_lock:
        earlier_lock.touch()
        earlier_lock.chmod(0o444)

    def earlier_locks() -> list[tuple[int, int]]:
        return [(path.stat().st_ino, path.stat().st_mode) for path in stepped.root.glob(earlier_lock.name)]

    created = earlier_locks()
    lock_file = slime_component.open_lock_file(stepped.root / DRIVER_LOCK_FILE)
    assert stepped.take_driver_lock(lock_file) is not None and not session.exists()
    os.close(lock_file)
    monkeypatch.setattr(slime_runner, "serving_session", lambda args: "rollout:abc")
    monkeypatch.setattr(slime_runner, "serving_config_digest", lambda _args: "digest-fixed")
    lease = slime_runner.serving_record(types.SimpleNamespace(), stepped.root)
    assert read_json(session) == {
        "session": "rollout:abc",
        "lease": lease,
        "config_digest": "digest-fixed",
    }

    stepped.close()
    assert not session.exists() and [event for _, event in driver_events(stepped)] == ["disposed"]
    assert earlier_locks() == created


#: The process of a training service that closes on the save root of its first argument, and so disposes the serving
#: session. With a second argument ``real``, the real command does that. The service ignores and blocks SIGALRM, which
#: the disposal's process inherits.
CLOSING_SERVICE = """
import signal, sys
from pathlib import Path
import pytest
from tests.support import slime_driver
signal.signal(signal.SIGALRM, signal.SIG_IGN)
signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGALRM,))
slime_driver.stub_slime_parser(Path(sys.argv[1]), pytest.MonkeyPatch())
service = slime_driver.new_service()
if sys.argv[2:] == ["real"]:
    service.disposal = None
service.close()
"""


def is_lock_taken(path: Path) -> bool:
    """Whether another open file holds the lock of the file ``path``."""
    lock = slime_component.locked_file(path)
    if lock is not None:
        os.close(lock)
    return lock is None


def is_driver_lock_taken(root: Path) -> bool:
    """Whether a component, a driver or a disposal of the save root ``root`` holds the lock of the drivers."""
    return is_lock_taken(root / DRIVER_LOCK_FILE)


@pytest.mark.unit
def test_no_driver_starts_until_the_disposal_of_a_killed_service_ended(tmp_path, parsed, caplog):
    session, held = tmp_path / SERVING_FILE, tmp_path / "held-disposal"
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    held.touch()
    component = None
    try:
        kill_service_at((tmp_path / "disposing").exists, CLOSING_SERVICE, tmp_path)
        component = new_service()
        component.start_jobs()
        component.submit(sft_job(component))
        wait_until(lambda: "job job-0 waits" in caplog.text)
        # The disposal still runs. A driver that started now could reuse the session that it ends.
        assert session.exists() and not (tmp_path / "driver-events").exists()
        held.unlink()
        wait_until(lambda: component.status("job-0").state != "running")
        assert component.status("job-0").state == "finished", component.status("job-0").error
        assert not session.exists()
        assert [event for _, event in driver_events(component)] == ["disposed", "start", "train job-0"]
    finally:
        held.unlink(missing_ok=True)
        if component is not None:
            component.close()


@pytest.mark.unit
@pytest.mark.parametrize("keeps_record", [False, True])
def test_a_disposal_that_hangs_ends_and_the_next_close_disposes_the_session(stepped, monkeypatch, keeps_record):
    session, record = stepped.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)
    markers = [stepped.root / name for name in ("held-disposal", "short-deadline")]
    for marker in markers:
        marker.touch()
    # The kernel ends the disposal long before. Without its deadline, this limit fails the test.
    monkeypatch.setattr(slime_component, "DISPOSAL_TIMEOUT_S", 120)
    # While a driver of the component still runs, the disposal keeps the record.
    stepped.has_unstopped_driver = keeps_record
    with pytest.raises(subprocess.CalledProcessError) as raised:
        stepped.close()
    assert raised.value.returncode == -signal.SIGALRM
    assert ("--dispose-and-keep-record" in raised.value.cmd) is keeps_record

    stepped.has_unstopped_driver = False
    stepped.drop_driver_lock()
    assert read_json(session) == record and not is_driver_lock_taken(stepped.root)
    for marker in markers:
        marker.unlink()
    stepped.close()
    assert not session.exists() and [event for _, event in driver_events(stepped)] == ["disposed"]


@pytest.mark.unit
def test_a_disposal_whose_import_of_ray_hangs_ends_after_its_service_was_killed(tmp_path, parsed):
    session, record = tmp_path / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)
    held, held_ray = tmp_path / "held-disposal", tmp_path / "ray.py"
    held.touch()
    # The real command runs in the save root, so it imports this file as Ray.
    held_ray.write_text(HELD_RAY)
    try:
        kill_service_at((tmp_path / "disposing").exists, CLOSING_SERVICE, tmp_path, "real")
        assert is_driver_lock_taken(tmp_path), "the disposal ended with its service"
        (tmp_path / "short-deadline").touch()
        wait_until(lambda: not is_driver_lock_taken(tmp_path))
        assert read_json(session) == record
    finally:
        # A disposal without a deadline ends now too.
        held.unlink()
    held_ray.unlink()
    component = new_service()
    component.close()
    assert not session.exists() and [event for _, event in driver_events(component)] == ["disposed"]


@pytest.mark.unit
def test_a_disposal_that_hangs_before_its_own_deadline_begins_ends_with_the_close(stepped, monkeypatch):
    session, record = stepped.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)
    # As an interpreter that hangs at its start.
    stepped.disposal = "import time; time.sleep(600)"
    with monkeypatch.context() as patch:
        patch.setattr(slime_component, "DISPOSAL_TIMEOUT_S", 0.1)
        with pytest.raises(subprocess.TimeoutExpired):
            stepped.close()
    assert read_json(session) == record and not is_driver_lock_taken(stepped.root)
    stepped.disposal = DISPOSAL
    stepped.close()
    assert not session.exists()


#: A disposal of the serving session, which runs in the save root. It adds a line to ``disposals``, and it fails while
#: the file ``unreachable`` exists. As the real one, it keeps the record if the component asks for that.
DISPOSAL = f"""
import sys
from pathlib import Path
with open("disposals", "a") as disposals:
    disposals.write("disposal\\n")
if Path("unreachable").exists():
    sys.exit("the Ray cluster does not answer")
if sys.argv[1] == "--dispose":
    Path({SERVING_FILE!r}).unlink()
"""


@pytest.mark.unit
def test_a_process_that_a_disposal_left_does_not_keep_the_lock_of_the_drivers(stepped):
    write_json(stepped.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
    (stepped.root / "leaving-child").touch()
    stepped.close()
    [(_, started), (_, ended_last)] = driver_events(stepped)
    child = int(started.removeprefix("child "))
    try:
        os.kill(child, 0)
        assert not is_driver_lock_taken(stepped.root), "the child still has the lock"
    finally:
        os.kill(child, signal.SIGKILL)
    assert ended_last == "disposed" and not (stepped.root / SERVING_FILE).exists()


@pytest.mark.unit
@pytest.mark.skipif(os.geteuid() == 0, reason="root opens every file")
def test_a_log_that_another_service_left_does_not_keep_the_serving_session(stepped, caplog):
    session, earlier_log = stepped.root / SERVING_FILE, stepped.root / SERVING_LOG
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    earlier_log.write_text("an earlier disposal\n")
    earlier_log.chmod(0o444)
    created = earlier_log.stat()
    stepped.disposal = DISPOSAL
    (stepped.root / "unreachable").touch()

    def disposals() -> int:
        return len((stepped.root / "disposals").read_text().splitlines())

    # A disposal that fails runs once for each close, and its output is in a log of this service.
    with pytest.raises(subprocess.CalledProcessError):
        stepped.close()
    assert disposals() == 1 and session.exists() and stepped.driver_lock is None
    [own_log] = stepped.root.glob("reef-serving-*.log")
    assert "the Ray cluster does not answer" in own_log.read_text() and str(own_log) in caplog.text

    (stepped.root / "unreachable").unlink()
    stepped.close()
    assert disposals() == 2 and not session.exists()
    # The earlier log is the same file, with the same content and permissions.
    kept = earlier_log.stat()
    assert (kept.st_ino, kept.st_mode, earlier_log.read_text()) == (
        created.st_ino,
        created.st_mode,
        "an earlier disposal\n",
    )


#: ``DISPOSAL`` that removes the session only while the lock of the drivers is taken, so that no driver can start.
LOCKED_DISPOSAL = f"""
import fcntl, sys
from pathlib import Path
with open({DRIVER_LOCK_FILE!r}) as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        Path({SERVING_FILE!r}).unlink()
    else:
        sys.exit("a driver could start during the disposal")
"""


def refuse_signals(patch: pytest.MonkeyPatch) -> None:
    """Make each stop of a driver that ignores the end of its input fail soon: the driver takes no signal."""

    def _refuse(process_group: int, signal_number: int) -> None:
        raise PermissionError("the driver takes no signal")

    patch.setattr(os, "killpg", _refuse)
    patch.setattr(slime_component, "DRIVER_STOP_TIMEOUT_S", 0.1)


def prevent_stop(component: SlimeTrainingComponent, patch: pytest.MonkeyPatch) -> None:
    """Make each stop of the idle driver of ``component`` fail soon: the driver takes no signal, and it hangs when its
    input ends, after the event ``stuck``. A later stop must wait for cleanup or kill the process."""
    (component.job_directory(component.idle_driver.job.job_id) / "stuck").touch()
    refuse_signals(patch)


@pytest.mark.unit
@pytest.mark.parametrize("failing", [("driver",), ("session",), ("driver", "session")])
def test_a_failed_close_releases_what_it_can_and_the_next_close_releases_the_rest(stepped, monkeypatch, failing):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, session = stepped.idle_driver.process, stepped.root / SERVING_FILE
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    stepped.disposal = DISPOSAL

    with monkeypatch.context() as patch:
        if "driver" in failing:
            prevent_stop(stepped, patch)
        if "session" in failing:
            (stepped.root / "unreachable").touch()
        expected = subprocess.CalledProcessError if "session" in failing else PermissionError
        with pytest.raises(expected) as raised:
            stepped.close()

    # The failure of one resource leaves the other released, and the error of each failure is in the traceback.
    assert (process.poll() is None) is ("driver" in failing)
    assert process.stdin.closed
    # The record stays after a failed disposal, and also after a successful one while the driver runs.
    assert session.exists()
    if failing == ("driver", "session"):
        assert isinstance(raised.value.__context__, PermissionError)
    last_event = "stuck" if "driver" in failing else "close"
    wait_until(lambda: driver_events(stepped)[-1][1] == last_event)

    def close_again() -> None:
        """Close with a short time for the driver's stop, which kills the driver before it confirms the release."""
        monkeypatch.setattr(slime_component, "DRIVER_STOP_TIMEOUT_S", 0.1)
        if "driver" in failing:
            with pytest.raises(RuntimeError, match=f"exit status {-signal.SIGKILL};"):
                stepped.close()
        else:
            stepped.close()

    (stepped.root / "unreachable").unlink(missing_ok=True)
    close_again()
    assert process.poll() is not None and stepped.idle_driver is None and not session.exists()
    # The released session is not disposed again, also when a session started since.
    newer = {"session": "rollout:abc", "lease": "1" * 32}
    write_json(session, newer)
    close_again()
    assert read_json(session) == newer
    assert len((stepped.root / "disposals").read_text().splitlines()) == (2 if "session" in failing else 1)
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", last_event]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("has_session", "failing"),
    [
        # The first close finds no session, or disposes the one it finds, and cannot stop the driver.
        (False, "driver"),
        (True, "driver"),
        # The first close cannot dispose the session, which another component then replaces.
        (True, "session"),
    ],
)
def test_a_later_close_leaves_the_session_of_another_component(stepped, monkeypatch, has_session, failing):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, session = stepped.idle_driver.process, stepped.root / SERVING_FILE
    disposals = stepped.root / "disposals"
    disposals.touch()
    stepped.disposal = DISPOSAL
    if has_session:
        write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    with monkeypatch.context() as patch:
        if failing == "driver":
            prevent_stop(stepped, patch)
        else:
            (stepped.root / "unreachable").touch()
        with pytest.raises(PermissionError if failing == "driver" else subprocess.CalledProcessError):
            stepped.close()
    if failing == "driver":
        wait_until(lambda: driver_events(stepped)[-1][1] == "stuck")
    (stepped.root / "unreachable").unlink(missing_ok=True)

    # The sessions of one save root have the same name, and each has a lease of its own.
    newer = {"session": "rollout:abc", "lease": "1" * 32}
    write_json(session, newer)
    if failing == "driver":
        monkeypatch.setattr(slime_component, "DRIVER_STOP_TIMEOUT_S", 0.1)
        for _ in range(2):
            with pytest.raises(RuntimeError, match=f"exit status {-signal.SIGKILL};"):
                stepped.close()
    else:
        stepped.close()

    assert read_json(session) == newer
    assert process.poll() is not None and stepped.idle_driver is None
    # Only the first close disposed a session.
    assert len(disposals.read_text().splitlines()) == (1 if has_session else 0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stopped_by", "is_replaced"),
    # A later close stops the driver, or the thread that hands the driver over to another service.
    [("close", False), ("close", True), ("handover", False)],
)
def test_the_record_of_a_disposed_session_stays_until_the_idle_driver_ended(
    stepped, monkeypatch, stopped_by, is_replaced
):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, session = stepped.idle_driver.process, stepped.root / SERVING_FILE
    held_close = stepped.job_directory("job-0") / "held-close"
    held_close.touch()
    record = {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)

    try:
        with monkeypatch.context() as patch:
            refuse_signals(patch)
            with pytest.raises(PermissionError, match="the driver takes no signal"):
                stepped.close()
        assert process.poll() is None and read_json(session) == record and is_driver_lock_taken(stepped.root)
    finally:
        held_close.unlink()
        process.wait()

    if is_replaced:
        record = {"session": "rollout:abc", "lease": "1" * 32}
        write_json(session, record)
    else:

        def _refuse(path: Path, missing_ok: bool = False) -> None:
            raise PermissionError(f"cannot remove {path}")

        # The driver ended, and the record cannot be removed yet. No other service can start a driver meanwhile.
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", _refuse)
            with pytest.raises(PermissionError, match="cannot remove"):
                stepped.close()
        assert read_json(session) == record and is_driver_lock_taken(stepped.root)

    if stopped_by == "close":
        stepped.close()
    else:
        request = take_request(stepped)
        try:
            stepped.hand_over_idle_driver()
        finally:
            os.close(request)
    assert stepped.idle_driver is None and not is_driver_lock_taken(stepped.root)
    # Only the record of the disposed session is gone, and no call disposed a session again.
    assert read_json(session) == (record if is_replaced else None)
    stepped.close()
    assert [event for _, event in driver_events(stepped)].count("disposed") == 1


@pytest.mark.unit
def test_a_close_leaves_the_session_while_the_driver_of_an_earlier_service_runs(stepped):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    held_close, session = stepped.job_directory("job-0") / "held-close", stepped.root / SERVING_FILE
    held_close.touch()
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    orphan = lose_service(stepped)

    def close_new_service() -> None:
        replacement = new_service()
        replacement.dispose_command = lambda lease: [sys.executable, "-c", LOCKED_DISPOSAL]
        replacement.close()
        assert replacement.driver_lock is None

    try:
        close_new_service()
        assert session.exists() and orphan.poll() is None
    finally:
        held_close.unlink()
        orphan.wait()
    # No driver uses the session now, and none can start on it during the disposal.
    close_new_service()
    assert not session.exists()


@pytest.mark.unit
@pytest.mark.parametrize("is_replaced", [False, True])
def test_a_close_disposes_the_session_of_its_own_driver_that_no_signal_stopped(stepped, monkeypatch, is_replaced):
    driver_metrics, events = stepped.driver_metrics, stepped.root / "driver-events"
    drivers: list[subprocess.Popen[bytes]] = []
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "hanging").touch()

    def cancel_then_stop(process, job, directory):
        drivers.append(process)
        wait_until(lambda: events.exists() and "train job-0" in events.read_text())
        stepped.cancel(job.job_id)
        return driver_metrics(process, job, directory)

    session, held, disposing = (stepped.root / name for name in (SERVING_FILE, "held-disposal", "disposing"))
    record = {"session": "rollout:abc", "lease": "0" * 32}
    try:
        with monkeypatch.context() as patch:
            refuse_signals(patch)
            patch.setattr(stepped, "driver_metrics", cancel_then_stop)
            ran(stepped, sft_job(stepped))
        write_json(session, record)
        held.touch()
        with ThreadPoolExecutor(max_workers=1) as pool:
            closing = pool.submit(stepped.close)
            try:
                wait_until(disposing.exists, timeout_seconds=120)
                if is_replaced:
                    # What a driver that is still starting does: it records a new session while the old one ends.
                    record = {"session": "rollout:abc", "lease": "1" * 32}
                    write_json(session, record)
            finally:
                held.unlink()
            with pytest.raises(RuntimeError, match="exit status None;"):
                closing.result()
        # The old session is disposed. The driver can still change the record, so the close leaves it.
        assert drivers[0].poll() is None and driver_events(stepped)[-1][1] == "disposed"
        assert read_json(session) == record
        assert slime_component.locked_file(stepped.root / DRIVER_LOCK_FILE) is None
    finally:
        for process in drivers:
            process.kill()
            process.wait()

    # The service ends too. The next one finds the record, and its close disposes what the driver could have started.
    stepped.has_unstopped_driver = False
    stepped.drop_driver_lock()
    new_service().close()
    assert [event for _, event in driver_events(stepped)][-2:] == ["disposed", "disposed"] and not session.exists()


@pytest.mark.unit
@pytest.mark.parametrize("ending", [signal.SIGTERM, signal.SIGKILL])
def test_a_driver_that_ends_just_before_the_stop_must_confirm_the_release(stepped, monkeypatch, ending):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, killpg = stepped.idle_driver, os.killpg

    def end_then_signal(process_group, signal_number):
        # The driver ends, and its exit status is read, between the component's check and the signal.
        idle.process.send_signal(ending)
        idle.process.wait()
        with pytest.raises(ProcessLookupError) as missing:
            killpg(process_group, signal_number)
        raise missing.value

    with monkeypatch.context() as patch:
        patch.setattr(os, "killpg", end_then_signal)
        if ending == signal.SIGTERM:
            stepped.close()
        else:
            with pytest.raises(RuntimeError, match=f"exit status {-signal.SIGKILL};"):
                stepped.close()
    assert stepped.idle_driver is None and idle.requests.closed


@pytest.mark.unit
def test_a_driver_whose_stop_failed_gets_no_other_job_and_no_successor(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    with monkeypatch.context() as patch:
        prevent_stop(stepped, patch)
        with pytest.raises(PermissionError):
            stepped.stop_idle_driver()
    wait_until(lambda: driver_events(stepped)[-1][1] == "stuck")

    # Retrying SIGTERM during cleanup cannot make the driver report a successful release.
    with monkeypatch.context() as patch:
        patch.setattr(slime_component, "DRIVER_STOP_TIMEOUT_S", 0.1)
        for job_id in ("job-1", "job-2"):
            status = ran(stepped, continuing_job(stepped, "job-0", job_id))
            assert status.state == "failed" and f"exit status {-signal.SIGKILL};" in status.error
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "stuck"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("caller", "marker", "exit_status"),
    [
        ("job", "failing-close", RELEASE_FAILED_EXIT_STATUS),
        ("archive", "failing-close", RELEASE_FAILED_EXIT_STATUS),
        ("release", "failing-close", RELEASE_FAILED_EXIT_STATUS),
        ("close", "failing-close", RELEASE_FAILED_EXIT_STATUS),
        # The driver takes SIGTERM but does not end in time.
        ("archive", "stuck", -signal.SIGKILL),
        # The driver ended by itself before the call.
        ("job", "killed", -signal.SIGKILL),
        ("archive", "killed", -signal.SIGKILL),
        ("release", "killed", -signal.SIGKILL),
        ("close", "killed", -signal.SIGKILL),
    ],
)
def test_the_caller_that_stops_the_idle_driver_and_each_later_one_get_its_release_failure(
    stepped, monkeypatch, caller, marker, exit_status
):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, save_root = stepped.idle_driver, scenario_save_root(stepped.root, "s")
    session = stepped.root / SERVING_FILE
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    stepped.disposal = DISPOSAL
    if marker == "killed":
        idle.process.kill()
        idle.process.wait()
    else:
        (stepped.job_directory("job-0") / marker).touch()

    job_ids = iter(("job-1", "job-2"))

    def run_other_scenarios_job() -> None:
        status = ran(stepped, replace(sft_job(stepped, next(job_ids)), scenario="other"))
        assert status.state == "failed"
        raise RuntimeError(status.error)

    calls = {
        "job": run_other_scenarios_job,
        "archive": lambda: stepped.archive_scenario("s"),
        "release": lambda: stepped.release_job_resources(idle),
        "close": stepped.close,
    }
    failure = f"driver of job job-0 did not confirm the release of its workers .exit status {exit_status};"
    with monkeypatch.context() as patch:
        if marker == "stuck":
            patch.setattr(slime_component, "DRIVER_STOP_TIMEOUT_S", 0.1)
        with pytest.raises(RuntimeError, match=failure) as raised:
            calls[caller]()

    # The driver's log can hold the samples of a scenario that is not the caller's.
    assert "the workers did not end" not in str(raised.value)
    assert idle.process.returncode == exit_status and stepped.idle_driver is None
    # Only ``close`` disposes the session, also when it fails.
    assert session.exists() is (caller != "close")

    # A retry gets the same failure, and so does each other call. A closed component takes no job.
    for later in ("archive", "close") if caller == "close" else ("job", "archive", "close"):
        with pytest.raises(RuntimeError, match=failure):
            calls[later]()
    # Nothing is left to release.
    calls["release"]()
    # No call archived the scenario or started a driver.
    assert save_root.is_dir() and not session.exists()
    assert [event for _, event in driver_events(stepped)].count("start") == 1


@pytest.mark.unit
def test_a_close_while_a_job_ends_gets_the_release_failure_of_its_driver(stepped, monkeypatch):
    driver_metrics = stepped.driver_metrics

    def keep_then_close(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        # Another thread closes the component. It then waits for the job thread, which runs this.
        stepped.closed = True
        return metrics

    monkeypatch.setattr(stepped, "driver_metrics", keep_then_close)
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "failing-close").touch()
    # A closed component writes no result, so the job resumes after a restart.
    assert ran(stepped, sft_job(stepped)).state == "running"

    with pytest.raises(RuntimeError, match="did not confirm the release"):
        stepped.close()
    assert stepped.idle_driver is None


class FakeDriver:
    """A driver process that runs until one of ``ends_on``: the name of a signal, or ``eof`` for the end of its input.

    It ends with the exit status ``status``. The signals in ``refused`` cannot be sent to it. ``steps`` is what
    ``stop_driver`` did with it, in order.
    """

    pid = 4242

    def __init__(self, ends_on: str, refused: tuple[str, ...] = (), status: int = 0) -> None:
        self.ends_on, self.refused, self.status = ends_on, refused, status
        self.returncode: int | None = None
        self.stdin = types.SimpleNamespace(close=self.close_input, closed=False)
        self.steps: list[str] = []

    def poll(self) -> int | None:
        if self.ends_on in self.steps:
            self.returncode = self.status
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.steps.append("wait" if timeout is None else "wait with timeout")
        if self.poll() is None:
            assert timeout is not None, "the driver never ends"
            raise subprocess.TimeoutExpired("driver", timeout)
        return self.status

    def close_input(self) -> None:
        self.stdin.closed = True
        if "eof" not in self.steps:
            self.steps.append("eof")

    def signal_group(self, process_group: int, signal_number: int) -> None:
        name = signal.Signals(signal_number).name
        if name in self.refused:
            self.steps.append(f"refused {name}")
            raise PermissionError(name)
        self.steps.append(name)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ends_on", "refused", "steps"),
    [
        # The input of a driver that takes SIGTERM stays open until the driver ended.
        ("SIGTERM", (), ["SIGTERM", "wait with timeout", "eof"]),
        ("SIGKILL", (), ["SIGTERM", "wait with timeout", "SIGKILL", "wait", "eof"]),
        ("eof", ("SIGTERM",), ["refused SIGTERM", "eof", "wait with timeout"]),
        ("SIGKILL", ("SIGTERM",), ["refused SIGTERM", "eof", "wait with timeout", "SIGKILL", "wait"]),
        # No signal ends the driver: the stop fails after one wait with a timeout, and the input is closed.
        ("nothing", ("SIGKILL",), ["SIGTERM", "wait with timeout", "refused SIGKILL", "eof"]),
        ("nothing", ("SIGTERM", "SIGKILL"), ["refused SIGTERM", "eof", "wait with timeout", "refused SIGKILL"]),
    ],
)
def test_a_stop_escalates_and_closes_the_drivers_input(monkeypatch, ends_on, refused, steps):
    process = FakeDriver(ends_on, refused)
    monkeypatch.setattr(os, "killpg", process.signal_group)
    if ends_on == "nothing":
        with pytest.raises(PermissionError, match="SIGKILL"):
            slime_component.stop_driver(process)
    else:
        assert slime_component.stop_driver(process)
    assert process.steps == steps


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ends_on", "status", "is_replaceable"),
    [
        ("SIGTERM", signal.SIGTERM, True),
        # The job failed when the signal came, and the driver still released the workers.
        ("SIGTERM", 1, True),
        ("SIGTERM", RELEASE_FAILED_EXIT_STATUS, False),
        ("SIGTERM", -signal.SIGTERM, False),
        ("SIGTERM", -signal.SIGSEGV, False),
        ("SIGKILL", -signal.SIGKILL, False),
        # The driver ended by itself before the stop.
        ("nothing", 1, True),
        ("nothing", signal.SIGTERM, True),
        ("nothing", -signal.SIGKILL, False),
        ("nothing", RELEASE_FAILED_EXIT_STATUS, False),
    ],
)
def test_the_exit_status_tells_whether_a_new_driver_can_replace_the_idle_one(
    stepped, monkeypatch, ends_on, status, is_replaceable
):
    process = FakeDriver(ends_on, status=status)
    if ends_on == "nothing":
        process.returncode = status
    monkeypatch.setattr(os, "killpg", process.signal_group)
    stepped.idle_driver = slime_component.IdleDriver(process, process.stdin, sft_job(stepped))
    for _ in range(2):
        if is_replaceable:
            stepped.stop_idle_driver()
        else:
            with pytest.raises(RuntimeError, match=f"exit status {status};"):
                stepped.stop_idle_driver()
        assert stepped.idle_driver is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("has_pipe", "has_result", "status", "is_released"),
    [
        # The driver waited for its next job, but the component had not read the result yet.
        (True, True, -signal.SIGKILL, False),
        # The driver trained the job.
        (True, False, -signal.SIGKILL, False),
        (False, False, -signal.SIGKILL, False),
        # The driver had no next job, and its release of the workers did not end.
        (False, True, -signal.SIGKILL, False),
        # ``driver.main`` never ends with this status.
        (False, False, 3, False),
        # The job failed, or a signal ended the driver, and the driver then released its workers.
        (True, False, 1, True),
        (False, False, 1, True),
        (False, False, int(signal.SIGTERM), True),
    ],
)
def test_a_driver_that_ended_by_itself_must_confirm_the_release(stepped, has_pipe, has_result, status, is_released):
    process = FakeDriver("nothing")
    process.returncode = status
    if not has_pipe:
        process.stdin = None
    save_root, directory = scenario_save_root(stepped.root, "s"), stepped.job_directory("job-0")
    save_root.mkdir(parents=True)
    directory.mkdir()
    (directory / DRIVER_LOG).write_text("out of memory")
    if has_result:
        write_json(directory / DRIVER_RESULT_FILE, {"metrics": {}})

    # A driver that wrote its result reports the metrics with the failure.
    failure_type = JobFailedWithMetricsError if has_result else RuntimeError
    with pytest.raises(failure_type, match=f"exited with {status}; the end of {DRIVER_LOG}:\nout of memory"):
        stepped.driver_metrics(process, sft_job(stepped), directory)

    if is_released:
        stepped.archive_scenario("s")
        assert not save_root.exists()
        return
    failure = f"driver of job job-0 did not confirm the release of its workers (exit status {status};"
    refused = ran(stepped, sft_job(stepped, "job-1"))
    assert refused.state == "failed" and failure in refused.error
    with pytest.raises(RuntimeError, match="driver of job job-0 did not confirm the release"):
        stepped.archive_scenario("s")
    # No call archived the scenario or started a driver.
    assert save_root.is_dir() and not (stepped.root / "driver-events").exists()


@pytest.mark.unit
@pytest.mark.parametrize("status", [0, RELEASE_FAILED_EXIT_STATUS])
def test_the_retry_of_a_refused_stop_reports_how_the_release_ended_since(stepped, monkeypatch, status):
    process = FakeDriver("release", refused=("SIGTERM", "SIGKILL"), status=status)
    monkeypatch.setattr(os, "killpg", process.signal_group)
    stepped.idle_driver = slime_component.IdleDriver(process, process.stdin, sft_job(stepped))
    # The driver still runs, so each call tries again.
    for _ in range(2):
        with pytest.raises(PermissionError):
            stepped.stop_idle_driver()
        assert stepped.idle_driver is not None and stepped.release_failure is None

    # The first call closed the input, so the driver released its workers after that call.
    process.steps.append("release")
    if status == 0:
        stepped.stop_idle_driver()
    else:
        with pytest.raises(RuntimeError, match=f"exit status {status};"):
            stepped.stop_idle_driver()
    assert stepped.idle_driver is None


@pytest.mark.unit
@pytest.mark.parametrize("waiting", ["a job", "an archive of its scenario"])
def test_an_idle_driver_stops_only_for_a_service_that_waits_and_a_refused_stop_is_tried_again(
    stepped, monkeypatch, waiting
):
    process = FakeDriver("release", refused=("SIGTERM", "SIGKILL"))
    monkeypatch.setattr(os, "killpg", process.signal_group)
    stepped.idle_driver = slime_component.IdleDriver(process, process.stdin, sft_job(stepped))
    stepped.hand_over_idle_driver()
    unrelated = slime_component.locked_file(slime_component.scenario_lock_file(stepped.root, "other"))
    try:
        stepped.hand_over_idle_driver()
    finally:
        os.close(unrelated)
    assert process.steps == [] and stepped.idle_driver is not None

    if waiting == "a job":
        request = take_request(stepped)
    else:
        request = slime_component.locked_file(slime_component.scenario_lock_file(stepped.root, "s"))
    try:
        stepped.hand_over_idle_driver()
        assert "refused SIGKILL" in process.steps
        assert stepped.idle_driver is not None and stepped.release_failure is None
        # The first stop closed the input, so the driver released its workers after it.
        process.steps.append("release")
        stepped.hand_over_idle_driver()
        assert stepped.idle_driver is None and stepped.release_failure is None
    finally:
        os.close(request)


@pytest.mark.unit
def test_no_driver_replaces_one_that_no_signal_stopped_after_its_job(stepped, monkeypatch):
    process = FakeDriver("nothing", refused=("SIGTERM", "SIGKILL"))
    monkeypatch.setattr(os, "killpg", process.signal_group)
    job = sft_job(stepped)
    stepped.submit(job)
    stepped.cancel(job.job_id)
    with pytest.raises(PermissionError):
        stepped.driver_metrics(process, job, stepped.job_directory(job.job_id))
    # The component keeps no handle of the driver, which still runs.
    assert stepped.idle_driver is None
    with pytest.raises(RuntimeError, match="exit status None;"):
        stepped.stop_idle_driver()


class Runner:
    """The runner a driver starts: records its settings, the job it ran, and its close."""

    def __init__(self, settings: SlimeSettings, calls: dict[str, Any], serving: bool = False) -> None:
        calls["settings"] = settings
        calls["serving"] = serving
        self.calls = calls

    def run(self, job: TrainingJob, directory: Path) -> dict[str, Any]:
        self.calls["job"] = job
        return {"train/loss": 0.25}

    def close(self) -> None:
        self.calls["closed"] = True


def replace_runner(patch: pytest.MonkeyPatch, make_runner: Callable[[SlimeSettings, bool], Runner]) -> None:
    """Let ``SlimeWorkers.start`` take only the runner of ``make_runner``, which gets the settings and ``serving``."""

    def _start(workers, settings, job, directory, *, serving):
        workers.is_released = False
        workers.runner = make_runner(settings, serving)
        return workers.runner

    patch.setattr(slime_runner.SlimeWorkers, "start", _start)


def job_directory(root: Path, data: JobData, rollout: bool) -> Path:
    directory = root / "reef-jobs" / "job-0"
    start = root / "reef-starts" / "base"
    start.mkdir(parents=True)
    SlimeStart(None, None, {}, None).write(start)
    job_parameters = {
        **parameters("sft"),
        **({"harbor": {}} if rollout else {}),
    }
    # The job file that LocalJobComponent.submit writes: the job data reference with its local path and its tasks'.
    ref = job_data_ref(data)
    write_json(
        directory / JOB_FILE,
        {
            "scenario": "s",
            "start": str(start),
            "data": {**ref.to_dict(), "path": str(ref.path), "task_paths": [str(path) for path in ref.task_paths]},
            "parameters": job_parameters,
        },
    )
    write_json(directory / DRIVER_FILE, settings_to_json(SETTINGS))
    return directory


@pytest.mark.unit
@pytest.mark.parametrize(("task_job", "session"), [(False, False), (True, False), (False, True)])
def test_the_driver_uses_the_serving_session_for_a_task_job_and_while_one_runs(
    tmp_path, monkeypatch, task_job, session
):
    calls: dict[str, Any] = {}
    replace_runner(monkeypatch, lambda settings, serving: Runner(settings, calls, serving))
    (tmp_path / "add").mkdir()
    data = JobData("tasks", (TaskSample(tmp_path / "add"),)) if task_job else batch_for(0)
    directory = job_directory(tmp_path, data, task_job)
    if session:
        write_json(tmp_path / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
    # The input is at its end, as after the component's process ended: the driver closes after the job.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    driver.main([str(directory)])

    arguments = calls["settings"].arguments
    # A trajectory job without a session starts no rollout engines; a job on the session keeps the
    # deployment's options, which the session's engines started with.
    serving = task_job or session
    assert calls["serving"] is serving
    assert arguments == (SETTINGS.arguments if serving else (*SETTINGS.arguments, NO_ROLLOUT_ENGINES))
    assert calls["job"].job_id == "job-0" and calls["closed"]
    metrics = json.loads((directory / DRIVER_RESULT_FILE).read_text())["metrics"]
    assert metrics["train/loss"] == 0.25 and metrics["driver_uptime_s"] >= 0.0
    assert set(metrics) == {"train/loss", "driver_uptime_s"}


@pytest.mark.unit
@pytest.mark.parametrize("saved_step", [0, 2])
def test_a_failed_job_still_closes_the_driver(tmp_path, monkeypatch, saved_step):
    calls: dict[str, Any] = {}

    class Failing(Runner):
        def run(self, job, directory):
            raise RuntimeError("the workers died")

    replace_runner(monkeypatch, lambda settings, serving: Failing(settings, calls, serving))
    directory = job_directory(tmp_path, batch_for(0), False)
    if saved_step:
        checkpoint = {"step": saved_step, "path": "start", "artifact_path": "start", "metrics": {}}
        write_json(directory / CHECKPOINTS_FILE, {"checkpoints": [checkpoint]})
    with pytest.raises(RuntimeError, match="the workers died"):
        driver.main([str(directory)])
    assert calls["closed"] and not (directory / DRIVER_RESULT_FILE).exists()
    # The runner recorded no steps, so the job failed before its training loop.
    assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": saved_step}}


@pytest.mark.unit
@pytest.mark.parametrize("released_by", ["the failed start", "the end of the driver", "an interrupted close"])
def test_a_failed_release_has_an_exit_status_of_its_own(tmp_path, monkeypatch, capsys, released_by):
    class Unreleased(Runner):
        def close(self):
            if released_by == "an interrupted close":
                raise SystemExit("the workers did not end")
            raise RuntimeError("the workers did not end")

    def start(workers, settings, job, directory, *, serving):
        workers.is_released = False
        if released_by == "the failed start":
            workers.resources = Unreleased(settings, {})
            raise RuntimeError("the workers did not start")
        workers.runner = Unreleased(settings, {})
        return workers.runner

    monkeypatch.setattr(slime_runner.SlimeWorkers, "start", start)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    with pytest.raises(SystemExit) as exited:
        driver.main([str(job_directory(tmp_path, batch_for(0), False))])
    assert exited.value.code == RELEASE_FAILED_EXIT_STATUS
    assert "the workers did not end" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize("ending", ["release", "failed release", "failed sync"])
def test_the_removal_of_the_marker_is_durable_before_the_driver_reports_the_release(
    tmp_path, monkeypatch, exit_calls, ending
):
    failed_status = (os._exit, RELEASE_FAILED_EXIT_STATUS)
    marker = tmp_path / UNRELEASED_DRIVER_FILE
    synced: list[tuple[Path, bool, list[tuple[Any, ...]]]] = []

    class EndingRunner(Runner):
        def close(self):
            assert marker.exists()
            if ending == "failed release":
                raise RuntimeError("the workers did not end")

    def sync(path: Path) -> None:
        synced.append((path, marker.exists(), list(exit_calls)))
        if ending == "failed sync":
            raise OSError("the disk failed")

    replace_runner(monkeypatch, lambda settings, serving: EndingRunner(settings, {}))
    monkeypatch.setattr(driver, "fsync_dir", sync)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    arguments = [str(job_directory(tmp_path, batch_for(0), False))]
    if ending == "release":
        driver.main(arguments)
    else:
        with pytest.raises(SystemExit if ending == "failed release" else OSError):
            driver.main(arguments)

    # The sync comes after the removal, and the status of a failed release stays until the sync ended.
    assert synced == ([] if ending == "failed release" else [(tmp_path, False, [failed_status])])
    assert exit_calls == ([] if ending == "release" else [failed_status])
    assert marker.exists() is (ending == "failed release")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("step", "cause", "status"),
    [
        ("connection to Ray", "signal", signal.SIGTERM),
        ("reservation of the GPUs", "signal", RELEASE_FAILED_EXIT_STATUS),
        ("reservation of the GPUs", "error", RELEASE_FAILED_EXIT_STATUS),
    ],
)
def test_a_reservation_that_did_not_return_its_placement_group_is_a_failed_release(
    tmp_path, monkeypatch, capsys, exit_calls, step, cause, status
):
    events: list[str] = []

    def reach(event: str) -> None:
        events.append(event)
        if event == step:
            if cause == "error":
                raise RuntimeError("an actor on the reserved GPUs died")
            signal.raise_signal(signal.SIGTERM)

    placement = types.ModuleType("slime.ray.placement_group")
    placement.create_placement_groups = lambda args: reach("reservation of the GPUs")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, placement.__name__, placement)
    monkeypatch.setattr("ray.is_initialized", lambda: False)
    monkeypatch.setattr("ray.init", lambda **options: reach("connection to Ray"))
    monkeypatch.setattr("ray.nodes", list)
    monkeypatch.setattr("ray.shutdown", lambda: reach("disconnection"))
    # What the real start of the workers gets from Slime's parser and the checkpoints.
    monkeypatch.setattr(slime_runner, "job_slime_arguments", lambda *job: (Namespace(rollout_num_gpus=0), None, None))
    storage = types.SimpleNamespace(megatron_root=tmp_path / "megatron", read_pending_intent=lambda: None)
    monkeypatch.setattr(slime_runner, "prepare_checkpoint_storage", lambda args, retention, **_kwargs: storage)
    monkeypatch.setattr(slime_runner, "load_start_checkpoint", lambda args, rollout_id, load_optimizer_state: None)
    handler = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(SystemExit) as exited:
            driver.main([str(job_directory(tmp_path, batch_for(0), False))])
    finally:
        signal.signal(signal.SIGTERM, handler)

    is_unconfirmed = status == RELEASE_FAILED_EXIT_STATUS
    assert exited.value.code == status and events[-1] == "disconnection"
    assert exit_calls == ([(os._exit, RELEASE_FAILED_EXIT_STATUS)] if is_unconfirmed else [])
    log = capsys.readouterr().err
    assert ("returned no placement group" in log) is is_unconfirmed
    # The log also has the error that ended the start.
    assert ("an actor on the reserved GPUs died" in log) is (cause == "error")


@pytest.mark.unit
@pytest.mark.parametrize("owner", ["Reef", "Ray"])
@pytest.mark.parametrize("moment", ["before the handler changes", "while the error is logged"])
def test_a_signal_after_a_failed_start_keeps_the_exit_status_of_the_failed_release(
    tmp_path, monkeypatch, owner, moment
):
    previous, set_handler = signal.getsignal(signal.SIGTERM), signal.signal
    events: list[str] = []

    def send() -> None:
        events.append("signal")
        signal.raise_signal(signal.SIGTERM)

    def send_then_set(signum, handler):
        # Python runs the old handler for a signal that arrived just before the change.
        monkeypatch.setattr(signal, "signal", set_handler)
        send()
        return set_handler(signum, handler)

    class Unreleased:
        def close(self):
            events.append("release")
            raise RuntimeError("the workers did not end")

    def start(workers, settings, job, directory, *, serving):
        workers.is_released, workers.resources = False, Unreleased()
        if owner == "Ray":
            set_handler(signal.SIGTERM, lambda signum, frame: sys.exit(signum))
        if moment == "before the handler changes":
            monkeypatch.setattr(signal, "signal", send_then_set)
        else:
            monkeypatch.setattr("traceback.print_exc", send)
        raise RuntimeError("the workers did not start")

    monkeypatch.setattr(slime_runner.SlimeWorkers, "start", start)
    try:
        with pytest.raises(SystemExit) as exited:
            driver.main([str(job_directory(tmp_path, batch_for(0), False))])
    finally:
        set_handler(signal.SIGTERM, previous)
    assert exited.value.code == RELEASE_FAILED_EXIT_STATUS
    # The signal prevented no attempt of the release.
    assert events == (["signal", "release"] if moment == "before the handler changes" else ["release", "signal"])


@pytest.mark.unit
# The exit status of the handler that Ray installs while the runner starts. None: ``driver.main`` keeps its own.
@pytest.mark.parametrize("ray_status", [None, signal.SIGTERM, 1])
@pytest.mark.parametrize(
    ("ending", "status"),
    [
        ("end of input", 0),
        ("failed job", 1),
        ("signal during the job", signal.SIGTERM),
        ("failed start", 1),
        ("signal during the start", signal.SIGTERM),
        ("failed release of a failed start", RELEASE_FAILED_EXIT_STATUS),
        ("signal before the driver gets the runner", signal.SIGTERM),
        # The signal at each line is then a second one, before or after the first.
        ("signal as the driver handles a failed start", 1),
    ],
)
def test_a_signal_at_any_line_claims_no_release_that_did_not_run(
    tmp_path, monkeypatch, exit_calls, ending, status, ray_status
):
    events: list[str] = []
    set_handler = signal.signal

    def send_then_set(signum, new_handler):
        # Python runs the old handler for a signal that arrived just before the change.
        monkeypatch.setattr(signal, "signal", set_handler)
        signal.raise_signal(signal.SIGTERM)
        return set_handler(signum, new_handler)

    class EndingRunner(Runner):
        def run(self, job, directory):
            if ending == "failed job":
                raise RuntimeError("the workers died")
            if ending == "signal during the job":
                signal.raise_signal(signal.SIGTERM)
            return {}

        def close(self):
            events.append("release")

    class Resources:
        """What the start took before its runner."""

        def close(self):
            if ending == "failed release of a failed start":
                raise RuntimeError("the workers did not end")
            events.append("release")

    def start(workers, settings, job, directory, *, serving):
        events.append("start")
        workers.is_released, workers.resources = False, Resources()
        if ray_status is not None:
            signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(ray_status))
        if ending == "signal as the driver handles a failed start":
            monkeypatch.setattr(signal, "signal", send_then_set)
            raise RuntimeError("the workers did not start")
        if ending in ("failed start", "failed release of a failed start"):
            raise RuntimeError("the workers did not start")
        if ending == "signal during the start":
            signal.raise_signal(signal.SIGTERM)
        workers.runner = EndingRunner(settings, {})
        if ending == "signal before the driver gets the runner":
            signal.raise_signal(signal.SIGTERM)
        return workers.runner

    def send_at_line(frame, event, argument):
        """Send SIGTERM before the line number ``line`` of those that ``driver.main`` runs after the start."""
        if frame.f_code is not driver.main.__code__:
            return None
        if event == "line" and "start" in events:
            events.append("line")
            if events.count("line") == line:
                events.append("signal")
                signal.raise_signal(signal.SIGTERM)
        return send_at_line

    monkeypatch.setattr(slime_runner.SlimeWorkers, "start", start)
    can_release = ending != "failed release of a failed start"
    # Only Ray's handler raises at a second signal, which can then prevent the release.
    can_prevent = ending == "signal as the driver handles a failed start" and ray_status is not None
    prevented: list[int] = []
    directory = job_directory(tmp_path, batch_for(0), False)
    handler, trace = signal.getsignal(signal.SIGTERM), sys.gettrace()
    try:
        for line in itertools.count(1):
            events.clear()
            exit_calls.clear()
            monkeypatch.setattr(sys, "stdin", io.StringIO(""))
            sys.settrace(send_at_line)
            try:
                driver.main([str(directory)])
                exited = 0
            except SystemExit as exc:
                exited = exc.code
            except RuntimeError:
                # The exit status of Python after an error.
                exited = 1
            finally:
                sys.settrace(trace)
            if exit_calls:
                # This call ends the process, whatever its status was.
                [(function, exited)] = exit_calls
                assert function is os._exit
            released = events.count("release")
            if can_prevent and released == 0:
                prevented.append(line)
            else:
                assert released == int(can_release), f"line {line} exits with {exited}"
            # A signal at no line prevents a true report of the release.
            assert (exited != RELEASE_FAILED_EXIT_STATUS) is (released == 1), f"line {line} exits with {exited}"
            if "signal" not in events:
                # The driver ended before this line, so no signal changed its status.
                break
    finally:
        set_handler(signal.SIGTERM, handler)
    assert bool(prevented) is can_prevent
    if ending.startswith("signal") and ending != "signal during the job" and ray_status is not None:
        status = ray_status
    assert line > 5 and exited == status


@pytest.mark.unit
def test_compatible_continuation_reuses_warm_driver_and_stops_on_incompatible_or_archive(
    tmp_path, parsed, monkeypatch
):
    monkeypatch.setattr(slime_component, "role_arguments", lambda args, _role: args)
    role_config = tmp_path / "roles.yaml"
    role_config.write_text("actor: {}\n")
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    component.script = REUSABLE_DRIVER
    component.start_jobs()
    try:
        status0 = ended(component, sft_job(component, "job-0"))
        assert status0.state == "finished", status0.error
        assert status0.metrics["driver_started"] == 1
        pid0 = component.idle_driver.process.pid

        # Compatible continuation reuses the exact same driver process (no driver_started metric).
        status1 = ended(component, continuing_job(component, "job-0", "job-1"))
        assert status1.state == "finished", status1.error
        assert "driver_started" not in status1.metrics
        assert component.idle_driver.process.pid == pid0

        # Changing the role config file forces a fresh driver.
        role_config.write_text("actor: {lr: 2e-6}\n")
        status2 = ended(component, continuing_job(component, "job-1", "job-2"))
        assert status2.state == "finished", status2.error
        assert status2.metrics["driver_started"] == 1
        pid2 = component.idle_driver.process.pid
        assert pid2 != pid0

        # Archiving the scenario stops the idle driver cleanly.
        assert component.idle_driver is not None
        component.archive_scenario("s")
        assert component.idle_driver is None
        with pytest.raises(ProcessLookupError):
            os.kill(pid2, 0)
    finally:
        component.close()


@pytest.mark.unit
def test_can_keep_workers_distinguishes_startup_no_load_optim_from_actor_override(tmp_path, parsed, monkeypatch):
    component = Component(SETTINGS)
    component.start_jobs()
    try:
        job = sft_job(component, "job-0")
        family = slime_component.objective_loss_family(job.parameters["objective"])
        params = slime_component.SlimeJobParameters.from_parameters(job.parameters)
        family_args = component.loss_family_args(family, params)
        family_args.no_load_optim = True

        # Slime's automatic startup-weight no_load_optim=True does not block worker reuse, and is not mutated.
        seen_base: list[bool] = []

        def keep_inherited(args: Any, _role: str) -> Any:
            seen_base.append(args.no_load_optim)
            return args

        monkeypatch.setattr(slime_component, "role_arguments", keep_inherited)
        assert component.can_keep_workers(job) is True
        assert seen_base == [False]
        assert family_args.no_load_optim is True

        # An explicit actor override setting no_load_optim=True disables worker reuse.
        def actor_resets_optimizer(args: Any, _role: str) -> Any:
            override = SlimeArguments(**vars(args))
            override.no_load_optim = True
            return override

        monkeypatch.setattr(slime_component, "role_arguments", actor_resets_optimizer)
        assert component.can_keep_workers(job) is False

        # The checkpoint storage records from the base arguments whether a checkpoint has optimizer state. The record
        # is wrong for an actor that saves otherwise, so live workers are not reused.
        def actor_saves_no_optimizer(args: Any, _role: str) -> Any:
            override = SlimeArguments(**vars(args))
            override.no_save_optim = True
            return override

        monkeypatch.setattr(slime_component, "role_arguments", actor_saves_no_optimizer)
        assert component.can_keep_workers(job) is False

        # The same holds in the other direction.
        def actor_saves_the_optimizer(args: Any, _role: str) -> Any:
            override = SlimeArguments(**vars(args))
            override.no_save_optim = False
            return override

        family_args.no_save_optim = True
        monkeypatch.setattr(slime_component, "role_arguments", actor_saves_the_optimizer)
        assert component.can_keep_workers(job) is False

        # When both save weights only, the live workers keep the Adam state that no checkpoint has. A job that asks for
        # a load or a reset of the optimizer state still needs new workers.
        monkeypatch.setattr(slime_component, "role_arguments", lambda args, _role: args)
        for load_optimizer_state, keeps in ((None, True), (True, False), (False, False)):
            chosen = {**job.parameters, "load_optimizer_state": load_optimizer_state}
            assert component.can_keep_workers(replace(job, parameters=chosen)) is keeps
    finally:
        component.close()


@pytest.mark.unit
def test_stop_driver_handles_missing_process_group_and_closes_stdin(monkeypatch):
    events: list[str] = []

    class FakeStdin:
        def close(self) -> None:
            events.append("stdin.close")

    class EndedDriver:
        pid = 12345
        stdin = FakeStdin()

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            events.append("wait")
            return 0

    def raise_missing(_pid: int, _sig: int) -> None:
        events.append("killpg")
        raise ProcessLookupError

    monkeypatch.setattr(slime_component.os, "killpg", raise_missing)
    # The driver ended by itself, before the signal.
    assert slime_component.stop_driver(EndedDriver()) is False  # type: ignore[arg-type]
    assert events == ["killpg", "wait", "stdin.close"]


@pytest.mark.unit
def test_a_runner_that_does_not_start_records_no_trained_steps(tmp_path, monkeypatch) -> None:
    def fail_to_start(workers, settings, job, directory, *, serving):
        raise RuntimeError("no GPUs")

    monkeypatch.setattr(slime_runner.SlimeWorkers, "start", fail_to_start)
    directory = job_directory(tmp_path, batch_for(0), False)
    with pytest.raises(RuntimeError, match="no GPUs"):
        driver.main([str(directory)])
    assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 0}}


@pytest.mark.unit
def test_a_metrics_failure_is_written_by_the_driver_and_restored_by_the_component(tmp_path, parsed, monkeypatch):
    metrics = {
        "rollout_rewards": {"task-0": [1.0], "task-1": []},
        "removed_rollouts": 1,
        "failed_rollouts": 1,
        "failed_by_cause": {"harness_error": 1},
        "scored_share": 0.5,
        "trained_steps": 1,
    }
    calls: dict[str, Any] = {}

    class RefusingRunner(Runner):
        def run(self, job, directory):
            raise TooManyRolloutsFailedError("too many rollouts failed: 1 of 2 (50%), over the limit of 25%", metrics)

    replace_runner(monkeypatch, lambda settings, serving: RefusingRunner(settings, calls, serving))
    directory = job_directory(tmp_path, batch_for(0), False)
    with pytest.raises(TooManyRolloutsFailedError, match="1 of 2"):
        driver.main([str(directory)])
    assert calls["closed"]
    assert not (directory / DRIVER_RESULT_FILE).exists()
    assert read_json(directory / DRIVER_REFUSAL_FILE) == {
        "error": "too many rollouts failed: 1 of 2 (50%), over the limit of 25%",
        "metrics": metrics,
    }

    component = Component(SETTINGS)
    component.script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"payload = {read_json(directory / DRIVER_REFUSAL_FILE)!r}\n"
        f"(Path(sys.argv[1]) / {DRIVER_REFUSAL_FILE!r}).write_text(json.dumps(payload))\n"
        "raise SystemExit(1)\n"
    )
    # The component reads the error file of this driver, not one that an earlier driver left.
    (directory / DRIVER_REFUSAL_FILE).unlink()
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert (
            status.error == "TooManyRolloutsFailedError: too many rollouts failed: 1 of 2 (50%), over the limit of 25%"
        )
        assert status.metrics == metrics
        assert (component.job_directory("job-0") / DRIVER_LOG).exists()
        assert not (component.job_directory("job-0") / DRIVER_RESULT_FILE).exists()
    finally:
        component.close()


@pytest.mark.unit
def test_ordinary_driver_failure_preserves_metrics_and_driver_log_tail(tmp_path, parsed, monkeypatch) -> None:
    calls: dict[str, Any] = {}

    class CrashingAfterStepRunner(Runner):
        def run(self, job, directory):
            write_json(directory / DRIVER_ERROR_FILE, {"metrics": {"trained_steps": 1}})
            raise RuntimeError("boom after step 1")

        def close(self) -> None:
            calls["closed"] = True
            raise RuntimeError("cleanup failed")

    replace_runner(monkeypatch, lambda settings, serving: CrashingAfterStepRunner(settings, calls, serving))
    directory = job_directory(tmp_path, batch_for(0), False)
    with pytest.raises(SystemExit) as exited:
        driver.main([str(directory)])
    assert exited.value.code == RELEASE_FAILED_EXIT_STATUS
    assert calls["closed"]
    assert not (directory / DRIVER_RESULT_FILE).exists()
    assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 1}}

    # An operator confirms the release, which the failed close did not.
    (tmp_path / UNRELEASED_DRIVER_FILE).unlink()
    component = Component(SETTINGS)
    component.script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"(Path(sys.argv[1]) / {DRIVER_ERROR_FILE!r}).write_text(json.dumps({{'metrics': {{'trained_steps': 1}}}}))\n"
        "print('boom after step 1')\n"
        "raise SystemExit(1)\n"
    )
    (directory / DRIVER_ERROR_FILE).unlink()
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert status.error.startswith("JobFailedWithMetricsError: the Slime driver exited with 1")
        assert "boom after step 1" in status.error
        assert status.metrics == {"trained_steps": 1}
        assert not (component.job_directory("job-0") / DRIVER_RESULT_FILE).exists()
    finally:
        component.close()


@pytest.mark.unit
def test_driver_cleanup_failure_after_result_preserves_metrics_and_log_tail(parsed, monkeypatch) -> None:
    component = Component(SETTINGS)
    monkeypatch.setattr(component, "can_keep_workers", lambda job: False)
    component.script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"(Path(sys.argv[1]) / {DRIVER_RESULT_FILE!r}).write_text(json.dumps({{'metrics': {{'trained_steps': 2}}}}))\n"
        "print('cleanup exploded')\n"
        "raise SystemExit(1)\n"
    )
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert status.error.startswith("JobFailedWithMetricsError: the Slime driver exited with 1")
        assert "cleanup exploded" in status.error
        assert status.metrics == {"trained_steps": 2}
        assert not (component.job_directory("job-0") / DRIVER_ERROR_FILE).exists()
    finally:
        component.close()


@pytest.mark.unit
def test_a_close_that_fails_after_a_recorded_error_joins_that_error(tmp_path, monkeypatch) -> None:
    metrics = {"failed_rollouts": 1, "trained_steps": 0}
    calls: dict[str, Any] = {}

    class RefusingRunner(Runner):
        def run(self, job, directory):
            raise TooManyRolloutsFailedError("too many rollouts failed", metrics)

        def close(self) -> None:
            raise RuntimeError("the GPUs stayed held")

    replace_runner(monkeypatch, lambda settings, serving: RefusingRunner(settings, calls, serving))
    directory = job_directory(tmp_path, batch_for(0), False)
    with pytest.raises(SystemExit) as exited:
        driver.main([str(directory)])
    assert exited.value.code == RELEASE_FAILED_EXIT_STATUS
    # The component reports the recorded error, so the cleanup failure is part of it.
    assert not (directory / DRIVER_RESULT_FILE).exists()
    assert read_json(directory / DRIVER_REFUSAL_FILE) == {
        "error": "too many rollouts failed; then closing the Slime runner failed: the GPUs stayed held",
        "metrics": metrics,
    }


@pytest.mark.unit
def test_a_restart_keeps_the_refusal_that_the_driver_wrote_and_runs_no_driver(tmp_path, parsed, monkeypatch) -> None:
    metrics = {"rollout_rewards": {"task-0": [1.0]}, "failed_rollouts": 3, "trained_steps": 1}
    component = Component(SETTINGS)
    # The restored refusal needs no model: the scenario's model is not on this host after the restart.
    monkeypatch.setattr(component, "model_of", lambda job: "org/scenario-model")

    def unavailable(model):
        raise RuntimeError(f"{model} is not on this host")

    monkeypatch.setattr(slime_component, "model_directory", unavailable)
    # The driver refused the job, and the component stopped before it recorded the job's result.
    write_json(
        component.job_directory("job-0") / DRIVER_REFUSAL_FILE,
        {
            "error": "too many rollouts failed: 3 of 4 (75%), over the limit of 50%",
            "metrics": metrics,
        },
    )
    component.script = "import sys; print('a driver ran'); sys.exit(0)"
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert (
            status.error == "TooManyRolloutsFailedError: too many rollouts failed: 3 of 4 (75%), over the limit of 50%"
        )
        assert status.metrics == metrics
        assert not (component.job_directory("job-0") / DRIVER_LOG).exists()
    finally:
        component.close()


@pytest.mark.unit
def test_a_refusal_of_the_driver_that_a_job_waits_for_is_the_result_of_the_job(tmp_path, parsed, caplog) -> None:
    metrics = {"failed_rollouts": 3, "trained_steps": 1}
    component = Component(SETTINGS)
    directory = component.job_directory("job-0")
    directory.mkdir(parents=True)
    # The driver of an earlier component has the lock of the drivers.
    lock = slime_component.locked_file(component.root / DRIVER_LOCK_FILE)
    assert lock is not None
    try:
        try:
            component.start_jobs()
            component.submit(sft_job(component))
            wait_until(lambda: "job job-0 waits" in caplog.text, message="the component did not wait")
            write_json(directory / DRIVER_REFUSAL_FILE, {"error": "3 of 4", "metrics": metrics})
        finally:
            os.close(lock)
        status = finished(component, "job-0")
        assert (status.state, status.error) == ("failed", "TooManyRolloutsFailedError: 3 of 4")
        assert status.metrics == metrics and not (directory / DRIVER_LOG).exists()
    finally:
        component.close()


@pytest.mark.unit
def test_a_warm_driver_error_result_waits_for_exit_without_parking(tmp_path, parsed, monkeypatch):
    metrics = {"failed_rollouts": 1, "trained_steps": 0}
    real_read_json = slime_component.read_json

    def read_and_signal(path: Path) -> dict[str, Any] | None:
        value = real_read_json(path)
        if path.name == DRIVER_RESULT_FILE and (path.parent / DRIVER_REFUSAL_FILE).exists():
            (path.parent / "polled-after-error").touch()
        return value

    monkeypatch.setattr(slime_component, "read_json", read_and_signal)
    component = Component(SETTINGS)
    component.script = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from reef.storage.durable_files import write_json\n"
        "from reef.train.slime_backend.dataset import save_root\n"
        "directory = Path(sys.argv[1])\n"
        'settings = json.loads((directory / "driver.json").read_text())\n'
        'paths = dict(a[2:].split("=", 1) for a in settings["arguments"] if a.startswith("--save"))\n'
        'start = save_root(paths["save-hf"]) / "reef-starts" / "rollout_0"\n'
        "start.mkdir(parents=True, exist_ok=True)\n"
        '(start / "start.json").write_text(json.dumps(\n'
        '    {"rollout_id": 0, "objective": None, "algorithm_state": {}, "schedule_state": None}))\n'
        'megatron = Path(paths["save"])\n'
        '(megatron / "iter_0000000").mkdir(parents=True, exist_ok=True)\n'
        '(megatron / "latest_checkpointed_iteration.txt").write_text("0")\n'
        'write_json(directory / "checkpoints.json", {"checkpoints": [\n'
        '    {"step": 2, "path": str(start), "artifact_path": str(start), "metrics": {}, "changed_kinds": []}]})\n'
        'write_json(directory / "driver-result.json", {"metrics": {"pid": os.getpid()}})\n'
        "line = sys.stdin.readline()\n"
        "directory = directory.with_name(json.loads(line))\n"
        f"payload = {{'error': 'too many rollouts failed', 'metrics': {metrics!r}}}\n"
        f"write_json(directory / {DRIVER_REFUSAL_FILE!r}, payload)\n"
        "for _ in range(100):\n"
        '    if (directory / "polled-after-error").exists():\n'
        "        break\n"
        "    time.sleep(0.05)\n"
        'payload["error"] += "; then closing the Slime runner failed: cleanup boom"\n'
        f"write_json(directory / {DRIVER_REFUSAL_FILE!r}, payload)\n"
        f"raise SystemExit({RELEASE_FAILED_EXIT_STATUS})\n"
    )
    component.start_jobs()
    try:
        component.submit(sft_job(component, "job-0"))
        status0 = finished(component, "job-0")
        assert status0.state == "finished", status0.error
        pid0 = status0.metrics["pid"]

        job1 = replace(sft_job(component, "job-1", status0.checkpoints[-1].path), previous_job_id="job-0")
        component.submit(job1)
        status1 = finished(component, "job-1")
        assert status1.state == "failed"
        assert status1.error == (
            "TooManyRolloutsFailedError: too many rollouts failed; then closing the Slime runner failed: cleanup boom"
        )
        assert status1.metrics == metrics
        assert (component.job_directory("job-1") / "polled-after-error").exists()
        assert not (component.job_directory("job-1") / DRIVER_RESULT_FILE).exists()
        # The refusal is the job's result, and the failed release still stops each next driver.
        assert component.idle_driver is None and "job job-1 did not confirm" in component.release_failure
        with pytest.raises(ProcessLookupError):
            os.kill(pid0, 0)
    finally:
        component.release_failure = None
        component.close()


WARM_OR_FRESH_FAILURE_DRIVER = """
import json, os, sys
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.slime_backend.dataset import save_root

directory = Path(sys.argv[1])
if directory.name == "job-0":
    settings = json.loads((directory / "driver.json").read_text())
    paths = dict(a[2:].split("=", 1) for a in settings["arguments"] if a.startswith("--save"))
    start = save_root(paths["save-hf"]) / "reef-starts" / "rollout_0"
    start.mkdir(parents=True, exist_ok=True)
    (start / "start.json").write_text(json.dumps(
        {"rollout_id": 0, "objective": None, "algorithm_state": {}, "schedule_state": None}
    ))
    megatron = Path(paths["save"])
    (megatron / "iter_0000000").mkdir(parents=True, exist_ok=True)
    (megatron / "latest_checkpointed_iteration.txt").write_text("0")
    write_json(directory / "checkpoints.json", {"checkpoints": [
        {"step": 2, "path": str(start), "artifact_path": str(start), "metrics": {}, "changed_kinds": []}
    ]})
    write_json(directory / "driver-result.json", {"metrics": {"pid": os.getpid(), "rollout": 0}})
    line = sys.stdin.readline()
    if not line:
        raise SystemExit(0)
    directory = directory.with_name(json.loads(line))
    write_json(directory / "__ERROR_FILE__", __ERROR_PAYLOAD__)
    if __WRITE_ROLLOUT__:
        write_json(directory / "rollout.json", {"rollout_id": 1, "step": 1})
    print("continued driver failed")
    raise SystemExit(1)

(directory / "fresh-ran").touch()
write_json(directory / "driver-result.json", {"metrics": {"pid": os.getpid(), "retried": True}})
"""


@pytest.mark.unit
def test_continued_idle_driver_metrics_only_failure_before_rollout_retries_fresh_driver(parsed, monkeypatch) -> None:
    component = Component(SETTINGS)
    component.script = (
        WARM_OR_FRESH_FAILURE_DRIVER.replace("__ERROR_PAYLOAD__", repr({"metrics": {"trained_steps": 0}}))
        .replace("__WRITE_ROLLOUT__", "False")
        .replace("__ERROR_FILE__", DRIVER_ERROR_FILE)
    )
    component.start_jobs()
    try:
        component.submit(sft_job(component, "job-0"))
        status0 = finished(component, "job-0")
        assert status0.state == "finished", status0.error
        pid0 = status0.metrics["pid"]

        job1 = replace(sft_job(component, "job-1", status0.checkpoints[-1].path), previous_job_id="job-0")
        component.submit(job1)
        status1 = finished(component, "job-1")
        assert status1.state == "finished", status1.error
        assert status1.metrics["driver_started"] == 1
        assert status1.metrics["retried"] is True
        assert status1.metrics["pid"] != pid0
        directory1 = component.job_directory("job-1")
        assert (directory1 / "fresh-ran").exists()
        assert not (directory1 / DRIVER_ERROR_FILE).exists()
    finally:
        component.close()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error_payload", "write_rollout", "expected_error_prefix", "expected_metrics"),
    [
        (
            {
                "error": "too many rollouts failed",
                "metrics": {"failed_rollouts": 2, "trained_steps": 0},
            },
            False,
            "TooManyRolloutsFailedError: too many rollouts failed",
            {"failed_rollouts": 2, "trained_steps": 0},
        ),
        (
            {"error": "no trainable prompt groups", "metrics": {"trained_steps": 0}},
            False,
            "JobFailedWithMetricsError: no trainable prompt groups",
            {"trained_steps": 0},
        ),
        (
            {"metrics": {"trained_steps": 0}},
            True,
            "JobFailedWithMetricsError: the Slime driver exited with 1",
            {"trained_steps": 0},
        ),
    ],
)
def test_continued_idle_driver_does_not_retry_with_refusal_error_or_rollout(
    parsed, monkeypatch, error_payload, write_rollout, expected_error_prefix, expected_metrics
) -> None:
    component = Component(SETTINGS)
    error_file = DRIVER_REFUSAL_FILE if expected_error_prefix.startswith("TooMany") else DRIVER_ERROR_FILE
    component.script = (
        WARM_OR_FRESH_FAILURE_DRIVER.replace("__ERROR_PAYLOAD__", repr(error_payload))
        .replace("__WRITE_ROLLOUT__", repr(write_rollout))
        .replace("__ERROR_FILE__", error_file)
    )
    component.start_jobs()
    try:
        component.submit(sft_job(component, "job-0"))
        status0 = finished(component, "job-0")
        assert status0.state == "finished", status0.error
        pid0 = status0.metrics["pid"]

        job1 = replace(sft_job(component, "job-1", status0.checkpoints[-1].path), previous_job_id="job-0")
        component.submit(job1)
        status1 = finished(component, "job-1")
        assert status1.state == "failed"
        assert status1.error.startswith(expected_error_prefix), status1.error
        assert status1.metrics == expected_metrics
        directory1 = component.job_directory("job-1")
        assert not (directory1 / "fresh-ran").exists()
        assert read_json(directory1 / error_file) == error_payload
        assert (directory1 / ROLLOUT_FILE).exists() is write_rollout
        assert component.idle_driver is None
        with pytest.raises(ProcessLookupError):
            os.kill(pid0, 0)
    finally:
        component.close()


@pytest.mark.unit
def test_a_refusal_during_a_failed_preparation_is_the_result_of_the_job(stepped, monkeypatch) -> None:
    refusal = {"error": "3 of 4", "metrics": {"failed_rollouts": 3, "trained_steps": 1}}

    def unavailable(job):
        raise RuntimeError("the model is not on this host")

    def refuse(job, directory):
        write_json(directory / DRIVER_REFUSAL_FILE, refusal)

    monkeypatch.setattr(stepped, "prepare_driver_files", unavailable)
    # The driver of another component refuses the job before it ends.
    monkeypatch.setattr(stepped, "wait_while_trained_elsewhere", refuse)
    status = ran(stepped, sft_job(stepped))
    assert (status.state, status.error) == ("failed", "TooManyRolloutsFailedError: 3 of 4")
    assert status.metrics == refusal["metrics"]


def write_slime_stub_dir(directory: Path) -> Path:
    """Write minimal fallback stub modules for missing optional Slime dependencies into ``directory``."""
    files = {
        "wandb": {"wandb.py": ""},
        "sglang": {
            "sglang/__init__.py": "",
            "sglang/srt/__init__.py": "",
            "sglang/srt/server_args.py": "class ServerArgs:\n    pass\n",
        },
        "sglang_router": {
            "sglang_router/__init__.py": "",
            "sglang_router/launch_router.py": "class RouterArgs:\n    pass\n",
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    for package, modules in files.items():
        spec = importlib.util.find_spec(package)
        # Earlier tests call install_slime_parser_stubs(), which leaves ModuleSpec(name, loader=None) in sys.modules
        # with no submodule_search_locations; child processes do not inherit those in-memory stubs.
        if spec is not None and (spec.loader is not None or spec.submodule_search_locations is not None):
            continue
        for rel_path, content in modules.items():
            path = directory / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    return directory


COLOCATED_CANCEL_DRIVER = r"""
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
import ray

from slime.ray.placement_group import RolloutStartup
from slime.ray.rollout import RolloutManager
from slime.ray.training_recovery import RECOVERY_NAMESPACE
from reef.train.slime_backend import driver, runner as slime_runner
from reef.train.slime_backend.dataset import save_root
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.batches import TrainingBatchProcessor
from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage, RetentionSettings
from reef.train.slime_backend.rollout_group import SERVING_FILE, SlimeRolloutGroup
from reef.train.slime_backend.runner import SlimeJobRunner

SlimeJobRunner.start_jobs = lambda self: None
root = Path(sys.argv[1]).parent.parent
colocated = @COLOCATED@
namespace = @NAMESPACE@
session = f"rollout:{namespace}"

def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if (root / "generating").exists():
        raise RuntimeError("the next job reached its rollout")
    (root / "generating").touch()
    time.sleep(600)

class Manager(RolloutManager.__ray_metadata__.modified_class):
    def __init__(self, serving):
        self.args = SimpleNamespace(
            rollout_batch_size=1,
            load_debug_rollout_data=None,
            rollout_data_transport="ray",
            ci_test=False,
            use_fault_tolerance=False,
        )
        self.serving, self.recovery, self.servers, self.data_source = serving, None, {}, [0, 1]
        self.batch_builder, self.generate_rollout = SimpleNamespace(), generate_rollout
        self._recovery_admission_was_paused = self.weight_version = None

class Serving:
    def health_monitoring_pause(self):
        pass

    def health_monitoring_resume(self):
        return {}

    def detach_training(self, job_id, timeout=None):
        pass

    def dispose(self, timeout=None):
        count_file = root / "disposed_count"
        count = int(count_file.read_text()) if count_file.exists() else 0
        count_file.write_text(str(count + 1))

class TrainGroup:
    train_parallel_config = {"dp_size": 1}

    def set_rollout_manager(self, rollout_manager):
        pass

    def update_weights(self):
        pass

    def async_train(self, rollout_id, rollout_data_ref, external_data=None):
        return [{"train/loss": 0.5}]

    def async_pop_metrics(self):
        return [{}]

    def save_model(self, rollout_id, force_sync=False):
        pass

    def release(self):
        pass

class Workers:
    is_released, runner = True, None

    def start(self, settings, job, directory, *, serving):
        self.is_released = False
        ray.init(
            address="@ADDRESS@",
            namespace=namespace,
            log_to_driver=False,
            runtime_env={"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"]}},
        )
        slime_runner.serving_session = lambda args: session
        slime_runner.retire_lease = lambda lease, nodes: None
        serving_file = root / SERVING_FILE
        lease = slime_runner.serving_record(SimpleNamespace(), root)
        options = dict(num_cpus=0, num_gpus=0, namespace=RECOVERY_NAMESPACE, lifetime="detached", get_if_exists=True)
        owner = ray.remote(Serving).options(name=f"{session}:serving", **options).remote()
        manager = ray.remote(Manager).options(name=session, **options).remote(owner)
        startup = RolloutStartup(SimpleNamespace(rollout_cleanup_timeout=60), manager=manager, serving=owner)
        group = SlimeRolloutGroup(
            startup,
            colocated=colocated,
            router_url="http://unused",
            serving_file=serving_file,
            lease=lease,
        )
        scenario_root = save_root([a for a in settings.arguments if a.startswith("--save-hf=")][-1].split("=", 1)[1])
        source = scenario_root / "source-hf"
        source.mkdir(parents=True, exist_ok=True)
        args = SlimeArguments(
            loss_family="slime",
            loss_type="policy_loss",
            advantage_estimator="grpo",
            rewards_normalization=True,
            n_samples_per_prompt=2,
            rollout_batch_size=1,
            over_sampling_batch_size=None,
            group_rm=False,
            reward_key=None,
            custom_generate_function_path=None,
            data_source_path=None,
            rollout_function_path="slime.rollout.sglang_rollout.generate_rollout",
            partial_rollout=False,
            dynamic_sampling_filter_path=None,
            rollout_top_p=1.0,
            use_rollout_routing_replay=False,
            use_score_centering=False,
            compute_advantages_and_returns=False,
            use_rollout_logprobs=False,
            custom_rollout_data_keys=("producing_artifact_ids",),
            reef_rollout_tensor_dtypes={},
            reef_external_batch_keys=(),
            reef_rollout_log_skip_keys=(),
            score_centering=False,
            global_batch_size=1,
            num_steps_per_rollout=1,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            hf_checkpoint=str(scenario_root / "model"),
            megatron_lora_rank=0,
            megatron_lora_alpha=8,
            megatron_lora_target_modules=None,
            save_hf=str(scenario_root / "hf" / "{rollout_id}"),
            save=str(scenario_root / "megatron"),
            load=None,
            megatron_to_hf_mode="raw",
            ref_load=None,
            start_rollout_id=0,
            use_critic=False,
            critic_save=None,
            critic_save_interval=1,
            critic_steps_per_actor=None,
            num_critic_only_steps=0,
            decoupled_lr=None,
            megatron_config_path=None,
            no_load_optim=False,
        )
        storage = CheckpointStorage(
            RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0),
            hf_template=args.save_hf,
            megatron_root=scenario_root / "megatron",
            critic_root=None,
            source_hf=source,
            measure=lambda path: 1,
            disk_usage=lambda path: SimpleNamespace(total=1 << 40, free=1 << 40),
            critic_save_interval=1,
            saves_optimizer=True,
        )
        processor = TrainingBatchProcessor(
            SlimeArguments(custom_rollout_data_keys=(), reef_rollout_tensor_dtypes={}, use_dynamic_batch_size=True),
            {"dp_size": 1, "vpp_size": 1},
        )
        self.runner = SlimeJobRunner(
            args,
            TrainGroup(),
            None,
            batch_processor=processor,
            storage=storage,
            lora=False,
            loss_family="slime",
            rollout_group=group,
        )
        return self.runner

    def close(self):
        if self.runner is not None and not self.is_released:
            self.runner.close()
            ray.shutdown()
            self.is_released = True

driver.SlimeWorkers = Workers
driver.main()
"""


@pytest.mark.parametrize("colocated", [False, True], ids=["separate", "colocated"])
def test_a_cancel_during_generation_leaves_the_deployment_able_to_train(tmp_path, monkeypatch, colocated) -> None:
    ray = pytest.importorskip("ray")
    pytest.importorskip("slime")
    stub_dir = write_slime_stub_dir(tmp_path / "slime-stubs")
    existing_pythonpath = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*existing_pythonpath, str(stub_dir)]))
    stub_slime_parser(tmp_path, monkeypatch)
    namespace = f"slime-cancel-{colocated}"
    address = ray.init(num_cpus=2, include_dashboard=False, object_store_memory=80_000_000).address_info["address"]
    arguments = (*SETTINGS.arguments, f"--save={tmp_path}/megatron", f"--save-hf={tmp_path}/hf/{{rollout_id}}")
    component = ScriptedComponent(replace(SETTINGS, arguments=arguments))
    component.script = (
        COLOCATED_CANCEL_DRIVER.replace("@COLOCATED@", str(colocated))
        .replace("@NAMESPACE@", repr(namespace))
        .replace("@ADDRESS@", address)
    )
    (tmp_path / "prompts.jsonl").write_text(json.dumps({"prompt": "p"}) + "\n")
    parameters = {"objective": "slime_dataset", "dataset": {"path": str(tmp_path / "prompts.jsonl")}}

    def dataset_job(job_id: str, scenario: str):
        data = job_data_ref(JobData("empty", ()))
        return replace(sft_job(component, job_id), data=data, parameters=parameters, scenario=scenario)

    try:
        component.submit(dataset_job("job-0", "math"))
        deadline = time.monotonic() + 60
        component.start_jobs()
        while not (component.root / "generating").exists():
            status = component.status("job-0")
            if status.state != "running" or time.monotonic() >= deadline:
                log_path = component.job_directory("job-0") / "driver.log"
                detail = log_path.read_text()[-3000:] if log_path.exists() else (status.error or "no driver.log")
                raise AssertionError(f"job-0 did not reach generation ({status.state}): {detail}")
            time.sleep(0.1)
        started = time.monotonic()
        component.cancel("job-0")
        component.submit(dataset_job("job-1", "math"))
        while (status := component.status("job-1")).state == "running":
            assert time.monotonic() < started + 45
            time.sleep(0.1)
        assert component.release_failure is None
        assert not (component.root / UNRELEASED_DRIVER_FILE).exists()
        assert "the next job reached its rollout" in (status.error or "")
        if colocated:
            assert (component.root / "disposed_count").read_text() == "1"
        else:
            assert not (component.root / "disposed_count").exists()

        component.submit(dataset_job("job-2", "code"))
        while (code_status := component.status("job-2")).state == "running":
            assert time.monotonic() < started + 45
            time.sleep(0.1)
        assert component.release_failure is None
        assert "the next job reached its rollout" in (code_status.error or "")
    finally:
        component.release_failure = None
        component.close()
        ray.shutdown()


@pytest.mark.unit
@pytest.mark.parametrize("hf_complete", [False, True])
def test_submit_defers_stale_tracker_only_for_terminal_pending_intent_and_cleans_on_launch(
    tmp_path: Path, parsed, monkeypatch: pytest.MonkeyPatch, hf_complete: bool
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.storage import (
        MEGATRON_TRACKER,
        CheckpointStorage,
        RetentionSettings,
        latest_megatron_iteration,
        write_hf_export_marker,
    )

    real_prepare_storage = slime_runner.prepare_checkpoint_storage
    component = Component(SETTINGS)
    job0 = sft_job(component, "job-0")
    job1 = sft_job(component, "job-1")
    save_root = component.save_root_of(job1)
    root_args = component.save_root_args(save_root)
    source_hf = tmp_path / "source-hf"
    source_hf.mkdir(parents=True, exist_ok=True)
    (source_hf / "model.safetensors").write_bytes(b"0" * 4096)
    retention = RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0)
    storage = CheckpointStorage(
        retention,
        hf_template=root_args.save_hf,
        megatron_root=root_args.save,
        source_hf=source_hf,
        disk_usage=lambda _path: Namespace(total=1 << 40, used=0, free=1 << 40),
        jobs_root=component.jobs_root,
    )
    owner_dir = component.job_directory(job0.job_id)
    owner_dir.mkdir(parents=True, exist_ok=True)
    with storage.admit(rollout_id=0):
        storage.begin_save(job0.job_id, 0, reward=0.5, schedule_state=None)
        hf0, actor0 = storage.pair_paths(0)
        actor0.mkdir(parents=True)
        (actor0 / "weights").write_bytes(b"w" * 16)
        (actor0.parent / MEGATRON_TRACKER).write_text("0", encoding="utf-8")
        if hf_complete:
            hf0.mkdir(parents=True)
            (hf0 / "model.safetensors").write_bytes(b"h" * 16)
            write_hf_export_marker(hf0, 0)

    # A resumable owner (no result.json) must still reject a new base-start submission.
    with pytest.raises(ValueError, match="startup weights only before the first saved rollout"):
        component.submit(job1)
    assert storage.intent_path.exists()
    assert latest_megatron_iteration(storage.megatron_root) == 0

    # Once the owner is terminal, submission accepts job-1 without reconciling storage.
    write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})
    with pytest.raises(ValueError, match="startup weights hold no optimizer state"):
        component.submit(replace(job1, parameters={**parameters("sft"), "load_optimizer_state": True}))

    component.submit(job1)
    assert storage.intent_path.exists()
    assert actor0.is_dir()
    assert latest_megatron_iteration(storage.megatron_root) == 0
    if hf_complete:
        assert hf0.is_dir()

    # The strict launch check still rejects while the tracker exists.
    strict_params = SlimeJobParameters.from_parameters(job1.parameters, is_submitted=True)
    with pytest.raises(ValueError, match="startup weights only before the first saved rollout"):
        component.check_start(job1, strict_params, defer_terminal_intent=False)

    # Once worker release is confirmed and driver_lock is held, check_launch reconciles and passes.
    import copy

    launch_args = copy.copy(root_args)
    launch_args.hf_checkpoint = str(source_hf)
    monkeypatch.setattr(slime_component, "prepare_checkpoint_storage", real_prepare_storage)
    monkeypatch.setattr(slime_component, "job_slime_arguments", lambda *_a, **_kw: (launch_args, None, retention))
    files = slime_component.DriverFiles(None, component.save_root_settings(save_root, source_hf), None)
    driver_lock = slime_component.locked_file(component.root / DRIVER_LOCK_FILE)
    assert driver_lock is not None
    try:
        component.driver_lock = driver_lock
        component.check_driver_record()
        component.check_launch(job1, files)
    finally:
        component.drop_driver_lock()

    assert not storage.intent_path.exists()
    assert not hf0.exists()
    assert not actor0.exists()
    assert latest_megatron_iteration(storage.megatron_root) is None


@pytest.mark.unit
@pytest.mark.parametrize("reason", ["no_intent", "prior_complete", "published_tracked"])
def test_submit_does_not_defer_stale_tracker_when_intent_will_not_clear_tracker(
    tmp_path: Path, parsed, reason: str
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.storage import (
        MEGATRON_TRACKER,
        CheckpointStorage,
        RetentionSettings,
        write_hf_export_marker,
    )

    component = Component(SETTINGS)
    job0 = sft_job(component, "job-0")
    job1 = sft_job(component, "job-1")
    root_args = component.save_root_args(component.save_root_of(job1))
    source_hf = tmp_path / "source-hf"
    source_hf.mkdir(parents=True, exist_ok=True)
    (source_hf / "model.safetensors").write_bytes(b"0" * 4096)
    storage = CheckpointStorage(
        RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0),
        hf_template=root_args.save_hf,
        megatron_root=root_args.save,
        source_hf=source_hf,
        disk_usage=lambda _path: Namespace(total=1 << 40, used=0, free=1 << 40),
        jobs_root=component.jobs_root,
    )
    owner_dir = component.job_directory(job0.job_id)
    owner_dir.mkdir(parents=True, exist_ok=True)
    write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})

    if reason == "no_intent":
        storage.megatron_root.mkdir(parents=True, exist_ok=True)
        (storage.megatron_root / MEGATRON_TRACKER).write_text("0", encoding="utf-8")
    elif reason == "published_tracked":
        with storage.admit(rollout_id=0):
            storage.begin_save(job0.job_id, 0, reward=0.1, schedule_state=None)
            hf0, actor0 = storage.pair_paths(0)
            hf0.mkdir(parents=True)
            (hf0 / "model.safetensors").write_bytes(b"h" * 16)
            write_hf_export_marker(hf0, 0)
            actor0.mkdir(parents=True)
            (actor0 / "weights").write_bytes(b"w" * 16)
            (actor0.parent / MEGATRON_TRACKER).write_text("0", encoding="utf-8")
            storage.complete(job0.job_id, 0, reward=0.1)
    else:
        with storage.admit(rollout_id=0):
            hf0, actor0 = storage.pair_paths(0)
            hf0.mkdir(parents=True)
            (hf0 / "model.safetensors").write_bytes(b"h" * 16)
            write_hf_export_marker(hf0, 0)
            actor0.mkdir(parents=True)
            (actor0 / "weights").write_bytes(b"w" * 16)
            (actor0.parent / MEGATRON_TRACKER).write_text("0", encoding="utf-8")
            storage.complete(job0.job_id, 0, reward=0.1)
        with storage.admit(rollout_id=1):
            storage.begin_save(job0.job_id, 1, reward=0.2, schedule_state=None)
            _hf1, actor1 = storage.pair_paths(1)
            actor1.mkdir(parents=True)
            (actor1 / "weights").write_bytes(b"w" * 16)
            (actor1.parent / MEGATRON_TRACKER).write_text("1", encoding="utf-8")

    with pytest.raises(ValueError, match="startup weights only before the first saved rollout"):
        component.submit(job1)
    assert not (component.job_directory(job1.job_id) / JOB_FILE).exists()


@pytest.mark.unit
@pytest.mark.parametrize("case", ["case1", "case3_terminal"])
def test_restarted_component_preflight_preserves_pending_save_until_worker_release_confirmed(
    tmp_path: Path, parsed, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    import copy

    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.reef_adapters.training_job.storage import (
        MEGATRON_TRACKER,
        CheckpointStorage,
        RetentionSettings,
        latest_megatron_iteration,
        pending_scheduler_path,
    )

    real_prepare_storage = slime_runner.prepare_checkpoint_storage
    source_hf = tmp_path / "source-hf"
    source_hf.mkdir(parents=True, exist_ok=True)
    (source_hf / "model.safetensors").write_bytes(b"0" * 4096)
    save_hf = str(tmp_path / "hf" / "{rollout_id}")
    save_megatron = str(tmp_path / "megatron")
    retention = RetentionSettings(max_storage_bytes=1 << 30, min_free_space_bytes=0)

    def make_args():
        args = worker_args(
            tmp_path,
            megatron_lora_rank=0,
            hf_checkpoint=str(source_hf),
            save_hf=save_hf,
            save=save_megatron,
        )
        args.no_save_optim = False
        return args

    monkeypatch.setattr(slime_component, "prepare_slime_arguments", lambda *_a, **_kw: (make_args(), retention))
    monkeypatch.setattr(slime_component, "prepare_checkpoint_storage", real_prepare_storage)

    settings = SlimeSettings(
        ("--hf-checkpoint", str(source_hf), "--save", save_megatron, "--save-hf", save_hf),
        SETTINGS.execution,
        SETTINGS.ray_address,
        SETTINGS.namespace,
    )
    storage = CheckpointStorage(
        retention,
        hf_template=save_hf,
        megatron_root=save_megatron,
        source_hf=source_hf,
        saves_optimizer=True,
    )
    owner_dir = tmp_path / "reef-jobs" / "job-0"
    owner_dir.mkdir(parents=True, exist_ok=True)
    if case == "case3_terminal":
        write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})

    with storage.admit(rollout_id=0):
        storage.begin_save("job-0", 0, reward=0.5, schedule_state=None)
        hf0, actor0 = storage.pair_paths(0)
        hf0.mkdir(parents=True)
        (hf0 / "partial.safetensors").write_bytes(b"p" * 16)
        staging0 = storage.hf_root / ".reef-staging-0"
        staging0.mkdir(parents=True)
        (staging0 / "staged").write_bytes(b"s" * 8)
        actor0.mkdir(parents=True)
        shard = actor0 / "shard.bin"
        save_scheduler_progress(actor0.parent, 0, 2)
        if case == "case3_terminal":
            (actor0.parent / MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    pending_file = pending_scheduler_path(actor0.parent, 0)
    write_json(tmp_path / UNRELEASED_DRIVER_FILE, {"job": "job-0"})

    with shard.open("ab") as writer:
        writer.write(b"first")
        writer.flush()
        # Restarted component has a deployment model so constructor runs storage preflight before driver checks.
        restarted = Component(settings)
        assert storage.intent_path.exists()
        assert hf0.is_dir()
        assert (hf0 / "partial.safetensors").is_file()
        assert staging0.is_dir()
        assert actor0.is_dir()
        assert pending_file.is_file()
        assert latest_megatron_iteration(actor0.parent) == (0 if case == "case3_terminal" else None)

        # The unreleased writer can still write through its open handle and update the tracker.
        writer.write(b"-second")
        writer.flush()
        assert shard.read_bytes() == b"first-second"
        if case == "case1":
            (actor0.parent / MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    with pytest.raises(RuntimeError, match="driver of job job-0 did not confirm the release of its workers"):
        restarted.check_driver_record()
    assert storage.intent_path.exists()
    assert actor0.is_dir()

    # Restore Case-1 tracker state, confirm worker release, and run worker-safe launch recovery.
    if case == "case1":
        (actor0.parent / MEGATRON_TRACKER).unlink()
    (tmp_path / UNRELEASED_DRIVER_FILE).unlink()
    restarted.release_failure = None

    job1 = sft_job(restarted, "job-1")
    launch_args = copy.copy(make_args())
    monkeypatch.setattr(slime_component, "job_slime_arguments", lambda *_a, **_kw: (launch_args, None, retention))
    files = slime_component.DriverFiles(None, settings, None)
    driver_lock = slime_component.locked_file(restarted.root / DRIVER_LOCK_FILE)
    assert driver_lock is not None
    try:
        restarted.driver_lock = driver_lock
        restarted.check_driver_record()
        restarted.check_launch(job1, files)
    finally:
        restarted.drop_driver_lock()

    assert not storage.intent_path.exists()
    assert not hf0.exists()
    assert not staging0.exists()
    assert not actor0.exists()
    assert not pending_file.exists()
    assert latest_megatron_iteration(actor0.parent) is None


@pytest.mark.unit
@pytest.mark.parametrize("order", ["both services run before the job comes", "the second starts after the job came"])
def test_a_second_training_worker_continues_a_job_that_stopped_on_the_first(tmp_path, parsed, order) -> None:
    resuming_driver = """
import os, signal, sys, time, types
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.local_jobs import saved_checkpoints
from reef.train.slime_backend.checkpoints import SlimeRound, SlimeStart, write_rollout_start
from reef.train.slime_backend.dataset import save_root

class Runner:
    def __init__(self, settings, job, directory):
        paths = dict(a[2:].split("=", 1) for a in settings.arguments if a.startswith("--save"))
        self.root = directory.parent.parent
        self.save_hf = paths["save-hf"]
        self.starts = save_root(self.save_hf) / "reef-starts"
        self.megatron = Path(paths["save"])
        self.events = self.root / "driver-events"
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(70))
        self.record("start")

    def record(self, event):
        with open(self.events, "a") as events:
            events.write(f"{os.getpid()} {event}\\n")

    def save_step(self, directory, existing, rollout_id, step):
        hf_dir = Path(self.save_hf.format(rollout_id=rollout_id))
        hf_dir.mkdir(parents=True, exist_ok=True)
        (self.megatron / f"iter_{rollout_id:07d}").mkdir(parents=True, exist_ok=True)
        (self.megatron / "latest_checkpointed_iteration.txt").write_text(str(rollout_id))
        start_dir, artifact_dir = write_rollout_start(
            self.starts,
            hf_dir,
            SlimeRound(rollout_id, step, None, None, None, {}),
            None,
            lora=False,
            component_root=self.root,
        )
        entries = [
            {
                "step": saved.step,
                "path": saved.path,
                "artifact_path": saved.artifact_path,
                "metrics": dict(saved.metrics),
                "directory": str(directory),
            }
            for saved in existing
        ]
        entries.append(
            {
                "step": step,
                "path": str(start_dir),
                "artifact_path": str(artifact_dir),
                "metrics": {},
                "directory": str(directory),
            }
        )
        write_json(directory / "checkpoints.json", {"checkpoints": entries})

    def run(self, job, directory):
        self.record(f"train {job.job_id}")
        existing = saved_checkpoints(directory)
        if existing:
            loaded_step = existing[-1].step
            loaded_rollout = SlimeStart.read(Path(existing[-1].path)).rollout_id
            if loaded_step != 1 or loaded_rollout != 0:
                raise RuntimeError(f"unexpected saved checkpoint: step={loaded_step}, rollout={loaded_rollout}")
            self.record(f"resumed step {loaded_step} rollout {loaded_rollout}")
            rollout_id, step = loaded_rollout + 1, loaded_step + 1
            self.save_step(directory, existing, rollout_id, step)
            return {"rollout_id": rollout_id}
        write_json(directory / "rollout.json", {"rollout_id": 0, "step": 1})
        self.save_step(directory, (), 0, 1)
        self.record("saved step 1")
        while Path("hanging").exists():
            time.sleep(0.01)
        return {"rollout_id": 0}

    def close(self):
        self.record("close")

class SlimeWorkers:
    is_released, has_closed, runner = True, False, None

    def start(self, settings, job, directory, *, serving):
        self.is_released = False
        self.runner = Runner(settings, job, directory)
        return self.runner

    def close(self):
        if not self.has_closed:
            self.has_closed = True
            if self.runner is not None:
                self.runner.close()
            self.is_released = True

runner_mod = types.ModuleType("reef.train.slime_backend.runner")
runner_mod.SlimeWorkers = SlimeWorkers
sys.modules[runner_mod.__name__] = runner_mod
from reef.train.slime_backend import driver

driver.main()
"""
    queue = memory_coordination(lease_seconds=30).work_queue
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
    (tmp_path / "root-snapshot").mkdir()
    backends("s").register(Artifact.local(tmp_path / "root-snapshot"), metadata={})
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks"))
    checks = DeploymentChecks(ScenarioComponents())
    services: dict[str, TrainingJobWorker] = {}

    def start_service(name: str) -> ScriptedComponent:
        component = ScriptedComponent(SETTINGS)
        component.script = resuming_driver
        worker = TrainingJobWorker(
            component, queue, data_store, backends, checks=checks, worker_id=name, poll_seconds=0.05
        )
        services[name] = worker
        worker.start()
        return component

    def item():
        return queue.read(JOBS_QUEUE, "job-0")

    component = start_service("a")
    if order.startswith("both"):
        start_service("b")
    hanging = component.job_directory("job-0") / "hanging"
    hanging.parent.mkdir()
    hanging.touch()
    try:
        queue.append(NewWork(JOBS_QUEUE, "job-0", "s", job_kind("slime"), JobPayload.of(sft_job(component)).to_json()))
        events = component.root / "driver-events"
        wait_until(lambda: events.exists() and "saved step 1" in events.read_text(), timeout_seconds=20)
        first = item().worker_id
        assert first in services
        if "b" not in services:
            start_service("b")
        second = next(name for name in services if name != first)
        services[first].stop()
        hanging.unlink()
        wait_until(lambda: item().worker_id == second or item().final, timeout_seconds=20)
        wait_until(lambda: item().state == "finished", timeout_seconds=20)
        assert services[second].component.status("job-0").state == "finished"
        assert [entry.checkpoint.step for entry in JOB_KIND_CONTRACT.progress_of(item())] == [1, 2]
        assert [event for _, event in driver_events(component)] == [
            "start",
            "train job-0",
            "saved step 1",
            "close",
            "start",
            "train job-0",
            "resumed step 1 rollout 0",
        ]
    finally:
        hanging.unlink(missing_ok=True)
        for service in services.values():
            service.stop()


@pytest.mark.unit
def test_adopted_slime_job_publishes_data_and_start_to_job_json_under_driver_lock(tmp_path, parsed) -> None:
    reading_driver = """
import sys
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.slime_backend.driver import read_job
directory = Path(sys.argv[1])
job = read_job(directory)
write_json(directory / "driver-result.json", {"metrics": {
    "data_path": str(job.data.path),
    "task_paths": [str(path) for path in job.data.task_paths],
    "start": job.start,
}})
"""
    component = ScriptedComponent(SETTINGS)
    component.script = reading_driver
    directory = component.job_directory("job-0")
    base_job = replace(
        sft_job(component),
        request_id="req-9",
        component="policy",
        previous_job_id="prev-8",
        train_from_artifact_id="art-7",
        model="org/slime-model",
    )
    host_a_data = tmp_path / "host-a-data"
    host_a_start = str(tmp_path / "host-a-root" / "reef-starts" / "rollout_0")
    write_json(
        directory / JOB_FILE,
        {
            "scenario": base_job.scenario,
            "start": host_a_start,
            "data": {**base_job.data.to_dict(), "path": str(host_a_data), "task_paths": [str(tmp_path / "a-task")]},
            "parameters": dict(base_job.parameters),
            "request_id": base_job.request_id,
            "component": base_job.component,
            "previous_job_id": base_job.previous_job_id,
            "train_from_artifact_id": base_job.train_from_artifact_id,
            "model": base_job.model,
        },
    )

    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "b-task",)
    host_b_start = component.base_start
    held_lock = slime_component.locked_file(component.root / DRIVER_LOCK_FILE)
    assert held_lock is not None
    component.start_jobs(resume_existing=False)
    try:
        component.submit(
            replace(
                base_job,
                start=host_b_start,
                data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
            )
        )
        wait_until(lambda: component.driver_request is not None, timeout_seconds=20)
        # While another process holds DRIVER_LOCK_FILE, job.json stays at host A's paths.
        before = read_json(directory / JOB_FILE)
        assert before is not None
        assert before["start"] == host_a_start
        assert before["data"]["path"] == str(host_a_data)
        assert before["data"]["task_paths"] == [str(tmp_path / "a-task")]

        os.close(held_lock)
        held_lock = None
        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        assert status.metrics == {
            "data_path": str(host_b_data),
            "task_paths": [str(path) for path in host_b_tasks],
            "start": host_b_start,
            "driver_started": 1,
        }
        after = read_json(directory / JOB_FILE)
        assert after is not None
        assert after["start"] == host_b_start
        assert after["data"]["path"] == str(host_b_data)
        assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]
        assert after["request_id"] == "req-9"
        assert after["component"] == "policy"
        assert after["previous_job_id"] == "prev-8"
        assert after["train_from_artifact_id"] == "art-7"
        assert after["model"] == "org/slime-model"
    finally:
        if held_lock is not None:
            os.close(held_lock)
        component.close()


@pytest.mark.unit
def test_slime_fresh_job_keeps_its_own_paths_if_job_json_changes_while_waiting_for_driver_lock(
    tmp_path, parsed
) -> None:
    reading_driver = """
import sys
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.slime_backend.driver import read_job
directory = Path(sys.argv[1])
job = read_job(directory)
write_json(directory / "driver-result.json", {"metrics": {
    "data_path": str(job.data.path),
    "task_paths": [str(path) for path in job.data.task_paths],
    "start": job.start,
}})
"""
    component = ScriptedComponent(SETTINGS)
    component.script = reading_driver
    directory = component.job_directory("job-0")
    base_job = sft_job(component)
    host_a_data = tmp_path / "host-a-data"
    host_a_tasks = (tmp_path / "a-task",)
    host_a_start = str(tmp_path / "host-a-root" / "reef-starts" / "rollout_0")
    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "b-task",)
    host_b_start = component.base_start
    held_lock = slime_component.locked_file(component.root / DRIVER_LOCK_FILE)
    assert held_lock is not None
    component.start_jobs(resume_existing=False)
    try:
        component.submit(
            replace(
                base_job,
                start=host_b_start,
                data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
            )
        )
        wait_until(lambda: component.driver_request is not None, timeout_seconds=20)
        # Simulate another process rewriting job.json while this component waits for DRIVER_LOCK_FILE.
        recorded = read_json(directory / JOB_FILE)
        assert recorded is not None
        write_json(
            directory / JOB_FILE,
            {
                **recorded,
                "start": host_a_start,
                "data": {
                    **recorded["data"],
                    "path": str(host_a_data),
                    "task_paths": [str(path) for path in host_a_tasks],
                },
            },
        )

        os.close(held_lock)
        held_lock = None
        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        assert status.metrics == {
            "data_path": str(host_b_data),
            "task_paths": [str(path) for path in host_b_tasks],
            "start": host_b_start,
            "driver_started": 1,
        }
        after = read_json(directory / JOB_FILE)
        assert after is not None
        assert after["start"] == host_b_start
        assert after["data"]["path"] == str(host_b_data)
        assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]

        def pending_cleared() -> bool:
            with component.idle_driver_lock:
                if component.adopted_job_files:
                    return False
            with component.jobs_lock:
                return not component.adopted_submissions

        wait_until(pending_cleared, timeout_seconds=20)
    finally:
        if held_lock is not None:
            os.close(held_lock)
        component.close()


@pytest.mark.unit
def test_failed_deferred_slime_job_file_publication_retries_with_adopting_data_and_start(
    tmp_path, parsed, monkeypatch
) -> None:
    reading_driver = """
import sys
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.slime_backend.driver import read_job
directory = Path(sys.argv[1])
job = read_job(directory)
write_json(directory / "driver-result.json", {"metrics": {
    "data_path": str(job.data.path),
    "task_paths": [str(path) for path in job.data.task_paths],
    "start": job.start,
}})
"""
    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    component = ScriptedComponent(SETTINGS)
    component.script = reading_driver
    directory = component.job_directory("job-0")
    base_job = replace(
        sft_job(component),
        request_id="req-9",
        component="policy",
        previous_job_id="prev-8",
        train_from_artifact_id="art-7",
        model="org/slime-model",
    )
    host_a_data = tmp_path / "host-a-data"
    host_a_start = str(tmp_path / "host-a-root" / "reef-starts" / "rollout_0")
    write_json(
        directory / JOB_FILE,
        {
            "scenario": base_job.scenario,
            "start": host_a_start,
            "data": {**base_job.data.to_dict(), "path": str(host_a_data), "task_paths": [str(tmp_path / "a-task")]},
            "parameters": dict(base_job.parameters),
            "request_id": base_job.request_id,
            "component": base_job.component,
            "previous_job_id": base_job.previous_job_id,
            "train_from_artifact_id": base_job.train_from_artifact_id,
            "model": base_job.model,
        },
    )
    initial_mtime_ns = (directory / JOB_FILE).stat().st_mtime_ns

    failed_once = False
    original_write = slime_component.write_json

    def fail_first_job_file(path: Path, value: Any) -> None:
        nonlocal failed_once
        if path == directory / JOB_FILE and not failed_once:
            failed_once = True
            raise OSError("temporary storage error")
        original_write(path, value)

    monkeypatch.setattr(slime_component, "write_json", fail_first_job_file)
    other_driver_waits = 0
    original_wait = component.wait_while_trained_elsewhere

    def observe_wait(job: TrainingJob, job_dir: Path) -> None:
        nonlocal other_driver_waits
        other_driver_waits += 1
        original_wait(job, job_dir)

    monkeypatch.setattr(component, "wait_while_trained_elsewhere", observe_wait)
    retried = threading.Event()
    retry_snapshot: dict[str, Any] = {}
    original_retry = component.retry_job

    def observe_retry(job_id: str, exc: OSError, *, wait_first: bool = False) -> None:
        with component.idle_driver_lock:
            pending_files = dict(component.adopted_job_files)
        with component.jobs_lock:
            has_adopted = job_id in component.adopted_submissions
        retry_snapshot.update(
            {
                "exc_type": type(exc),
                "has_adopted": has_adopted,
                "pending_files": pending_files,
                "has_result": (directory / RESULT_FILE).exists(),
                "state": component.status(job_id).state,
            }
        )
        retried.set()
        original_retry(job_id, exc, wait_first=wait_first)

    monkeypatch.setattr(component, "retry_job", observe_retry)
    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "b-task",)
    host_b_start = component.base_start
    component.start_jobs(resume_existing=False)
    try:
        component.submit(
            replace(
                base_job,
                start=host_b_start,
                data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
            )
        )
        assert retried.wait(20)
        assert retry_snapshot == {
            "exc_type": JobPublicationError,
            "has_adopted": True,
            "pending_files": {},
            "has_result": False,
            "state": "running",
        }
        assert other_driver_waits == 0

        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        assert status.metrics == {
            "data_path": str(host_b_data),
            "task_paths": [str(path) for path in host_b_tasks],
            "start": host_b_start,
            "driver_started": 1,
        }
        after = read_json(directory / JOB_FILE)
        assert after is not None
        assert after["start"] == host_b_start
        assert after["data"]["path"] == str(host_b_data)
        assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]
        assert after["request_id"] == "req-9"
        assert after["component"] == "policy"
        assert after["previous_job_id"] == "prev-8"
        assert after["train_from_artifact_id"] == "art-7"
        assert after["model"] == "org/slime-model"
        assert after["submitted_at_ns"] == initial_mtime_ns
        assert other_driver_waits == 0

        def pending_cleared() -> bool:
            with component.idle_driver_lock:
                if component.adopted_job_files:
                    return False
            with component.jobs_lock:
                return not component.adopted_submissions

        wait_until(pending_cleared, timeout_seconds=20)
        with component.idle_driver_lock:
            component.adopted_job_files["job-0"] = {
                **after,
                "start": str(tmp_path / "host-c-root" / "reef-starts" / "rollout_0"),
            }
        component.flush_adopted_job_file("job-0", directory)
        flushed_again = read_json(directory / JOB_FILE)
        assert flushed_again is not None
        assert flushed_again["submitted_at_ns"] == initial_mtime_ns
    finally:
        component.close()


@pytest.mark.unit
def test_failed_continued_slime_job_file_publication_keeps_idle_driver_and_retries(
    tmp_path, parsed, monkeypatch
) -> None:
    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    component = ScriptedComponent(SETTINGS)
    component.script = REUSABLE_DRIVER
    component.start_jobs(resume_existing=False)
    try:
        component.submit(sft_job(component, "job-0"))
        status0 = finished(component, "job-0")
        assert status0.state == "finished", status0.error
        assert component.idle_driver is not None
        pid0 = component.idle_driver.process.pid

        job_1 = continuing_job(component, "job-0", "job-1")
        job_1_dir = component.job_directory("job-1")
        write_json(
            job_1_dir / JOB_FILE,
            {
                "scenario": job_1.scenario,
                "start": str(tmp_path / "host-a-root" / "reef-starts" / "rollout_0"),
                "data": {
                    **job_1.data.to_dict(),
                    "path": str(tmp_path / "host-a-data"),
                    "task_paths": [str(tmp_path / "a-task")],
                },
                "parameters": dict(job_1.parameters),
                "request_id": job_1.request_id,
                "component": job_1.component,
                "previous_job_id": job_1.previous_job_id,
                "train_from_artifact_id": job_1.train_from_artifact_id,
                "model": job_1.model,
            },
        )
        failed_once = False
        original_write = slime_component.write_json

        def fail_first_job_file(path: Path, value: Any) -> None:
            nonlocal failed_once
            if path == job_1_dir / JOB_FILE and not failed_once:
                failed_once = True
                raise OSError("temporary storage error")
            original_write(path, value)

        monkeypatch.setattr(slime_component, "write_json", fail_first_job_file)
        retried = threading.Event()
        retry_snapshot: dict[str, Any] = {}
        original_retry = component.retry_job

        def observe_retry(job_id: str, exc: OSError, *, wait_first: bool = False) -> None:
            with component.idle_driver_lock:
                pending_files = dict(component.adopted_job_files)
                idle_pid = None if component.idle_driver is None else component.idle_driver.process.pid
            with component.jobs_lock:
                has_adopted = job_id in component.adopted_submissions
            retry_snapshot.update(
                {
                    "exc_type": type(exc),
                    "has_adopted": has_adopted,
                    "pending_files": pending_files,
                    "has_result": (job_1_dir / RESULT_FILE).exists(),
                    "state": component.status(job_id).state,
                    "idle_pid": idle_pid,
                    "unreleased": read_json(component.root / UNRELEASED_DRIVER_FILE),
                }
            )
            retried.set()
            original_retry(job_id, exc, wait_first=wait_first)

        monkeypatch.setattr(component, "retry_job", observe_retry)
        host_b_data = tmp_path / "host-b-data"
        host_b_tasks = (tmp_path / "b-task",)
        component.submit(
            replace(
                job_1,
                data=replace(job_1.data, reader=LocalJobData(host_b_data, host_b_tasks)),
            )
        )
        assert retried.wait(20)
        assert retry_snapshot == {
            "exc_type": JobPublicationError,
            "has_adopted": True,
            "pending_files": {},
            "has_result": False,
            "state": "running",
            "idle_pid": pid0,
            "unreleased": {"job": "job-0"},
        }

        status1 = finished(component, "job-1")
        assert status1.state == "finished", status1.error
        assert "driver_started" not in status1.metrics
        after = read_json(job_1_dir / JOB_FILE)
        assert after is not None
        assert after["start"] == job_1.start
        assert after["data"]["path"] == str(host_b_data)
        assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]
        assert component.idle_driver is not None
        assert component.idle_driver.process.pid == pid0

        def pending_cleared() -> bool:
            with component.idle_driver_lock:
                if component.adopted_job_files:
                    return False
            with component.jobs_lock:
                return not component.adopted_submissions

        wait_until(pending_cleared, timeout_seconds=20)
    finally:
        component.close()


@pytest.mark.unit
@pytest.mark.parametrize("with_recorded_directory", [True, False])
def test_slime_continued_rollout_id_and_status_resolve_relocated_sibling_paths(
    tmp_path, parsed, with_recorded_directory
) -> None:
    shared_root = tmp_path / "hosts" / "b" / "mnt" / "shared"
    start_dir = shared_root / "reef-starts" / "rollout_0"
    hf_dir = shared_root / "hf" / "rollout_0"
    SlimeStart(0, None, {}, None).write(start_dir)
    hf_dir.mkdir(parents=True)

    component = ScriptedComponent(SETTINGS)
    try:
        # Place the component's jobs_root directly under shared_root so sibling checkpoints share parent.parent.
        component.jobs_root = shared_root / "jobs"
        directory = component.job_directory("job-0")
        job = sft_job(component, "job-0")
        write_json(
            directory / JOB_FILE,
            {
                "scenario": job.scenario,
                "start": "/host-a/shared/reef-starts/rollout_0",
                "data": {**job.data.to_dict(), "path": str(tmp_path / "data"), "task_paths": []},
                "parameters": dict(job.parameters),
            },
        )
        entry: dict[str, Any] = {
            "step": 1,
            "path": "/host-a/shared/reef-starts/rollout_0",
            "artifact_path": "/host-a/shared/hf/rollout_0",
            "metrics": {},
        }
        if with_recorded_directory:
            entry["directory"] = "/host-a/shared/jobs/job-0"
        write_json(directory / CHECKPOINTS_FILE, {"checkpoints": [entry]})

        assert continued_rollout_id(job, directory, shared_root / "megatron") == 0
        checkpoints = component.status("job-0").checkpoints
        assert len(checkpoints) == 1
        assert checkpoints[0].path == str(start_dir)
        assert checkpoints[0].artifact_path == str(hf_dir)
    finally:
        component.close()


@pytest.mark.unit
@pytest.mark.parametrize("layout", ["top_level", "scenario"])
@pytest.mark.parametrize("ended", [False, True])
def test_published_start_stays_immutable_across_interleaved_polls_and_resolves_per_root_id(
    tmp_path, parsed, layout, ended
) -> None:
    def settings_for(root: Path) -> SlimeSettings:
        return replace(
            SETTINGS,
            arguments=(
                *SETTINGS.arguments,
                f"--save={root / 'megatron'}",
                f"--save-hf={root / 'hf' / 'rollout_{rollout_id}'}",
            ),
        )

    root_a = tmp_path / "mount-a" / "shared"
    root_b = tmp_path / "hosts" / "b" / "mnt" / "shared"
    root_c = tmp_path / "other" / "shared"
    shared_root_id = ensure_root_id(root_a)
    root_b.mkdir(parents=True)
    write_json(root_b / ROOT_ID_FILE, {"root_id": shared_root_id})

    component_a = ScriptedComponent(settings_for(root_a))
    component_b = ScriptedComponent(settings_for(root_b))
    component_c = ScriptedComponent(settings_for(root_c))
    try:
        assert component_a.root == root_a.resolve()
        assert component_b.root == root_b.resolve()
        assert component_c.root == root_c.resolve()
        assert component_a.root_id == component_b.root_id == shared_root_id
        assert component_c.root_id != shared_root_id

        job_b = sft_job(component_b, "job-0")
        if layout == "scenario":
            save_root_a = scenario_save_root(component_a.root, "s")
            save_root_b = scenario_save_root(component_b.root, "s")
        else:
            save_root_a = component_a.root
            save_root_b = component_b.root

        hf_dir_a = save_root_a / "hf" / "rollout_0"
        hf_dir_a.mkdir(parents=True)
        start_dir_a, artifact_dir_a = write_rollout_start(
            save_root_a / "reef-starts",
            hf_dir_a,
            SlimeRound(0, 1, None, None, None, {}),
            None,
            lora=False,
            component_root=component_a.root,
        )
        start_dir_b = save_root_b / "reef-starts" / "rollout_0"
        artifact_dir_b = save_root_b / "hf" / "rollout_0"
        SlimeStart(0, None, {}, None).write(start_dir_b)
        artifact_dir_b.mkdir(parents=True)
        original_note_bytes = (artifact_dir_a / PUBLISHED_START).read_bytes()
        (artifact_dir_b / PUBLISHED_START).write_bytes(original_note_bytes)

        for comp in (component_a, component_b):
            job_dir = comp.job_directory("job-0")
            write_json(
                job_dir / JOB_FILE,
                {
                    "scenario": job_b.scenario,
                    "start": str(start_dir_a),
                    "data": {**job_b.data.to_dict(), "path": str(tmp_path / "data"), "task_paths": []},
                    "parameters": dict(job_b.parameters),
                },
            )
            write_json(
                job_dir / CHECKPOINTS_FILE,
                {
                    "checkpoints": [
                        {
                            "step": 1,
                            "path": str(start_dir_a),
                            "artifact_path": str(artifact_dir_a),
                            "metrics": {},
                            "directory": str(component_a.job_directory("job-0")),
                        }
                    ]
                },
            )
            if ended:
                write_json(job_dir / RESULT_FILE, {"state": "finished", "metrics": {}})

        held_lock = None
        if not ended:
            held_lock = slime_component.locked_file(component_b.root / DRIVER_LOCK_FILE)
            assert held_lock is not None
        try:
            # Host B reads status (even while DRIVER_LOCK_FILE is held for an unfinished job).
            status_b = component_b.status("job-0")
            assert len(status_b.checkpoints) == 1
            assert status_b.checkpoints[0].artifact_path == str(artifact_dir_b)

            # Interleave Host A polling status between Host B's status read and Host B's upload.
            status_a = component_a.status("job-0")
            assert len(status_a.checkpoints) == 1

            snapshot_dir = tmp_path / "uploaded-snapshot"
            shutil.copytree(Path(status_b.checkpoints[0].artifact_path), snapshot_dir)
        finally:
            if held_lock is not None:
                os.close(held_lock)

        # Neither host mutated PUBLISHED_START on disk or in the uploaded snapshot.
        assert (artifact_dir_a / PUBLISHED_START).read_bytes() == original_note_bytes
        assert (artifact_dir_b / PUBLISHED_START).read_bytes() == original_note_bytes
        assert (snapshot_dir / PUBLISHED_START).read_bytes() == original_note_bytes

        # Host B resolves the relative start against its own mount root; check_start_root accepts it.
        resolved_b = component_b.import_start(snapshot_dir)
        assert resolved_b == str(start_dir_b)
        assert Path(resolved_b).is_relative_to(component_b.root)
        if layout == "top_level":
            component_b.check_start_root(replace(sft_job(component_b, "job-1"), start=resolved_b))
        else:
            assert Path(resolved_b).parent == save_root_b / "reef-starts"

        # A component with a different root_id keeps the raw path and rejects it.
        resolved_c = component_c.import_start(snapshot_dir)
        assert resolved_c == str(start_dir_a)
        with pytest.raises(ValueError, match="no save root"):
            component_c.check_start_root(replace(sft_job(component_c, "job-1"), start=resolved_c))
    finally:
        component_a.close()
        component_b.close()
        component_c.close()


@pytest.mark.unit
def test_ensure_root_id_is_idempotent_and_write_rollout_start_records_relative_reference(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "shared"
    first_id = ensure_root_id(root)
    assert ensure_root_id(root) == first_id
    assert read_json(root / ROOT_ID_FILE) == {"root_id": first_id}

    hf_dir = root / "hf" / "rollout_0"
    hf_dir.mkdir(parents=True)
    start_dir, artifact_dir = write_rollout_start(
        root / "reef-starts",
        hf_dir,
        SlimeRound(0, 1, None, None, None, {}),
        None,
        lora=False,
        component_root=root,
    )
    assert read_json(artifact_dir / PUBLISHED_START) == {
        "start": str(start_dir),
        "root_id": first_id,
        "relative_start": "reef-starts/rollout_0",
    }

    relocated = tmp_path / "other-mount" / "shared"
    assert resolve_published_start(artifact_dir, root=relocated, root_id=first_id) == str(
        relocated / "reef-starts" / "rollout_0"
    )
    assert resolve_published_start(artifact_dir, root=relocated, root_id="different-id") == str(start_dir)

    for bad_relative in ("../escape", "/abs/path", ""):
        write_json(
            artifact_dir / PUBLISHED_START,
            {"start": str(start_dir), "root_id": first_id, "relative_start": bad_relative},
        )
        assert resolve_published_start(artifact_dir, root=relocated, root_id=first_id) == str(start_dir)

    write_published_start(artifact_dir, start_dir)
    assert resolve_published_start(artifact_dir, root=relocated, root_id=first_id) == str(start_dir)

    (artifact_dir / PUBLISHED_START).unlink()
    with pytest.raises(ValueError, match="is not a snapshot that a Slime component published"):
        resolve_published_start(artifact_dir, root=relocated, root_id=first_id)

    # Filesystem without hard links falls back to the flock-guarded path.
    locked_root = tmp_path / "no-hardlink"
    original_link = os.link

    def refuse_link(src: Any, dst: Any) -> None:
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(os, "link", refuse_link)
    fallback_id = ensure_root_id(locked_root)
    monkeypatch.setattr(os, "link", original_link)
    assert ensure_root_id(locked_root) == fallback_id
    assert read_json(locked_root / ROOT_ID_FILE) == {"root_id": fallback_id}


@pytest.mark.unit
@pytest.mark.parametrize("layout", ["full", "scenario_lora"])
def test_training_worker_stages_legacy_published_start_without_mutating_shared_artifact(
    tmp_path, parsed, layout
) -> None:
    def settings_for(root: Path) -> SlimeSettings:
        return replace(
            SETTINGS,
            arguments=(
                *SETTINGS.arguments,
                f"--save={root / 'megatron'}",
                f"--save-hf={root / 'hf' / 'rollout_{rollout_id}'}",
            ),
        )

    root_a = tmp_path / "mount-a" / "shared"
    root_b = tmp_path / "hosts" / "b" / "mnt" / "shared"
    root_c = tmp_path / "other" / "shared"
    shared_root_id = ensure_root_id(root_a)
    root_b.mkdir(parents=True)
    write_json(root_b / ROOT_ID_FILE, {"root_id": shared_root_id})

    component_a = ScriptedComponent(settings_for(root_a))
    component_b = ScriptedComponent(settings_for(root_b))
    component_c = ScriptedComponent(settings_for(root_c))
    worker = None
    try:
        if layout == "scenario_lora":
            save_root_a = scenario_save_root(component_a.root, "s")
            save_root_b = scenario_save_root(component_b.root, "s")
            start_dir_a = save_root_a / "reef-starts" / "rollout_0"
            start_dir_b = save_root_b / "reef-starts" / "rollout_0"
            artifact_dir_a = start_dir_a / "release"
            artifact_dir_b = start_dir_b / "release"
            (artifact_dir_b / "adapter").mkdir(parents=True)
            (artifact_dir_b / "adapter" / "adapter_config.json").write_text("{}", encoding="utf-8")
            (artifact_dir_b / "adapter" / "adapter_model.safetensors").write_text("adapter-0", encoding="utf-8")
        else:
            save_root_a = component_a.root
            save_root_b = component_b.root
            start_dir_a = save_root_a / "reef-starts" / "rollout_0"
            start_dir_b = save_root_b / "reef-starts" / "rollout_0"
            artifact_dir_a = save_root_a / "hf" / "rollout_0"
            artifact_dir_b = save_root_b / "hf" / "rollout_0"
            artifact_dir_b.mkdir(parents=True)
            (artifact_dir_b / "model.safetensors").write_text("weights-0", encoding="utf-8")

        SlimeStart(0, None, {}, None).write(start_dir_b)
        # Legacy note written before root_id/relative_start: only contains host A's absolute start path.
        write_published_start(artifact_dir_b, start_dir_a)
        original_note_bytes = (artifact_dir_b / PUBLISHED_START).read_bytes()
        rel_start = start_dir_b.relative_to(component_b.root).as_posix()

        job_b = sft_job(component_b, "job-0")
        job_dir_b = component_b.job_directory("job-0")
        write_json(
            job_dir_b / JOB_FILE,
            {
                "scenario": job_b.scenario,
                "start": str(start_dir_a),
                "data": {**job_b.data.to_dict(), "path": str(tmp_path / "data"), "task_paths": []},
                "parameters": dict(job_b.parameters),
            },
        )
        write_json(
            job_dir_b / CHECKPOINTS_FILE,
            {
                "checkpoints": [
                    {
                        "step": 1,
                        "path": str(start_dir_a),
                        "artifact_path": str(artifact_dir_a),
                        "metrics": {},
                        "directory": str(component_a.job_directory("job-0")),
                    }
                ]
            },
        )
        write_json(job_dir_b / RESULT_FILE, {"state": "finished", "metrics": {}})

        queue = memory_coordination(lease_seconds=30).work_queue
        backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "artifacts")
        (tmp_path / "root-snapshot").mkdir()
        backends("s").register(Artifact.local(tmp_path / "root-snapshot"), metadata={})
        data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks"))
        checks = DeploymentChecks(ScenarioComponents())
        worker = TrainingJobWorker(
            component_b, queue, data_store, backends, checks=checks, worker_id="b", poll_seconds=0.05
        )
        worker.start()
        queue.append(NewWork(JOBS_QUEUE, "job-0", "s", job_kind("slime"), JobPayload.of(job_b).to_json()))
        wait_until(lambda: queue.read(JOBS_QUEUE, "job-0").state == "finished", timeout_seconds=20)

        # Shared artifact on disk remains byte-for-byte unchanged.
        assert (artifact_dir_b / PUBLISHED_START).read_bytes() == original_note_bytes

        item = queue.read(JOBS_QUEUE, "job-0")
        content = JOB_KIND_CONTRACT.progress_of(item)[0].checkpoint.content
        assert content is not None
        materialized = backends("s").contents.materialize(content)
        if layout == "scenario_lora":
            assert (materialized / "adapter" / "adapter_config.json").read_text(encoding="utf-8") == "{}"
            assert (materialized / "adapter" / "adapter_model.safetensors").read_text(encoding="utf-8") == "adapter-0"
        else:
            assert (materialized / "model.safetensors").read_text(encoding="utf-8") == "weights-0"
        assert read_json(materialized / PUBLISHED_START) == {
            "start": str(start_dir_b),
            "root_id": component_b.root_id,
            "relative_start": rel_start,
        }

        resolved_b = component_b.import_start(materialized)
        assert resolved_b == str(start_dir_b)
        if layout == "full":
            component_b.check_start_root(replace(sft_job(component_b, "job-1"), start=resolved_b))
        else:
            assert Path(resolved_b).parent == save_root_b / "reef-starts"

        resolved_c = component_c.import_start(materialized)
        assert resolved_c == str(start_dir_b)
        with pytest.raises(ValueError, match="no save root"):
            component_c.check_start_root(replace(sft_job(component_c, "job-1"), start=resolved_c))

        # A snapshot that already carries a foreign root_id is not staged or rewritten.
        foreign_dir = tmp_path / "foreign-artifact"
        foreign_dir.mkdir()
        write_published_start(foreign_dir, start_dir_a, root_id=component_c.root_id, relative_start=rel_start)
        with component_b.upload_checkpoint_dir(
            SavedCheckpoint(1, str(start_dir_b), str(foreign_dir), {})
        ) as upload_dir:
            assert upload_dir == foreign_dir
            assert read_json(upload_dir / PUBLISHED_START) == {
                "start": str(start_dir_a),
                "root_id": component_c.root_id,
                "relative_start": rel_start,
            }
            with pytest.raises(ValueError, match="no save root"):
                component_b.check_start_root(
                    replace(sft_job(component_b, "job-1"), start=component_b.import_start(upload_dir))
                )
    finally:
        if worker is not None:
            worker.stop()
        component_a.close()
        component_b.close()
        component_c.close()
