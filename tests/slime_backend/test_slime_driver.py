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
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent
from typing import Any

import pytest
import yaml
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.artifact.artifact import Artifact, ArtifactSourceError
from reef.artifact.components import ComponentChecks, ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.live_objects import DeploymentChecks
from reef.core.training_jobs import SavedCheckpoint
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
from reef.train.slime_backend import driver, driver_handoff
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
    SCENARIO_ROOTS,
    SlimeRound,
    SlimeStart,
    ensure_root_id,
    resolve_published_start,
    write_published_start,
    write_rollout_start,
)
from reef.train.slime_backend.component import (
    ARCHIVED_SCENARIO_ROOTS,
    SCENARIO_FILE,
    SlimeTrainingComponent,
    scenario_save_root,
)
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE, SERVING_LOG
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
    continuing_job,
    ended,
    new_service,
    ran,
    sft_job,
    stub_slime_parser,
)
from tests.support.slime_stack import batch_for, parameters, worker_args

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
#: Wait for the signal that stops the job. The component blocks SIGTERM at launch, so a stop that arrives
#: between publishing readiness and entering sigwait remains pending.
WAITING_DRIVER = """
import signal, sys
from pathlib import Path
directory = Path(sys.argv[1])
(directory / "started").touch()
received = signal.sigwait((signal.SIGTERM,))
(directory / f"received-{signal.Signals(received).name}").touch()
sys.exit(received)
"""


class Component(ScriptedComponent):
    """The component with a driver that saves one checkpoint."""

    script = SAVING_DRIVER


@pytest.fixture
def parsed(tmp_path, monkeypatch):
    """The calls of ``stub_slime_parser``."""
    return stub_slime_parser(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def exit_calls(monkeypatch) -> Iterator[list[tuple[Any, ...]]]:
    """What ``driver.main`` leaves to call at the exit of its process: each function with its arguments.

    Some tests run ``driver.main`` in their own process, whose exit status it must not change.
    """
    calls: list[tuple[Any, ...]] = []

    def _unregister(function: Callable[..., object]) -> None:
        calls[:] = [call for call in calls if call[0] != function]

    registry = types.SimpleNamespace(register=lambda *call: calls.append(call), unregister=_unregister)
    monkeypatch.setattr(driver, "atexit", registry)
    previous = signal.getsignal(signal.SIGTERM)
    try:
        yield calls
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.integration
def test_driver_checkpoints_survive_restart_and_resume_only_from_a_valid_start(parsed):
    component = Component(SETTINGS)
    component.start_jobs()
    try:
        # One parse, as a job that starts no rollout engines, with stand-ins for the flags that each job sets; a
        # malformed option fails here.
        assert parsed == [(*STARTUP_JOB_ARGUMENTS, *SETTINGS.arguments, NO_ROLLOUT_ENGINES)]
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "finished", status.error
        assert [(checkpoint.step, checkpoint.metrics) for checkpoint in status.checkpoints] == [
            (2, {"train/loss": 0.5})
        ]
        # The driver started from the deployment's settings, with the checkpoint paths of the scenario's save root.
        driver_settings = component.save_root_settings(scenario_save_root(component.root, "s"))
        assert driver_settings.arguments[: len(SETTINGS.arguments)] == SETTINGS.arguments
        assert status.metrics == {
            "trained_steps": 2,
            "arguments": list(driver_settings.arguments),
            "driver_started": 1,
        }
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
    finally:
        component.close()

    restarted = new_service()
    restarted.start_jobs()
    try:
        assert restarted.status("job-0") == status
        continuation = ended(restarted, continuing_job(restarted, "job-0", "job-1"))
        assert continuation.state == "finished", continuation.error
        assert continuation.metrics["rollout_id"] == 1
        assert Path(continuation.checkpoints[-1].path).name == "rollout_1"
        assert restarted.status("job-0") == status
    finally:
        restarted.close()


@pytest.mark.integration
def test_relative_save_roots_isolate_colliding_scenario_names_through_archive_and_restart(
    tmp_path, parsed, monkeypatch
):
    # The deployment's relative paths resolve against the Reef process's working directory; each driver runs in
    # its job's directory.
    served = tmp_path / "served"
    served.mkdir()
    monkeypatch.chdir(served)
    options = save_root_options(Path("work/checkpoints"))
    arguments = slime_arguments({"training_backend_options": options})
    settings = replace(SETTINGS, arguments=tuple(arguments))
    component = Component(settings)
    component.start_jobs()
    try:
        assert component.root == served / "work" / "checkpoints"
        assert component.facts.shares_scenarios and not component.facts.concurrent_jobs
        scenarios = ("math", "code/v2", "code-v2")
        roots = {name: scenario_save_root(component.root, name) for name in scenarios}
        assert len(set(roots.values())) == len(scenarios)
        for name in scenarios[1:]:
            assert roots[name].parent == component.root / SCENARIO_ROOTS
            assert roots[name].name.startswith("code-v2-")
        starts = {}
        for index, scenario in enumerate(scenarios):
            job = replace(sft_job(component, f"job-{index}"), scenario=scenario)
            status = ended(component, job)
            assert status.state == "finished", status.error
            root = roots[scenario]
            starts[scenario] = status.checkpoints[0].path
            assert Path(starts[scenario]) == root / "reef-starts" / "rollout_0"
            assert (root / "megatron" / "iter_0000000").is_dir()
            assert read_json(root / SCENARIO_FILE) == {"scenario": scenario}
            arguments = read_json(component.job_directory(job.job_id) / DRIVER_FILE)["arguments"]
            assert arguments[-2:] == [f"--save={root / 'megatron'}", f"--save-hf={root / 'hf/{rollout_id}'}"]
        for source, target in itertools.permutations(scenarios, 2):
            with pytest.raises(ValueError, match=f"is a checkpoint of scenario '{source}'"):
                component.check_job(replace(sft_job(component, "wrong", starts[source]), scenario=target))
        for scenario in scenarios:
            with pytest.raises(ValueError, match="only before the first saved rollout"):
                component.check_job(replace(sft_job(component, "reset"), scenario=scenario))
            component.check_job(replace(sft_job(component, "resume", starts[scenario]), scenario=scenario))
        outside = tmp_path / "elsewhere" / "reef-starts" / "rollout_0"
        SlimeStart(0, None, {}, None).write(outside)
        with pytest.raises(ValueError, match="in no save root"):
            component.check_job(replace(sft_job(component, "job-2", str(outside)), scenario="math"))
        # A deleted scenario's save root moves aside, so a new scenario of that name starts from the startup weights.
        component.archive_scenario("math")
        assert not roots["math"].exists() and len(list((component.root / ARCHIVED_SCENARIO_ROOTS).iterdir())) == 1
    finally:
        component.close()

    restarted = ScriptedComponent(settings)
    try:
        resumed = ran(restarted, replace(sft_job(restarted, "resume", starts["code/v2"]), scenario="code/v2"))
        assert resumed.state == "finished" and resumed.metrics["rollout_id"] == 1, resumed.error
        reset = ran(restarted, replace(sft_job(restarted, "reset"), scenario="math"))
        assert reset.state == "finished" and reset.metrics["rollout_id"] == 0, reset.error
        assert (roots["code-v2"] / "megatron" / "latest_checkpointed_iteration.txt").read_text() == "0"
    finally:
        restarted.close()


def save_root_options(root: Path) -> dict[str, str]:
    """The deployment's Slime options, with the checkpoint roots under ``root``."""
    return {"hf-checkpoint": "/models/test", "save": str(root / "megatron"), "save-hf": str(root / "hf/{rollout_id}")}


@pytest.mark.integration
def test_model_layout_follows_the_scenario_across_restarts_and_explicit_deployments(tmp_path, parsed):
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

    # Reload the recorded model on a fresh service. The unknown model must not have changed the live checkpoint.
    restarted = ScriptedComponent(replace(SETTINGS, arguments=arguments))
    try:
        assert restarted.model_of(following) == str(model)
        resumed = ran(restarted, following)
        assert resumed.state == "finished" and resumed.metrics["rollout_id"] == 1, resumed.error
        assert read_json(restarted.job_directory("job-1") / DRIVER_FILE)["arguments"][-1] == driver_arguments[-1]
    finally:
        restarted.close()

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

    # With no deployment model the same unsupported layout is valid when the deployment supplies all flags.
    options = save_root_options(tmp_path / "explicit")
    options.pop("hf-checkpoint")
    layout = ("--num-layers=28", "--swiglu", "--normalization=RMSNorm")
    arguments = (*slime_arguments({"training_backend_options": options}), *layout)
    component = Component(replace(SETTINGS, arguments=arguments))
    component.start_jobs()
    try:
        for index, selected in enumerate((unknown, model)):
            scenario = f"model-{index}"
            job = replace(
                sft_job(component, scenario, str(component.model_base_start(str(selected)))), scenario=scenario
            )
            status = ended(component, job)
            assert status.state == "finished", status.error
            driver_arguments = read_json(component.job_directory(job.job_id) / DRIVER_FILE)["arguments"]
            assert set(layout) <= set(driver_arguments)
            assert driver_arguments[-1] == f"--hf-checkpoint={selected.resolve()}"
            assert read_json(scenario_save_root(component.root, scenario) / SCENARIO_FILE)["model"] == str(selected)
    finally:
        component.close()


@pytest.mark.property
def test_a_kl_term_takes_the_jobs_model_as_its_reference_unless_the_options_name_one() -> None:
    models = ([], ["--hf-checkpoint=/models/a"], ["--hf-checkpoint=old", "--hf-checkpoint", "/models/a"])
    terms = ([], ["--kl-coef=0"], ["--kl-coef=0.01"], ["--use-kl-loss"], ["--kl-coef=0.1", "--kl-coef=0"])
    for model, term, explicit in itertools.product(models, terms, ([], ["--ref-load=/models/ref"])):
        arguments = [*model, *term, *explicit]
        needs_ref = bool(model) and not explicit and term in (["--kl-coef=0.01"], ["--use-kl-loss"])
        expected = [*arguments, "--ref-load=/models/a"] if needs_ref else arguments.copy()
        projected = with_reference_model(arguments)
        assert projected == expected
        assert with_reference_model(projected) == projected


@pytest.mark.property
@hypothesis_settings(max_examples=20, deadline=None)
@given(rollout_ids=st.lists(st.integers(0, 9999999), min_size=2, max_size=6, unique=True))
@example(rollout_ids=[3, 5])
def test_retention_only_invalidates_deleted_branches(rollout_ids):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        component = Component(SETTINGS)
        megatron = Path(root) / "megatron"
        jobs = {}
        for rollout_id in rollout_ids:
            (megatron / f"iter_{rollout_id:07d}").mkdir(parents=True)
            start = Path(root) / "reef-starts" / f"rollout_{rollout_id}"
            SlimeStart(rollout_id, None, {}, None).write(start)
            jobs[rollout_id] = sft_job(component, "branch", str(start))
        latest = max(rollout_ids)
        (megatron / "latest_checkpointed_iteration.txt").write_text(str(latest))
        component.start_jobs()
        try:
            deleted = set()
            for rollout_id in rollout_ids:
                if rollout_id == latest:
                    continue
                component.check_job(jobs[rollout_id])
                (megatron / f"iter_{rollout_id:07d}").rmdir()
                deleted.add(rollout_id)
                for candidate, job in jobs.items():
                    if candidate in deleted:
                        with pytest.raises(ValueError, match="checkpoint retention deleted it"):
                            component.check_job(job)
                    else:
                        component.check_job(job)
        finally:
            component.close()


@pytest.mark.integration
@pytest.mark.parametrize("killed", [False, True])
def test_failed_driver_log_is_private_and_only_a_confirmed_release_survives_restart(stepped, monkeypatch, killed):
    ending = "os.kill(os.getpid(), signal.SIGKILL)" if killed else "sys.exit(1)"
    exit_status = -signal.SIGKILL if killed else 1
    output = "Megatron could not load the checkpoint"
    with monkeypatch.context() as patch:
        # Record ownership before training, as driver.main does when it takes the workers.
        patch.setattr(
            stepped,
            "script",
            f"""
import os, signal, sys
from pathlib import Path
from reef.storage.durable_files import write_json
write_json(Path(sys.argv[1]).parent.parent / {UNRELEASED_DRIVER_FILE!r}, {{"job": "job-0"}})
print({output!r}, flush=True)
{ending}
""",
        )
        failed = ran(stepped, sft_job(stepped))
    assert failed.state == "failed"
    assert f"exited with {exit_status};" in failed.error and output in failed.error

    # A killed driver leaves workers that can still run, also without a result. Only a confirmed release lets another
    # driver start.
    following = ran(stepped, sft_job(stepped, "job-1"))
    if killed:
        assert following.state == "failed"
        assert "driver of job job-0 did not confirm the release" in following.error and output not in following.error
        assert not (stepped.root / "driver-events").exists()
        confirm_release(stepped.root, sft_job(stepped, "recovered"), "driver of job job-0 did not confirm the release")
    else:
        assert following.state == "finished", following.error
        stepped.close()
    restarted = new_service()
    try:
        assert restarted.status("job-0") == failed
        job = sft_job(restarted, "recovered") if killed else continuing_job(restarted, "job-1", "recovered")
        recovered = ran(restarted, job)
        assert recovered.state == "finished" and recovered.metrics["rollout_id"] == (0 if killed else 1)
        assert output not in (restarted.job_directory("recovered") / DRIVER_LOG).read_text()
    finally:
        restarted.close()


@pytest.mark.integration
def test_a_cancel_stops_the_driver_and_a_close_leaves_the_job_to_resume(parsed):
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
        # Cancellation publishes the result before the driver exits. Check it before close can stop the driver.
        wait_until((directory / "received-SIGTERM").exists)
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
    assert (directory / "received-SIGTERM").exists()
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
    component.driver_owner.release_failure = None
    component.close()


@pytest.fixture
def reusing(stepped):
    """The ``stepped`` component with its job thread, which runs each submitted job."""
    stepped.start_jobs()
    return stepped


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
    assert record.is_file()

    def snapshot():
        return {path: path.read_bytes() if path.exists() else None for path in (record, root / "driver-events")}

    files = snapshot()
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
        assert snapshot() == files
        assert sorted(save_root.rglob("*")) == save_root_files
    record.unlink()


@pytest.mark.integration
def test_job_logs_and_checkpoints_stay_isolated_across_dataset_reload_and_scenario_handoff(reusing):
    def dataset_job(job: TrainingJob, path: str) -> TrainingJob:
        chosen = {**parameters("slime_dataset"), "dataset": {"path": path}}
        return replace(job, data=job_data_ref(JobData(job.job_id)), parameters=chosen)

    # Preserve whitespace in the pipe protocol, then switch scenario and change the dataset in place.
    first = ended(reusing, sft_job(reusing))
    second = ended(reusing, continuing_job(reusing, "job-0", " job-1"))
    third = ended(reusing, dataset_job(replace(sft_job(reusing, "job-2"), scenario="other"), "/data/a.jsonl"))
    next_job = replace(continuing_job(reusing, "job-2", "job-3"), scenario="other")
    fourth = ended(reusing, dataset_job(next_job, "/data/b.jsonl"))

    for initial, continuation in ((first, second), (third, fourth)):
        for number, status in enumerate((initial, continuation)):
            assert status.state == "finished", status.error
            assert Path(status.checkpoints[-1].path).name == f"rollout_{number}"
            log = (reusing.job_directory(status.job_id) / DRIVER_LOG).read_text()
            assert f"training {status.job_id}" in log
            for other in (first, second, third, fourth):
                if other.job_id != status.job_id:
                    assert other.job_id.strip() not in log
        uptime, later = (status.metrics["driver_uptime_s"] for status in (initial, continuation))
        assert 0 <= uptime < later
        assert initial.metrics == {"trained_steps": 2, "rollout_id": 0, "driver_started": 1, "driver_uptime_s": uptime}
        assert continuation.metrics == {"trained_steps": 2, "rollout_id": 1, "driver_uptime_s": later}
    events = driver_events(reusing)
    process_id, other_id = events[0][0], events[-1][0]
    assert process_id != other_id
    assert events == [
        (process_id, "start"),
        (process_id, "train job-0"),
        (process_id, "train  job-1"),
        (process_id, "close"),
        (other_id, "start"),
        (other_id, "train job-2"),
        (other_id, "train job-3"),
    ]
    reusing.archive_scenario("s")
    assert reusing.driver_owner.idle_driver is not None and reusing.driver_owner.idle_driver.job.job_id == "job-3"
    assert Path(fourth.checkpoints[-1].path).is_dir()
    reusing.archive_scenario("other")
    assert reusing.driver_owner.idle_driver is None and driver_events(reusing)[-1] == (other_id, "close")


@pytest.mark.integration
def test_restart_recovers_legacy_jobs_once_without_accepting_new_legacy_options(stepped, monkeypatch):
    harbor = {"step_deadline_seconds": 30}
    job = replace(sft_job(stepped), parameters={**parameters("slime_dataset"), "harbor": harbor})
    with pytest.raises(ValueError, match=r"takes no .*step_deadline_seconds"):
        stepped.submit(job)
    with monkeypatch.context() as patch:
        # An earlier Reef accepted the job.
        patch.setattr(stepped, "check_job", lambda job: None)
        stepped.submit(job)

    # Recover from disk on a new component, then redeliver the old job while it owns a live driver.
    stepped.close()
    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-0").state != "running")
        status = restarted.status("job-0")
        assert status.state == "finished", status.error
        idle = restarted.driver_owner.idle_driver
        assert idle.job.job_id == "job-0"
        restarted.submit(job)
        with pytest.raises(ValueError, match=r"takes no .*step_deadline_seconds"):
            restarted.submit(replace(job, job_id="new", start=status.checkpoints[0].path))
        assert restarted.status("job-0") == status and restarted.driver_owner.idle_driver.process is idle.process
    finally:
        restarted.close()
    assert [event for _, event in driver_events(restarted)] == ["start", "train job-0", "close"]


@pytest.mark.integration
def test_lost_worker_and_sigterm_replace_only_the_affected_generation(reusing):
    first = ended(reusing, sft_job(reusing))
    assert first.state == "finished", first.error
    initial = reusing.driver_owner.idle_driver.process
    directory = reusing.job_directory("job-1")
    directory.mkdir()
    (directory / "lost-worker").touch()
    replaced = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
    assert replaced.state == "finished", replaced.error
    assert (replaced.metrics["rollout_id"], replaced.metrics["driver_started"]) == (1, 1)
    assert initial.poll() is not None
    replacement = reusing.driver_owner.idle_driver.process
    replacement.terminate()
    replacement.wait()
    recovered = ended(reusing, continuing_job(reusing, "job-1", "job-2"))
    assert recovered.state == "finished", recovered.error
    assert (recovered.metrics["rollout_id"], recovered.metrics["driver_started"]) == (2, 1)
    final = reusing.driver_owner.idle_driver.process
    assert len({initial.pid, replacement.pid, final.pid}) == 3
    reused = ended(reusing, continuing_job(reusing, "job-2", "job-3"))
    assert reused.state == "finished" and "driver_started" not in reused.metrics
    assert reusing.driver_owner.idle_driver.job.job_id == "job-3"
    assert driver_events(reusing) == [
        (str(process.pid), event)
        for process, actions in (
            (initial, ("start", "train job-0", "close")),
            (replacement, ("start", "train job-1", "close")),
            (final, ("start", "train job-2", "train job-3")),
        )
        for event in actions
    ]


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["before write", "broken pipe", "successful write"])
def test_killed_idle_driver_blocks_jobs_and_archive_through_restart_at_every_handoff_boundary(reusing, moment):
    ended(reusing, sft_job(reusing))
    process = reusing.driver_owner.idle_driver.process

    def die_during_write(request):
        process.kill()
        if moment == "broken pipe":
            # The exit status can still be missing when the request fails.
            raise BrokenPipeError
        process.wait()
        return len(request)

    if moment == "before write":
        process.kill()
        process.wait()
    else:
        requests = types.SimpleNamespace(closed=False, write=die_during_write)
        reusing.driver_owner.idle_driver = replace(reusing.driver_owner.idle_driver, requests=requests)

    # A successful write transfers responsibility to the next job, even if no work begins.
    accepted = moment == "successful write"
    owner = "job-1" if accepted else "job-0"
    failure = f"driver of job {owner} did not confirm the release of its workers"
    refused = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
    assert refused.state == "failed"
    if accepted:
        assert f"exited with {-signal.SIGKILL}" in refused.error
    else:
        assert f"{failure} (exit status {-signal.SIGKILL};" in refused.error
    retry = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
    assert retry.state == "failed" and failure in retry.error, retry.error
    with pytest.raises(RuntimeError, match="did not confirm the release"):
        reusing.archive_scenario("s")
    assert scenario_save_root(reusing.root, "s").is_dir() and reusing.driver_owner.idle_driver is None
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0"]

    following = continuing_job(reusing, "job-0", "job-3")
    confirm_release(reusing.root, following, failure)
    restarted = new_service()
    try:
        status = ran(restarted, following)
        assert status.state == "finished" and status.metrics["rollout_id"] == 1, status.error
        assert status.metrics["driver_started"] == 1
        assert restarted.driver_owner.idle_driver.process.pid != process.pid
    finally:
        restarted.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "start", "train job-3", "close"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("previous", "marker", "broken_release"),
    [
        ("job-0", "failing", False),
        ("job-0", "hanging", False),
        ("job-0", "skipping", False),
        ("job-0", "skipping", True),
        (None, "skipping", True),
        ("job-0", "lost-worker", True),
    ],
)
def test_checkpointless_outcomes_resume_from_the_last_good_rollout_only_after_release(
    reusing, previous, marker, broken_release
):
    if previous is not None:
        assert ended(reusing, sft_job(reusing)).state == "finished"

    def next_job(job_id: str) -> TrainingJob:
        return sft_job(reusing, job_id) if previous is None else continuing_job(reusing, previous, job_id)

    directory = reusing.job_directory("job-1")
    directory.mkdir()
    (directory / marker).touch()
    if broken_release:
        (directory / "failing-close").touch()
    reusing.submit(next_job("job-1"))
    if marker == "hanging":
        wait_until(lambda: driver_events(reusing)[-1][1] == "train job-1")
        reusing.cancel("job-1")
    wait_until(lambda: reusing.status("job-1").state != "running" and driver_events(reusing)[-1][1] == "close")
    status = reusing.status("job-1")
    assert not status.checkpoints and reusing.driver_owner.idle_driver is None
    events = ["start"]
    if previous:
        events.append("train job-0")
    if marker in ("failing", "hanging"):
        events.append("train job-1")
    events.append("close")
    assert [event for _, event in driver_events(reusing)] == events
    assert len({process_id for process_id, _ in driver_events(reusing)}) == 1
    if broken_release:
        assert status.state == "failed" and "the workers did not end" in status.error
        assert f"exited with {RELEASE_FAILED_EXIT_STATUS};" in status.error
        assert ("a training worker died" in status.error) is (marker == "lost-worker")
        assert (directory / DRIVER_RESULT_FILE).exists() is (marker == "skipping")
        failure = "driver of job job-1 did not confirm the release of its workers"
        for job_id in ("job-2", "job-3"):
            refused = ended(reusing, next_job(job_id))
            assert refused.state == "failed" and failure in refused.error
            assert "the workers did not end" not in refused.error
            with pytest.raises(RuntimeError, match=failure):
                reusing.archive_scenario("s")
        with pytest.raises(RuntimeError, match=failure):
            reusing.close()
        assert scenario_save_root(reusing.root, "s").is_dir()
        confirm_release(reusing.root, next_job("job-4"), failure)
    else:
        if marker == "skipping":
            assert status.state == "finished" and status.metrics["skipped"] == 1
        else:
            error = "cancelled" if marker == "hanging" else "the training step failed"
            assert status.state == "failed" and error in status.error
        reusing.close()
    restarted = new_service()
    try:
        assert restarted.status("job-1") == status
        recovered = ran(restarted, next_job("job-4"))
        assert recovered.state == "finished", recovered.error
        assert recovered.metrics["rollout_id"] == (0 if previous is None else 1)
        assert recovered.metrics["driver_started"] == 1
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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("moment", "job_id", "late_checkpoint"),
    [
        ("starting", "job-0", False),
        ("training", "job-0", False),
        ("idle", "job-0", False),
        ("training", "job-0", True),
        ("training", "job-1", True),
    ],
)
def test_service_loss_serializes_recovery_and_archive_even_when_a_late_checkpoint_arrives(
    tmp_path, parsed, monkeypatch, caplog, moment, job_id, late_checkpoint
):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 0)
    component = new_service()
    directory, events = component.job_directory(job_id), component.root / "driver-events"
    directory.mkdir()
    held_start, hanging, held_close = (directory / name for name in ("held-start", "hanging", "held-close"))
    held_close.touch()
    if moment != "idle":
        hanging.touch()
    if moment == "starting":
        held_start.touch()

    def is_training() -> bool:
        return events.exists() and f"train {job_id}" in events.read_text()

    def is_reached() -> bool:
        if moment == "starting":
            return (directory / "starting").exists()
        return is_training() if moment == "training" else (directory / RESULT_FILE).exists()

    save_root = scenario_save_root(component.root, "s")
    try:
        kill_service_at(is_reached, SERVICE, tmp_path, job_id)
        resumed = "job-1" if moment == "idle" else job_id
        if moment == "idle":
            component.submit(continuing_job(component, job_id, resumed))
        component.start_jobs()
        wait_until(lambda: f"job {resumed} waits" in caplog.text)
        assert "the Slime driver of an earlier component still trains it" in caplog.text
        with pytest.raises(ItemDeferredError, match="another training service still runs"):
            component.archive_scenario("s")
        assert not component.status(resumed).checkpoints
        if moment != "idle":
            held_start.unlink(missing_ok=True)
            wait_until(is_training)
            if late_checkpoint:
                # Finish in the orphan. The resumed process must adopt exactly that checkpoint.
                (directory / "skipping").touch()
                hanging.unlink()
            else:
                os.kill(int(driver_events(component)[0][0]), signal.SIGTERM)

        wait_until(lambda: driver_events(component)[-1][1] == "closing")
        with pytest.raises(ItemDeferredError, match="another training service still runs"):
            component.archive_scenario("s")
        assert save_root.is_dir()
        trained = ["start", "train job-0", *(["train job-1"] if job_id == "job-1" else [])]
        assert [event for _, event in driver_events(component)] == [*trained, "closing"]
        if late_checkpoint:
            saved = (directory / CHECKPOINTS_FILE).read_bytes()
        hanging.unlink(missing_ok=True)
        held_close.unlink()
        wait_until(lambda: component.status(resumed).state != "running")
        status = component.status(resumed)
        assert status.state == "finished" and status.metrics["driver_started"] == 1, status.error
        assert [Path(checkpoint.path).name for checkpoint in status.checkpoints] == [f"rollout_{resumed[-1]}"]
        if late_checkpoint:
            assert (directory / CHECKPOINTS_FILE).read_bytes() == saved
        expected = [*trained, "closing", "close", "start", *([] if late_checkpoint else [f"train {resumed}"])]
        assert [event for _, event in driver_events(component)] == expected
        assert driver_events(component)[0][0] != driver_events(component)[-1][0]
        component.archive_scenario("s")
        assert not save_root.exists()
        (archived,) = (component.root / ARCHIVED_SCENARIO_ROOTS).iterdir()
        assert SlimeStart.read(archived / "reef-starts" / f"rollout_{resumed[-1]}").rollout_id == int(resumed[-1])
    finally:
        for marker in (held_start, hanging, held_close):
            marker.unlink(missing_ok=True)
        component.close()


def lose_service(component: SlimeTrainingComponent) -> subprocess.Popen[bytes]:
    """Close what the kernel closes when the process of ``component`` ends: the input of its idle driver, and its own
    descriptor of the lock. Return the driver, which the component no longer knows."""
    idle = component.driver_owner.idle_driver
    idle.requests.close()
    component.driver_owner.idle_driver = None
    component.driver_owner.drop_driver_lock()
    return idle.process


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["clean release", "failed release", "SIGKILL"])
def test_waiter_cancellation_and_shutdown_survive_each_outcome_of_an_orphaned_driver(stepped, caplog, ending):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    held_close = stepped.job_directory("job-0") / "held-close"
    held_close.touch()
    if ending != "clean release":
        (stepped.job_directory("job-0") / "failing-close").touch()
    orphan = lose_service(stepped)
    waiting = new_service()
    waiting.start_jobs()
    failure = "driver of job job-0 did not confirm the release of its workers"
    try:
        waiting.submit(continuing_job(waiting, "job-0", "job-1"))
        wait_until(lambda: "job job-1 waits" in caplog.text)
        waiting.cancel("job-1")
        waiting.submit(continuing_job(waiting, "job-0", "job-2"))
        wait_until(lambda: "job job-2 waits" in caplog.text and driver_events(stepped)[-1][1] == "closing")
        if ending == "clean release":
            waiting.close()
            assert (
                orphan.poll() is None
                and waiting.driver_owner.driver_lock is None
                and waiting.driver_owner.driver_request is None
            )
            assert waiting.status("job-2").state == "running"
        else:
            if ending == "SIGKILL":
                orphan.kill()
            else:
                held_close.unlink()
            wait_until(lambda: waiting.status("job-2").state != "running")
            refused = waiting.status("job-2")
            assert refused.state == "failed" and failure in refused.error
            with pytest.raises(RuntimeError, match=failure) as raised:
                waiting.archive_scenario("s")
            assert not isinstance(raised.value, ItemDeferredError)
            with pytest.raises(RuntimeError, match=failure):
                waiting.close()
    finally:
        held_close.unlink(missing_ok=True)
        orphan.wait()
        waiting.driver_owner.release_failure = None
        waiting.close()
    events = ["start", "train job-0", "closing", *([] if ending == "SIGKILL" else ["close"])]
    assert [event for _, event in driver_events(stepped)] == events

    if ending != "clean release":
        following = continuing_job(stepped, "job-0", "job-3")
        confirm_release(stepped.root, following, failure)
    restarted = new_service()
    restarted.start_jobs()
    try:
        assert restarted.status("job-1").error == "cancelled"
        if ending == "clean release":
            wait_until(lambda: restarted.status("job-2").state != "running")
            status = restarted.status("job-2")
        else:
            assert restarted.status("job-2") == refused
            status = ended(restarted, following)
        assert status.state == "finished" and status.metrics["rollout_id"] == 1, status.error
    finally:
        restarted.close()
    assert [event for _, event in driver_events(stepped)] == [*events, "start", f"train {status.job_id}", "close"]


def stop_at(
    component: SlimeTrainingComponent, monkeypatch: pytest.MonkeyPatch, step: str, stop: Callable[[], None]
) -> None:
    """Let ``component`` call ``stop`` in each job: before ``run``, when ``run_job`` already looked for a cancel, or
    after another method ``step`` of it or of its ``driver_owner``."""
    owner = component if hasattr(component, step) else component.driver_owner
    call = getattr(owner, step)

    def call_and_stop(*arguments):
        if step == "run":
            stop()
            return call(*arguments)
        result = call(*arguments)
        stop()
        return result

    monkeypatch.setattr(owner, step, call_and_stop)


@pytest.mark.integration
def test_cancellation_at_every_prelaunch_boundary_leaves_nothing_to_replay_after_restart(stepped, monkeypatch):
    prepare_driver_files, prepared = stepped.prepare_driver_files, []

    def record_then_prepare(job):
        prepared.append(job.job_id)
        return prepare_driver_files(job)

    monkeypatch.setattr(stepped, "prepare_driver_files", record_then_prepare)
    steps = ("run", "prepare_driver_files", "waiting", "take_driver_lock", "wait_for_archive")
    for step in steps:
        with monkeypatch.context() as patch:
            if step == "waiting":
                lock = driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE)

                def cancel_then_release(seconds, descriptor=lock):
                    stepped.cancel("waiting")
                    os.close(descriptor)

                patch.setattr(driver_handoff, "time", types.SimpleNamespace(sleep=cancel_then_release))
            else:
                stop_at(stepped, patch, step, lambda job_id=step: stepped.cancel(job_id))
            cancelled = ran(stepped, sft_job(stepped, step))
        assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
        assert not (stepped.job_directory(step) / DRIVER_LOG).exists()
        assert not scenario_save_root(stepped.root, "s").exists() and not (stepped.root / "driver-events").exists()
        assert stepped.driver_owner.driver_lock is None and stepped.driver_owner.driver_request is None
        assert not is_driver_lock_taken(stepped.root) and not is_lock_taken(stepped.root / DRIVER_REQUEST_FILE)
    # Only a job that was already cancelled before run avoids the model download.
    assert prepared == list(steps[1:])
    stepped.close()
    restarted = new_service()
    restarted.start_jobs()
    try:
        fresh = ended(restarted, sft_job(restarted, "fresh"))
        assert fresh.state == "finished" and fresh.metrics["rollout_id"] == 0, fresh.error
        assert [event for _, event in driver_events(restarted)] == ["start", "train fresh"]
        for job_id in steps:
            status = restarted.status(job_id)
            assert (status.state, status.error) == ("failed", "cancelled")
    finally:
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("step", "scenario", "is_launched", "ending"),
    [
        # A job of another scenario would replace the idle driver, and a job of its scenario would train in it.
        ("run", "other", False, "close"),
        ("prepare_driver_files", "other", False, "cancel"),
        ("write_driver_files", "s", False, "cancel"),
        ("continued_driver", "other", False, "close"),
        ("write_driver_files", "other", False, "close"),
        # The process of the new driver runs, and it has no workers yet.
        ("take_driver_lock", "other", True, "cancel"),
        ("wait_for_archive", "other", True, "close"),
        ("check_launch", "other", True, "cancel"),
        # Only this step takes the idle driver.
        ("stop_idle_driver", "other", True, "close"),
        ("stop_idle_driver", "other", True, "cancel"),
        ("write_driver_files", "s", False, "close"),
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
    assert not is_lock_taken(reusing.root / DRIVER_REQUEST_FILE)
    assert launched == [*(["job-1"] if is_launched else []), *(["job-2"] if "start" in events else [])]
    # The job writes to its save root only after the last wait.
    assert scenario_save_root(reusing.root, "other").exists() is (step in ("check_launch", "stop_idle_driver"))


@pytest.mark.integration
@pytest.mark.parametrize("is_local", [True, False], ids=["same service", "another service"])
def test_repeated_failed_launches_never_displace_the_original_workers(reusing, monkeypatch, is_local):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    service = reusing if is_local else new_service()
    process = reusing.driver_owner.idle_driver.process
    is_ready = driver_handoff.StandbyDriver.is_ready
    failures = (
        ("write files", "no space left on device"),
        ("cancel after files", "cancelled"),
        ("launch", "FileNotFoundError"),
        ("import", "a library is missing"),
        ("cancel during import", "cancelled"),
        ("cancel once ready", "cancelled"),
    )
    # Only the service that owns the idle driver performs these checks before handing it over.
    if is_local:
        failures += (
            ("storage", "no space for the next checkpoint"),
            ("competing rollout", "only before the first saved rollout"),
        )

    def refuse_files(job, directory, files):
        raise OSError("no space left on device")

    def refuse_storage(args, retention, jobs_root=None, reconcile=False):
        raise RuntimeError("no space for the next checkpoint")

    other_root = scenario_save_root(reusing.root, "other")

    def save_rollout() -> None:
        megatron = other_root / "megatron"
        megatron.mkdir(parents=True)
        (megatron / "latest_checkpointed_iteration.txt").write_text("0")

    def fail_launch(moment, job_id):
        directory = service.job_directory(job_id)
        directory.mkdir()

        def cancel():
            service.cancel(job_id)

        def cancel_once_ready(standby, timeout_s):
            if not is_ready(standby, timeout_s):
                return False
            cancel()
            return True

        with monkeypatch.context() as patch:
            if moment == "write files":
                patch.setattr(service, "write_driver_files", refuse_files)
            elif moment == "cancel after files":
                stop_at(service, patch, "write_driver_files", cancel)
            elif moment == "launch":
                patch.setattr(service, "driver_command", lambda directory: [str(directory / "missing-python")])
            elif moment == "import":
                (directory / "failing-import").touch()
            elif moment == "cancel during import":
                (directory / "held-import").touch()
            elif moment == "cancel once ready":
                patch.setattr(driver_handoff.StandbyDriver, "is_ready", cancel_once_ready)
            elif moment == "storage":
                patch.setattr(slime_component, "prepare_checkpoint_storage", refuse_storage)
            else:
                stop_at(service, patch, "prepare_driver_files", save_rollout)
            service.submit(replace(sft_job(service, job_id), scenario="other"))
            if moment == "cancel during import":
                wait_until((directory / "importing").exists)
                cancel()
            # A cancelled job publishes its result before its run ends.
            wait_until(lambda: service.status(job_id).state != "running" and service.driver_owner.reusable_job is None)
        return service.status(job_id)

    try:
        if not is_local:
            service.start_jobs()
        for index, (moment, error) in enumerate(failures, 1):
            idle = reusing.driver_owner.idle_driver
            job_id = f"failed-{index}"
            status = fail_launch(moment, job_id)
            assert status.state == "failed" and error in status.error, (moment, status.error)
            if moment in ("storage", "competing rollout"):
                assert status.metrics == {"trained_steps": 0}
            else:
                assert not list(service.job_directory(job_id).glob("driver*"))
                assert not other_root.exists()
            reusing.driver_owner.hand_over_idle_driver()
            assert service.driver_owner.driver_request is None and reusing.driver_owner.idle_driver is idle
            assert idle.process is process and process.poll() is None
            reused = ended(reusing, continuing_job(reusing, f"job-{index - 1}", f"job-{index}"))
            assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
            assert reused.metrics["rollout_id"] == index
        expected = ["start", *(f"train job-{index}" for index in range(len(failures) + 1))]
        assert driver_events(reusing) == [(str(process.pid), event) for event in expected]
        verify_ready_handoff(reusing, service, expected)
    finally:
        if not is_local:
            service.close()


def verify_ready_handoff(reusing, service, trained):
    """After all the failed launches, hand over the same workers only once a real successor is ready."""
    idle = reusing.driver_owner.idle_driver
    directory = service.job_directory("ready")
    held_import = directory / "held-import"
    directory.mkdir()
    held_import.touch()
    try:
        service.submit(replace(sft_job(service, "ready"), scenario="fresh"))
        wait_until((directory / "importing").exists)
        reusing.driver_owner.hand_over_idle_driver()
        assert reusing.driver_owner.idle_driver is idle and idle.process.poll() is None
        if service is not reusing:
            reused = ended(reusing, continuing_job(reusing, idle.job.job_id, "last"))
            assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
            trained = [*trained, "train last"]
        assert [event for _, event in driver_events(reusing)] == trained

        held_import.unlink()
        wait_until(lambda: service.status("ready").state != "running")
        status = service.status("ready")
        assert status.state == "finished" and status.metrics["driver_started"] == 1, status.error
        assert [event for _, event in driver_events(reusing)] == [*trained, "close", "start", "train ready"]
        assert idle.process.poll() is not None
        log = (directory / DRIVER_LOG).read_text()
        assert 0 <= log.find("the imports ended") < log.find("training ready")
        assert not list(directory.glob("driver-files-*"))
    finally:
        held_import.unlink(missing_ok=True)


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


def assert_terminal_redelivery(component, *job_ids):
    """A competing service receiving duplicate queue deliveries cannot reclaim a finished run or rewrite its files."""
    observer = new_service()
    files = {}
    events = driver_events(component)
    idle = component.driver_owner.idle_driver
    try:
        jobs = []
        for job_id in job_ids:
            directory = component.job_directory(job_id)
            jobs.append(local_jobs.submitted_job(job_id, "slime", read_json(directory / JOB_FILE)))
            for name in (JOB_FILE, RESULT_FILE, CHECKPOINTS_FILE):
                path = directory / name
                files[path] = path.read_bytes() if path.exists() else None
        for job in (*jobs, *reversed(jobs)):
            before = component.status(job.job_id)
            assert before.state in ("finished", "failed")
            observer.submit(job)
            assert observer.status(job.job_id) == before
            assert not observer.queue and observer.driver_owner.driver_request is None
    finally:
        observer.close()
    assert driver_events(component) == events and component.driver_owner.idle_driver is idle
    assert {path: path.read_bytes() if path.exists() else None for path in files} == files


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["during the imports", "while the ready process waits for the lock"])
def test_killed_standby_releases_its_request_and_only_the_unfinished_job_is_recoverable(reusing, moment):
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
    assert_terminal_redelivery(restarted, "job-0", "job-1", "job-2")
    assert not is_lock_taken(request) and not is_driver_lock_taken(reusing.root)


@pytest.mark.integration
def test_inherited_child_cannot_block_archive_or_training_on_the_recreated_scenario(stepped):
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "leaving-child").touch()
    assert ran(stepped, sft_job(stepped)).state == "finished"
    [child] = [int(event.removeprefix("child ")) for _, event in driver_events(stepped) if event.startswith("child ")]
    try:
        # The archive stops the driver, and then it needs the lock.
        stepped.archive_scenario("s")
        os.kill(child, 0)
        assert not scenario_save_root(stepped.root, "s").exists() and stepped.driver_owner.driver_lock is None
        restarted = new_service()
        try:
            fresh = ran(restarted, sft_job(restarted, "fresh"))
            assert fresh.state == "finished" and fresh.metrics["rollout_id"] == 0, fresh.error
            assert restarted.driver_owner.idle_driver.process.pid != child
            os.kill(child, 0)
        finally:
            restarted.close()
    finally:
        os.kill(child, signal.SIGKILL)


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["while the driver is idle", "while the job trains"])
def test_bidirectional_handoff_retains_one_checkpoint_chain_per_scenario_under_redelivery(reusing, caplog, moment):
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
            reusing.driver_owner.hand_over_idle_driver()
            assert reusing.status("job-0").state == "running"
            assert [event for _, event in driver_events(reusing)] == ["start", "train job-0"]
            hanging.unlink()
        wait_until(lambda: other.status("job-1").state != "running")
        first, second = reusing.status("job-0"), other.status("job-1")
        assert (first.state, second.state) == ("finished", "finished"), (first.error, second.error)
        assert len(first.checkpoints) == 1 and reusing.driver_owner.idle_driver is None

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
    assert_terminal_redelivery(reusing, "job-0", "job-1", "job-2", "job-3")
    for scenario, job_ids in (("s", ("job-0", "job-2", "job-3")), ("other", ("job-1",))):
        for rollout, job_id in enumerate(job_ids):
            (checkpoint,) = reusing.status(job_id).checkpoints
            assert (
                Path(checkpoint.path)
                == scenario_save_root(reusing.root, scenario) / "reef-starts" / f"rollout_{rollout}"
            )
            assert SlimeStart.read(Path(checkpoint.path)).rollout_id == rollout


def take_request(component: SlimeTrainingComponent) -> int:
    """Take the lock of ``DRIVER_REQUEST_FILE`` as another service on the save root of ``component`` does for its job
    ``waiting``, which has no result. The caller closes the descriptor."""
    request = driver_handoff.locked_file(component.root / DRIVER_REQUEST_FILE)
    assert request is not None
    os.write(request, b"waiting")
    return request


@pytest.mark.integration
def test_a_request_arriving_during_publication_gets_the_lock_only_after_the_continuation(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    write_driver_files, requests = stepped.write_driver_files, []

    def wait_then_write(job, directory, files):
        # Another service starts to wait after this job was ready and before the job took the idle driver.
        with stepped.driver_owner.idle_driver_lock:
            requests.append(take_request(stepped))
        stepped.driver_owner.hand_over_idle_driver()
        write_driver_files(job, directory, files)

    monkeypatch.setattr(stepped, "write_driver_files", wait_then_write)
    try:
        status = ran(stepped, continuing_job(stepped, "job-0", "job-1"))
        assert status.state == "finished" and "driver_started" not in status.metrics, status.error
        # The next job of this service cannot come first.
        assert stepped.driver_owner.idle_driver is None and stepped.driver_owner.driver_lock is None
        # The waiting participant can take the actual lock while it still owns the request.
        lock = driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE)
        assert lock is not None
        os.close(lock)
    finally:
        for request in requests:
            os.close(request)
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "train job-1", "close"]
    assert_terminal_redelivery(stepped, "job-1", "job-0")


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["cancel", "close"])
def test_withdrawn_requests_spare_the_owner_and_only_shutdown_replays_on_restart(reusing, caplog, ending):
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
        assert other.driver_owner.driver_request is not None
        if ending == "cancel":
            other.cancel("job-1")
        else:
            other.close()
        wait_until(lambda: other.driver_owner.driver_request is None)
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
    wait_until(lambda: not reusing.driver_owner.is_idle_driver_watched)

    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-1").state != "running")
        status = restarted.status("job-1")
        if ending == "close":
            assert status.state == "finished" and status.metrics["rollout_id"] == 0, status.error
        else:
            assert status.state == "failed" and status.error == "cancelled"
    finally:
        restarted.close()
    events = [event for _, event in driver_events(restarted)]
    assert events.count("train job-1") == int(ending == "close")
    assert_terminal_redelivery(restarted, "job-1", "job-2")


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["as soon as it has the request", "while it waits"])
def test_cancelled_request_cannot_be_revived_by_redelivery_before_the_next_poll(reusing, monkeypatch, moment):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    idle, other, request = reusing.driver_owner.idle_driver, new_service(), reusing.root / DRIVER_REQUEST_FILE
    take_driver_lock, can_look_again, kept = other.driver_owner.take_driver_lock, threading.Event(), []

    def cancel_then_hand_over() -> None:
        other.cancel("job-1")
        reusing.driver_owner.hand_over_idle_driver()
        # The other service did not look at its job yet, so it still has the lock of its request.
        assert other.driver_owner.driver_request is not None
        kept.append(reusing.driver_owner.idle_driver is idle and idle.process.poll() is None)
        # A duplicate can arrive while the cancelled request still owns the file descriptor.
        other.submit(replace(sft_job(other, "job-1"), scenario="other"))
        reusing.driver_owner.hand_over_idle_driver()
        assert reusing.driver_owner.idle_driver is idle

    def take_then_cancel(lock_file):
        lock = take_driver_lock(lock_file)
        # The first service can have the lock of the request for a moment, when it looks for one.
        if other.driver_owner.driver_request is not None:
            with reusing.driver_owner.idle_driver_lock:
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
                patch.setattr(other.driver_owner, "take_driver_lock", take_then_cancel)
                other.submit(replace(sft_job(other, "job-1"), scenario="other"))
            else:
                patch.setattr(driver_handoff, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=hold_look))
                # The thread of the first service that looks for requests needs this lock.
                with reusing.driver_owner.idle_driver_lock:
                    other.submit(replace(sft_job(other, "job-1"), scenario="other"))
                    wait_until(lambda: request.read_text() == "job-1")
                    cancel_then_hand_over()
                can_look_again.set()
            wait_until(lambda: bool(kept) and other.driver_owner.reusable_job is None)
        assert kept == [True] and other.status("job-1").error == "cancelled"
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        can_look_again.set()
        other.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-2"]
    assert_terminal_redelivery(reusing, "job-1", "job-2")


@pytest.mark.integration
def test_competing_recovery_attempts_observe_one_result_and_leave_the_original_workers_in_place(
    reusing, monkeypatch, caplog
):
    directory = reusing.job_directory("job-0")
    hanging = directory / "hanging"
    directory.mkdir()
    hanging.touch()
    services = []

    def refuse(*arguments):
        raise OSError("no space left on device")

    def recover(failure):
        other = new_service()
        services.append(other)
        take_driver_lock, wait_for_driver_lock = (
            other.driver_owner.take_driver_lock,
            other.driver_owner.wait_for_driver_lock,
        )

        def wait_without_process(job, directory, standby):
            def take_then_end(lock_file):
                lock = take_driver_lock(lock_file)
                assert other.driver_owner.driver_request is not None
                standby.process.kill()
                return lock

            monkeypatch.setattr(other.driver_owner, "take_driver_lock", take_then_end)
            return wait_for_driver_lock(job, directory, standby)

        if failure in ("prepare_driver_files", "write_driver_files"):
            monkeypatch.setattr(other, failure, refuse)
        elif failure == "launch":
            monkeypatch.setattr(other, "driver_command", lambda directory: [str(directory / "missing-python")])
        elif failure == "import":
            (directory / "failing-import").touch()
        elif failure == "death while waiting":
            monkeypatch.setattr(other.driver_owner, "wait_for_driver_lock", wait_without_process)
        caplog.clear()
        other.start_jobs()
        logged = "job job-0 waits" if failure is None else "job job-0 cannot be prepared or launched"
        wait_until(lambda: logged in caplog.text)
        (directory / "failing-import").unlink(missing_ok=True)
        assert (other.driver_owner.driver_request is None) is (failure is not None)

    try:
        reusing.submit(sft_job(reusing))
        wait_until((directory / ROLLOUT_FILE).exists)
        # Leave every competing service alive. A result from any of them would cancel the owner.
        for failure in ("prepare_driver_files", "write_driver_files", "launch", "import", "death while waiting", None):
            recover(failure)
            assert reusing.status("job-0").state == "running" and not (directory / RESULT_FILE).exists()
        hanging.unlink()
        wait_until(
            lambda: (
                reusing.status("job-0").state != "running"
                and all(s.driver_owner.reusable_job is None for s in services)
            )
        )
        status = reusing.status("job-0")
        assert status.state == "finished" and len(status.checkpoints) == 1, status.error
        for service in services:
            assert service.status("job-0") == status
            assert service.driver_owner.driver_request is None and service.driver_owner.driver_lock is None
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        hanging.unlink(missing_ok=True)
        for service in services:
            service.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-1"]


@pytest.mark.integration
@pytest.mark.parametrize("first", ["handoff", "failure"])
def test_racing_launch_failure_and_idle_handoff_publish_one_durable_winner(stepped, monkeypatch, caplog, first):
    caplog.set_level("INFO", logger=driver_handoff.logger.name)
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, other = stepped.driver_owner.idle_driver, new_service()
    directory = stepped.job_directory("job-1")
    monkeypatch.setattr(other, "driver_command", lambda directory: [str(directory / "missing-python")])
    try:
        if first == "handoff":
            held_start = directory / "held-start"
            directory.mkdir()
            held_start.touch()
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    training = pool.submit(ran, stepped, continuing_job(stepped, "job-0", "job-1"))
                    wait_until((directory / "starting").exists)
                    other.start_jobs()
                    wait_until(lambda: "job job-1 cannot be prepared or launched" in caplog.text)
                    assert stepped.status("job-1").state == "running"
                    held_start.unlink()
                    status = training.result()
                finally:
                    held_start.unlink(missing_ok=True)
            assert status.state == "finished" and len(status.checkpoints) == 1, status.error
            assert "driver_started" not in status.metrics
        else:
            trainings = []
            with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:

                def train_then_write(path, value):
                    if path.name == RESULT_FILE and not trainings:
                        stepped.driver_owner.hand_over_idle_driver()
                        assert stepped.driver_owner.idle_driver is idle
                        trainings.append(pool.submit(stepped.run_job, "job-1"))
                        wait_until(lambda: "job job-1 waits for an archive or a failed job" in caplog.text)
                    write_json(path, value)

                patch.setattr(local_jobs, "write_json", train_then_write)
                failed = ran(other, continuing_job(stepped, "job-0", "job-1"))
                for training in trainings:
                    training.result()
            assert failed.state == "failed" and "FileNotFoundError" in failed.error
            assert len(trainings) == 1 and stepped.driver_owner.idle_driver is idle
    finally:
        other.close()
    assert_terminal_redelivery(stepped, "job-0", "job-1")
    previous = "job-1" if first == "handoff" else "job-0"
    reused = ran(stepped, continuing_job(stepped, previous, "job-2"))
    assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    assert reused.metrics["rollout_id"] == (2 if first == "handoff" else 1)
    actions = ["start", "train job-0", *(["train job-1"] if first == "handoff" else []), "train job-2"]
    assert driver_events(stepped) == [(str(idle.process.pid), action) for action in actions]


@pytest.mark.integration
def test_launch_failure_and_terminated_idle_driver_release_only_after_their_durable_writes(stepped, monkeypatch):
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
    assert taken == [True] and stepped.driver_owner.driver_lock is None and not is_driver_lock_taken(stepped.root)
    # Reuse the same service and root after the failed launch, with a real driver this time.
    assert ran(stepped, sft_job(stepped, "first")).state == "finished"
    process, record, synced = stepped.driver_owner.idle_driver.process, stepped.root / UNRELEASED_DRIVER_FILE, []
    process.terminate()
    process.wait()
    monkeypatch.setattr(driver_handoff, "fsync_dir", lambda path: synced.append((path, record.exists())))
    # No new driver starts for the job, which could replace the record.
    stop_at(stepped, monkeypatch, "continued_driver", lambda: stepped.cancel("job-1"))
    assert ran(stepped, continuing_job(stepped, "first", "job-1")).error == "cancelled"
    # The sync comes after the removal, so a crash of the host cannot bring the record back.
    assert synced == [(stepped.root, False)] and not record.exists() and stepped.driver_owner.release_failure is None
    following = ran(stepped, continuing_job(stepped, "first", "job-2"))
    assert following.state == "finished" and following.metrics["driver_started"] == 1, following.error
    # This driver removes its own record, so the component has nothing to sync.
    stepped.driver_owner.stop_idle_driver()
    assert len(synced) == 1 and not record.exists()
    assert_terminal_redelivery(stepped, "job-0", "first", "job-1", "job-2")
    assert stepped.status("job-0") == failed


def assert_archived_checkpoint(root, scenario, rollout_id):
    """An archive moves the complete checkpoint, including the training files needed for a replay."""
    (archived,) = (root / ARCHIVED_SCENARIO_ROOTS).iterdir()
    assert read_json(archived / SCENARIO_FILE)["scenario"] == scenario
    assert SlimeStart.read(archived / "reef-starts" / f"rollout_{rollout_id}").rollout_id == rollout_id
    assert (archived / "megatron" / f"iter_{rollout_id:07d}").is_dir()
    assert (archived / "megatron" / "latest_checkpointed_iteration.txt").read_text() == str(rollout_id)


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["while the driver starts", "while the job trains", "while the driver is idle"])
def test_cross_scenario_archive_preserves_both_checkpoint_histories_while_another_driver_runs(
    reusing, monkeypatch, moment
):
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
            patch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 60)
            patch.setattr(driver_handoff, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=start_driver))
            archiving.archive_scenario("other")
        assert len(waits) == (1 if moment == "while the driver starts" else 0) and not save_root.exists()
        assert archiving.driver_owner.driver_lock is None and archiving.driver_owner.driver_request is None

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
    assert_archived_checkpoint(reusing.root, "other", 0)
    assert_terminal_redelivery(reusing, "job-0", "job-1", "job-2")
    live = scenario_save_root(reusing.root, "s")
    assert (live / "megatron" / "latest_checkpointed_iteration.txt").read_text() == "1"
    assert not save_root.exists()


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["while the job trains", "while the driver is idle"])
def test_concurrent_archive_waits_for_release_and_cannot_move_a_redelivered_job_twice(reusing, monkeypatch, moment):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 60)
    directory, save_root = reusing.job_directory("job-0"), scenario_save_root(reusing.root, "s")
    events, hanging, held_close = reusing.root / "driver-events", directory / "hanging", directory / "held-close"
    directory.mkdir()
    held_close.touch()
    if moment == "while the job trains":
        hanging.touch()
    archiving, scenario_lock = new_service(), driver_handoff.scenario_lock_file(reusing.root, "s")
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
                reusing.driver_owner.hand_over_idle_driver()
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
    assert reusing.status("job-0").state == "finished" and reusing.driver_owner.idle_driver is None
    assert_terminal_redelivery(reusing, "job-0")
    # An archive that comes second has nothing to move, and no call left a lock.
    for service in (reusing, archiving):
        service.archive_scenario("s")
    assert not save_root.exists() and len(list((reusing.root / ARCHIVED_SCENARIO_ROOTS).iterdir())) == 1
    assert not is_driver_lock_taken(reusing.root) and not is_lock_taken(scenario_lock)
    archiving.close()
    assert_archived_checkpoint(reusing.root, "s", 0)


@pytest.mark.integration
def test_archive_wait_releases_only_the_uncancelled_job_and_preserves_the_idle_owner_until_then(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    original = stepped.driver_owner.idle_driver.process
    save_root, job_thread = scenario_save_root(stepped.root, "other"), threading.get_ident()
    scenario_lock = driver_handoff.scenario_lock_file(stepped.root, "other")
    archives = [driver_handoff.locked_file(scenario_lock)]
    waiting = []

    def end_wait(seconds):
        if threading.get_ident() != job_thread or not archives:
            time.sleep(seconds)
            return
        assert not save_root.exists()
        if not waiting:
            stepped.cancel("job-1")
            waiting.append("cancel")
        else:
            os.close(archives.pop())
            waiting.append("release")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(driver_handoff, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=end_wait))
            cancelled = ran(stepped, replace(sft_job(stepped, "job-1"), scenario="other"))
            assert cancelled.error == "cancelled" and not save_root.exists()
            assert (
                stepped.driver_owner.idle_driver.job.job_id == "job-0"
                and stepped.driver_owner.idle_driver.process is original
            )
            assert is_lock_taken(scenario_lock)
            status = ran(stepped, replace(sft_job(stepped, "job-2"), scenario="other"))
    finally:
        for archive in archives:
            os.close(archive)
    assert status.state == "finished" and save_root.is_dir(), status.error
    assert waiting == ["cancel", "release"] and original.poll() is not None
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "close", "start", "train job-2"]


@pytest.mark.integration
def test_archive_defers_through_unknown_driver_records_and_moves_once_after_release(stepped, monkeypatch):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 0)
    save_root, path = scenario_save_root(stepped.root, "s"), stepped.root / UNRELEASED_DRIVER_FILE
    save_root.mkdir(parents=True)
    sentinel = save_root / "data"
    sentinel.write_text("still training")
    driver_lock = driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE)
    try:
        for record in ("missing", "unknown job", "unreadable"):
            if record == "unknown job":
                write_json(path, {"job": "job-9"})
            elif record == "unreadable":
                path.chmod(0)
            with pytest.raises(ItemDeferredError, match="another training service still runs"):
                stepped.archive_scenario("s")
            assert sentinel.read_text() == "still training" and stepped.driver_owner.release_failure is None
            assert not is_lock_taken(driver_handoff.scenario_lock_file(stepped.root, "s"))
    finally:
        path.unlink(missing_ok=True)
        os.close(driver_lock)
    stepped.archive_scenario("s")
    assert not save_root.exists()
    (archived,) = (stepped.root / ARCHIVED_SCENARIO_ROOTS).iterdir()
    assert (archived / "data").read_text() == "still training"


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["killed", "lost service", "failed handoff"])
def test_unreleased_workers_block_every_scenario_until_recovery_then_only_the_requested_archive_moves(
    stepped, monkeypatch, ending
):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 60)
    assert ran(stepped, replace(sft_job(stepped), scenario="other")).state == "finished"
    assert ran(stepped, sft_job(stepped, "job-1")).state == "finished"
    failure = "driver of job job-1 did not confirm the release of its workers"
    process = stepped.driver_owner.idle_driver.process
    if ending == "failed handoff":
        (stepped.job_directory("job-1") / "failing-close").touch()
        other = new_service()
        other.start_jobs()
        try:
            refused = ended(other, replace(sft_job(other, "job-2"), scenario="third"))
            assert refused.state == "failed" and failure in refused.error
            for service in (stepped, other):
                with pytest.raises(RuntimeError, match=failure):
                    service.archive_scenario("s")
        finally:
            other.driver_owner.release_failure = None
            other.close()
        assert [event for _, event in driver_events(stepped)][-3:] == ["start", "train job-1", "close"]
    else:
        process.kill()
        process.wait()
        if ending == "lost service":
            lose_service(stepped)
    for scenario in ("s", "other"):
        with pytest.raises(RuntimeError, match=failure):
            new_service().archive_scenario(scenario)
        assert scenario_save_root(stepped.root, scenario).is_dir()
    assert (stepped.driver_owner.release_failure is None) is (ending == "lost service")
    confirm_release(stepped.root, continuing_job(stepped, "job-1", "retry"), failure)
    recovered = new_service()
    try:
        recovered.archive_scenario("s")
        assert not scenario_save_root(stepped.root, "s").exists()
        assert Path(recovered.status("job-0").checkpoints[-1].path).is_dir()
    finally:
        recovered.close()


@pytest.mark.property
def test_every_group_and_other_umask_only_affects_lock_creation(stepped):
    paths = [stepped.root / name for name in (DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE)]

    def files() -> list[tuple[int, int]]:
        return [(path.stat().st_ino, path.stat().st_mode & 0o777) for path in paths]

    def take_and_drop() -> None:
        lock_file = driver_handoff.open_lock_file(stepped.root / DRIVER_LOCK_FILE)
        try:
            assert stepped.driver_owner.take_driver_lock(lock_file) is not None
        finally:
            os.close(lock_file)
        assert is_driver_lock_taken(stepped.root)
        stepped.driver_owner.drop_driver_lock()

    previous = os.umask(0)
    try:
        for mask in range(0o100):
            os.umask(mask)
            take_and_drop()
            created = files()
            assert [mode for _, mode in created] == [0o660 & ~mask] * 2
            # A subsequent service with the opposite umask must preserve the administrator's inode and mode.
            modes = (0o640, 0o600 | mask)
            for path, mode in zip(paths, modes, strict=True):
                path.chmod(mode)
            os.umask(mask ^ 0o077)
            take_and_drop()
            assert files() == [(inode, mode) for (inode, _), mode in zip(created, modes, strict=True)]
            for path in paths:
                path.unlink()
    finally:
        os.umask(previous)


@pytest.mark.integration
@pytest.mark.skipif(os.geteuid() == 0, reason="root opens every file")
def test_repaired_permissions_admit_one_job_after_each_lock_denies_access(stepped):
    save_root = scenario_save_root(stepped.root, "s")
    save_root.mkdir(parents=True)
    request = stepped.root / DRIVER_REQUEST_FILE
    locks = (stepped.root / DRIVER_LOCK_FILE, request, driver_handoff.scenario_lock_file(stepped.root, "s"))
    for index, path in enumerate(locks):
        path.touch()
        path.chmod(0o444)
        created = path.stat()
        try:
            refused = ran(stepped, sft_job(stepped, f"refused-{index}"))
            assert refused.state == "failed" and "PermissionError" in refused.error and str(path) in refused.error
            if path != request:
                with pytest.raises(PermissionError):
                    stepped.archive_scenario("s")
            assert stepped.driver_owner.driver_lock is None and stepped.driver_owner.driver_request is None
            assert (path.stat().st_ino, path.stat().st_mode) == (created.st_ino, created.st_mode)
        finally:
            path.chmod(0o644)
        assert save_root.is_dir() and not (stepped.root / "driver-events").exists()
    recovered = ran(stepped, sft_job(stepped))
    assert recovered.state == "finished" and recovered.metrics["rollout_id"] == 0, recovered.error
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0"]


@pytest.mark.integration
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_unreadable_release_record_blocks_restart_and_repairs_do_not_authorize_reuse(stepped):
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

    # Restoring access reveals the owner, but cannot serve as confirmation of a release.
    record.chmod(0o600)
    recovered = new_service()
    refusal = ran(recovered, sft_job(recovered, "readable"))
    assert refusal.state == "failed" and "driver of job job-9 did not confirm the release" in refusal.error
    with pytest.raises(RuntimeError, match="driver of job job-9"):
        recovered.close()
    assert not (stepped.root / "driver-events").exists()
    record.unlink()
    restarted = new_service()
    try:
        assert ran(restarted, sft_job(restarted, "job-1")).state == "finished"
    finally:
        restarted.close()


@pytest.mark.integration
def test_pending_cancellation_during_startup_allows_clean_recovery_without_a_stale_lock(stepped, monkeypatch):
    driver_metrics, killpg = stepped.driver_owner.driver_metrics, os.killpg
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
        patch.setattr(stepped.driver_owner, "driver_metrics", cancel_then_stop)
        cancelled = ran(stepped, sft_job(stepped))

    assert starting.exists()
    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    # The driver ended before it started workers, and the next job gets a new one.
    assert not (stepped.root / "driver-events").exists()
    assert not (stepped.root / UNRELEASED_DRIVER_FILE).exists()
    assert not is_driver_lock_taken(stepped.root)
    stepped.close()
    restarted = new_service()
    restarted.start_jobs()
    try:
        assert restarted.status("job-0") == cancelled
        assert ended(restarted, sft_job(restarted, "job-1")).state == "finished"
        assert [event for _, event in driver_events(restarted)] == ["start", "train job-1"]
    finally:
        restarted.close()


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


@pytest.mark.integration
def test_interrupted_release_during_signal_handler_replacement_requires_confirmation_after_restart(
    stepped, monkeypatch
):
    with monkeypatch.context() as patch:
        patch.setattr(stepped, "script", TWICE_INTERRUPTED_DRIVER)
        failed = ran(stepped, sft_job(stepped))
    # Ray's handler gave the status 15, which would claim a release.
    assert failed.state == "failed" and f"exited with {RELEASE_FAILED_EXIT_STATUS};" in failed.error

    refused = ran(stepped, sft_job(stepped, "job-1"))
    assert refused.state == "failed" and "driver of job job-0 did not confirm the release" in refused.error
    assert not (stepped.root / "driver-events").exists()
    retry = sft_job(stepped, "retry")
    confirm_release(stepped.root, retry, "driver of job job-0 did not confirm the release")
    restarted = new_service()
    try:
        assert ran(restarted, retry).state == "finished"
        assert [event for _, event in driver_events(restarted)] == ["start", "train retry"]
    finally:
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("moment", "logged"),
    [("during training", "the workers did not end"), ("after the driver is kept", "did not confirm the release")],
)
def test_cancellation_survives_restart_and_release_repair_with_or_without_a_checkpoint(
    reusing, monkeypatch, caplog, moment, logged
):
    driver_metrics, directory = reusing.driver_owner.driver_metrics, reusing.job_directory("job-0")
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
            patch.setattr(reusing.driver_owner, "driver_metrics", keep_then_cancel)
            reusing.submit(sft_job(reusing))
        wait_until(lambda: logged in caplog.text)

    status = reusing.status("job-0")
    assert (status.state, status.error) == ("failed", "cancelled") and reusing.driver_owner.idle_driver is None
    # The job thread is alive, and it starts no driver for the next job.
    following = continuing_job(reusing, "job-0", "job-1") if status.checkpoints else sft_job(reusing, "job-1")
    refused = ended(reusing, following)
    assert refused.state == "failed" and "driver of job job-0 did not confirm the release" in refused.error
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "close"]
    retry = replace(following, job_id="recovered")
    confirm_release(reusing.root, retry, "driver of job job-0 did not confirm the release")
    restarted = new_service()
    try:
        recovered = ran(restarted, retry)
        assert restarted.status("job-0") == status
        assert recovered.state == "finished" and recovered.metrics["rollout_id"] == int(bool(status.checkpoints))
    finally:
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["before the driver is kept", "after the driver is kept"])
def test_archive_at_completion_isolates_recreated_scenarios_even_when_rollout_numbers_repeat(
    stepped, monkeypatch, moment
):
    # The scenario that the deletion worker archives while each job ends. No job of the scenario "other" runs.
    archived = {"job-0": "s", "job-1": "other", "job-2": "other"}
    driver_metrics = stepped.driver_owner.driver_metrics

    def read_then_archive(path):
        value = read_json(path)
        if path.name == DRIVER_RESULT_FILE and value is not None:
            stepped.archive_scenario(archived[path.parent.name])
        return value

    def keep_then_archive(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        assert stepped.driver_owner.idle_driver.process is process
        stepped.archive_scenario(archived[job.job_id])
        return metrics

    if moment == "before the driver is kept":
        # driver_metrics has read the result of the job and takes the lock next.
        monkeypatch.setattr(driver_handoff, "read_json", read_then_archive)
    else:
        monkeypatch.setattr(stepped.driver_owner, "driver_metrics", keep_then_archive)

    first = ran(stepped, sft_job(stepped))

    # The archive does not fail the job, and its driver released the workers.
    assert first.state == "finished" and first.checkpoints, first.error
    assert stepped.driver_owner.idle_driver is None
    process_id = driver_events(stepped)[0][0]
    assert driver_events(stepped) == [(process_id, "start"), (process_id, "train job-0"), (process_id, "close")]

    # A new scenario of that name trains from the startup weights in a new driver, which stays for its next job.
    second = ran(stepped, sft_job(stepped, "job-1"))
    assert second.state == "finished", second.error
    assert (second.metrics["rollout_id"], second.metrics["driver_started"]) == (0, 1)
    events = driver_events(stepped)[3:]
    new_id = events[0][0]
    assert events == [(new_id, "start"), (new_id, "train job-1")] and new_id != process_id
    assert stepped.driver_owner.idle_driver.job.job_id == "job-1"
    # A redelivery of the archived job names the same rollout path as the new scenario.
    assert first.checkpoints[0].path == second.checkpoints[0].path
    assert_terminal_redelivery(stepped, "job-0", "job-1")
    continued = ran(stepped, continuing_job(stepped, "job-1", "job-2"))
    assert continued.state == "finished" and continued.metrics["rollout_id"] == 1
    assert "driver_started" not in continued.metrics
    assert_archived_checkpoint(stepped.root, "s", 0)
    live = scenario_save_root(stepped.root, "s")
    assert (live / "megatron" / "latest_checkpointed_iteration.txt").read_text() == "1"


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["before the driver is kept", "after the driver is kept"])
def test_cancellation_winner_is_durable_across_duplicate_delivery_and_a_second_continuation(
    stepped, monkeypatch, moment
):
    idle_driver = driver_handoff.IdleDriver
    driver_metrics = stepped.driver_owner.driver_metrics

    def cancel_then_keep(process, requests, job):
        # The last stopping check passed, but the driver is not yet visible to the component.
        stepped.cancel(job.job_id)
        return idle_driver(process, requests, job)

    def keep_then_cancel(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        # The driver is idle, and run_job has not written the job's result yet.
        assert stepped.driver_owner.idle_driver.process is process
        stepped.cancel(job.job_id)
        return metrics

    with monkeypatch.context() as patch:
        if moment == "before the driver is kept":
            patch.setattr(driver_handoff, "IdleDriver", cancel_then_keep)
        else:
            patch.setattr(stepped.driver_owner, "driver_metrics", keep_then_cancel)
        cancelled = ran(stepped, sft_job(stepped))

    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    assert stepped.driver_owner.idle_driver is None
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
    assert_terminal_redelivery(stepped, "job-0", "job-1", "job-2", "job-3")
    assert stepped.status("job-2").error == "cancelled"
    final = ran(stepped, continuing_job(stepped, "job-3", "job-4"))
    assert final.state == "finished" and final.metrics["rollout_id"] == 3, final.error
    assert driver_events(stepped)[-1] == (new_id, "train job-4")


@pytest.mark.integration
@pytest.mark.parametrize("released", [True, False])
def test_recovery_after_result_write_failure_reuses_the_saved_checkpoint_without_retraining(
    stepped, monkeypatch, released
):
    directory = stepped.job_directory("job-0")
    directory.mkdir()
    if not released:
        (directory / "failing-close").touch()

    def refuse_result(path, value):
        if path.name == RESULT_FILE:
            assert stepped.driver_owner.idle_driver.job.job_id == "job-0"
            raise OSError("no space left on device")
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(local_jobs, "write_json", refuse_result)
        # A failed release does not hide the error of the write.
        with pytest.raises(OSError, match="no space left"):
            ran(stepped, sft_job(stepped))

    assert stepped.driver_owner.idle_driver is None and stepped.driver_owner.reusable_job is None
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "close"]
    # The job keeps its checkpoint and has not ended, so a restart resumes it.
    status = stepped.status("job-0")
    assert status.state == "running" and len(status.checkpoints) == 1

    following = ran(stepped, continuing_job(stepped, "job-0", "job-1"))
    events = [event for _, event in driver_events(stepped)][3:]
    if released:
        assert following.state == "finished", following.error
        assert events == ["start", "train job-1"] and stepped.driver_owner.idle_driver.job.job_id == "job-1"
    else:
        assert following.state == "failed" and "driver of job job-0 did not confirm the release" in following.error
        assert events == []
        confirm_release(
            stepped.root,
            continuing_job(stepped, "job-0", "recovery"),
            "driver of job job-0 did not confirm the release",
        )
        (directory / "failing-close").unlink()
    if released:
        stepped.close()
    # Simulate the resumed runner finding that all scheduled work was already checkpointed.
    (directory / "skipping").touch()
    original = (directory / CHECKPOINTS_FILE).read_bytes()
    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-0").state != "running")
        resumed = restarted.status("job-0")
        assert resumed.state == "finished" and resumed.metrics["skipped"] == 1, resumed.error
        assert resumed.checkpoints == status.checkpoints and (directory / CHECKPOINTS_FILE).read_bytes() == original
        assert [event for _, event in driver_events(restarted)].count("train job-0") == 1
    finally:
        restarted.close()


@pytest.mark.integration
def test_cancellation_and_archived_layout_failures_leave_the_previous_model_resumable(stepped, tmp_path, monkeypatch):
    # Reef derives no layout of this model type, so a job of the model fails while the component prepares its driver.
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "config.json").write_text('{"model_type": "gpt_oss"}')
    start = str(stepped.model_base_start(str(unknown)))
    model_directory = slime_component.model_directory

    def archive_then_find(model):
        stepped.archive_scenario("other")
        return model_directory(model)

    assert ran(stepped, sft_job(stepped)).state == "finished"
    # A cancelled job never starts, so the driver stays idle.
    stepped.submit(replace(sft_job(stepped, "job-1", start), scenario="other"))
    stepped.cancel("job-1")
    stepped.run_job("job-1")
    assert stepped.driver_owner.idle_driver.job.job_id == "job-0"

    for archived in (False, True):
        job_id = "archived" if archived else "unsupported"
        with monkeypatch.context() as patch:
            if archived:
                patch.setattr(slime_component, "model_directory", archive_then_find)
            failed = ran(stepped, replace(sft_job(stepped, job_id, start), scenario="other"))
        assert failed.state == "failed" and "of the type 'gpt_oss'" in failed.error
        assert not scenario_save_root(stepped.root, "other").exists()
        assert not (stepped.job_directory(job_id) / DRIVER_FILE).exists()
        assert stepped.driver_owner.idle_driver.job.job_id == "job-0"
    reused = ran(stepped, continuing_job(stepped, "job-0", "job-3"))
    assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "train job-3"]
    # A corrected layout can train a fresh model without inheriting either failed attempt.
    write_json(unknown / "config.json", {"model_type": "qwen3"})
    repaired = ran(stepped, replace(sft_job(stepped, "repaired", start), scenario="other"))
    assert repaired.state == "finished" and repaired.metrics["rollout_id"] == 0, repaired.error
    assert repaired.metrics["driver_started"] == 1
    assert read_json(scenario_save_root(stepped.root, "other") / SCENARIO_FILE)["model"] == str(unknown)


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


@pytest.mark.integration
def test_repeated_download_failures_and_shutdown_hand_over_only_after_a_ready_restart(
    reusing, held_download, tmp_path
):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    model = tmp_path / "model"
    original = reusing.driver_owner.idle_driver.process
    save_root = scenario_save_root(reusing.root, "other")
    errors = (
        ("bad-layout", "of the type 'gpt_oss'"),
        ("failed-download", "the model hub does not answer"),
        ("cancel", "cancelled"),
        ("close", None),
    )
    for index, (job_id, error) in enumerate(errors, 1):
        write_json(model / "config.json", {"model_type": "gpt_oss" if job_id == "bad-layout" else "qwen3"})
        held_download.error = ArtifactSourceError(error) if job_id == "failed-download" else None
        held_download.has_started.clear()
        held_download.can_finish.clear()
        other = new_service()
        other.start_jobs()
        closing = threading.Thread(target=other.close)
        directory = other.job_directory(job_id)
        try:
            other.submit(replace(sft_job(other, job_id, str(other.model_base_start(str(model)))), scenario="other"))
            assert held_download.has_started.wait(timeout=60)
            reusing.driver_owner.hand_over_idle_driver()
            assert reusing.driver_owner.idle_driver.process is original and other.driver_owner.driver_request is None
            assert [path.name for path in directory.iterdir()] == [JOB_FILE] and not save_root.exists()
            if job_id == "cancel":
                other.cancel(job_id)
            elif job_id == "close":
                closing.start()
                wait_until(lambda service=other: service.closed)
            assert other.driver_owner.reusable_job is not None
            held_download.can_finish.set()
            wait_until(lambda service=other: service.driver_owner.reusable_job is None)
            status = other.status(job_id)
            assert status.state == ("running" if error is None else "failed")
            assert (error or "") in (status.error or "")
            assert not (directory / DRIVER_FILE).exists() and not save_root.exists()
            reused = ended(reusing, continuing_job(reusing, f"job-{index - 1}", f"job-{index}"))
            assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
            assert reusing.driver_owner.idle_driver.process is original and reused.metrics["rollout_id"] == index
        finally:
            held_download.can_finish.set()
            if closing.ident is not None:
                closing.join()
            other.close()
    # Only the interrupted download is replayable. Even this one cannot claim the workers until it succeeds.
    held_download.has_started.clear()
    held_download.can_finish.clear()
    restarted = new_service()
    restarted.start_jobs()
    try:
        assert held_download.has_started.wait(timeout=60)
        assert reusing.driver_owner.idle_driver.process is original and restarted.driver_owner.driver_request is None
        held_download.can_finish.set()
        wait_until(lambda: restarted.status("close").state != "running")
        status = restarted.status("close")
        assert status.state == "finished" and reusing.driver_owner.idle_driver is None, status.error
        assert (
            read_json(restarted.job_directory("close") / DRIVER_FILE)["arguments"][-1]
            == f"--hf-checkpoint={model.resolve()}"
        )
        assert held_download.models == [str(model)] * (len(errors) + 1)
        assert [event for _, event in driver_events(reusing)] == [
            "start",
            *(f"train job-{index}" for index in range(len(errors) + 1)),
            "close",
            "start",
            "train close",
        ]
    finally:
        held_download.can_finish.set()
        restarted.close()


@pytest.mark.integration
def test_download_allows_an_intervening_job_but_reclaims_only_its_own_scenario(reusing, held_download, tmp_path):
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
        assert (
            reusing.driver_owner.idle_driver,
            reusing.driver_owner.driver_lock,
            reusing.driver_owner.driver_request,
        ) == (None, None, None)
        assert [path.name for path in reusing.job_directory("job-1").iterdir()] == [JOB_FILE]
        # Finish a full rollout and a continuation on the intervening service before releasing the download.
        next_job = replace(continuing_job(other, "job-2", "job-3"), scenario="ready")
        warm = ended(other, next_job)
        assert warm.state == "finished" and warm.metrics["rollout_id"] == 1 and "driver_started" not in warm.metrics
        assert reusing.status("job-1").state == "running"
        held_download.can_finish.set()
        wait_until(lambda: reusing.status("job-1").state != "running")
        assert reusing.status("job-1").state == "finished", reusing.status("job-1").error
        assert reusing.status("job-1").metrics["rollout_id"] == 0
        assert read_json(scenario_save_root(reusing.root, "other") / SCENARIO_FILE)["model"] == str(tmp_path / "model")
    finally:
        held_download.can_finish.set()
        other.close()
    assert [event for _, event in driver_events(reusing)] == [
        "start",
        "train job-0",
        "close",
        "start",
        "train job-2",
        "train job-3",
        "close",
        "start",
        "train job-1",
    ]


@pytest.mark.integration
def test_preparation_protects_only_a_continuation_against_its_own_scenario_archive(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    original = stepped.driver_owner.idle_driver.process

    def run_contender(job, archive):
        kept = []

        def request():
            with stepped.driver_owner.idle_driver_lock:
                if archive:
                    lock = driver_handoff.locked_file(driver_handoff.scenario_lock_file(stepped.root, "s"))
                else:
                    lock = take_request(stepped)
                try:
                    stepped.driver_owner.hand_over_idle_driver()
                    kept.append(
                        (stepped.driver_owner.idle_driver is not None, stepped.driver_owner.driver_lock is not None)
                    )
                finally:
                    os.close(lock)

        with monkeypatch.context() as patch:
            stop_at(stepped, patch, "prepare_driver_files", request)
            status = ran(stepped, job)
        protected = archive and job.scenario == "s"
        assert status.state == "finished" and kept == [(protected, protected)], status.error
        assert ("driver_started" in status.metrics) is not protected
        assert stepped.driver_owner.idle_driver.job.job_id == job.job_id

    run_contender(continuing_job(stepped, "job-0", "job-1"), archive=True)
    assert stepped.driver_owner.idle_driver.process is original
    run_contender(continuing_job(stepped, "job-1", "job-2"), archive=False)
    assert original.poll() is not None
    run_contender(replace(sft_job(stepped, "job-3"), scenario="other"), archive=True)
    assert [event for _, event in driver_events(stepped)] == [
        "start",
        "train job-0",
        "train job-1",
        "close",
        "start",
        "train job-2",
        "close",
        "start",
        "train job-3",
    ]


@pytest.mark.integration
def test_failed_continuations_leave_the_live_driver_and_checkpoint_intact_until_repair(tmp_path, parsed, monkeypatch):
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
        idle = component.driver_owner.idle_driver
        path = scenario_save_root(component.root, "s") / SCENARIO_FILE
        earlier = read_json(path)
        checkpoint = Path(component.status("job-0").checkpoints[-1].path) / "start.json"
        original = checkpoint.read_bytes()

        def verify_refusal(job_id, error):
            failed = ran(component, continuing_job(component, "job-0", job_id))
            assert failed.state == "failed" and error in failed.error
            assert not (component.job_directory(job_id) / DRIVER_FILE).exists()
            assert component.driver_owner.idle_driver is idle and idle.process.poll() is None
            assert checkpoint.read_bytes() == original

        role_config.unlink()
        verify_refusal("missing", "FileNotFoundError")
        role_config.write_text("megatron: [")
        verify_refusal("malformed", "ParserError")
        role_config.write_text("megatron: []\n")

        # A concurrent replacement of either field after preparation must survive the failed launch.
        for job_id, record, error in (
            ("scenario", {"scenario": "new"}, "trains scenario 'new', not 's'"),
            ("model", {"scenario": "s", "model": "org/new"}, "changed from None to 'org/new'"),
        ):
            with monkeypatch.context() as patch:
                stop_at(component, patch, "prepare_driver_files", lambda value=record: write_json(path, value))
                verify_refusal(job_id, error)
            assert read_json(path) == record
            write_json(path, earlier)
        reused = ran(component, continuing_job(component, "job-0", "repaired"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
        assert reused.metrics["rollout_id"] == 1
        assert driver_events(component) == [
            (str(idle.process.pid), event) for event in ("start", "train job-0", "train repaired")
        ]
    finally:
        component.close()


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


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["before result", "after result", "during handoff", "after handoff"])
def test_checkpoint_refusal_cannot_reclaim_a_new_owner_or_replay_the_failed_queue_item(
    stepped, tmp_path, monkeypatch, moment
):
    refused = sft_job(stepped)
    worker = job_worker(stepped, refused, tmp_path, RefusingChecks())
    driver_metrics, take_abandoned_run = stepped.driver_owner.driver_metrics, worker.take_abandoned_run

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
    with monkeypatch.context() as patch:
        if moment == "before result":
            patch.setattr(stepped.driver_owner, "driver_metrics", keep_then_refuse)
            ran(stepped, refused)
        else:
            ran(stepped, refused)
            if moment == "during handoff":
                patch.setattr(worker, "take_abandoned_run", choose_then_continue)
            elif moment == "after handoff":
                ran(stepped, continuing_job(stepped, "job-0", "job-1"))
            worker.run_once()

    item = worker.queue.read(JOBS_QUEUE, "job-0")
    assert item.state == "failed" and "refused checkpoint 2 of job job-0" in item.error
    assert stepped.status("job-0").state == ("failed" if moment == "before result" else "finished")
    idle = stepped.driver_owner.idle_driver
    transferred = moment in ("during handoff", "after handoff")
    if transferred:
        assert idle is not None and idle.job.job_id == "job-1"
        assert stepped.status("job-1").state == "finished"
    else:
        assert idle is None
    # The next idle poll must leave the same queue result and ownership. Verify actual use, too.
    assert not worker.run_once()
    assert worker.queue.read(JOBS_QUEUE, "job-0") == item
    assert stepped.driver_owner.idle_driver is idle
    if transferred:
        continued = ran(stepped, continuing_job(stepped, "job-1", "job-2"))
        assert continued.state == "finished" and continued.metrics["rollout_id"] == 2, continued.error
        assert "driver_started" not in continued.metrics
        expected = ["start", "train job-0", "train job-1", "train job-2"]
    else:
        stepped.archive_scenario("s")
        assert not scenario_save_root(stepped.root, "s").exists()
        expected = ["start", "train job-0", "close"]
    assert [event for _, event in driver_events(stepped)] == expected


@pytest.mark.integration
@pytest.mark.parametrize("failed_call", ["submit", "finish"])
def test_queue_retry_transfers_ownership_once_and_can_continue_after_failed_attempt_cleanup(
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
    idle = reusing.driver_owner.idle_driver
    assert idle is not None and idle.job.job_id == "job-0" and idle.process.poll() is None
    # A successful retry must retain usable workers even when the failed attempt releases its resources later.
    assert not worker.run_once()
    assert queue.read(JOBS_QUEUE, "job-0") == item
    second = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
    assert second.state == "finished" and second.metrics["rollout_id"] == 1, second.error
    assert "driver_started" not in second.metrics
    assert reusing.driver_owner.idle_driver.process is idle.process
    assert driver_events(reusing) == [
        (str(idle.process.pid), event) for event in ("start", "train job-0", "train job-1")
    ]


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


@pytest.mark.property
@pytest.mark.parametrize("load_optimizer_state", [None, True, False])
def test_continuation_requires_every_identity_field_and_compatible_optimizer_state(parsed, load_optimizer_state):
    component = Component(SETTINGS)
    chosen = {**parameters("sft"), "load_optimizer_state": load_optimizer_state}
    previous, following = (replace(job, parameters=chosen) for job in finished_and_continuing_jobs(component))
    # A reused rollout number in a different root is a different checkpoint. No combination
    # of an identity mismatch with another mismatch should restore eligibility.
    changes = {
        "previous_job_id": "job-9",
        "start": "/elsewhere/reef-starts/rollout_0",
        "scenario": "other",
        "component": "other",
        "parameters": {**chosen, "options": {"lr": 1e-5}},
    }
    for size in range(len(changes) + 1):
        for fields in itertools.combinations(changes, size):
            candidate = replace(following, **{name: changes[name] for name in fields})
            assert component.continues_job(previous, candidate) is (
                not fields and load_optimizer_state is not False
            ), fields
    assert not component.continues_job(previous, replace(following, previous_job_id=None))


@pytest.mark.property
def test_continuation_requires_every_durable_record_and_recovers_after_repair(parsed):
    component = Component(SETTINGS)
    previous, following = finished_and_continuing_jobs(component)
    directory = component.job_directory(previous.job_id)
    faults = {
        directory / RESULT_FILE: {"state": "failed", "metrics": {}, "error": "cancelled"},
        directory / DRIVER_FILE: settings_to_json(replace(SETTINGS, arguments=("--hf-checkpoint=/models/other",))),
        component.job_directory(following.job_id) / ROLLOUT_FILE: {"rollout_id": 1, "step": 2},
    }
    original = {path: path.read_bytes() if path.exists() else None for path in faults}
    for size in range(1, len(faults) + 1):
        for damaged in itertools.combinations(faults, size):
            assert component.continues_job(previous, following)
            for path in damaged:
                write_json(path, faults[path])
            # No repair is sufficient until the last incompatible record has been restored.
            for path in reversed(damaged):
                assert not component.continues_job(previous, following), damaged
                if original[path] is None:
                    path.unlink()
                else:
                    path.write_bytes(original[path])
            assert component.continues_job(previous, following)


@pytest.mark.property
def test_only_dataset_contents_are_reloadable_without_new_workers(parsed):
    component = Component(SETTINGS)
    previous, following = finished_and_continuing_jobs(component)
    choices = [None, *({"path": f"/data/{name}.jsonl", "epochs": n} for name, n in itertools.product("ab", (1, 2)))]

    def with_source(dataset):
        return {**parameters("slime_dataset"), **({"dataset": dataset} if dataset is not None else {})}

    for source, target in itertools.product(choices, repeat=2):
        before = replace(previous, parameters=with_source(source))
        after = replace(following, parameters=with_source(target))
        same_kind = (source is None) == (target is None)
        assert component.continues_job(before, after) is same_kind, (source, target)
        for change in ({"save_interval": 1}, {"options": {"lr": 1e-5}}):
            assert not component.continues_job(before, replace(after, parameters={**after.parameters, **change}))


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


@pytest.mark.property
def test_reuse_requires_known_worker_functions_and_no_extra_weights_with_or_without_a_session(tmp_path, parsed):
    previous, following = finished_and_continuing_jobs(Component(SETTINGS))
    (tmp_path / "add").mkdir()
    sources = (JobData("tasks", (TaskSample(tmp_path / "add"),)), JobData("dataset"))
    families = (
        *((name, {}, True) for name in ("sft", "pg", "sao", "slime_dataset", "sdft", "sdpo", "opsd", "openclawrl")),
        ("opd", {"teacher-checkpoint": "/models/teacher"}, True),
        (f"{__name__}:InheritedTeacherAlgorithm", {}, True),
        (f"{__name__}:ProvidedTeacherAlgorithm", {}, False),
        (f"{__name__}:ProvidedStartAlgorithm", {}, False),
    )
    for serving, old_actor, updates in itertools.product((False, True), repeat=3):
        arguments = list(SETTINGS.arguments)
        if old_actor:
            arguments.append("--keep-old-actor")
        if updates:
            arguments.append("--ref-update-interval=4")
        settings = replace(SETTINGS, arguments=tuple(arguments))
        component = Component(settings)
        for job in (previous, following):
            write_json(component.job_directory(job.job_id) / DRIVER_FILE, settings_to_json(settings))
        if serving:
            write_json(component.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
        for objective, options, known in families:
            chosen = {"objective": SLIME_ALGORITHMS.get(objective, objective), "algorithm_options": options}
            expected = known and not (old_actor or updates)
            before = replace(previous, parameters=chosen)
            for data in sources if objective == "slime_dataset" else ():
                candidate = replace(following, data=job_data_ref(data), parameters=chosen)
                assert component.can_keep_workers(candidate) is expected
                assert component.continues_job(before, candidate) is expected
            after = replace(following, parameters=chosen)
            assert component.can_keep_workers(after) is expected, (objective, serving, arguments)
            assert component.continues_job(before, after) is expected, (objective, serving, arguments)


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


@pytest.mark.integration
@pytest.mark.parametrize("weights_only", [False, True])
def test_both_roles_must_save_their_optimizer_state_as_the_deployment_does(role_config, monkeypatch, weights_only):
    def configure(args, family, arguments):
        args.use_critic, args.no_save_optim = True, weights_only
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    # Both roles share one checkpoint record. Try each way to inherit, enable or disable saving it.
    for actor, critic in itertools.product((None, False, True), repeat=2):
        roles = [
            {"name": role, "role": role, "overrides": {} if value is None else {"no_save_optim": value}}
            for role, value in (("actor", actor), ("critic", critic))
        ]
        role_config.write_text(yaml.safe_dump({"megatron": roles}))
        consistent = all(value is None or value == weights_only for value in (actor, critic))
        # A fresh optimizer always requires new workers. Restoring one also requires a saved optimizer.
        for load, resumable in ((None, True), (False, False), (True, not weights_only)):
            job = replace(sft_job(component), parameters={**parameters("sao"), "load_optimizer_state": load})
            directory = component.job_directory(job.job_id)
            files = component.prepare_driver_files(job)
            # Change the deployment between preparation and publication. Only a new attempt should see it.
            write_actor_overrides(role_config, {"no_save_optim": not weights_only if consistent else weights_only})
            component.write_driver_files(job, directory, files)
            assert component.can_keep_workers(job) is (consistent and resumable), (actor, critic, load)
            component.write_driver_files(job, directory, component.prepare_driver_files(job))
            assert component.can_keep_workers(job) is (not consistent and resumable), (actor, critic, load)
            role_config.write_text(yaml.safe_dump({"megatron": roles}))


class ProvidedCriticAlgorithm(PgAlgorithm):
    """A provided family that requires optimizer state for its critic."""

    def configure_critic_args(self, critic_args):
        critic_args.reef_load_optimizer_state = True


@pytest.mark.property
def test_only_active_custom_critic_hooks_prevent_reuse(parsed, monkeypatch):
    def configure(args, family, arguments):
        args.use_critic, args.custom_critic_args_hook_path = use_critic, hook
        # As loss_family_arguments does: Reef's own hook takes the place of the deployment's.
        configure_critic_args_hook(args)
        return args, None

    previous, following = finished_and_continuing_jobs(Component(SETTINGS))
    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    provided = f"{__name__}:ProvidedCriticAlgorithm"
    objectives = ("sao", SLIME_ALGORITHMS["pg"], provided, "sft")
    # The deployment hook need not exist. A reuse decision must never execute it.
    for use_critic, hook in itertools.product((False, True), (None, "deployment.hooks.configure_critic")):
        component = Component(SETTINGS)
        for objective, load in itertools.product(objectives, (None, False, True)):
            chosen = {**parameters(objective), "load_optimizer_state": load}
            before, after = (replace(job, parameters=chosen) for job in (previous, following))
            custom = hook is not None or objective == provided
            expected = load is not False and not (use_critic and custom)
            assert component.can_keep_workers(after) is expected, (objective, load, use_critic, hook)
            assert component.continues_job(before, after) is expected


@pytest.mark.property
def test_worker_hooks_prevent_reuse_even_when_combined(parsed, monkeypatch):
    channels = (
        "reef_chained_megatron_init_path",
        "reef_chained_before_train_step_hook_path",
        "custom_megatron_init_path",
        "custom_megatron_before_train_step_hook_path",
        "custom_megatron_before_log_prob_hook_path",
        "rollout_data_postprocess_path",
    )
    hooks = {}

    def configure(args, family, arguments):
        return SlimeArguments(**{**vars(args), **hooks}), None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(SETTINGS)
    previous, following = finished_and_continuing_jobs(component)
    for width in range(len(channels) + 1):
        for names in itertools.combinations(channels, width):
            hooks = dict.fromkeys(names, "deployment.hooks.keep_state")
            # Each deployment caches parsed options independently.
            assert Component(SETTINGS).continues_job(previous, following) is (not names), names
    # A plain job after the customized ones can still resume.
    hooks.clear()
    assert component.continues_job(previous, following)


@pytest.mark.property
@pytest.mark.parametrize("role", ["actor", "critic"])
def test_actor_and_critic_reuse_follow_the_jobs_snapshot_of_stateful_overrides(role_config, monkeypatch, role):
    def configure(args, family, arguments):
        args.use_critic = True
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    job = replace(sft_job(component), parameters=parameters("sao"))
    directory = component.job_directory(job.job_id)
    # Reusing a process may change learning rates, but cannot rerun initialization or clear hook state.
    safe = {"lr": 3e-6, "no_load_optim": False, "finetune": False, "no_load_rng": False}
    stateful = [
        {"no_load_optim": True},
        {"no_load_rng": True},
        {"finetune": True},
        {"load": "/models/checkpoint"},
        {"ckpt_step": 3},
        *(
            {name: "deployment.hooks.keep_state"}
            for name in (
                "custom_megatron_init_path",
                "reef_chained_megatron_init_path",
                "custom_megatron_before_train_step_hook_path",
                "reef_chained_before_train_step_hook_path",
                "custom_megatron_before_log_prob_hook_path",
                "rollout_data_postprocess_path",
            )
        ),
    ]
    if role == "actor":
        stateful.extend(({"keep_old_actor": True}, {"ref_update_interval": 4}))
    else:
        stateful.extend(({"reef_load_optimizer_state": True}, {"reef_load_optimizer_state": False}))

    for override in [{}, *stateful]:
        roles = [
            {"name": name, "role": name, "overrides": {**safe, **(override if name == role else {})}}
            for name in ("actor", "critic")
        ]
        role_config.write_text(yaml.safe_dump({"megatron": roles}))
        component.write_driver_files(job, directory, component.prepare_driver_files(job))
        # After preparation the deployment file says the opposite. The driver can only see the snapshot.
        write_actor_overrides(role_config, {} if override else {"no_load_optim": True})
        assert component.can_keep_workers(job) is (not override), (role, override)
    assert not component.args.keep_old_actor and component.args.ref_update_interval is None
    assert component.args.no_load_optim and component.args.no_load_rng and component.args.finetune


@pytest.mark.integration
def test_live_driver_tracks_prepared_overrides_across_continuations_restarts_and_archive(role_config, monkeypatch):
    settings = replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}"))
    component = ScriptedComponent(settings)
    driver_command = component.driver_command

    def change_then_start(directory):
        # The deployment file changes between job preparation and the driver's first read.
        write_actor_overrides(role_config, {"lr": 3e-6, "no_load_optim": True})
        return driver_command(directory)

    monkeypatch.setattr(component, "driver_command", change_then_start)
    component.start_jobs()
    try:
        initial, changed = {"lr": 1e-6}, {"lr": 2e-6}
        standalone = {**changed, "no_load_optim": True}
        history = (initial, initial, changed, changed, standalone, changed)
        pids = []
        for index, overrides in enumerate(history):
            write_actor_overrides(role_config, overrides)
            prepared = role_config.read_text()
            job_id = f"job-{index}"
            job = continuing_job(component, f"job-{index - 1}", job_id) if index else sft_job(component)
            status = ended(component, job)
            assert status.state == "finished", status.error
            directory = component.job_directory(job_id)
            assert (directory / ROLE_CONFIG_FILE).read_text() == prepared
            reused = index in (1, 3)
            if reused:
                assert "driver_started" not in status.metrics
            else:
                assert status.metrics["driver_started"] == 1
                assert (directory / "parsed-role-config").read_text() == prepared
            if overrides == standalone:
                assert component.driver_owner.idle_driver is None
            else:
                idle = component.driver_owner.idle_driver
                assert idle is not None and idle.job.job_id == job_id
                assert (idle.process.pid in pids) is reused
                pids.append(idle.process.pid)
        assert [event for _, event in driver_events(component)] == [
            "start",
            "train job-0",
            "train job-1",
            "close",
            "start",
            "train job-2",
            "train job-3",
            "close",
            "start",
            "train job-4",
            "close",
            "start",
            "train job-5",
        ]
        component.archive_scenario("s")
        assert component.driver_owner.idle_driver is None
        with pytest.raises(ProcessLookupError):
            os.kill(pids[-1], 0)
    finally:
        component.close()


@pytest.mark.property
def test_role_snapshots_refresh_both_workers_and_disappear_when_a_custom_config_can_replace_them(
    role_config, tmp_path, monkeypatch
):
    def write_rates(actor: float, critic: float) -> str:
        rates = {"actor": actor, "critic": critic}
        roles = [{"name": role, "role": role, "overrides": {"lr": rate}} for role, rate in rates.items()]
        role_config.write_text(yaml.safe_dump({"megatron": roles}))
        return role_config.read_text()

    arguments = (*SETTINGS.arguments, f"--megatron-config-path={role_config}")
    component = Component(replace(SETTINGS, arguments=arguments))
    job, directory = sft_job(component), component.job_directory("job-0")
    component.submit(job)
    calls: dict[str, Any] = {}
    replace_runner(monkeypatch, lambda settings, serving: Runner(settings, calls, serving))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    flag = "--megatron-config-path="
    custom = tmp_path / "custom.yaml"
    custom.write_text(yaml.safe_dump({"megatron_config_path": str(role_config)}))
    snapshot = directory / ROLE_CONFIG_FILE
    for actor, critic in itertools.product((1e-6, 2e-6), (3e-6, 4e-6)):
        prepared = write_rates(actor, critic)
        component.write_driver_files(job, directory, component.prepare_driver_files(job))
        changed = write_rates(2e-6 if actor == 1e-6 else 1e-6, 4e-6 if critic == 3e-6 else 3e-6)
        calls.clear()
        driver.main([str(directory)])
        paths = [argument.removeprefix(flag) for argument in calls["settings"].arguments if argument.startswith(flag)]
        assert paths[0] == str(role_config) and paths[-1] == str(snapshot)
        args = worker_args(tmp_path, megatron_config_path=paths[-1])
        assert [role_arguments(args, role).lr for role in ("actor", "critic")] == [actor, critic]
        assert role_config.read_text() == changed and snapshot.read_text() == prepared

        # Reattempting a job must remove the previous copy both with a custom config and without a role file.
        if actor == 1e-6:
            settings = replace(SETTINGS, arguments=(*arguments, f"--custom-config-path={custom}"))
        else:
            settings = SETTINGS
        restarted = Component(settings)
        restarted.write_driver_files(job, directory, restarted.prepare_driver_files(job))
        write_actor_overrides(role_config, {"no_load_optim": True})
        assert not snapshot.exists()
        assert restarted.can_keep_workers(job) is (settings == SETTINGS)


@dataclass(frozen=True)
class OldActorOptions:
    """The options of ``OldActorAlgorithm``."""

    old_actor: bool = False


class OldActorAlgorithm(PgAlgorithm):
    """The test family ``pg`` with an option that turns on Slime's old actor."""

    settings_type = OldActorOptions

    def configure_backend_args(self, args: Namespace) -> None:
        args.keep_old_actor = args.pg_old_actor


@pytest.mark.property
def test_algorithm_old_actor_and_deployment_reference_updates_independently_prevent_reuse(parsed, monkeypatch):
    def configure(args, family, arguments):
        options, _ = family.parse_driver_options(arguments)
        family.apply_driver_options(args, options)
        family.configure_backend_args(args)
        return args, None

    # What loss_family_arguments does with the algorithm's options, without its import of Megatron's LoRA stack.
    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    previous, following = finished_and_continuing_jobs(Component(SETTINGS))
    for updates in ((), ("--ref-update-interval=4",)):
        component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, *updates)))
        for old_actor in (False, True, False):
            chosen = {"objective": f"{__name__}:OldActorAlgorithm", "algorithm_options": {"old-actor": old_actor}}
            before, after = (replace(job, parameters=chosen) for job in (previous, following))
            expected = not (old_actor or updates)
            assert component.can_keep_workers(after) is expected
            assert component.continues_job(before, after) is expected
            assert not component.args.keep_old_actor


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


@pytest.mark.property
def test_algorithm_role_selection_is_independent_of_deployment_file_contents_and_stale_copies(
    role_config, monkeypatch
):
    def configure(args, family, arguments):
        family.configure_backend_args(args)
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    calls: dict[str, Any] = {}
    replace_runner(monkeypatch, lambda settings, serving: Runner(settings, calls, serving))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    algorithms = ("SiblingRoleConfigAlgorithm", "NoRoleConfigAlgorithm", "SameRoleConfigAlgorithm")
    for index, (algorithm, deployment) in enumerate(itertools.product(algorithms, ("none", "present", "deleted"))):
        settings = SETTINGS
        if deployment != "none":
            settings = replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}"))
        component = Component(settings)
        if deployment == "present":
            write_actor_overrides(role_config, {"lr": 1e-6})
        else:
            role_config.unlink(missing_ok=True)
        job = replace(sft_job(component, f"job-{index}"), parameters=parameters(f"{__name__}:{algorithm}"))
        directory = component.job_directory(job.job_id)
        component.submit(job)
        # The driver must never discover a copy left by an earlier attempt.
        (directory / ROLE_CONFIG_FILE).write_text("stale")
        component.write_driver_files(job, directory, component.prepare_driver_files(job))
        assert not (directory / ROLE_CONFIG_FILE).exists()
        selected = role_config if deployment != "none" else None
        if algorithm == "SiblingRoleConfigAlgorithm":
            selected = (selected or Path("/models/megatron.yaml")).with_name("algorithm.yaml")
        elif algorithm == "NoRoleConfigAlgorithm":
            selected = None
        assert component.can_keep_workers(job) is (deployment == "none" and selected is None)
        calls.clear()
        driver.main([str(directory)])
        assert calls["closed"] and calls["job"].job_id == job.job_id
        args, _, _ = argument_module.job_slime_arguments(
            calls["settings"],
            objective_loss_family(job.parameters["objective"]),
            SlimeJobParameters.from_parameters(job.parameters),
        )
        assert args.megatron_config_path == (None if selected is None else str(selected))

    # The subprocess must also finish and leave no idle driver when the algorithm picks another path.
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    try:
        job = replace(sft_job(component, "fresh"), parameters=parameters(f"{__name__}:SiblingRoleConfigAlgorithm"))
        status = ran(component, job)
        assert status.state == "finished", status.error
        assert component.driver_owner.idle_driver is None
    finally:
        component.close()


@pytest.mark.property
def test_only_refreshing_the_job_copy_can_change_reuse_for_built_in_and_external_algorithms(role_config):
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    for objective in ("sao", SLIME_ALGORITHMS["pg"]):
        job = replace(sft_job(component), parameters=parameters(objective))
        directory = component.job_directory(job.job_id)
        for unsafe in (False, True, False):
            write_actor_overrides(role_config, {"no_load_optim": True} if unsafe else {})
            prepared = role_config.read_bytes()
            files = component.prepare_driver_files(job)
            write_actor_overrides(role_config, {} if unsafe else {"no_load_optim": True})
            component.write_driver_files(job, directory, files)
            assert (directory / ROLE_CONFIG_FILE).read_bytes() == prepared
            assert component.can_keep_workers(job) is not unsafe


@pytest.mark.integration
def test_disposal_process_only_retires_the_observed_lease_even_when_a_session_name_is_reused(parsed):
    component = new_service()
    root = component.root
    component.start_jobs()
    component.disposal = "raise SystemExit(5)"
    component.close()
    assert not (root / SERVING_LOG).exists()

    # Record real subprocess arguments and retirement order without connecting to a Ray cluster.
    script = """
import ray
from reef.train.slime_backend import disposal, runner
ray.init = lambda **kwargs: None
ray.shutdown = lambda: None
runner.dispose_serving = lambda name, timeout_s: print("disposed", name)
runner.retire_lease = lambda lease, nodes: print("retired", lease)
disposal.main()
"""
    session = root / SERVING_FILE
    current = {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, current)
    for number in (1, 2):
        newer = {**current, "lease": str(number) * 32}
        component = new_service()
        component.start_jobs()
        # A new lease appears between the component reading the record and the subprocess reading it.
        component.disposal = (
            f"from pathlib import Path; Path({str(session)!r}).write_text({json.dumps(newer)!r})\n" + script
        )
        component.close()
        assert read_json(session) == newer
        assert not is_driver_lock_taken(root)
        current = newer
    component = new_service()
    component.start_jobs()
    component.disposal = script
    component.close()
    assert not session.exists()
    lines = (root / SERVING_LOG).read_text().splitlines()
    assert [line for line in lines if line.startswith(("disposed ", "retired "))] == [
        "disposed rollout:abc",
        f"retired {current['lease']}",
    ]


@pytest.mark.integration
@pytest.mark.parametrize("has_earlier_lock", [False, True])
def test_session_disposal_releases_only_the_driver_lock_even_with_a_surviving_child(
    stepped, monkeypatch, has_earlier_lock
):
    # An earlier version locked a file of its own for the session. A service of another user could leave it, without
    # write access for this one, after its session ended. The lock of the drivers is writable.
    earlier_lock, session = stepped.root / "reef-serving.lock", stepped.root / SERVING_FILE
    if has_earlier_lock:
        earlier_lock.touch()
        earlier_lock.chmod(0o444)

    def earlier_locks() -> list[tuple[int, int]]:
        return [(path.stat().st_ino, path.stat().st_mode) for path in stepped.root.glob(earlier_lock.name)]

    created = earlier_locks()
    lock_file = driver_handoff.open_lock_file(stepped.root / DRIVER_LOCK_FILE)
    assert stepped.driver_owner.take_driver_lock(lock_file) is not None and not session.exists()
    os.close(lock_file)
    monkeypatch.setattr(slime_runner, "serving_session", lambda args: "rollout:abc")
    monkeypatch.setattr(slime_runner, "serving_config_digest", lambda _args: "digest-fixed")
    lease = slime_runner.serving_record(types.SimpleNamespace(), stepped.root)
    assert read_json(session) == {
        "session": "rollout:abc",
        "lease": lease,
        "config_digest": "digest-fixed",
    }

    (stepped.root / "leaving-child").touch()
    stepped.close()
    [(_, started), (_, ended_last)] = driver_events(stepped)
    child = int(started.removeprefix("child "))
    try:
        os.kill(child, 0)
        assert not is_driver_lock_taken(stepped.root), "the child still has the lock"
        assert ended_last == "disposed" and not session.exists()
        # Prove the lock can actually be reused while the orphan is alive.
        successor = new_service()
        try:
            assert ran(successor, sft_job(successor)).state == "finished"
            assert is_driver_lock_taken(stepped.root)
            os.kill(child, 0)
        finally:
            successor.close()
    finally:
        os.kill(child, signal.SIGKILL)
    assert earlier_locks() == created
    assert not is_driver_lock_taken(stepped.root)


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
    lock = driver_handoff.locked_file(path)
    if lock is not None:
        os.close(lock)
    return lock is None


def is_driver_lock_taken(root: Path) -> bool:
    """Whether a component, a driver or a disposal of the save root ``root`` holds the lock of the drivers."""
    return is_lock_taken(root / DRIVER_LOCK_FILE)


@pytest.mark.integration
@pytest.mark.parametrize("hung_import", [False, True])
def test_successor_cannot_train_until_orphan_disposal_releases_the_lock(tmp_path, parsed, caplog, hung_import):
    session, held, ray = tmp_path / SERVING_FILE, tmp_path / "held-disposal", tmp_path / "ray.py"
    record = {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)
    held.touch()
    if hung_import:
        ray.write_text(HELD_RAY)
    try:
        args = ["real"] if hung_import else []
        kill_service_at((tmp_path / "disposing").exists, CLOSING_SERVICE, tmp_path, *args)
        assert is_driver_lock_taken(tmp_path), "the disposal ended with its service"
        if hung_import:
            # The parent ignored and blocked SIGALRM. The orphan still has its own deadline.
            (tmp_path / "short-deadline").touch()
            wait_until(lambda: not is_driver_lock_taken(tmp_path))
            assert read_json(session) == record
            held.unlink()
            ray.unlink()
            new_service().close()
            assert not session.exists()
        component = new_service()
        component.start_jobs()
        try:
            component.submit(sft_job(component))
            if not hung_import:
                wait_until(lambda: "job job-0 waits" in caplog.text)
                assert read_json(session) == record and not (tmp_path / "driver-events").exists()
                held.unlink()
            status = finished(component, "job-0")
            assert status.state == "finished", status.error
            assert not session.exists()
            assert [event for _, event in driver_events(component)] == ["disposed", "start", "train job-0"]
        finally:
            held.unlink(missing_ok=True)
            component.close()
        assert not is_driver_lock_taken(tmp_path)
        assert new_service().status("job-0") == status
    finally:
        held.unlink(missing_ok=True)


@pytest.mark.integration
@pytest.mark.parametrize("hang", ["interpreter", "disposal"])
@pytest.mark.parametrize("keeps_record", [False, True])
def test_timed_out_disposal_leaves_the_lease_retryable_exactly_once(stepped, monkeypatch, hang, keeps_record):
    session, record = stepped.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)
    stepped.driver_owner.has_unstopped_driver = keeps_record
    with monkeypatch.context() as patch:
        if hang == "interpreter":
            patch.setattr(stepped, "disposal", "import time; time.sleep(600)")
            patch.setattr(driver_handoff, "DISPOSAL_TIMEOUT_S", 0.1)
            with pytest.raises(subprocess.TimeoutExpired) as timeout:
                stepped.close()
            command = timeout.value.cmd
        else:
            for name in ("held-disposal", "short-deadline"):
                (stepped.root / name).touch()
            # The internal deadline must fire before the parent's timeout.
            patch.setattr(driver_handoff, "DISPOSAL_TIMEOUT_S", 120)
            with pytest.raises(subprocess.CalledProcessError) as raised:
                stepped.close()
            assert raised.value.returncode == -signal.SIGALRM
            command = raised.value.cmd
            for name in ("held-disposal", "short-deadline"):
                (stepped.root / name).unlink()
        assert ("--dispose-and-keep-record" in command) is keeps_record
        assert record["lease"] in command
    stepped.driver_owner.has_unstopped_driver = False
    stepped.driver_owner.drop_driver_lock()
    assert read_json(session) == record and not is_driver_lock_taken(stepped.root)
    stepped.close()
    assert not session.exists()
    stepped.close()
    new_service().close()
    assert [event for _, event in driver_events(stepped)] == ["disposed"]
    assert not is_driver_lock_taken(stepped.root)


#: A disposal of the serving session, which runs in the save root. It adds a line to ``disposals``, and it fails while
#: the file ``unreachable`` exists. As the real one, it keeps the record if the component asks for that.
DISPOSAL = f"""
import sys
from pathlib import Path
with open("disposals", "a") as disposals:
    disposals.write(sys.argv[3] + "\\n")
if Path("unreachable").exists():
    sys.exit("the Ray cluster does not answer")
if sys.argv[1] == "--dispose":
    Path({SERVING_FILE!r}).unlink()
"""


@pytest.mark.integration
@pytest.mark.skipif(os.geteuid() == 0, reason="root opens every file")
def test_restarts_isolate_disposal_logs_and_preserve_other_services_read_only_files(stepped, caplog):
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
    assert disposals() == 1 and session.exists() and stepped.driver_owner.driver_lock is None
    [own_log] = stepped.root.glob("reef-serving-*.log")
    assert "the Ray cluster does not answer" in own_log.read_text() and str(own_log) in caplog.text

    (stepped.root / "unreachable").unlink()
    stepped.close()
    assert disposals() == 2 and not session.exists()
    saved = own_log.read_bytes()
    successor = new_service()
    successor.disposal = DISPOSAL
    write_json(session, {"session": "rollout:abc", "lease": "1" * 32})
    successor.close()
    assert disposals() == 3 and not session.exists()
    assert own_log.read_bytes() == saved
    assert (stepped.root / "disposals").read_text().splitlines() == ["0" * 32, "0" * 32, "1" * 32]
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
    patch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)


def prevent_stop(component: SlimeTrainingComponent, patch: pytest.MonkeyPatch) -> None:
    """Make each stop of the idle driver of ``component`` fail soon: the driver takes no signal, and it hangs when its
    input ends, after the event ``stuck``. A later stop must wait for cleanup or kill the process."""
    (component.job_directory(component.driver_owner.idle_driver.job.job_id) / "stuck").touch()
    refuse_signals(patch)


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["driver", "session", "both", "driver without session"])
@pytest.mark.parametrize("replaced", [False, True])
def test_retrying_close_only_disposes_the_original_lease(stepped, monkeypatch, failure, replaced):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, session = stepped.driver_owner.idle_driver.process, stepped.root / SERVING_FILE
    has_session = failure != "driver without session"
    driver_stuck = failure != "session"
    unreachable = failure in ("session", "both")
    original = {"session": "rollout:abc", "lease": "0" * 32}
    disposals = stepped.root / "disposals"
    disposals.touch()
    stepped.disposal = DISPOSAL
    if has_session:
        write_json(session, original)
    with monkeypatch.context() as patch:
        if driver_stuck:
            prevent_stop(stepped, patch)
        if unreachable:
            (stepped.root / "unreachable").touch()
        with pytest.raises(subprocess.CalledProcessError if unreachable else PermissionError) as raised:
            stepped.close()
        if failure == "both":
            assert isinstance(raised.value.__context__, PermissionError)
    last_event = "stuck" if driver_stuck else "close"
    wait_until(lambda: driver_events(stepped)[-1][1] == last_event)
    assert (process.poll() is None) is driver_stuck
    assert process.stdin.closed
    assert read_json(session) == (original if has_session else None)
    assert disposals.read_text().splitlines() == [original["lease"]] * int(has_session)

    (stepped.root / "unreachable").unlink(missing_ok=True)
    monkeypatch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)
    # Other components can replace the session before any of the retries. The name stays the same.
    for generation in range(1, 4):
        newer = {**original, "lease": str(generation) * 32}
        changed = replaced or generation > 1
        if changed:
            write_json(session, newer)
        if driver_stuck:
            with pytest.raises(RuntimeError, match=f"exit status {-signal.SIGKILL};"):
                stepped.close()
        else:
            stepped.close()
        assert process.poll() is not None and stepped.driver_owner.idle_driver is None
        assert read_json(session) == (newer if changed else None)
        attempts = int(has_session) + int(unreachable and not replaced)
        assert disposals.read_text().splitlines() == [original["lease"]] * attempts
        assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", last_event]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stopped_by", "is_replaced"),
    # A later close stops the driver, or the thread that hands the driver over to another service.
    list(itertools.product(("close", "handover"), (False, True))),
)
def test_handover_and_close_preserve_a_replacement_lease_through_record_removal_retries(
    stepped, monkeypatch, stopped_by, is_replaced
):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, session = stepped.driver_owner.idle_driver.process, stepped.root / SERVING_FILE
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
            for _ in range(2):
                with pytest.raises(PermissionError, match="cannot remove"):
                    stepped.close()
                assert is_driver_lock_taken(stepped.root)
                assert read_json(session) == record
        assert read_json(session) == record and is_driver_lock_taken(stepped.root)

    if stopped_by == "close":
        stepped.close()
    else:
        request = take_request(stepped)
        try:
            stepped.driver_owner.hand_over_idle_driver()
        finally:
            os.close(request)
    assert stepped.driver_owner.idle_driver is None and not is_driver_lock_taken(stepped.root)
    # Only the record of the disposed session is gone, and no call disposed a session again.
    assert read_json(session) == (record if is_replaced else None)
    stepped.close()
    assert [event for _, event in driver_events(stepped)].count("disposed") == 1

    new_service().close()
    assert not session.exists()
    assert [event for _, event in driver_events(stepped)].count("disposed") == 1 + int(is_replaced)
    assert not is_driver_lock_taken(stepped.root)


@pytest.mark.integration
def test_repeated_restarts_leave_an_orphans_session_until_it_releases_the_lock(stepped):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    held_close, session = stepped.job_directory("job-0") / "held-close", stepped.root / SERVING_FILE
    held_close.touch()
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    orphan = lose_service(stepped)

    def close_new_service() -> None:
        replacement = new_service()
        replacement.dispose_command = lambda lease, keeps_record: [sys.executable, "-c", LOCKED_DISPOSAL]
        replacement.close()
        assert replacement.driver_owner.driver_lock is None

    try:
        for _ in range(2):
            close_new_service()
            assert is_driver_lock_taken(stepped.root)
            assert read_json(session) == {"session": "rollout:abc", "lease": "0" * 32}
            assert orphan.poll() is None
    finally:
        held_close.unlink()
        orphan.wait()
    # No driver uses the session now, and none can start on it during the disposal.
    close_new_service()
    assert not session.exists()

    successor = new_service()
    try:
        status = ran(successor, continuing_job(successor, "job-0", "job-1"))
        assert status.state == "finished", status.error
        assert status.metrics["rollout_id"] == 1
        assert successor.driver_owner.idle_driver.process.pid != orphan.pid
    finally:
        successor.close()


@pytest.mark.integration
@pytest.mark.parametrize("is_replaced", [False, True])
def test_cancellation_fences_a_surviving_driver_until_the_next_service_disposes_its_lease(
    stepped, monkeypatch, is_replaced
):
    driver_metrics, events = stepped.driver_owner.driver_metrics, stepped.root / "driver-events"
    drivers: list[subprocess.Popen[bytes]] = []
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "hanging").touch()

    def cancel_then_stop(process, job, directory):
        drivers.append(process)
        wait_until(lambda: events.exists() and "train job-0" in events.read_text())
        stepped.cancel(job.job_id)
        with pytest.raises(PermissionError) as denied:
            driver_metrics(process, job, directory)
        raise denied.value

    session, held, disposing = (stepped.root / name for name in (SERVING_FILE, "held-disposal", "disposing"))
    record = {"session": "rollout:abc", "lease": "0" * 32}
    try:
        with monkeypatch.context() as patch:
            refuse_signals(patch)
            patch.setattr(stepped.driver_owner, "driver_metrics", cancel_then_stop)
            cancelled = ran(stepped, sft_job(stepped))
        assert cancelled.state == "failed" and cancelled.error == "cancelled"
        assert stepped.driver_owner.idle_driver is None
        with pytest.raises(RuntimeError, match="exit status None;"):
            stepped.driver_owner.stop_idle_driver()
        assert drivers[0].poll() is None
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
        assert driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE) is None
    finally:
        for process in drivers:
            process.kill()
            process.wait()

    # The service ends too. The next one finds the record, and its close disposes what the driver could have started.
    stepped.driver_owner.has_unstopped_driver = False
    stepped.driver_owner.drop_driver_lock()
    new_service().close()
    assert [event for _, event in driver_events(stepped)][-2:] == ["disposed", "disposed"] and not session.exists()

    assert new_service().status("job-0") == cancelled
    assert not is_driver_lock_taken(stepped.root)


@pytest.mark.integration
@pytest.mark.parametrize("ending", [signal.SIGTERM, signal.SIGKILL])
def test_only_a_confirmed_stop_allows_the_next_service_to_train_after_a_signal_race(stepped, monkeypatch, ending):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, killpg = stepped.driver_owner.idle_driver, os.killpg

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
    assert stepped.driver_owner.idle_driver is None and idle.requests.closed

    assert (stepped.root / UNRELEASED_DRIVER_FILE).exists() is (ending == signal.SIGKILL)
    restarted = new_service()
    try:
        status = ran(restarted, replace(sft_job(restarted, "job-1"), scenario="other"))
        if ending == signal.SIGTERM:
            assert status.state == "finished", status.error
            assert restarted.driver_owner.idle_driver.process.pid != idle.process.pid
        else:
            assert status.state == "failed" and "job job-0 did not confirm" in status.error
            assert not (restarted.job_directory("job-1") / DRIVER_LOG).exists()
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()


@pytest.mark.integration
def test_refused_stop_blocks_both_continuations_and_new_scenarios_across_restart(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    with monkeypatch.context() as patch:
        prevent_stop(stepped, patch)
        with pytest.raises(PermissionError):
            stepped.driver_owner.stop_idle_driver()
    wait_until(lambda: driver_events(stepped)[-1][1] == "stuck")

    # Retrying SIGTERM during cleanup cannot make the driver report a successful release.
    with monkeypatch.context() as patch:
        patch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)
        for job_id in ("job-1", "job-2"):
            status = ran(stepped, continuing_job(stepped, "job-0", job_id))
            assert status.state == "failed" and f"exit status {-signal.SIGKILL};" in status.error
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "stuck"]

    restarted = new_service()
    try:
        for job_id in ("job-1", "job-2"):
            assert restarted.status(job_id) == stepped.status(job_id)
        status = ran(restarted, replace(sft_job(restarted, "job-3"), scenario="other"))
        assert status.state == "failed" and "job job-0 did not confirm" in status.error
        assert [event for _, event in driver_events(restarted)] == ["start", "train job-0", "stuck"]
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize("caller", ["job", "archive", "release", "close"])
@pytest.mark.parametrize("marker", ["failing-close", "stuck", "killed"])
def test_failed_release_blocks_other_scenarios_and_survives_restart(stepped, monkeypatch, caller, marker):
    exit_status = RELEASE_FAILED_EXIT_STATUS if marker == "failing-close" else -signal.SIGKILL
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, save_root = stepped.driver_owner.idle_driver, scenario_save_root(stepped.root, "s")
    session = stepped.root / SERVING_FILE
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    stepped.disposal = DISPOSAL
    if marker == "killed":
        idle.process.kill()
        idle.process.wait()
    else:
        (stepped.job_directory("job-0") / marker).touch()

    job_ids = itertools.count(1)

    def run_other_scenarios_job() -> None:
        status = ran(stepped, replace(sft_job(stepped, f"job-{next(job_ids)}"), scenario="other"))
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
            patch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)
        with pytest.raises(RuntimeError, match=failure) as raised:
            calls[caller]()

    # The driver's log can hold the samples of a scenario that is not the caller's.
    assert "the workers did not end" not in str(raised.value)
    assert idle.process.returncode == exit_status and stepped.driver_owner.idle_driver is None
    # Only ``close`` disposes the session, also when it fails.
    assert session.exists() is (caller != "close")

    # A retry gets the same failure, and so does each other call. A closed component takes no job.
    for later in ("archive", "close") if caller == "close" else ("job", "archive", "close"):
        with pytest.raises(RuntimeError, match=failure) as repeated:
            calls[later]()
        assert "the workers did not end" not in str(repeated.value)
    # Nothing is left to release.
    calls["release"]()
    # No call archived the scenario or started a driver.
    assert save_root.is_dir() and not session.exists()
    assert [event for _, event in driver_events(stepped)].count("start") == 1

    assert read_json(stepped.root / UNRELEASED_DRIVER_FILE) == {"job": "job-0"}
    restarted = new_service()
    try:
        other = replace(sft_job(restarted, "job-restart"), scenario="other")
        status = ran(restarted, other)
        assert status.state == "failed" and "job job-0 did not confirm" in status.error
        assert "the workers did not end" not in status.error
        assert not (restarted.job_directory(other.job_id) / DRIVER_LOG).exists()
        with pytest.raises(RuntimeError, match="job job-0 did not confirm"):
            restarted.archive_scenario("s")
        assert save_root.is_dir()
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()


@pytest.mark.integration
def test_close_during_publication_prevents_resume_while_workers_are_unaccounted_for(stepped, monkeypatch):
    driver_metrics = stepped.driver_owner.driver_metrics

    def keep_then_close(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        # Another thread closes the component. It then waits for the job thread, which runs this.
        stepped.closed = True
        return metrics

    monkeypatch.setattr(stepped.driver_owner, "driver_metrics", keep_then_close)
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "failing-close").touch()
    # A closed component writes no result, so the job resumes after a restart.
    assert ran(stepped, sft_job(stepped)).state == "running"

    with pytest.raises(RuntimeError, match="did not confirm the release"):
        stepped.close()
    assert stepped.driver_owner.idle_driver is None

    directory = stepped.job_directory("job-0")
    assert not (directory / RESULT_FILE).exists()
    assert read_json(stepped.root / UNRELEASED_DRIVER_FILE) == {"job": "job-0"}
    restarted = new_service()
    restarted.start_jobs()
    try:
        status = finished(restarted, "job-0")
        assert status.state == "failed" and "job job-0 did not confirm" in status.error
        assert [event for _, event in driver_events(restarted)] == ["start", "train job-0", "close"]
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()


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


@pytest.mark.integration
@pytest.mark.parametrize("refuse_term", [False, True])
@pytest.mark.parametrize("ending", ["cooperative", "stubborn", "refused"])
def test_a_driver_stop_reaps_the_child_or_leaves_a_refused_stop_retryable(monkeypatch, ending, refuse_term):
    script = """
import signal, sys
if sys.argv[1] == "cooperative":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(15))
else:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ready", flush=True)
sys.stdin.buffer.read()
if sys.argv[1] != "cooperative":
    signal.pause()
"""
    send = os.killpg
    observed = []
    monkeypatch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 2 if ending == "cooperative" else 0.05)
    with subprocess.Popen(
        [sys.executable, "-c", script, ending], stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
    ) as child:
        assert child.stdin is not None and child.stdout is not None

        def signal_group(pid, sig):
            assert pid == child.pid
            observed.append((sig, child.stdin.closed))
            if (sig == signal.SIGTERM and refuse_term) or (sig == signal.SIGKILL and ending == "refused"):
                raise PermissionError(sig.name)
            send(pid, sig)

        monkeypatch.setattr(os, "killpg", signal_group)
        try:
            assert child.stdout.readline() == b"ready\n"
            if ending == "refused":
                with pytest.raises(PermissionError, match="SIGKILL"):
                    driver_handoff.stop_driver(child)
                assert child.poll() is None and child.stdin.closed
                assert observed == [(signal.SIGTERM, False), (signal.SIGKILL, refuse_term)]
                monkeypatch.setattr(os, "killpg", send)
            assert driver_handoff.stop_driver(child)
            assert child.stdin.closed
            assert child.returncode == (
                (0 if refuse_term else signal.SIGTERM) if ending == "cooperative" else -signal.SIGKILL
            )
            assert observed == [(signal.SIGTERM, False)] + (
                [] if ending == "cooperative" else [(signal.SIGKILL, refuse_term)]
            )
            assert not driver_handoff.stop_driver(child)
        finally:
            if child.poll() is None:
                child.kill()


@pytest.mark.property
@pytest.mark.parametrize("refusals", [0, 2])
def test_only_documented_driver_exit_codes_release_persisted_ownership(stepped, monkeypatch, refusals):
    job = sft_job(stepped)
    record = stepped.root / UNRELEASED_DRIVER_FILE
    exits = (
        (0, 1, signal.SIGTERM, RELEASE_FAILED_EXIT_STATUS, -signal.SIGKILL)
        if refusals
        else range(-signal.NSIG + 1, 256)
    )
    for status in exits:
        process = FakeDriver("release", refused=("SIGTERM", "SIGKILL"), status=status)
        stepped.driver_owner.idle_driver = driver_handoff.IdleDriver(process, process.stdin, job)
        stepped.driver_owner.release_failure = None
        record.touch()
        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", process.signal_group)
            for _ in range(refusals):
                with pytest.raises(PermissionError, match="SIGKILL"):
                    stepped.driver_owner.stop_idle_driver()
                assert process.stdin.closed and stepped.driver_owner.idle_driver.process is process
                assert stepped.driver_owner.release_failure is None and record.exists()
        process.steps.append("release")
        # All possible normal exits and all signal deaths. Only the documented success,
        # handled error and graceful shutdown exits confirm that the workers ended.
        released = status in (0, 1, signal.SIGTERM)
        for _ in range(2):
            if released:
                stepped.driver_owner.stop_idle_driver()
            else:
                with pytest.raises(RuntimeError, match=f"exit status {status};"):
                    stepped.driver_owner.stop_idle_driver()
            assert stepped.driver_owner.idle_driver is None and process.stdin.closed
            assert record.exists() is not released, status


@pytest.mark.property
@hypothesis_settings(max_examples=24, deadline=None)
@given(
    status=st.one_of(
        st.sampled_from([1, signal.SIGTERM, -signal.SIGKILL, RELEASE_FAILED_EXIT_STATUS]),
        st.integers(1 - signal.NSIG, 255).filter(bool),
    ),
    has_pipe=st.booleans(),
    saved=st.sampled_from(["none", "result", "error", "both"]),
    steps=st.integers(0, 100_000),
)
@example(-signal.SIGKILL, True, "result", 0)
@example(-signal.SIGKILL, True, "none", 0)
@example(-signal.SIGKILL, False, "none", 0)
@example(-signal.SIGKILL, False, "result", 0)
@example(3, False, "none", 0)
@example(1, True, "none", 0)
@example(1, False, "none", 0)
@example(15, False, "none", 0)
@example(1, True, "both", 2)
def test_failure_metrics_and_ownership_are_independent_of_the_request_pipe(status, has_pipe, saved, steps):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        component = new_service()
        try:
            process = FakeDriver("nothing")
            process.returncode = status
            if not has_pipe:
                process.stdin = None
            save_root = scenario_save_root(component.root, "s")
            directory = component.job_directory("job-0")
            save_root.mkdir(parents=True)
            directory.mkdir()
            (directory / DRIVER_LOG).write_text("out of memory")
            if saved in ("result", "both"):
                write_json(directory / DRIVER_RESULT_FILE, {"metrics": {"trained_steps": steps}})
            if saved in ("error", "both"):
                write_json(directory / DRIVER_ERROR_FILE, {"metrics": {"trained_steps": steps + 1}})
            failure = RuntimeError if saved == "none" else JobFailedWithMetricsError
            with pytest.raises(failure, match=f"exited with {status}; the end of {DRIVER_LOG}:\nout of memory") as exc:
                component.driver_owner.driver_metrics(process, sft_job(component), directory)
            if saved != "none":
                # Failure metrics take precedence over a previously flushed successful result.
                assert exc.value.metrics == {"trained_steps": steps + int(saved in ("error", "both"))}
            assert component.driver_owner.idle_driver is None
            assert process.stdin is None or process.stdin.closed
            if status in (1, signal.SIGTERM):
                component.archive_scenario("s")
                assert not save_root.exists()
            else:
                message = f"driver of job job-0 did not confirm the release of its workers (exit status {status};"
                refused = ran(component, sft_job(component, "job-1"))
                assert refused.state == "failed" and message in refused.error
                with pytest.raises(RuntimeError, match="driver of job job-0 did not confirm the release"):
                    component.archive_scenario("s")
                assert save_root.is_dir() and not (component.root / "driver-events").exists()
        finally:
            component.driver_owner.release_failure = None
            component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(
    waiting=st.sampled_from(["job", "archive"]),
    requests=st.lists(st.sampled_from(["other", "none", "waiting"]), min_size=1, max_size=8),
)
@example("job", ["none", "other"])
@example("archive", ["none", "other"])
@example("archive", ["waiting", "none", "other", "waiting"])
def test_handover_retries_a_refused_stop_only_while_a_relevant_service_waits(waiting, requests):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        component = new_service()
        process = FakeDriver("release", refused=("SIGTERM", "SIGKILL"))
        patch.setattr(os, "killpg", process.signal_group)
        component.driver_owner.idle_driver = driver_handoff.IdleDriver(process, process.stdin, sft_job(component))
        try:
            for index, request in enumerate([*requests, "waiting"]):
                before = len(process.steps)
                descriptor = None
                if request == "waiting" and waiting == "job":
                    descriptor = take_request(component)
                elif request != "none":
                    scenario = "s" if request == "waiting" else "other"
                    descriptor = driver_handoff.locked_file(
                        driver_handoff.scenario_lock_file(component.root, scenario)
                    )
                try:
                    component.driver_owner.hand_over_idle_driver()
                    assert (
                        component.driver_owner.idle_driver.process is process
                        and component.driver_owner.release_failure is None
                    )
                    if request == "waiting":
                        assert "refused SIGKILL" in process.steps[before:]
                    else:
                        assert len(process.steps) == before
                    if index == len(requests):
                        process.steps.append("release")
                        component.driver_owner.hand_over_idle_driver()
                        assert (
                            component.driver_owner.idle_driver is None
                            and component.driver_owner.release_failure is None
                        )
                finally:
                    if descriptor is not None:
                        os.close(descriptor)
        finally:
            process.steps.append("release")
            component.close()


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


@pytest.mark.property
def test_only_trajectory_jobs_without_an_existing_session_drop_the_rollout_engines(tmp_path, monkeypatch, exit_calls):
    for kind, session, role_config in itertools.product(
        ("trajectory", "task", "dataset"), (False, True), (False, True)
    ):
        root = tmp_path / f"{kind}-{session}-{role_config}"
        (root / "add").mkdir(parents=True)
        calls: dict[str, Any] = {}
        replace_runner(monkeypatch, lambda settings, serving, calls=calls: Runner(settings, calls, serving))
        data = JobData("tasks", (TaskSample(root / "add"),)) if kind == "task" else batch_for(0)
        directory = job_directory(root, data, kind == "task")
        if kind == "dataset":
            submitted = read_json(directory / JOB_FILE)
            submitted["parameters"] = {"objective": "slime_dataset", "dataset": {"path": "prompts.jsonl"}}
            write_json(directory / JOB_FILE, submitted)
        if session:
            write_json(root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
        arguments = SETTINGS.arguments
        if role_config:
            role = directory / ROLE_CONFIG_FILE
            role.write_text("actor: {}")
            arguments = (*arguments, f"--megatron-config-path={role}")
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        driver.main([str(directory)])
        serving = kind != "trajectory" or session
        assert calls["serving"] is serving
        assert calls["settings"].arguments == (arguments if serving else (*arguments, NO_ROLLOUT_ENGINES))
        assert not exit_calls and not (root / UNRELEASED_DRIVER_FILE).exists()
        assert calls["job"].job_id == "job-0" and calls["closed"]
        metrics = json.loads((directory / DRIVER_RESULT_FILE).read_text())["metrics"]
        assert metrics["train/loss"] == 0.25 and metrics["driver_uptime_s"] >= 0.0
        assert set(metrics) == {"train/loss", "driver_uptime_s"}


@pytest.mark.property
@hypothesis_settings(deadline=None, max_examples=16)
@given(steps=st.lists(st.integers(1, 10**5), max_size=5, unique=True), during_start=st.booleans())
@example([], True)
@example([], False)
@example([2], False)
@example([2, 5, 9], True)
def test_failures_before_training_restore_exactly_the_last_saved_step(steps, during_start):
    calls = {}

    class Failing(Runner):
        def run(self, job, directory):
            raise RuntimeError("the workers died")

    def start(workers, settings, job, directory, *, serving):
        if during_start:
            raise RuntimeError("no GPUs")
        workers.is_released = False
        workers.runner = Failing(settings, calls, serving)
        return workers.runner

    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setattr(slime_runner.SlimeWorkers, "start", start)
        directory = job_directory(Path(root), batch_for(0), False)
        if steps:
            checkpoints = [
                {"step": i, "path": f"start-{i}", "artifact_path": f"start-{i}", "metrics": {}} for i in sorted(steps)
            ]
            write_json(directory / CHECKPOINTS_FILE, {"checkpoints": checkpoints})
        with pytest.raises(RuntimeError, match="no GPUs" if during_start else "the workers died"):
            driver.main([str(directory)])
        assert bool(calls.get("closed")) is not during_start
        assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": max(steps, default=0)}}
        assert not (directory / DRIVER_RESULT_FILE).exists()
        assert not (directory / DRIVER_REFUSAL_FILE).exists()
        assert not (Path(root) / UNRELEASED_DRIVER_FILE).exists()


@pytest.mark.property
@pytest.mark.parametrize("stage", ["start", "job", "refusal", "end of input"])
def test_release_and_sync_must_both_finish_before_clearing_the_exit_guard(tmp_path, exit_calls, capsys, stage):
    for fault in ("none", "close", "interrupted close", "sync"):
        check_exit_guard(tmp_path / fault, exit_calls, capsys, stage, fault)


def check_exit_guard(root, exit_calls, capsys, stage, fault):
    directory = job_directory(root, batch_for(0), False)
    record = root / UNRELEASED_DRIVER_FILE
    events = []
    exit_calls.clear()

    class Workers(Runner):
        def run(self, job, directory):
            if stage == "job":
                raise RuntimeError("training failed")
            if stage == "refusal":
                raise TooManyRolloutsFailedError("rollout refused", {"failed_rollouts": 2})
            return super().run(job, directory)

        def close(self):
            assert read_json(record) == {"job": "job-0"}
            events.append("close")
            if fault == "interrupted close":
                raise SystemExit("the workers did not end")
            if fault == "close":
                raise RuntimeError("the workers did not end")

    def start(workers, settings, job, directory, *, serving):
        workers.is_released = False
        if stage == "start":
            workers.resources = Workers(settings, {})
            raise RuntimeError("start failed")
        workers.runner = Workers(settings, {})
        return workers.runner

    def sync(path):
        assert path == root and not record.exists()
        assert exit_calls == [(os._exit, RELEASE_FAILED_EXIT_STATUS)]
        events.append("sync")
        if fault == "sync":
            raise OSError("the disk failed")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(slime_runner.SlimeWorkers, "start", start)
        patch.setattr(driver, "fsync_dir", sync)
        patch.setattr(sys, "stdin", io.StringIO(""))
        arguments = [str(directory)]
        if fault in ("interrupted close", "close"):
            with pytest.raises(SystemExit) as exited:
                driver.main(arguments)
            assert exited.value.code == RELEASE_FAILED_EXIT_STATUS
            assert "the workers did not end" in capsys.readouterr().err
        elif fault == "sync":
            with pytest.raises(OSError, match="the disk failed"):
                driver.main(arguments)
        elif stage == "end of input":
            driver.main(arguments)
        elif stage == "refusal":
            with pytest.raises(TooManyRolloutsFailedError, match="rollout refused"):
                driver.main(arguments)
        else:
            with pytest.raises(RuntimeError, match="start failed" if stage == "start" else "training failed"):
                driver.main(arguments)

    unreleased = fault in ("close", "interrupted close")
    assert events == (["close"] if unreleased else ["close", "sync"])
    assert record.exists() is unreleased
    assert exit_calls == ([] if fault == "none" else [(os._exit, RELEASE_FAILED_EXIT_STATUS)])
    assert (directory / DRIVER_RESULT_FILE).exists() is (stage == "end of input")
    if stage == "refusal":
        message = "rollout refused"
        if fault == "close":
            message += "; then closing the Slime runner failed: the workers did not end"
        assert read_json(directory / DRIVER_REFUSAL_FILE) == {
            "metrics": {"trained_steps": 0, "failed_rollouts": 2},
            "error": message,
        }
        assert not (directory / DRIVER_ERROR_FILE).exists()
    elif stage != "end of input":
        assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 0}}


@pytest.mark.property
def test_only_an_interrupted_gpu_reservation_leaves_persisted_ownership(tmp_path, capsys, exit_calls):
    for step, cause in itertools.product(("connection to Ray", "reservation of the GPUs"), ("signal", "error")):
        with pytest.MonkeyPatch.context() as patch:
            exit_calls.clear()
            check_interrupted_reservation(tmp_path / f"{step}-{cause}", patch, capsys, exit_calls, step, cause)


def check_interrupted_reservation(tmp_path, monkeypatch, capsys, exit_calls, step, cause):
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

    directory = job_directory(tmp_path, batch_for(0), False)
    is_unconfirmed = step == "reservation of the GPUs"
    if cause == "error" and not is_unconfirmed:
        with pytest.raises(RuntimeError, match="an actor on the reserved GPUs died"):
            driver.main([str(directory)])
    else:
        with pytest.raises(SystemExit) as exited:
            driver.main([str(directory)])
        assert exited.value.code == (RELEASE_FAILED_EXIT_STATUS if is_unconfirmed else signal.SIGTERM)
    assert events == ["connection to Ray"] + ([step] if is_unconfirmed else []) + ["disconnection"]
    assert read_json(tmp_path / UNRELEASED_DRIVER_FILE) == ({"job": "job-0"} if is_unconfirmed else None)
    assert not (directory / DRIVER_RESULT_FILE).exists()
    assert (directory / DRIVER_ERROR_FILE).exists() is (cause == "error")
    assert exit_calls == ([(os._exit, RELEASE_FAILED_EXIT_STATUS)] if is_unconfirmed else [])
    log = capsys.readouterr().err
    assert ("returned no placement group" in log) is is_unconfirmed
    # The log also has the error that ended the start.
    assert ("an actor on the reserved GPUs died" in log) is (cause == "error" and is_unconfirmed)


@pytest.mark.property
def test_repeated_signals_cannot_confirm_a_failed_release(tmp_path, exit_calls):
    for status, moment in itertools.product(
        (None, signal.SIGTERM, 1), ("before the handler changes", "while the error is logged")
    ):
        with pytest.MonkeyPatch.context() as patch:
            exit_calls.clear()
            check_failure_handler(tmp_path / f"{status}-{moment}", patch, exit_calls, status, moment)


def check_failure_handler(tmp_path, monkeypatch, exit_calls, status, moment):
    previous, set_handler = signal.getsignal(signal.SIGTERM), signal.signal
    events: list[str] = []

    def send() -> None:
        events.append("signal")
        for _ in range(3):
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
        if status is not None:
            set_handler(signal.SIGTERM, lambda signum, frame: sys.exit(status))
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

    assert read_json(tmp_path / UNRELEASED_DRIVER_FILE) == {"job": "job-0"}
    assert exit_calls == [(os._exit, RELEASE_FAILED_EXIT_STATUS)]


@pytest.mark.property
@pytest.mark.parametrize("ray_status", [None, signal.SIGTERM, 1], ids=["reef", "ray-term", "ray-error"])
def test_each_interruptible_exit_confirms_release_only_after_durable_removal(tmp_path, exit_calls, ray_status):
    # Vary the interrupted line as well as the handler that can see a second signal.
    endings = {
        "end of input": 0,
        "failed job": 1,
        "signal during the job": signal.SIGTERM,
        "failed start": 1,
        "signal during the start": signal.SIGTERM,
        "failed release of a failed start": RELEASE_FAILED_EXIT_STATUS,
        "signal before the driver gets the runner": signal.SIGTERM,
        "signal as the driver handles a failed start": 1,
    }
    for ending, status in endings.items():
        with pytest.MonkeyPatch.context() as patch:
            check_interrupted_exit(tmp_path / ending, patch, exit_calls, ending, status, ray_status)


def check_interrupted_exit(tmp_path, monkeypatch, exit_calls, ending, status, ray_status):
    events: list[str] = []
    set_handler = signal.signal
    record = tmp_path / UNRELEASED_DRIVER_FILE
    real_sync = driver.fsync_dir

    def sync(root):
        assert root == tmp_path and not record.exists()
        assert events.count("release") == 1
        assert exit_calls == [(os._exit, RELEASE_FAILED_EXIT_STATUS)]
        real_sync(root)
        events.append("synced")

    monkeypatch.setattr(driver, "fsync_dir", sync)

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
        assert read_json(record) == {"job": job.job_id}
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
            for file in (DRIVER_ERROR_FILE, DRIVER_RESULT_FILE):
                (directory / file).unlink(missing_ok=True)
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
            assert record.exists() is (released == 0), (line, events)
            assert events.count("synced") == released, (line, events)
            if "signal" not in events:
                # The driver ended before this line, so no signal changed its status.
                assert (directory / DRIVER_RESULT_FILE).exists() is (ending == "end of input")
                break
    finally:
        set_handler(signal.SIGTERM, handler)
    assert bool(prevented) is can_prevent
    if ending.startswith("signal") and ending != "signal during the job" and ray_status is not None:
        status = ray_status
    assert line > 5 and exited == status


@pytest.mark.integration
def test_stop_driver_handles_missing_process_group_and_closes_stdin(monkeypatch):
    # Synchronize the exit at the signal boundary so stop_driver must still wait for a real child.
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.readline()"],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as child:
        assert child.stdin is not None
        stream = child.stdin

        def exit_before_signal(pid: int, sig: int) -> None:
            assert (pid, sig) == (child.pid, signal.SIGTERM)
            assert not stream.closed
            stream.write(b"exit\n")
            stream.flush()
            raise ProcessLookupError

        monkeypatch.setattr(slime_component.os, "killpg", exit_before_signal)
        assert driver_handoff.stop_driver(child) is False
        assert child.returncode == 0 and stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("refused", [False, True])
@pytest.mark.parametrize("failed_close", [False, True])
def test_driver_failure_survives_worker_cleanup_and_service_restart(parsed, monkeypatch, refused, failed_close):
    """Run the driver's entry point in the child. Only the GPU runner is replaced."""
    component = Component(SETTINGS)
    metrics: dict[str, Any] = {"trained_steps": 1}
    message = "too many rollouts failed: 1 of 2 (50%), over the limit of 25%"
    if refused:
        metrics.update(
            rollout_rewards={"task-0": [1.0], "task-1": []},
            removed_rollouts=1,
            failed_rollouts=1,
            failed_by_cause={"harness_error": 1},
            scored_share=0.5,
        )
    component.script = f"""
from pathlib import Path
from reef.train.slime_backend import driver

class Runner:
    def run(self, job, directory):
        if {refused}:
            raise driver.TooManyRolloutsFailedError({message!r}, {metrics!r})
        driver.write_json(directory / driver.DRIVER_ERROR_FILE, {{"metrics": {metrics!r}}})
        raise RuntimeError("boom after step 1")

    def close(self):
        Path("closed").touch(exist_ok=False)
        if {failed_close}:
            raise RuntimeError("the GPUs stayed held")

def start(workers, settings, job, directory, *, serving):
    workers.is_released = False
    workers.runner = Runner()
    return workers.runner

driver.SlimeWorkers.start = start
driver.main()
"""
    directory = component.job_directory("job-0")
    try:
        status = ran(component, sft_job(component))
        assert status.state == "failed", status.error
        assert status.metrics == metrics, status.error
        assert (directory / "closed").exists()
        assert not (directory / DRIVER_RESULT_FILE).exists()
        assert (component.root / UNRELEASED_DRIVER_FILE).exists() is failed_close
        assert (component.driver_owner.release_failure is not None) is failed_close
        if failed_close:
            assert f"exit status {RELEASE_FAILED_EXIT_STATUS};" in component.driver_owner.release_failure
        log = (directory / DRIVER_LOG).read_text()
        assert ("the GPUs stayed held" in log) is failed_close
        if refused:
            if failed_close:
                message += "; then closing the Slime runner failed: the GPUs stayed held"
            assert read_json(directory / DRIVER_REFUSAL_FILE) == {"error": message, "metrics": metrics}
            assert status.error == f"TooManyRolloutsFailedError: {message}"
        else:
            assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": metrics}
            code = RELEASE_FAILED_EXIT_STATUS if failed_close else 1
            assert status.error.startswith(f"JobFailedWithMetricsError: the Slime driver exited with {code};")
            assert "boom after step 1" in status.error
    finally:
        component.driver_owner.release_failure = None
        component.close()

    if refused and not failed_close:
        # Reproduce a service crash between the driver's refusal and local publication.
        (directory / RESULT_FILE).unlink()
        restarted = Component(SETTINGS)
        monkeypatch.setattr(restarted, "model_of", lambda job: "org/scenario-model")

        def unavailable(model):
            raise RuntimeError(f"{model} is not on this host")

        monkeypatch.setattr(slime_component, "model_directory", unavailable)
        restarted.script = 'from pathlib import Path; Path("unexpected-driver").touch()'
        restarted.start_jobs()
        try:
            assert finished(restarted, "job-0") == status
            assert (directory / DRIVER_LOG).read_text() == log
            assert not (directory / "unexpected-driver").exists()
        finally:
            restarted.close()
    else:
        assert Component(SETTINGS).status("job-0") == status


@pytest.mark.integration
@pytest.mark.parametrize("steps", [0, 2, 10000])
def test_log_tail_and_last_metrics_survive_a_crash_after_the_result(parsed, monkeypatch, steps) -> None:
    component = Component(SETTINGS)
    monkeypatch.setattr(component, "can_keep_workers", lambda job: False)
    component.script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"(Path(sys.argv[1]) / {DRIVER_RESULT_FILE!r}).write_text(json.dumps({{'metrics': {{'trained_steps': {steps}}}}}))\n"
        "print('discarded' + 'x' * 4096)\n"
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
        assert "discarded" not in status.error
        assert status.metrics == {"trained_steps": steps}
        assert "discarded" in (component.job_directory("job-0") / DRIVER_LOG).read_text()
        assert not (component.job_directory("job-0") / DRIVER_ERROR_FILE).exists()
    finally:
        component.close()

    assert Component(SETTINGS).status("job-0") == status


@pytest.mark.integration
@pytest.mark.parametrize("prepared", [True, False])
def test_refusal_from_another_driver_wins_even_if_local_preparation_fails(
    parsed, caplog, monkeypatch, prepared
) -> None:
    metrics = {"failed_rollouts": 3, "trained_steps": 1}
    component = Component(SETTINGS)
    directory = component.job_directory("job-0")
    directory.mkdir(parents=True)
    expected = "job job-0 waits"
    if not prepared:

        def unavailable(job):
            raise RuntimeError("the model is not on this host")

        monkeypatch.setattr(component, "prepare_driver_files", unavailable)
        expected = "may still be training on another Slime driver"
    # The driver of an earlier component has the lock of the drivers.
    lock = driver_handoff.locked_file(component.root / DRIVER_LOCK_FILE)
    assert lock is not None
    try:
        try:
            component.start_jobs()
            component.submit(sft_job(component))
            wait_until(lambda: expected in caplog.text, message="the component did not wait")
            assert component.status("job-0").state == "running"
            assert not (directory / RESULT_FILE).exists()
            write_json(directory / DRIVER_REFUSAL_FILE, {"error": "3 of 4", "metrics": metrics})
        finally:
            os.close(lock)
        status = finished(component, "job-0")
        assert (status.state, status.error) == ("failed", "TooManyRolloutsFailedError: 3 of 4")
        assert status.metrics == metrics and not (directory / DRIVER_LOG).exists()
    finally:
        component.close()

    assert Component(SETTINGS).status("job-0") == status
    assert not is_driver_lock_taken(component.root)


@pytest.mark.integration
@pytest.mark.parametrize("barrier", [None, "refusal", "error", "rollout", "release", "result", "late cleanup"])
def test_only_an_untouched_job_can_move_from_a_dead_warm_driver_to_a_new_one(parsed, monkeypatch, barrier):
    real_read_json = slime_component.read_json

    def read_and_signal(path: Path) -> dict[str, Any] | None:
        value = real_read_json(path)
        if path.name == DRIVER_RESULT_FILE and (path.parent / DRIVER_REFUSAL_FILE).exists():
            (path.parent / "polled-after-error").touch()
        return value

    monkeypatch.setattr(driver_handoff, "read_json", read_and_signal)
    component = Component(SETTINGS)
    metrics = {"trained_steps": 0}
    payload: dict[str, Any] = {"metrics": metrics}
    error_file = DRIVER_ERROR_FILE
    exit_status = RELEASE_FAILED_EXIT_STATUS if barrier in ("release", "late cleanup") else 1
    prefix = f"JobFailedWithMetricsError: the Slime driver exited with {exit_status};"
    if barrier in ("refusal", "late cleanup"):
        metrics["failed_rollouts"] = 1 if barrier == "late cleanup" else 2
        payload["error"] = "too many rollouts failed"
        error_file = DRIVER_REFUSAL_FILE
        prefix = "TooManyRolloutsFailedError: too many rollouts failed"
        if barrier == "late cleanup":
            prefix += "; then closing the Slime runner failed: cleanup boom"
    elif barrier == "error":
        payload["error"] = "no trainable prompt groups"
        prefix = "JobFailedWithMetricsError: no trainable prompt groups"

    component.script = f"""
import json, os, sys, time
from pathlib import Path
from reef.storage.durable_files import write_json
directory = Path(sys.argv[1])
if directory.name == "job-0":
    # Save the first checkpoint exactly as the other single-job drivers do.
{indent(SAVING_DRIVER, "    ")}
    request = sys.stdin.readline()
    if not request:
        raise SystemExit(0)
    directory = directory.with_name(json.loads(request))
    (directory / "warm-pid").write_text(str(os.getpid()))
    write_json(directory / {error_file!r}, {payload!r})
    if {barrier == "late cleanup"}:
        # Wait for the parent to observe the first refusal before publishing the final error.
        for _ in range(100):
            if (directory / "polled-after-error").exists():
                break
            time.sleep(0.05)
        payload = {payload!r}
        payload["error"] += "; then closing the Slime runner failed: cleanup boom"
        write_json(directory / {error_file!r}, payload)
    if {barrier == "rollout"}:
        write_json(directory / "rollout.json", {{"rollout_id": 1, "step": 1}})
    if {barrier == "result"}:
        write_json(directory / "driver-result.json", {{"metrics": {{"trained_steps": 4}}}})
    print("continued driver failed")
    raise SystemExit({exit_status})

(directory / "fresh-ran").touch(exist_ok=False)
write_json(directory / "driver-result.json", {{"metrics": {{"pid": os.getpid(), "retried": True}}}})
"""
    component.start_jobs()
    try:
        first = ended(component, sft_job(component))
        assert first.state == "finished", first.error
        pid = component.driver_owner.idle_driver.process.pid
        second = ended(component, continuing_job(component, "job-0", "job-1"))
        directory = component.job_directory("job-1")
        assert int((directory / "warm-pid").read_text()) == pid
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert (directory / "fresh-ran").exists() is (barrier is None)
        assert (directory / ROLLOUT_FILE).exists() is (barrier == "rollout")
        assert (component.driver_owner.release_failure is not None) is (barrier in ("release", "late cleanup"))
        if barrier is None:
            assert second.state == "finished", second.error
            assert second.metrics["driver_started"] == 1
            assert second.metrics["retried"] is True and second.metrics["pid"] != pid
            assert not (directory / error_file).exists()
        else:
            assert second.state == "failed", second
            assert second.error.startswith(prefix), second.error
            assert second.metrics == metrics
            if barrier == "late cleanup":
                assert (directory / "polled-after-error").exists()
                assert not (directory / DRIVER_RESULT_FILE).exists()
                assert "job job-1 did not confirm" in component.driver_owner.release_failure
                assert second.error == prefix
                payload["error"] += "; then closing the Slime runner failed: cleanup boom"
            assert read_json(directory / error_file) == payload
            assert component.driver_owner.idle_driver is None
    finally:
        component.driver_owner.release_failure = None
        component.close()
    restarted = Component(SETTINGS)
    assert restarted.status("job-0") == first
    assert restarted.status("job-1") == second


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
            log_passrate=False,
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
def test_a_cancel_during_generation_leaves_the_deployment_able_to_train(
    tmp_path, monkeypatch, colocated, request
) -> None:
    ray = pytest.importorskip("ray")
    pytest.importorskip("slime")
    stub_dir = write_slime_stub_dir(tmp_path / "slime-stubs")
    existing_pythonpath = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*existing_pythonpath, str(stub_dir)]))
    stub_slime_parser(tmp_path, monkeypatch)
    namespace = f"slime-cancel-{colocated}"
    # Release this cluster even if closing the component reports a worker failure.
    request.addfinalizer(ray.shutdown)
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
        assert component.driver_owner.release_failure is None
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
        assert component.driver_owner.release_failure is None
        assert "the next job reached its rollout" in (code_status.error or "")
    finally:
        component.driver_owner.release_failure = None
        component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=16, deadline=None)
@given(
    completed=st.integers(0, 3),
    pending=st.sampled_from(["none", "actor", "export"]),
    weights=st.binary(min_size=1, max_size=128),
)
@example(0, "none", b"a")
@example(1, "none", b"b")
@example(1, "actor", b"c")
@example(0, "actor", b"d")
@example(0, "export", b"e")
def test_only_the_first_unpublished_save_can_be_discarded_for_a_new_base_job(completed, pending, weights):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        check_base_submission(Path(root), patch, completed, pending, weights)


def check_base_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: int, pending: str, weights: bytes
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
        MEGATRON_TRACKER,
        latest_megatron_iteration,
        write_hf_export_marker,
    )
    from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
    from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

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

    tracker = storage.megatron_root / MEGATRON_TRACKER
    count = completed + int(pending != "none")
    if not count:
        tracker.parent.mkdir(parents=True, exist_ok=True)
        tracker.write_text("0")
    for rollout in range(count):
        with storage.admit(rollout_id=rollout):
            if rollout == count - 1:
                storage.begin_save(job0.job_id, rollout, reward=0.5, schedule_state=None)
            hf, actor = storage.pair_paths(rollout)
            actor.mkdir(parents=True)
            (actor / "weights").write_bytes(weights)
            tracker.write_text(str(rollout))
            if rollout < completed or pending == "export":
                hf.mkdir(parents=True)
                (hf / "model.safetensors").write_bytes(weights)
                write_hf_export_marker(hf, rollout)
            if rollout < completed:
                storage.complete(job0.job_id, rollout, reward=0.5)

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in save_root.rglob("*") if p.is_file()}

    before = snapshot()
    assert storage.intent_path.exists() is bool(count)

    def rejected():
        with pytest.raises(ValueError, match="startup weights only before the first saved rollout"):
            component.submit(job1)
        assert not (component.job_directory(job1.job_id) / JOB_FILE).exists()
        assert snapshot() == before

    rejected()
    write_json(owner_dir / RESULT_FILE, {"state": "failed", "metrics": {}, "error": "cancelled"})
    if completed or pending == "none":
        rejected()
        return

    with pytest.raises(ValueError, match="startup weights hold no optimizer state"):
        component.submit(replace(job1, parameters={**parameters("sft"), "load_optimizer_state": True}))
    component.submit(job1)
    assert snapshot() == before
    assert latest_megatron_iteration(storage.megatron_root) == 0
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
    driver_lock = driver_handoff.locked_file(component.root / DRIVER_LOCK_FILE)
    assert driver_lock is not None
    try:
        component.driver_owner.driver_lock = driver_lock
        component.driver_owner.check_driver_record()
        component.check_launch(job1, files)
    finally:
        component.driver_owner.drop_driver_lock()

    assert not storage.intent_path.exists()
    assert not hf.exists()
    assert not actor.exists()
    assert latest_megatron_iteration(storage.megatron_root) is None


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(terminal=st.booleans(), chunks=st.lists(st.binary(min_size=1, max_size=128), min_size=2, max_size=6))
@example(False, [b"first", b"-second"])
@example(True, [b"first", b"-second"])
def test_repeated_preflights_preserve_live_writes_until_confirmed_release(terminal, chunks):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        stub_slime_parser(Path(root), patch)
        check_live_writes(Path(root), patch, terminal, chunks)


def check_live_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: bool, chunks: list[bytes]) -> None:
    import copy

    from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import save_scheduler_progress
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
        MEGATRON_TRACKER,
        latest_megatron_iteration,
        pending_scheduler_path,
    )
    from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings
    from reef.train.slime_backend.reef_adapters.training_job.storage import CheckpointStorage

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
    if terminal:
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
        if terminal:
            (actor0.parent / MEGATRON_TRACKER).write_text("0", encoding="utf-8")

    pending_file = pending_scheduler_path(actor0.parent, 0)
    write_json(tmp_path / UNRELEASED_DRIVER_FILE, {"job": "job-0"})

    intent = storage.intent_path.read_bytes()
    scheduler = pending_file.read_bytes()
    tracker = actor0.parent / MEGATRON_TRACKER
    with shard.open("ab") as writer:
        for index, chunk in enumerate(chunks):
            writer.write(chunk)
            writer.flush()
            if index == 1:
                tracker.write_text("0")
            # Construction runs storage preflight before the component can check the driver.
            restarted = Component(settings)
            with pytest.raises(RuntimeError, match="driver of job job-0 did not confirm the release of its workers"):
                restarted.driver_owner.check_driver_record()
            assert storage.intent_path.read_bytes() == intent
            assert (hf0 / "partial.safetensors").read_bytes() == b"p" * 16
            assert (staging0 / "staged").read_bytes() == b"s" * 8
            assert pending_file.read_bytes() == scheduler
            assert latest_megatron_iteration(actor0.parent) == (0 if terminal or index else None)
            assert shard.read_bytes() == b"".join(chunks[: index + 1])

    # A nonterminal owner had no tracker before the writer advanced it.
    if not terminal:
        tracker.unlink()
    (tmp_path / UNRELEASED_DRIVER_FILE).unlink()
    restarted.driver_owner.release_failure = None

    job1 = sft_job(restarted, "job-1")
    launch_args = copy.copy(make_args())
    monkeypatch.setattr(slime_component, "job_slime_arguments", lambda *_a, **_kw: (launch_args, None, retention))
    files = slime_component.DriverFiles(None, settings, None)
    driver_lock = driver_handoff.locked_file(restarted.root / DRIVER_LOCK_FILE)
    assert driver_lock is not None
    try:
        restarted.driver_owner.driver_lock = driver_lock
        restarted.driver_owner.check_driver_record()
        restarted.check_launch(job1, files)
    finally:
        restarted.driver_owner.drop_driver_lock()

    assert not storage.intent_path.exists()
    assert not hf0.exists()
    assert not staging0.exists()
    assert not actor0.exists()
    assert not pending_file.exists()
    assert latest_megatron_iteration(actor0.parent) is None


@pytest.mark.integration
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
        status = services[second].component.status("job-0")
        assert status.state == "finished" and status.metrics["rollout_id"] == 1
        assert [(c.step, SlimeStart.read(Path(c.path)).rollout_id) for c in status.checkpoints] == [(1, 0), (2, 1)]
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


READ_PATHS_DRIVER = """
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


def fail_job_publication_once(monkeypatch, component, directory):
    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    failed_once = False
    original_write = slime_component.write_json

    def fail_first_job_file(path: Path, value: Any) -> None:
        nonlocal failed_once
        if path == directory / JOB_FILE and not failed_once:
            failed_once = True
            raise OSError("temporary storage error")
        original_write(path, value)

    monkeypatch.setattr(driver_handoff, "write_json", fail_first_job_file)
    retried = threading.Event()
    retry_snapshot: dict[str, Any] = {}
    original_retry = component.retry_job

    def observe_retry(job_id: str, exc: OSError, *, wait_first: bool = False) -> None:
        with component.driver_owner.idle_driver_lock:
            pending_files = dict(component.driver_owner.adopted_job_files)
            idle_pid = (
                None if component.driver_owner.idle_driver is None else component.driver_owner.idle_driver.process.pid
            )
        with component.jobs_lock:
            has_adopted = job_id in component.adopted_submissions
        retry_snapshot.update(
            {
                "exc_type": type(exc),
                "has_adopted": has_adopted,
                "pending_files": pending_files,
                "has_result": (directory / RESULT_FILE).exists(),
                "state": component.status(job_id).state,
                "idle_pid": idle_pid,
                "unreleased": read_json(component.root / UNRELEASED_DRIVER_FILE),
            }
        )
        retried.set()
        original_retry(job_id, exc, wait_first=wait_first)

    monkeypatch.setattr(component, "retry_job", observe_retry)
    return retried, retry_snapshot


def wait_for_adoption_cleanup(component):
    def pending_cleared() -> bool:
        with component.driver_owner.idle_driver_lock:
            if component.driver_owner.adopted_job_files:
                return False
        with component.jobs_lock:
            return not component.adopted_submissions

    wait_until(pending_cleared, timeout_seconds=20)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["adopted", "fresh", "retry"])
def test_job_publication_uses_the_submitting_hosts_paths_under_the_driver_lock(tmp_path, parsed, monkeypatch, mode):
    component = ScriptedComponent(SETTINGS)
    component.script = READ_PATHS_DRIVER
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
    host_a = {
        "scenario": base_job.scenario,
        "start": host_a_start,
        "data": {**base_job.data.to_dict(), "path": str(host_a_data), "task_paths": [str(tmp_path / "a-task")]},
        "parameters": dict(base_job.parameters),
        "request_id": base_job.request_id,
        "component": base_job.component,
        "previous_job_id": base_job.previous_job_id,
        "train_from_artifact_id": base_job.train_from_artifact_id,
        "model": base_job.model,
    }
    if mode != "fresh":
        write_json(directory / JOB_FILE, host_a)
        initial_mtime_ns = (directory / JOB_FILE).stat().st_mtime_ns
    if mode == "retry":
        retried, retry_snapshot = fail_job_publication_once(monkeypatch, component, directory)
    other_driver_waits = 0
    original_wait = component.driver_owner.wait_while_trained_elsewhere

    def observe_wait(job: TrainingJob, job_dir: Path) -> None:
        nonlocal other_driver_waits
        other_driver_waits += 1
        original_wait(job, job_dir)

    monkeypatch.setattr(component.driver_owner, "wait_while_trained_elsewhere", observe_wait)
    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "b-task",)
    host_b_start = component.base_start
    held_lock = None
    if mode != "retry":
        held_lock = driver_handoff.locked_file(component.root / DRIVER_LOCK_FILE)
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
        if held_lock is not None:
            wait_until(lambda: component.driver_owner.driver_request is not None, timeout_seconds=20)
            before = read_json(directory / JOB_FILE)
            if mode == "fresh":
                assert before["start"] == host_b_start and before["data"]["path"] == str(host_b_data)
                # Another host replaces the recorded paths while the local submission waits.
                write_json(directory / JOB_FILE, {**before, "start": host_a_start, "data": host_a["data"]})
            else:
                assert before == host_a
            os.close(held_lock)
            held_lock = None
        else:
            assert retried.wait(20)
            assert retry_snapshot == {
                "exc_type": JobPublicationError,
                "has_adopted": True,
                "pending_files": {},
                "has_result": False,
                "state": "running",
                "idle_pid": None,
                "unreleased": None,
            }
            assert other_driver_waits == 0

        # The subprocess may need a cold start after the deferred write succeeds.
        wait_until(lambda: component.status("job-0").state != "running", timeout_seconds=20)
        status = component.status("job-0")
        assert status.state == "finished", status.error
        assert status.metrics == {
            "trained_steps": 0,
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
        assert after["parameters"] == host_a["parameters"] and after["scenario"] == host_a["scenario"]
        wait_for_adoption_cleanup(component)
        if mode != "fresh":
            assert after["submitted_at_ns"] == initial_mtime_ns
        if mode == "retry":
            assert other_driver_waits == 0
            with component.driver_owner.idle_driver_lock:
                component.driver_owner.adopted_job_files["job-0"] = {
                    **after,
                    "start": str(tmp_path / "host-c-root" / "reef-starts" / "rollout_0"),
                }
            component.driver_owner.flush_adopted_job_file("job-0", directory)
            flushed_again = read_json(directory / JOB_FILE)
            assert flushed_again is not None
            assert flushed_again["submitted_at_ns"] == initial_mtime_ns
    finally:
        if held_lock is not None:
            os.close(held_lock)
        component.close()


@pytest.mark.integration
def test_failed_continued_slime_job_file_publication_keeps_idle_driver_and_retries(
    tmp_path, parsed, monkeypatch
) -> None:
    component = ScriptedComponent(SETTINGS)
    component.script = REUSABLE_DRIVER
    component.start_jobs(resume_existing=False)
    try:
        component.submit(sft_job(component, "job-0"))
        status0 = finished(component, "job-0")
        assert status0.state == "finished", status0.error
        assert component.driver_owner.idle_driver is not None
        pid0 = component.driver_owner.idle_driver.process.pid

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
        retried, retry_snapshot = fail_job_publication_once(monkeypatch, component, job_1_dir)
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
        assert component.driver_owner.idle_driver is not None
        assert component.driver_owner.idle_driver.process.pid == pid0

        wait_for_adoption_cleanup(component)
        assert after["parameters"] == dict(job_1.parameters)
        assert after["previous_job_id"] == job_1.previous_job_id
    finally:
        component.close()


@pytest.mark.integration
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

        journal = directory / CHECKPOINTS_FILE
        original = journal.read_bytes()
        assert continued_rollout_id(job, directory, shared_root / "megatron") == 0
        checkpoints = component.status("job-0").checkpoints
        assert len(checkpoints) == 1
        assert checkpoints[0].path == str(start_dir)
        assert checkpoints[0].artifact_path == str(hf_dir)
        assert SlimeStart.read(Path(checkpoints[0].path)).rollout_id == 0
        assert journal.read_bytes() == original
    finally:
        component.close()


@pytest.fixture
def mounted_components(tmp_path, parsed):
    """Two mounts of a single deployment and a third deployment with its own root."""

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

        yield component_a, component_b, component_c
    finally:
        component_a.close()
        component_b.close()
        component_c.close()


@pytest.mark.integration
@pytest.mark.parametrize("layout", ["top_level", "scenario"])
@pytest.mark.parametrize("ended", [False, True])
def test_published_start_stays_immutable_across_interleaved_polls_and_resolves_per_root_id(
    tmp_path, mounted_components, layout, ended
) -> None:
    component_a, component_b, component_c = mounted_components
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
        held_lock = driver_handoff.locked_file(component_b.root / DRIVER_LOCK_FILE)
        assert held_lock is not None
    try:
        # Host B reads status (even while DRIVER_LOCK_FILE is held for an unfinished job).
        status_b = component_b.status("job-0")
        assert len(status_b.checkpoints) == 1
        assert status_b.checkpoints[0].artifact_path == str(artifact_dir_b)

        # Interleave Host A polling status between Host B's status read and Host B's upload.
        status_a = component_a.status("job-0")
        assert len(status_a.checkpoints) == 1
        assert status_a.checkpoints[0].path == str(start_dir_a)
        assert status_b.checkpoints[0].path == str(start_dir_b)
        assert component_b.status("job-0").checkpoints == status_b.checkpoints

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


@pytest.mark.property
@hypothesis_settings(max_examples=20, deadline=None)
@given(st.integers(0, 10**6), st.sampled_from(["../escape", "/abs/path", "", "reef-starts/../../escape"]))
@example(0, "../escape")
@example(0, "/abs/path")
@example(0, "")
def test_ensure_root_id_is_idempotent_and_write_rollout_start_records_relative_reference(rollout, bad_relative):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        root = tmp_path / "shared"
        first_id = ensure_root_id(root)
        assert ensure_root_id(root) == first_id
        assert read_json(root / ROOT_ID_FILE) == {"root_id": first_id}

        hf_dir = root / "hf" / f"rollout_{rollout}"
        hf_dir.mkdir(parents=True)
        start_dir, artifact_dir = write_rollout_start(
            root / "reef-starts",
            hf_dir,
            SlimeRound(rollout, rollout + 1, None, None, None, {}),
            None,
            lora=False,
            component_root=root,
        )
        assert read_json(artifact_dir / PUBLISHED_START) == {
            "start": str(start_dir),
            "root_id": first_id,
            "relative_start": f"reef-starts/rollout_{rollout}",
        }

        relocated = tmp_path / "other-mount" / "shared"
        assert resolve_published_start(artifact_dir, root=relocated, root_id=first_id) == str(
            relocated / "reef-starts" / f"rollout_{rollout}"
        )
        assert resolve_published_start(artifact_dir, root=relocated, root_id="different-id") == str(start_dir)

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

        def refuse_link(src: Any, dst: Any) -> None:
            raise OSError(errno.ENOTSUP, "Operation not supported")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "link", refuse_link)
            fallback_id = ensure_root_id(locked_root)
        assert ensure_root_id(locked_root) == fallback_id
        assert read_json(locked_root / ROOT_ID_FILE) == {"root_id": fallback_id}


@pytest.mark.integration
@pytest.mark.parametrize("layout", ["full", "scenario_lora"])
def test_training_worker_stages_legacy_published_start_without_mutating_shared_artifact(
    tmp_path, mounted_components, layout
) -> None:
    component_a, component_b, component_c = mounted_components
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
        (entry,) = JOB_KIND_CONTRACT.progress_of(item)
        assert entry.checkpoint.step == 1
        content = entry.checkpoint.content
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

        resolved_a = component_a.import_start(materialized)
        assert resolved_a == str(start_dir_a)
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
