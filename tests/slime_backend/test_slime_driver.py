"""The Slime component runs each job in a driver process of its own, and the driver trains the job."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import time
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.slime_component import finished
from tests.support.slime_stack import batch_for, parameters, worker_args

from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import driver
from reef.train.slime_backend.arguments import (
    NO_ROLLOUT_ENGINES,
    STARTUP_JOB_ARGUMENTS,
    slime_arguments,
    with_reference_model,
)
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.component import (
    ARCHIVED_SCENARIO_ROOTS,
    DRIVER_LOG,
    SCENARIO_FILE,
    SCENARIO_ROOTS,
    SERVING_LOG,
    SlimeTrainingComponent,
    scenario_save_root,
)
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    DRIVER_FILE,
    DRIVER_REFUSAL_FILE,
    DRIVER_RESULT_FILE,
    ROLLOUT_FILE,
    hold_job,
)
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.settings import SlimeSettings, settings_to_json
from reef.train.task_rollouts import TooManyRolloutsFailedError

SETTINGS = SlimeSettings(
    arguments=("--seq-length=4096", "--hf-checkpoint=/models/test"),
    execution={"execution": {"training": "ray"}},
    ray_address="ray://head:10001",
    namespace="test",
)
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
# The component reads the file while the driver runs, so the driver replaces it whole, as LocalJobComponent.save_checkpoint does.
write_json(directory / "checkpoints.json", {"checkpoints": [
    {"step": 2, "path": str(start), "artifact_path": str(start), "metrics": {"train/loss": 0.5}, "changed_kinds": []}]})
write_json(directory / "driver-result.json", {"metrics": {"arguments": settings["arguments"]}})
"""
#: A driver that writes ``started`` in the job's directory and then waits until it is stopped.
WAITING_DRIVER = "import sys, time; from pathlib import Path; (Path(sys.argv[1]) / 'started').touch(); time.sleep(600)"


class Component(SlimeTrainingComponent):
    """The component with a driver that runs ``script`` on the job's directory."""

    script = SAVING_DRIVER

    def driver_command(self, directory: Path) -> list[str]:
        return [sys.executable, "-c", self.script, str(directory)]


@pytest.fixture
def parsed(tmp_path, monkeypatch):
    return fake_parser(tmp_path, monkeypatch)


def fake_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    """Slime's parse of the deployment's arguments, without Slime: the arguments it got, in ``calls``."""
    calls: list[tuple[str, ...]] = []

    def prepare(arguments, **options):
        calls.append(tuple(arguments))
        # Slime keeps the checkpoint paths as written.
        paths = dict(
            argument[2:].split("=", 1) for argument in arguments if argument.startswith(("--save=", "--save-hf="))
        )
        roots = {"save": paths["save"], "save_hf": paths["save-hf"]} if paths else {}
        # The model as written: the last --hf-checkpoint, or none for a deployment that names none.
        models = [argument.split("=", 1)[1] for argument in arguments if argument.startswith("--hf-checkpoint=")]
        model = models[-1] if models else None
        args = worker_args(tmp_path, megatron_lora_rank=0, hf_checkpoint=model, **roots)
        args.keep_old_actor = "--keep-old-actor" in arguments
        args.ref_update_interval = 4 if "--ref-update-interval=4" in arguments else None
        for argument in arguments:
            if argument.startswith("--megatron-config-path="):
                args.megatron_config_path = argument.split("=", 1)[1]
        return args, None

    monkeypatch.setattr(slime_component, "prepare_slime_arguments", prepare)
    monkeypatch.setattr(argument_module, "prepare_slime_arguments", prepare)
    # The job's loss family keeps the parsed arguments as they are.
    monkeypatch.setattr(argument_module, "loss_family_arguments", lambda args, family, arguments: (args, None))
    monkeypatch.setattr(
        slime_component, "prepare_checkpoint_storage", lambda args, retention, check_capacity=True: None
    )
    # The LoRA module loads Megatron's LoRA stack; the component reads only whether the actor trains one.
    lora = types.ModuleType("reef.train.slime_backend.reef_adapters.megatron.lora")
    lora.megatron_lora_enabled = lambda args: False  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, lora.__name__, lora)
    return calls


def sft_job(component: SlimeTrainingComponent, job_id: str = "job-0", start: str | None = None) -> TrainingJob:
    return TrainingJob(
        job_id,
        "slime",
        start or component.base_start,
        job_data_ref(batch_for(0)),
        parameters("sft"),
        scenario="s",
    )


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
def test_a_failed_driver_fails_its_job_with_the_end_of_its_output(tmp_path, parsed):
    component = Component(SETTINGS)
    component.start_jobs()
    component.script = "import sys; print('Megatron could not load the checkpoint'); sys.exit(3)"
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert "exited with 3" in status.error and "Megatron could not load the checkpoint" in status.error
    finally:
        component.close()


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


@pytest.mark.unit
def test_closing_the_component_disposes_the_serving_session_that_a_driver_left(tmp_path, parsed):
    component = Component(SETTINGS)
    component.start_jobs()
    root = component.root
    # No session: closing starts no disposal.
    component.dispose_command = lambda: [sys.executable, "-c", "raise SystemExit(5)"]  # type: ignore[method-assign]
    component.close()
    component = Component(SETTINGS)
    component.start_jobs()
    write_json(root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
    component.dispose_command = lambda: [  # type: ignore[method-assign]
        sys.executable,
        "-c",
        f"import pathlib; print('disposed'); pathlib.Path({str(root / SERVING_FILE)!r}).unlink()",
    ]
    component.close()
    assert not (root / SERVING_FILE).exists()
    assert "disposed" in (root / SERVING_LOG).read_text()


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
    monkeypatch.setattr(
        driver, "start_slime_runner", lambda settings, job, directory, *, serving: Runner(settings, calls, serving)
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    (tmp_path / "add").mkdir()
    data = JobData("tasks", (TaskSample(tmp_path / "add"),)) if task_job else batch_for(0)
    directory = job_directory(tmp_path, data, task_job)
    if session:
        write_json(tmp_path / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})

    driver.main([str(directory)])

    arguments = calls["settings"].arguments
    # A trajectory job without a session starts no rollout engines; a job on the session keeps the
    # deployment's options, which the session's engines started with.
    serving = task_job or session
    assert calls["serving"] is serving
    assert arguments == (SETTINGS.arguments if serving else (*SETTINGS.arguments, NO_ROLLOUT_ENGINES))
    assert calls["job"].job_id == "job-0" and calls["closed"]
    result = json.loads((directory / DRIVER_RESULT_FILE).read_text())
    assert result["metrics"]["train/loss"] == 0.25
    assert result["metrics"]["driver_uptime_s"] >= 0.0


@pytest.mark.unit
@pytest.mark.parametrize("saved_step", [0, 2])
def test_a_failed_job_still_closes_the_driver(tmp_path, monkeypatch, saved_step):
    calls: dict[str, Any] = {}

    class Failing(Runner):
        def run(self, job, directory):
            raise RuntimeError("the workers died")

    monkeypatch.setattr(
        driver, "start_slime_runner", lambda settings, job, directory, *, serving: Failing(settings, calls)
    )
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
def test_a_runner_that_does_not_start_records_no_trained_steps(tmp_path, monkeypatch) -> None:
    def fail_to_start(settings, job, directory, *, serving):
        raise RuntimeError("no GPUs")

    monkeypatch.setattr(driver, "start_slime_runner", fail_to_start)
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

    monkeypatch.setattr(
        driver, "start_slime_runner", lambda settings, job, directory, *, serving: RefusingRunner(settings, calls)
    )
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

    monkeypatch.setattr(
        driver,
        "start_slime_runner",
        lambda settings, job, directory, *, serving: CrashingAfterStepRunner(settings, calls),
    )
    directory = job_directory(tmp_path, batch_for(0), False)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        driver.main([str(directory)])
    assert calls["closed"]
    assert not (directory / DRIVER_RESULT_FILE).exists()
    assert read_json(directory / DRIVER_ERROR_FILE) == {"metrics": {"trained_steps": 1}}

    component = Component(SETTINGS)
    component.script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"(Path(sys.argv[1]) / {DRIVER_ERROR_FILE!r}).write_text(json.dumps({{'metrics': {{'trained_steps': 1}}}}))\n"
        "print('boom after step 1')\n"
        "raise SystemExit(2)\n"
    )
    (directory / DRIVER_ERROR_FILE).unlink()
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert status.error.startswith("JobFailedWithMetricsError: the Slime driver exited with 2")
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
        "raise SystemExit(2)\n"
    )
    component.start_jobs()
    try:
        component.submit(sft_job(component))
        status = finished(component, "job-0")
        assert status.state == "failed"
        assert status.error.startswith("JobFailedWithMetricsError: the Slime driver exited with 2")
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

    monkeypatch.setattr(
        driver, "start_slime_runner", lambda settings, job, directory, *, serving: RefusingRunner(settings, calls)
    )
    directory = job_directory(tmp_path, batch_for(0), False)
    with pytest.raises(RuntimeError, match="the GPUs stayed held"):
        driver.main([str(directory)])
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


#: Runs one job in a component of its own process, which the test kills. ``parsed`` fakes Slime's parser as in a test.
DYING_COMPONENT = """
import sys, time
from pathlib import Path
import pytest
from tests.slime_backend import test_slime_driver as tests

with pytest.MonkeyPatch.context() as patch:
    tests.fake_parser(Path(sys.argv[1]), patch)
    component = tests.Component(tests.SETTINGS)
    component.script = tests.LOCKED_DRIVER
    component.start_jobs()
    component.submit(tests.sft_job(component))
    time.sleep(600)
"""
#: A driver that inherits the lock of its job as ``driver`` does, and trains until the test writes ``finish``. It then records
#: that no other driver started, and saves its checkpoint.
LOCKED_DRIVER = f"""
import sys, time
from pathlib import Path
directory = Path(sys.argv[1])
(directory / "started").touch()
while not (directory / "finish").exists():
    time.sleep(0.05)
(directory / "ended-alone").write_text(str(not (directory / "second-driver").exists()))
{SAVING_DRIVER}
"""


def is_held(directory: Path) -> bool:
    """Whether a process holds the lock of the job in ``directory``."""
    lock = hold_job(directory)
    if lock is None:
        return True
    lock.close()
    return False


@pytest.mark.unit
def test_a_restarted_component_waits_for_the_driver_that_outlived_the_killed_one(tmp_path, parsed, caplog) -> None:
    dying = subprocess.Popen(
        [sys.executable, "-c", DYING_COMPONENT, str(tmp_path)], stdout=subprocess.DEVNULL, start_new_session=True
    )
    component = Component(SETTINGS)
    directory = component.job_directory("job-0")
    try:
        wait_until((directory / "started").exists, message="the first driver did not start", timeout_seconds=60)
        dying.kill()
        dying.wait()
        component.script = "import sys; from pathlib import Path; (Path(sys.argv[1]) / 'second-driver').touch()"
        component.start_jobs()
        wait_until(lambda: "job job-0 waits" in caplog.text, message="the component did not wait")
        assert is_held(directory) and not (directory / "second-driver").exists()
        (directory / "finish").touch()
        # The second driver of this test writes no result.
        status = finished(component, "job-0")
        assert "exited without driver-result.json" in status.error
        assert (directory / "ended-alone").read_text() == "True" and (directory / "second-driver").exists()
        # The checkpoint that the first driver saved after the restart belongs to the job.
        assert [checkpoint.step for checkpoint in status.checkpoints] == [2]
    finally:
        dying.kill()
        dying.wait()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "finish").touch()
        component.close()


@pytest.mark.unit
def test_a_job_that_waits_for_a_driver_can_be_cancelled(tmp_path, parsed, caplog) -> None:
    component = Component(SETTINGS)
    directory = component.job_directory("job-0")
    directory.mkdir(parents=True)
    lock = hold_job(directory)
    assert lock is not None
    with lock:
        component.start_jobs()
        component.submit(sft_job(component))
        wait_until(lambda: "job job-0 waits" in caplog.text, message="the component did not wait")
        component.cancel("job-0")
    # The lock is free before the component looks again, and the cancelled job still starts no driver.
    time.sleep(1.5)
    component.close()
    assert not (directory / "driver.log").exists()


@pytest.mark.unit
def test_a_refusal_of_the_driver_that_a_job_waits_for_is_the_result_of_the_job(tmp_path, parsed, caplog) -> None:
    metrics = {"failed_rollouts": 3, "trained_steps": 1}
    component = Component(SETTINGS)
    directory = component.job_directory("job-0")
    directory.mkdir(parents=True)
    lock = hold_job(directory)
    assert lock is not None
    try:
        with lock:
            component.start_jobs()
            component.submit(sft_job(component))
            wait_until(lambda: "job job-0 waits" in caplog.text, message="the component did not wait")
            write_json(directory / DRIVER_REFUSAL_FILE, {"error": "3 of 4", "metrics": metrics})
        status = finished(component, "job-0")
        assert (status.state, status.error) == ("failed", "TooManyRolloutsFailedError: 3 of 4")
        assert status.metrics == metrics and not (directory / DRIVER_LOG).exists()
    finally:
        component.close()


@pytest.mark.unit
def test_a_component_that_waits_for_a_driver_stops_its_idle_driver(tmp_path, parsed, monkeypatch, caplog) -> None:
    monkeypatch.setattr(slime_component, "role_arguments", lambda args, _role: args)
    component = Component(SETTINGS)
    component.script = WARM_DRIVER
    component.start_jobs()
    try:
        component.submit(sft_job(component, "job-0"))
        status = finished(component, "job-0")
        assert status.state == "finished" and component.idle_driver is not None, status.error
        directory = component.job_directory("job-1")
        directory.mkdir(parents=True)
        lock = hold_job(directory)
        assert lock is not None
        with lock:
            job = replace(sft_job(component, "job-1", status.checkpoints[-1].path), previous_job_id="job-0")
            component.submit(job)
            wait_until(lambda: component.idle_driver is None, message="the idle driver kept its GPUs")
            assert "job job-1 waits" in caplog.text
        status = finished(component, "job-1")
        assert status.state == "finished" and status.metrics["driver_started"] == 1, status.error
    finally:
        component.close()


@pytest.mark.unit
@pytest.mark.parametrize("is_contested", [False, True])
def test_the_driver_holds_its_next_job_or_releases_its_workers(tmp_path, monkeypatch, is_contested) -> None:
    first = job_directory(tmp_path, batch_for(0), False)
    second = first.with_name("job-1")
    shutil.copytree(first, second)
    events: list[tuple[str, bool]] = []

    class ObservingRunner(Runner):
        def run(self, job, directory):
            events.append((directory.name, is_held(second)))
            return {}

        def prepare_next_job(self) -> None:
            return

        def close(self) -> None:
            events.append(("close", is_held(second)))

    monkeypatch.setattr(
        driver, "start_slime_runner", lambda settings, job, directory, *, serving: ObservingRunner(settings, {})
    )
    monkeypatch.setattr(driver, "enter_job_directory", lambda directory: None)
    monkeypatch.setattr(driver, "NEXT_JOB_LOCK_TIMEOUT_S", 0.1)
    monkeypatch.setattr(sys, "stdin", io.StringIO('"job-1"\n'))
    if is_contested:
        other = hold_job(second)
        assert other is not None
        with other, pytest.raises(RuntimeError, match="another driver trains job job-1"):
            driver.main([str(first)])
        assert events == [(first.name, True), ("close", True)]
        assert not (second / DRIVER_RESULT_FILE).exists()
    else:
        driver.main([str(first)])
        assert events == [(first.name, False), ("job-1", True), ("close", True)]
    assert not is_held(second)


@pytest.mark.unit
@pytest.mark.parametrize("report", [ROLLOUT_FILE, DRIVER_RESULT_FILE, DRIVER_ERROR_FILE, DRIVER_REFUSAL_FILE])
def test_the_driver_does_not_run_a_next_job_that_another_driver_ran(tmp_path, monkeypatch, report) -> None:
    first = job_directory(tmp_path, batch_for(0), False)
    second = first.with_name("job-1")
    shutil.copytree(first, second)
    write_json(second / report, {"error": "3 of 4", "metrics": {"trained_steps": 1}})
    events: list[str] = []

    class ObservingRunner(Runner):
        def run(self, job, directory):
            events.append(directory.name)
            return {}

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr(
        driver, "start_slime_runner", lambda settings, job, directory, *, serving: ObservingRunner(settings, {})
    )
    monkeypatch.setattr(driver, "enter_job_directory", lambda directory: None)
    monkeypatch.setattr(sys, "stdin", io.StringIO('"job-1"\n'))
    before = {path.name: path.read_bytes() for path in second.iterdir()}
    with pytest.raises(RuntimeError, match="another driver already ran job job-1"):
        driver.main([str(first)])
    assert events == [first.name, "close"] and not is_held(second)
    # The report of the other driver stays as it was.
    assert {name: (second / name).read_bytes() for name in before} == before


WARM_DRIVER = """
import json, os, sys
from pathlib import Path
from reef.storage.durable_files import write_json
from reef.train.slime_backend.dataset import save_root

directory = Path(sys.argv[1])
rollout_id = 0
while True:
    settings = json.loads((directory / "driver.json").read_text())
    paths = dict(a[2:].split("=", 1) for a in settings["arguments"] if a.startswith("--save"))
    start = save_root(paths["save-hf"]) / "reef-starts" / f"rollout_{rollout_id}"
    start.mkdir(parents=True, exist_ok=True)
    (start / "start.json").write_text(json.dumps(
        {"rollout_id": rollout_id, "objective": None, "algorithm_state": {}, "schedule_state": None}
    ))
    megatron = Path(paths["save"])
    (megatron / f"iter_{rollout_id:07d}").mkdir(parents=True, exist_ok=True)
    (megatron / "latest_checkpointed_iteration.txt").write_text(str(rollout_id))
    write_json(directory / "checkpoints.json", {"checkpoints": [
        {"step": 2, "path": str(start), "artifact_path": str(start), "metrics": {}, "changed_kinds": []}
    ]})
    write_json(directory / "driver-result.json", {"metrics": {"pid": os.getpid(), "rollout": rollout_id}})
    line = sys.stdin.readline()
    if not line:
        break
    directory = directory.with_name(json.loads(line))
    rollout_id += 1
"""


@pytest.mark.unit
def test_a_warm_driver_error_result_waits_for_exit_without_parking(tmp_path, parsed, monkeypatch):
    metrics = {"failed_rollouts": 1, "trained_steps": 0}
    monkeypatch.setattr(slime_component, "role_arguments", lambda args, _role: args)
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
        "raise SystemExit(1)\n"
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
        assert component.idle_driver is None
        with pytest.raises(ProcessLookupError):
            os.kill(pid0, 0)
    finally:
        component.close()


@pytest.mark.unit
def test_compatible_continuation_reuses_warm_driver_and_stops_on_incompatible_or_archive(
    tmp_path, parsed, monkeypatch
):
    monkeypatch.setattr(slime_component, "role_arguments", lambda args, _role: args)
    role_config = tmp_path / "roles.yaml"
    role_config.write_text("actor: {}\n")
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    component.script = WARM_DRIVER
    component.start_jobs()
    try:
        job0 = sft_job(component, "job-0")
        component.submit(job0)
        status0 = finished(component, "job-0")
        assert status0.state == "finished", status0.error
        assert status0.metrics["driver_started"] == 1
        pid0 = status0.metrics["pid"]

        # Compatible continuation reuses the exact same driver process (no driver_started metric).
        job1 = replace(sft_job(component, "job-1", status0.checkpoints[-1].path), previous_job_id="job-0")
        component.submit(job1)
        status1 = finished(component, "job-1")
        assert status1.state == "finished", status1.error
        assert "driver_started" not in status1.metrics
        assert status1.metrics["pid"] == pid0

        # Changing the role config file forces a fresh driver.
        role_config.write_text("actor: {lr: 2e-6}\n")
        job2 = replace(sft_job(component, "job-2", status1.checkpoints[-1].path), previous_job_id="job-1")
        component.submit(job2)
        status2 = finished(component, "job-2")
        assert status2.state == "finished", status2.error
        assert status2.metrics["driver_started"] == 1
        pid2 = status2.metrics["pid"]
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
            override = types.SimpleNamespace(**vars(args))
            override.no_load_optim = True
            return override

        monkeypatch.setattr(slime_component, "role_arguments", actor_resets_optimizer)
        assert component.can_keep_workers(job) is False

        # A checkpoint saved without optimizer state restarts Adam on new workers, so live workers are not reused.
        def actor_saves_no_optimizer(args: Any, _role: str) -> Any:
            override = types.SimpleNamespace(**vars(args))
            override.no_save_optim = True
            return override

        monkeypatch.setattr(slime_component, "role_arguments", actor_saves_no_optimizer)
        assert component.can_keep_workers(job) is False

        # The checkpoint storage reads no_save_optim from the base arguments, whatever the actor's override says.
        def actor_saves_the_optimizer(args: Any, _role: str) -> Any:
            override = types.SimpleNamespace(**vars(args))
            override.no_save_optim = False
            return override

        family_args.no_save_optim = True
        monkeypatch.setattr(slime_component, "role_arguments", actor_saves_the_optimizer)
        assert component.can_keep_workers(job) is False
    finally:
        component.close()


@pytest.mark.unit
def test_stop_driver_handles_missing_process_group_and_closes_stdin(monkeypatch):
    events: list[str] = []

    class FakeStdin:
        def close(self) -> None:
            events.append("stdin.close")

    class FakeDriver:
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
    slime_component.stop_driver(FakeDriver())  # type: ignore[arg-type]
    assert events == ["killpg", "wait", "stdin.close"]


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
    monkeypatch.setattr(slime_component, "role_arguments", lambda args, role: args)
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
    monkeypatch.setattr(slime_component, "role_arguments", lambda args, role: args)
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
