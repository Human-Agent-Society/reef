"""Slime jobs run in driver processes: checkpoints, layouts, logs, restarts and cancels of one job."""

from __future__ import annotations

import itertools
import signal
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.protocol.training.job_data import JobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json
from reef.train.slime_backend.arguments import (
    NO_ROLLOUT_ENGINES,
    STARTUP_JOB_ARGUMENTS,
    slime_arguments,
    with_reference_model,
)
from reef.train.slime_backend.checkpoints import SCENARIO_ROOTS, SlimeStart
from reef.train.slime_backend.component import ARCHIVED_SCENARIO_ROOTS, SCENARIO_FILE, scenario_save_root
from reef.train.slime_backend.jobs import DRIVER_FILE, DRIVER_LOG, UNRELEASED_DRIVER_FILE
from reef.train.slime_backend.settings import settings_to_json
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.slime_component import finished
from tests.support.slime_driver import (
    SETTINGS,
    ScriptedComponent,
    continuing_job,
    ended,
    new_service,
    ran,
    sft_job,
    stub_slime_parser,
)
from tests.support.slime_driver_checks import Component, confirm_release, driver_events
from tests.support.slime_stack import parameters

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
