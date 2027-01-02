"""Slime jobs that continue each other: downloads, refused checkpoints, retries and what makes a continuation."""

from __future__ import annotations

import itertools
import os
import threading
import types
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.artifact.artifact import Artifact, ArtifactSourceError
from reef.artifact.components import ComponentChecks, ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.live_objects import DeploymentChecks
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOBS_QUEUE, job_kind
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.local_jobs import JOB_FILE, RESULT_FILE
from reef.train.service.worker import TrainingJobWorker
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend.component import SCENARIO_FILE, SlimeTrainingComponent, scenario_save_root
from reef.train.slime_backend.jobs import DRIVER_FILE, ROLLOUT_FILE
from reef.train.slime_backend.settings import settings_to_json
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.slime_driver import SETTINGS, ScriptedComponent, continuing_job, ended, new_service, ran, sft_job
from tests.support.slime_driver_checks import (
    Component,
    driver_events,
    finished_and_continuing_jobs,
    stop_at,
    take_request,
)
from tests.support.slime_stack import parameters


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
