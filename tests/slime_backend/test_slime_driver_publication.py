"""Publication of a Slime job's files and of the start that the next job continues."""

from __future__ import annotations

import errno
import os
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.artifact.artifact import Artifact
from reef.artifact.components import ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.live_objects import DeploymentChecks
from reef.core.training_jobs import SavedCheckpoint
from reef.core.work.jobs import JobPayload
from reef.core.work.queue import NewWork
from reef.core.work.training import JOB_KIND_CONTRACT, JOBS_QUEUE, job_kind
from reef.storage.data.job_data import LocalJobData
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train import local_jobs
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE, RESULT_FILE, JobPublicationError
from reef.train.service.worker import TrainingJobWorker
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import driver_handoff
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
from reef.train.slime_backend.component import scenario_save_root
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE
from reef.train.slime_backend.jobs import UNRELEASED_DRIVER_FILE, continued_rollout_id
from reef.train.slime_backend.settings import SlimeSettings
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until
from tests.support.slime_component import finished
from tests.support.slime_driver import REUSABLE_DRIVER, SETTINGS, ScriptedComponent, continuing_job, sft_job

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
