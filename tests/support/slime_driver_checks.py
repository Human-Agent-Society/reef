"""Helpers of the tests that run Slime jobs in driver processes.

The component needs Ray, so importing this module skips a test module where Ray is missing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train import local_jobs
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE, RESULT_FILE
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.component import (
    ARCHIVED_SCENARIO_ROOTS,
    SCENARIO_FILE,
    SlimeTrainingComponent,
    scenario_save_root,
)
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE
from reef.train.slime_backend.jobs import DRIVER_FILE, UNRELEASED_DRIVER_FILE
from reef.train.slime_backend.settings import SlimeSettings, settings_to_json
from tests.support.polling import wait_until
from tests.support.slime_driver import SETTINGS, ScriptedComponent, continuing_job, new_service, ran, sft_job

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


class Component(ScriptedComponent):
    """The component with a driver that saves one checkpoint."""

    script = SAVING_DRIVER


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


def lose_service(component: SlimeTrainingComponent) -> subprocess.Popen[bytes]:
    """Close what the kernel closes when the process of ``component`` ends: the input of its idle driver, and its own
    descriptor of the lock. Return the driver, which the component no longer knows."""
    idle = component.driver_owner.idle_driver
    idle.requests.close()
    component.driver_owner.idle_driver = None
    component.driver_owner.drop_driver_lock()
    return idle.process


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


def take_request(component: SlimeTrainingComponent) -> int:
    """Take the lock of ``DRIVER_REQUEST_FILE`` as another service on the save root of ``component`` does for its job
    ``waiting``, which has no result. The caller closes the descriptor."""
    request = driver_handoff.locked_file(component.root / DRIVER_REQUEST_FILE)
    assert request is not None
    os.write(request, b"waiting")
    return request


def assert_archived_checkpoint(root, scenario, rollout_id):
    """An archive moves the complete checkpoint, including the training files needed for a replay."""
    (archived,) = (root / ARCHIVED_SCENARIO_ROOTS).iterdir()
    assert read_json(archived / SCENARIO_FILE)["scenario"] == scenario
    assert SlimeStart.read(archived / "reef-starts" / f"rollout_{rollout_id}").rollout_id == rollout_id
    assert (archived / "megatron" / f"iter_{rollout_id:07d}").is_dir()
    assert (archived / "megatron" / "latest_checkpointed_iteration.txt").read_text() == str(rollout_id)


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


def write_actor_overrides(path: Path, overrides: dict[str, object]) -> None:
    """Write the file of ``--megatron-config-path`` with ``overrides`` for the actor role."""
    path.write_text(yaml.safe_dump({"megatron": [{"name": "actor", "role": "actor", "overrides": overrides}]}))


def is_lock_taken(path: Path) -> bool:
    """Whether another open file holds the lock of the file ``path``."""
    lock = driver_handoff.locked_file(path)
    if lock is not None:
        os.close(lock)
    return lock is None


def is_driver_lock_taken(root: Path) -> bool:
    """Whether a component, a driver or a disposal of the save root ``root`` holds the lock of the drivers."""
    return is_lock_taken(root / DRIVER_LOCK_FILE)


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
