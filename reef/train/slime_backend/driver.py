"""Slime jobs in a process outside the server: ``python -m reef.train.slime_backend.driver JOB_DIRECTORY``.

``SlimeTrainingComponent`` starts the driver for a job, with the job's
directory: ``job.json`` (the submitted job) and ``driver.json`` (the
deployment's Slime settings). A task job's driver, and a dataset job's, creates or attaches to the
component's Slime serving session, which holds the rollout engines and their
GPUs across jobs; a driver of another job does so while a session runs, and
otherwise places the job with Slime's own placement and starts no engines
(``--rollout-num-gpus=0``). The driver starts the workers with the loss family
of the job's objective and trains the job with ``SlimeJobRunner``
(``start_slime_runner``), which records its checkpoints in the directory, and writes the job's metrics to
``driver-result.json``, with the seconds since the driver started (``driver_uptime_s``).

The component can send another job ID as a JSON string on one line of standard input. The driver switches to
that job's directory and log and trains on the same workers. On EOF or SIGTERM it releases its workers and
placement or detaches from the serving session. A failed job exits with a non-zero status and logs the error.

One driver at a time trains a job. The driver inherits the lock of its first job from the component (``hold_job``) and
takes the lock of each next job itself. It holds its locks until it released its workers. When another process keeps the
lock of a next job, the driver fails, so that it does not hold GPUs that the other driver of the job needs.

``--dispose SAVE_ROOT RAY_ADDRESS NAMESPACE`` disposes the session that the
save root records: the component runs it when it closes.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import FrameType
from typing import TextIO

from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.local_jobs import JOB_FILE, submitted_job
from reef.train.slime_backend.arguments import NO_ROLLOUT_ENGINES
from reef.train.slime_backend.jobs import DRIVER_FILE, DRIVER_LOG, DRIVER_RESULT_FILE, hold_job
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.runner import dispose_component_serving, start_slime_runner
from reef.train.slime_backend.settings import settings_from_json

#: How long the disposal of the serving session may take, in seconds.
DISPOSE_TIMEOUT_S = 120.0
#: How long the driver tries to lock a next job, in seconds. The component closes its lock right after the request.
NEXT_JOB_LOCK_TIMEOUT_S = 10.0


def main(argv: Sequence[str] | None = None) -> None:
    started_at = time.monotonic()
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments[:1] == ["--dispose"] and len(arguments) == 4:
        root, ray_address, namespace = arguments[1:]
        dispose_component_serving(
            Path(root), ray_address=ray_address, namespace=namespace, timeout_s=DISPOSE_TIMEOUT_S
        )
        return
    if len(arguments) != 1:
        raise SystemExit(
            "usage: python -m reef.train.slime_backend.driver JOB_DIRECTORY\n"
            "       python -m reef.train.slime_backend.driver --dispose SAVE_ROOT RAY_ADDRESS NAMESPACE"
        )
    directory = Path(arguments[0])
    job = read_job(directory)
    settings_value = read_json(directory / DRIVER_FILE)
    if settings_value is None:
        raise SystemExit(f"{directory} holds no {DRIVER_FILE}")
    settings = settings_from_json(settings_value)
    # A task job and a dataset job roll out on the serving session's engines; another job trains on the
    # session's GPUs while a session holds them, else on GPUs of its own, without engines.
    serving = (
        job.data.kind == "task" or "dataset" in job.parameters or (directory.parent.parent / SERVING_FILE).exists()
    )
    if not serving:
        settings = settings_from_json({**settings_value, "arguments": [*settings.arguments, NO_ROLLOUT_ENGINES]})

    def stop(signum: int, frame: FrameType | None) -> None:
        raise SystemExit(f"the Slime driver of job {job.job_id} stopped on signal {signum}")

    # SIGTERM unwinds through ``close``, which releases the workers, the engines and the GPUs.
    signal.signal(signal.SIGTERM, stop)
    runner = start_slime_runner(settings, job, directory, serving=serving)
    next_job_locks: list[TextIO] = []
    try:
        while True:
            metrics = {**runner.run(job, directory), "driver_uptime_s": time.monotonic() - started_at}
            # The result tells the component that the job ended, so the job's log is complete before it.
            sys.stdout.flush()
            write_json(directory / DRIVER_RESULT_FILE, {"metrics": metrics})
            request = sys.stdin.readline()
            if not request:
                break
            directory = directory.with_name(json.loads(request))
            next_job_locks.append(hold_next_job(directory))
            enter_job_directory(directory)
            job = read_job(directory)
            runner.prepare_next_job()
    finally:
        runner.close()
        for lock in next_job_locks:
            lock.close()


def hold_next_job(directory: Path) -> TextIO:
    """The lock of the job in ``directory``, which the component sent to this driver.

    ``RuntimeError``: another process still holds the lock after ``NEXT_JOB_LOCK_TIMEOUT_S``.
    """
    deadline = time.monotonic() + NEXT_JOB_LOCK_TIMEOUT_S
    while True:
        lock = hold_job(directory)
        if lock is not None:
            return lock
        if time.monotonic() >= deadline:
            raise RuntimeError(f"another driver trains job {directory.name}")
        time.sleep(0.05)


def read_job(directory: Path) -> TrainingJob:
    """The job that the component submitted in ``directory``. ``SystemExit``: the directory holds none."""
    submitted = read_json(directory / JOB_FILE)
    if submitted is None:
        raise SystemExit(f"{directory} holds no {JOB_FILE}")
    return submitted_job(directory.name, "slime", submitted)


def enter_job_directory(directory: Path) -> None:
    """Give this process the working directory and the output of a driver that starts for the job in ``directory``."""
    # What the process printed since the last job stays in the last job's log.
    sys.stdout.flush()
    with open(directory / DRIVER_LOG, "ab") as log:
        os.dup2(log.fileno(), sys.stdout.fileno())
        os.dup2(log.fileno(), sys.stderr.fileno())
    os.chdir(directory)


if __name__ == "__main__":
    main()
