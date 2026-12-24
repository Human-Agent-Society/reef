"""Slime jobs in a process outside the server:
``python -m reef.train.slime_backend.driver JOB_DIRECTORY [LOCK_DESCRIPTOR]``.

``SlimeTrainingComponent`` starts the driver for a job, with the job's
directory: ``job.json`` (the submitted job) and ``driver.json`` (the
deployment's Slime settings). A task job's driver, and a dataset job's, creates or attaches to the
component's Slime serving session, which holds the rollout engines and their
GPUs across jobs; a driver of another job does so while a session runs, and
otherwise places the job with Slime's own placement and starts no engines
(``--rollout-num-gpus=0``). The driver starts the workers with the loss family
of the job's objective (``SlimeWorkers``) and trains the job with ``SlimeJobRunner``,
which records its checkpoints in the directory, and writes the job's metrics to
``driver-result.json``, with the seconds since the driver started (``driver_uptime_s``).

The component can send another job ID as a JSON string on one line of standard input. The driver switches to
that job's directory and log and trains on the same workers. On EOF or SIGTERM it releases its workers and
placement or detaches from the serving session. The exit status is then 0 after EOF and the signal's number, 15,
after SIGTERM. After a failed job or start, the driver writes the failure to ``driver-error.json``, or to
``driver-refusal.json`` when too many of the job's rollouts failed. It releases the workers too, logs the error and
exits with status 1.
When the release fails or does not run to its end, it logs the error and exits with ``RELEASE_FAILED_EXIT_STATUS``.
Only a complete release takes that status away, so repeated signals that prevent the release keep it.

``LOCK_DESCRIPTOR`` is the open file with the component's lock of the drivers. The driver holds the lock until it ends,
also when the component's process ended before. It writes ``UNRELEASED_DRIVER_FILE`` before it takes workers, and
removes the file after their release. So a component that did not start this driver also knows if it released them.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import FrameType
from typing import Any

from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.local_jobs import JOB_FILE, saved_checkpoints, submitted_job
from reef.train.slime_backend.arguments import NO_ROLLOUT_ENGINES
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    DRIVER_FILE,
    DRIVER_LOG,
    DRIVER_REFUSAL_FILE,
    DRIVER_RESULT_FILE,
    RELEASE_FAILED_EXIT_STATUS,
    ROLE_CONFIG_FILE,
    UNRELEASED_DRIVER_FILE,
)
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.runner import SlimeJobRunner, SlimeWorkers
from reef.train.slime_backend.settings import SlimeSettings, settings_from_json
from reef.train.task_rollouts import TooManyRolloutsFailedError


def main(argv: Sequence[str] | None = None) -> None:
    started_at = time.monotonic()
    arguments = sys.argv[1:] if argv is None else list(argv)
    if len(arguments) not in (1, 2):
        raise SystemExit("usage: python -m reef.train.slime_backend.driver JOB_DIRECTORY [LOCK_DESCRIPTOR]")
    if len(arguments) == 2:
        # A process that this one starts can outlive it, and must not keep the lock.
        os.set_inheritable(int(arguments[1]), False)
    directory = Path(arguments[0])
    job = read_job(directory)
    settings_value = read_json(directory / DRIVER_FILE)
    if settings_value is None:
        raise SystemExit(f"{directory} holds no {DRIVER_FILE}")
    settings = settings_from_json(settings_value)
    if (directory / ROLE_CONFIG_FILE).exists():
        # Slime's parser takes the last value of a flag, so the actor and the critic read the job's copy.
        role_config = f"--megatron-config-path={directory / ROLE_CONFIG_FILE}"
        settings = replace(settings, arguments=(*settings.arguments, role_config))
    # A task job and a dataset job roll out on the serving session's engines; another job trains on the
    # session's GPUs while a session holds them, else on GPUs of its own, without engines.
    serving = (
        job.data.kind == "task" or "dataset" in job.parameters or (directory.parent.parent / SERVING_FILE).exists()
    )
    if not serving:
        settings = replace(settings, arguments=(*settings.arguments, NO_ROLLOUT_ENGINES))

    closing = False
    # Made before the start, so the driver releases what an interrupted start took.
    workers = SlimeWorkers()
    unreleased = directory.parent.parent / UNRELEASED_DRIVER_FILE
    write_json(unreleased, {"job": job.job_id})
    # Ray's handler raises 15 or 1 at each signal, so repeated signals can end ``main`` before the release. Until the
    # workers are released, this call replaces every exit status. It runs no Python code that a signal could interrupt.
    atexit.register(os._exit, RELEASE_FAILED_EXIT_STATUS)

    def stop(signum: int, frame: FrameType | None) -> None:
        # The first signal ends the driver, and no later one interrupts the release. The signal gives the status of a
        # failed release, which the end of ``main`` replaces only after a complete one.
        nonlocal closing
        if not closing:
            closing = True
            raise SystemExit(RELEASE_FAILED_EXIT_STATUS)

    # The failures of a start, a job and a release are recorded in functions of their own. A ``try`` statement of its own
    # here would have a line that the outer ones do not cover, and an interruption there would skip the release.
    try:
        try:
            # SIGTERM unwinds through ``close``, which releases the workers, the engines and the GPUs.
            signal.signal(signal.SIGTERM, stop)
            # The component blocked SIGTERM at the process's start, so a signal that it sent since arrives now.
            signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGTERM,))
            runner = start_runner(workers, settings, job, directory, serving=serving)
            # Ray can install a handler of its own while the runner starts, and it raises 15 or 1.
            signal.signal(signal.SIGTERM, stop)
            while True:
                metrics = {**run_job(runner, job, directory), "driver_uptime_s": time.monotonic() - started_at}
                # The result tells the component that the job ended, so the job's log is complete before it.
                sys.stdout.flush()
                write_json(directory / DRIVER_RESULT_FILE, {"metrics": metrics})
                request = sys.stdin.readline()
                if not request:
                    break
                directory = directory.with_name(json.loads(request))
                enter_job_directory(directory)
                job = read_job(directory)
                write_json(unreleased, {"job": job.job_id})
                runner.prepare_next_job()
        finally:
            closing = True
            # After a failed start, Ray's handler can still be there, and it would interrupt the release.
            signal.signal(signal.SIGTERM, stop)
            close_workers(workers, directory)
    except BaseException as exc:
        try:
            closing = True
            signal.signal(signal.SIGTERM, stop)
            # A signal just before the release above prevented it. After that release, this call does nothing.
            workers.close()
        finally:
            if not workers.is_released:
                try:
                    # ``os._exit`` flushes nothing. The traceback also shows the error of a failed job, which this
                    # status replaces.
                    sys.stdout.flush()
                    traceback.print_exc()
                finally:
                    raise SystemExit(RELEASE_FAILED_EXIT_STATUS) from exc
        if isinstance(exc, SystemExit) and exc.code == RELEASE_FAILED_EXIT_STATUS:
            # ``stop`` raised it, and the release ended since.
            raise SystemExit(signal.SIGTERM) from exc
        raise
    finally:
        if workers.is_released:
            # First, so an error here keeps the exit status of a failed release. Without the sync, a crash of the host
            # could bring the file back after the driver reported the release.
            unreleased.unlink(missing_ok=True)
            fsync_dir(unreleased.parent)
            atexit.unregister(os._exit)


def start_runner(
    workers: SlimeWorkers, settings: SlimeSettings, job: TrainingJob, directory: Path, *, serving: bool
) -> SlimeJobRunner:
    """``workers.start``. A failed start is recorded (``record_failure``)."""
    try:
        return workers.start(settings, job, directory, serving=serving)
    except Exception as exc:
        record_failure(directory, exc)
        raise


def run_job(runner: SlimeJobRunner, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
    """The metrics of ``job``, which ``runner`` trains. A failure is recorded (``record_failure``)."""
    try:
        return runner.run(job, directory)
    except Exception as exc:
        # The error file tells the component why the job failed, so the job's log is complete before it.
        sys.stdout.flush()
        record_failure(directory, exc)
        raise


def close_workers(workers: SlimeWorkers, directory: Path) -> None:
    """``workers.close``. A failed release joins the error that the job in ``directory`` recorded, if it has one: the
    component reports a recorded error in place of the end of the log, so that error names both."""
    try:
        workers.close()
    except Exception as cleanup:
        for path in (directory / DRIVER_REFUSAL_FILE, directory / DRIVER_ERROR_FILE):
            recorded = read_json(path)
            if recorded is not None and "error" in recorded:
                error = f"{recorded['error']}; then closing the Slime runner failed: {cleanup}"
                write_json(path, {**recorded, "error": error})
        raise


def record_failure(directory: Path, failure: Exception) -> None:
    """Record that the job in ``directory`` failed with ``failure``.

    A ``TooManyRolloutsFailedError`` goes to ``DRIVER_REFUSAL_FILE``. Every other failure goes to ``DRIVER_ERROR_FILE``:

    - ``error`` and ``metrics`` of a ``JobFailedWithMetricsError``.
    - ``metrics`` that the runner wrote there when its training loop failed.
    - ``metrics`` with ``trained_steps`` alone, for a failure before the loop.

    Each record has ``trained_steps``. When the failure does not give the count, it is the step of the job's last saved
    checkpoint, or 0.
    """
    saved = saved_checkpoints(directory)
    metrics = {"trained_steps": saved[-1].step if saved else 0}
    if isinstance(failure, JobFailedWithMetricsError):
        metrics.update(failure.metrics)
    if isinstance(failure, TooManyRolloutsFailedError):
        write_json(directory / DRIVER_REFUSAL_FILE, {"error": str(failure), "metrics": metrics})
    elif isinstance(failure, JobFailedWithMetricsError):
        write_json(directory / DRIVER_ERROR_FILE, {"error": str(failure), "metrics": metrics})
    elif not (directory / DRIVER_ERROR_FILE).exists():
        write_json(directory / DRIVER_ERROR_FILE, {"metrics": metrics})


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
