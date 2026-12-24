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
after SIGTERM. After a failed job or start, the driver releases them too, logs the error and exits with status 1.
When the release fails or does not run to its end, it logs the error and exits with ``RELEASE_FAILED_EXIT_STATUS``.
Only a complete release takes that status away, so repeated signals that prevent the release keep it.

``LOCK_DESCRIPTOR`` is the open file with the component's lock of the drivers. The driver holds the lock until it ends,
also when the component's process ended before. It writes ``UNRELEASED_DRIVER_FILE`` before it takes workers, and
removes the file after their release. So a component that did not start this driver also knows if it released them.

``--dispose SAVE_ROOT LEASE RAY_ADDRESS NAMESPACE [LOCK_DESCRIPTOR]`` disposes the session that the
save root records under ``LEASE``: the component runs it when it closes. The process holds the lock of
``LOCK_DESCRIPTOR`` until it ends, as a driver does. ``--dispose-and-keep-record``, with the same arguments, leaves
the record: the component's own driver still runs and can change it.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import FrameType

from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.local_jobs import JOB_FILE, submitted_job
from reef.train.slime_backend.arguments import NO_ROLLOUT_ENGINES
from reef.train.slime_backend.jobs import (
    DRIVER_FILE,
    DRIVER_LOG,
    DRIVER_RESULT_FILE,
    RELEASE_FAILED_EXIT_STATUS,
    ROLE_CONFIG_FILE,
    UNRELEASED_DRIVER_FILE,
)
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.runner import SlimeWorkers, dispose_component_serving
from reef.train.slime_backend.settings import settings_from_json

#: How long the disposal of the serving session may take, in seconds.
DISPOSE_TIMEOUT_S = 120.0


def main(argv: Sequence[str] | None = None) -> None:
    started_at = time.monotonic()
    arguments = sys.argv[1:] if argv is None else list(argv)
    keeps_record = arguments[:1] == ["--dispose-and-keep-record"]
    is_disposal = keeps_record or arguments[:1] == ["--dispose"]
    required_count = 5 if is_disposal else 1
    if len(arguments) not in (required_count, required_count + 1):
        raise SystemExit(
            "usage: python -m reef.train.slime_backend.driver JOB_DIRECTORY [LOCK_DESCRIPTOR]\n"
            "       python -m reef.train.slime_backend.driver (--dispose | --dispose-and-keep-record) "
            "SAVE_ROOT LEASE RAY_ADDRESS NAMESPACE [LOCK_DESCRIPTOR]"
        )
    if len(arguments) > required_count:
        # A process that this one starts can outlive it, and must not keep the lock.
        os.set_inheritable(int(arguments[required_count]), False)
    if is_disposal:
        root, lease, ray_address, namespace = arguments[1:required_count]
        dispose_component_serving(
            Path(root),
            lease,
            ray_address=ray_address,
            namespace=namespace,
            timeout_s=DISPOSE_TIMEOUT_S,
            keeps_record=keeps_record,
        )
        return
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

    try:
        try:
            # SIGTERM unwinds through ``close``, which releases the workers, the engines and the GPUs.
            signal.signal(signal.SIGTERM, stop)
            # The component blocked SIGTERM at the process's start, so a signal that it sent since arrives now.
            signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGTERM,))
            runner = workers.start(settings, job, directory, serving=serving)
            # Ray can install a handler of its own while the runner starts, and it raises 15 or 1.
            signal.signal(signal.SIGTERM, stop)
            while True:
                metrics = {**runner.run(job, directory), "driver_uptime_s": time.monotonic() - started_at}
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
            workers.close()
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
