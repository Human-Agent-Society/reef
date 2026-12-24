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
placement or detaches from the serving session. A failed job exits with a non-zero status, writes its failure
details to ``driver-error.json``, and logs the error.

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

from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.local_jobs import JOB_FILE, saved_checkpoints, submitted_job
from reef.train.slime_backend.arguments import NO_ROLLOUT_ENGINES
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    DRIVER_FILE,
    DRIVER_LOG,
    DRIVER_RESULT_FILE,
    TOO_MANY_ROLLOUTS_FAILED,
    recorded_refusal,
)
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.runner import dispose_component_serving, start_slime_runner
from reef.train.slime_backend.settings import settings_from_json
from reef.train.task_rollouts import TooManyRolloutsFailedError

#: How long the disposal of the serving session may take, in seconds.
DISPOSE_TIMEOUT_S = 120.0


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
    try:
        runner = start_slime_runner(settings, job, directory, serving=serving)
    except Exception as exc:
        write_json(directory / DRIVER_ERROR_FILE, failure_record(directory, exc))
        raise
    error_payload: dict[str, object] | None = None
    try:
        while True:
            error_payload = None
            try:
                run_metrics = runner.run(job, directory)
            except Exception as exc:
                failure = failure_record(directory, exc)
                if "error" in failure:
                    error_payload = failure
                # The error file tells the component why the job failed, so the job's log is complete before it.
                sys.stdout.flush()
                write_json(directory / DRIVER_ERROR_FILE, failure)
                raise
            metrics = {**run_metrics, "driver_uptime_s": time.monotonic() - started_at}
            # The result tells the component that the job ended, so the job's log is complete before it.
            sys.stdout.flush()
            write_json(directory / DRIVER_RESULT_FILE, {"metrics": metrics})
            request = sys.stdin.readline()
            if not request:
                break
            directory = directory.with_name(json.loads(request))
            enter_job_directory(directory)
            job = read_job(directory)
            runner.prepare_next_job()
    finally:
        try:
            runner.close()
        except Exception as cleanup:
            # The component reports a recorded error in place of the end of the log, so the error names the failure.
            if error_payload is not None:
                error_payload["error"] = f"{error_payload['error']}; then closing the Slime runner failed: {cleanup}"
                write_json(directory / DRIVER_ERROR_FILE, error_payload)
            raise


def failure_record(directory: Path, failure: Exception) -> dict[str, object]:
    """The record of ``DRIVER_ERROR_FILE`` for the job in ``directory``, which failed with ``failure``.

    The first of these that exists:

    - ``error``, ``error_type`` and ``metrics`` of a refusal: ``failure`` itself, or the one that the file records. A
      refusal that another driver of the job recorded stays the job's result.
    - ``error`` and ``metrics`` of a ``JobFailedWithMetricsError``.
    - The record in the file: the runner writes the steps of a failed training loop there.
    - ``metrics`` with the ``trained_steps`` of the job's last saved checkpoint, or 0: the job failed before its loop.
    """
    refusal = failure if isinstance(failure, TooManyRolloutsFailedError) else recorded_refusal(directory)
    if refusal is not None:
        return {"error": str(refusal), "error_type": TOO_MANY_ROLLOUTS_FAILED, "metrics": dict(refusal.metrics)}
    if isinstance(failure, JobFailedWithMetricsError):
        return {"error": str(failure), "metrics": dict(failure.metrics)}
    recorded = read_json(directory / DRIVER_ERROR_FILE)
    if recorded is not None:
        return recorded
    saved = saved_checkpoints(directory)
    return {"metrics": {"trained_steps": saved[-1].step if saved else 0}}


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
