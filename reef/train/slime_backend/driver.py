"""One Slime job in a process of its own: ``python -m reef.train.slime_backend.driver JOB_DIRECTORY``.

``SlimeTrainingComponent`` starts the driver for each job, with the job's
directory: ``job.json`` (the submitted job) and ``driver.json`` (the
deployment's Slime settings). A task job's driver, and a dataset job's, creates or attaches to the
component's Slime serving session, which holds the rollout engines and their
GPUs across jobs; a driver of another job does so while a session runs, and
otherwise places the job with Slime's own placement and starts no engines
(``--rollout-num-gpus=0``). The driver starts the workers with the loss family
of the job's objective and trains the job with ``SlimeJobRunner``
(``start_slime_runner``), which records its checkpoints in the directory, and writes the job's metrics to
``driver-result.json``. When it exits, also on SIGTERM, it releases its workers
and detaches from the session, or releases the GPUs it placed. A failed job
exits with a non-zero status and the error on its output.

``--dispose SAVE_ROOT RAY_ADDRESS NAMESPACE`` disposes the session that the
save root records: the component runs it when it closes.
"""

from __future__ import annotations

import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from types import FrameType
from typing import Any

from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.local_jobs import JOB_FILE, submitted_job
from reef.train.slime_backend.arguments import NO_ROLLOUT_ENGINES
from reef.train.slime_backend.jobs import DRIVER_FILE, DRIVER_RESULT_FILE, TOO_MANY_ROLLOUTS_FAILED
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.runner import dispose_component_serving, start_slime_runner
from reef.train.slime_backend.settings import settings_from_json
from reef.train.task_rollouts import TooManyRolloutsFailedError

#: How long the disposal of the serving session may take, in seconds.
DISPOSE_TIMEOUT_S = 120.0


def main(argv: Sequence[str] | None = None) -> None:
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
    submitted = read_json(directory / JOB_FILE)
    settings_value = read_json(directory / DRIVER_FILE)
    if submitted is None or settings_value is None:
        raise SystemExit(f"{directory} holds no {JOB_FILE} and {DRIVER_FILE}")
    job = submitted_job(directory.name, "slime", submitted)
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
    error_payload: dict[str, Any] | None = None
    try:
        try:
            metrics = runner.run(job, directory)
        except JobFailedWithMetricsError as exc:
            error_payload = {"error": str(exc), "metrics": dict(exc.metrics)}
            if isinstance(exc, TooManyRolloutsFailedError):
                error_payload["error_type"] = TOO_MANY_ROLLOUTS_FAILED
            write_json(directory / DRIVER_RESULT_FILE, error_payload)
            raise
        write_json(directory / DRIVER_RESULT_FILE, {"metrics": dict(metrics)})
    finally:
        try:
            runner.close()
        except Exception as cleanup:
            # The component reports a recorded error in place of the end of the log, so the error names the failure.
            if error_payload is not None:
                error_payload["error"] = f"{error_payload['error']}; then closing the Slime runner failed: {cleanup}"
                write_json(directory / DRIVER_RESULT_FILE, error_payload)
            raise


if __name__ == "__main__":
    main()
