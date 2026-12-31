"""The ``harbor run`` command line of one trial, in the Harbor environment that Reef selects for it.

The round runner of a recipe starts Harbor as a child process, so that the trial runs in its own process group.
``harbor_command`` builds that command line, and ``harbor_environment`` the environment variables of the process; the
caller runs it, with its own time limit and its own errors. ``failure_output`` is the text of a failed run that the
caller puts in its error.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.task_environment import environment_config


def harbor_command(
    harbor: str,
    task_path: Path,
    agent: str,
    jobs_path: Path,
    *,
    environment: str = "docker",
    task_images: TaskImages | None = None,
    options: Sequence[str] = (),
) -> list[str]:
    """The command that runs ``agent`` once on the task ``task_path`` with the executable ``harbor``.

    Harbor writes the job under ``jobs_path``. On ``e2b`` the trial gets the environment class, the sandbox lifetime
    and the prepared images of an in-process trial (``environment_config``): ``-e e2b`` would select Harbor's own
    class, so ``-e`` names the import path of Reef's class, and each ``--ek`` gives it one keyword argument. Harbor's
    command line makes an environment config with that import path and no type. ``options`` are more ``harbor run``
    options, added at the end.

    ``task_images``, when given, holds the prepared images of the task (``TaskImages.for_task``). The trial then starts
    each environment that has an image from it, and builds no template for it. Raise ``ValueError`` when
    ``task_images`` lists no entry for ``task_path``, or when it is given for an environment other than ``e2b``.
    """
    environment_spec = environment
    environment_kwargs: list[str] = []
    if task_images is not None and environment != "e2b":
        raise ValueError(f"only an e2b trial starts from prepared images, not a {environment!r} trial")
    if environment == "e2b":
        prepared_images = () if task_images is None else task_images.for_task(task_path)
        config = environment_config(environment, task_path, prepared_images=prepared_images)
        environment_spec = config["import_path"]
        for name, value in config.get("kwargs", {}).items():
            # Harbor reads each value as JSON, and as a string when it is not JSON.
            text = value if isinstance(value, str) else json.dumps(value)
            environment_kwargs += ["--ek", f"{name}={text}"]
    return [
        harbor,
        "run",
        "-p",
        str(task_path),
        "-a",
        agent,
        "-e",
        environment_spec,
        "-o",
        str(jobs_path),
        "-n",
        "1",
        *environment_kwargs,
        *options,
    ]


def harbor_environment() -> dict[str, str]:
    """The environment variables of a ``harbor run`` child: those of this process, so that the credentials of the
    sandbox provider reach Harbor, and the switch of Harbor's command line to plain tracebacks. Without the switch,
    an error is drawn in a box around each source line, and ``failure_output`` keeps mostly the box. Harbor's
    telemetry is off unless the operator's environment already names ``HARBOR_TELEMETRY``."""
    environment = dict(os.environ) | {"TYPER_STANDARD_TRACEBACK": "1"}
    environment.setdefault("HARBOR_TELEMETRY", "0")
    return environment


#: The characters of each stream that ``failure_output`` keeps.
FAILURE_OUTPUT_CHARS = 500


def failure_output(stdout: str, stderr: str) -> str:
    """The end of the output of a ``harbor run`` that exited nonzero, for an error message.

    The value is the last ``FAILURE_OUTPUT_CHARS`` characters of ``stderr``, without the white space at its ends,
    then ``" | stdout: "`` and those of ``stdout``. A stream that is empty after the strip is left out, with its
    separator. Harbor 0.30 writes its own errors, such as an environment option that the class does not declare, to
    stdout and exits 1 with an empty stderr, so a caller captures both streams.
    """
    error = stderr.rstrip()[-FAILURE_OUTPUT_CHARS:].lstrip()
    output = stdout.rstrip()[-FAILURE_OUTPUT_CHARS:].lstrip()
    parts = [error] if error else []
    if output:
        parts.append("stdout: " + output)
    return " | ".join(parts)
