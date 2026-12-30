"""Runs Claude Code in its sandbox until it ends or its time is up, then writes ``end.json``.

A round starts it in the background and waits only for the file ``started``. The directory above ``tools/`` holds the
run: ``run.json`` with the command line, the environment and the time limits, ``workspace/`` with the task, ``checks/``
with the checks that the agent asked for, and ``answers/`` with the results. The agent writes to ``workspace/`` and
``checks/`` alone. The key of Claude Code is only in the environment of this process, which hands it on.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from task_check import next_check, task_document, write_whole

POLL_SECONDS = 1.0
#: The seconds between the signal that asks Claude Code to stop and the one that kills it.
STOP_SECONDS = 30
#: The most seconds that one check stops the agent's time.
CHECK_SECONDS = 3600
#: The most bytes of an output that ``end.json`` keeps, from its end. The result is the last line.
OUTPUT_BYTES = 100_000


def main(root: Path) -> None:
    """Run Claude Code once. A second start of the same run finds ``owner/`` and does nothing. An error of this script
    ends Claude Code too, and ``end.json`` then has ``error``."""
    try:
        (root / "owner").mkdir()
    except FileExistsError:
        return
    process = None
    try:
        run = json.loads((root / "run.json").read_text(encoding="utf-8"))
        with (root / "stdout.txt").open("wb") as stdout, (root / "stderr.txt").open("wb") as stderr:
            process = subprocess.Popen(
                run["argv"],
                cwd=root / "workspace",
                env={run["token_variable"]: os.environ[run["token_variable"]], **run["env"]},
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            (root / "started").touch()
            is_timeout = wait(process, root, run["agent_seconds"], run["total_seconds"])
        end = {name: tail(root / f"{name}.txt") for name in ("stdout", "stderr")}
        end.update(exit_code=process.returncode, is_timeout=is_timeout)
        end["task"] = task_document(root / "workspace" / "task")
    except Exception as error:
        if process is not None:
            stop(process)
        end = {"error": f"{type(error).__name__}: {error}", "task": {}}
    write_whole(root / "end.json", end)


def wait(process: subprocess.Popen[bytes], root: Path, agent_seconds: float, total_seconds: float) -> bool:
    """Wait until ``process`` ends, or stop it when its time is up: ``agent_seconds`` without the time that a check runs,
    or ``total_seconds``. Return whether its time was up."""
    started = seen = time.monotonic()
    used, waited, waited_for = 0.0, 0.0, 0
    while process.poll() is None:
        now = time.monotonic()
        check, seconds, seen = next_check(root / "answers"), now - seen, now
        if check != waited_for:
            waited, waited_for = 0.0, check
        # The agent writes the requests. So only the next one stops its time, and not for ever.
        if (root / "checks" / f"{check}.request.json").exists() and waited < CHECK_SECONDS:
            waited += seconds
        else:
            used += seconds
        write_whole(root / "seconds-left.json", max(0, int(agent_seconds - used)))
        if used >= agent_seconds or now - started >= total_seconds:
            stop(process)
            return True
        time.sleep(POLL_SECONDS)
    return False


def tail(path: Path) -> str:
    with path.open("rb") as output:
        output.seek(max(0, path.stat().st_size - OUTPUT_BYTES))
        return output.read().decode(errors="replace")


def stop(process: subprocess.Popen[bytes]) -> None:
    """End ``process`` and everything that it started, unless it ended already."""
    for sent in (signal.SIGTERM, signal.SIGKILL):
        if process.poll() is None:
            os.killpg(process.pid, sent)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(STOP_SECONDS)


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
