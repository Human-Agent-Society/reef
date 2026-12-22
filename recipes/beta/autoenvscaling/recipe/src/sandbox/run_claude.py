"""Runs Claude Code in its sandbox until it ends or its time is up, then writes ``end.json``.

A round starts it in the background and does not wait. The directory above ``tools/`` holds the run: ``run.json`` with
the command line, the environment and the time limits, ``workspace/`` with the task, and ``checks/`` with the checks
that the agent asked for. The key of Claude Code is only in the environment of this process, which hands it on.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from task_check import is_waiting, task_document, write_whole

POLL_SECONDS = 1.0
#: The seconds between the signal that asks Claude Code to stop and the one that kills it.
STOP_SECONDS = 30
#: The most characters of an output that ``end.json`` keeps, from its end. The result is the last line.
OUTPUT_CHARACTERS = 100_000


def main(root: Path) -> None:
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    checks, outputs = root / "checks", (root / "stdout.txt", root / "stderr.txt")
    with outputs[0].open("wb") as stdout, outputs[1].open("wb") as stderr:
        process = subprocess.Popen(
            run["argv"],
            cwd=root / "workspace",
            env={run["token_variable"]: os.environ[run["token_variable"]], **run["env"]},
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        started = seen = time.monotonic()
        used, is_timeout = 0.0, False
        while process.poll() is None:
            now = time.monotonic()
            # The agent does not pay for the time that it waits for a check.
            used, seen = used if is_waiting(checks) else used + now - seen, now
            write_whole(root / "seconds-left.json", max(0, int(run["agent_seconds"] - used)))
            if used >= run["agent_seconds"] or now - started >= run["total_seconds"]:
                is_timeout = True
                stop(process)
                break
            time.sleep(POLL_SECONDS)
    end = {name.stem: name.read_bytes().decode(errors="replace")[-OUTPUT_CHARACTERS:] for name in outputs}
    task = task_document(root / "workspace" / "task")
    write_whole(root / "end.json", {**end, "exit_code": process.returncode, "is_timeout": is_timeout, "task": task})


def stop(process: subprocess.Popen[bytes]) -> None:
    """End ``process`` and everything that it started."""
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(STOP_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
