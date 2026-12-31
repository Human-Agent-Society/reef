"""The task_check command of Claude Code, which runs it with its Bash tool as ``python3 "$REEF_DESIGNER_CHECK"``.

It needs only the Python standard library and holds no credential. It writes the task in ``./task/`` as a request file
below ``REEF_DESIGNER_CHECKS``, ``1.request.json`` for the first check, and a round of the recipe writes the answer
``1.json`` below ``REEF_DESIGNER_ANSWERS``, where the agent cannot write. A check outlasts one Bash call, so the command
stops waiting before that call's own limit and prints ``state: running``; ``--wait CHECK_ID`` then waits for that check
again, also after it ended.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path

POLL_SECONDS = 1.0
# Below the Bash tool's 600 s limit (BASH_MAX_TIMEOUT_MS), so the call ends with an answer, not a timeout.
WAIT_SECONDS = 540.0
#: The agent finishes with the best task that it has once this much of its time is left.
FINISH_SECONDS = 420
#: The most bytes of the files of a task, and of the task as JSON, which a round reads.
TASK_BYTES = 8_000_000
FINISH_TEXT = "Finish now: leave the best task you have in ./task and stop; no more checks."


def task_document(task: Path) -> dict[str, object]:
    """The task in the directory ``task``: its instruction, the files of its environment, tests and solution, and its
    hint. A link is followed inside the workspace, the directory of ``task``. The recipe refuses a document that misses
    something. A task that is too large, that links to another place, such as ``/proc``, or that cannot be read is
    ``{"error": <why>}``."""
    files = {
        path: path.relative_to(task).as_posix()
        for name in ("instruction.md", "hint.txt", "environment", "tests", "solution")
        for path in (task / name, *sorted((task / name).rglob("*")))
        if path.is_file()
    }
    try:
        # The task itself can be a link, so its parent as named is the workspace.
        workspace = task.absolute().parent.resolve()
        outside = [name for path, name in files.items() if not path.resolve().is_relative_to(workspace)]
        if outside:
            return {"error": f"the task links to a file outside of the workspace: {outside[0]!r}"}
        if sum(path.stat().st_size for path in files) > TASK_BYTES:
            return {"error": f"the task has more than {TASK_BYTES} bytes"}
        texts = {name: path.read_text(encoding="utf-8", errors="replace") for path, name in files.items()}
    except OSError as error:
        return {"error": f"the task cannot be read: {error}"}
    document: dict[str, object] = {"instruction": texts.pop("instruction.md", "")}
    if "hint.txt" in texts:
        document["hint"] = texts.pop("hint.txt")
    for label in ("environment", "tests", "solution"):
        document[label] = {
            name.partition("/")[2]: text for name, text in texts.items() if name.startswith(f"{label}/")
        }
    if len(json.dumps(document)) > TASK_BYTES:
        return {"error": f"the task has more than {TASK_BYTES} bytes as JSON"}
    return document


def write_whole(path: Path, value: object) -> None:
    """Write ``value`` as the JSON file ``path``, which a reader sees with all its text or not at all."""
    part = path.with_name(f"{path.name}.part")
    part.write_text(json.dumps(value), encoding="utf-8")
    part.replace(path)


def next_check(answers: Path) -> int:
    """The number of the check that a round answers next: one more than the answers that there are."""
    return 1 + sum(1 for _ in answers.glob("*.json"))


def main(arguments: list[str], environ: Mapping[str, str]) -> int:
    """Ask for a check, or with ``--wait`` take one that was asked for, and print its result once it ends, then the
    agent's time that is left. The time stands still while a check runs. Returns 1 for a check that does not exist."""
    parser = argparse.ArgumentParser(description="Check ./task: the oracle and nop trials of the task.")
    parser.add_argument("--wait", type=int, metavar="CHECK_ID", help="wait for this check instead of starting one")
    options = parser.parse_args(arguments)
    checks, answers = Path(environ["REEF_DESIGNER_CHECKS"]), Path(environ["REEF_DESIGNER_ANSWERS"])
    check_id = options.wait or next_check(answers)
    if options.wait is None and not (checks / f"{check_id}.request.json").exists():
        write_whole(checks / f"{check_id}.request.json", task_document(Path("task")))
    if not (checks / f"{check_id}.request.json").exists():
        print("--wait must name a check that this run started")
        return 1
    answer = answers / f"{check_id}.json"
    deadline = time.monotonic() + WAIT_SECONDS
    while not answer.exists() and time.monotonic() < deadline:
        time.sleep(POLL_SECONDS)
    if answer.exists():
        print(json.dumps(json.loads(answer.read_text(encoding="utf-8")), indent=2))
    else:
        print(f"state: running\ncheck_id: {check_id}")
        print(f'The check still runs. Run `python3 "$REEF_DESIGNER_CHECK" --wait {check_id}` to wait for its result.')
    left = int(json.loads(Path(environ["REEF_DESIGNER_CLOCK"]).read_text(encoding="utf-8")))
    print(f"Remaining time: {left} seconds.")
    if left <= FINISH_SECONDS:
        print(FINISH_TEXT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], os.environ))
