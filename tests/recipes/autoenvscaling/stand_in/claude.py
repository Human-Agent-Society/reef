"""A stand-in of Claude Code: it runs the ``agent.py`` beside it, a script of the test, then prints its result as
``claude -p --output-format json`` does. The script writes tasks (``write_task``) and checks them (``check``)."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
TASK = Path("task")
WISH = Path("../inputs/variant.md").read_text(encoding="utf-8")
RESULT = {"type": "result", "subtype": "success", "is_error": False, "result": "Done.", "num_turns": 3}


def write_task(port: int, **changes: str) -> None:
    """The task of ``document.json`` with ``port`` in it. ``changes`` maps a part, such as ``instruction``, to a text
    that goes after it."""
    document = json.loads((HERE / "document.json").read_text().replace("8471", str(port)))
    files = {"instruction.md": document["instruction"] + changes.get("instruction", ""), "hint.txt": document["hint"]}
    for label in ("environment", "tests", "solution"):
        files.update({f"{label}/{name}": text for name, text in document[label].items()})
    for name, text in files.items():
        (TASK / name).parent.mkdir(parents=True, exist_ok=True)
        (TASK / name).write_text(text)


def check(*arguments: str) -> str:
    command = [sys.executable, os.environ["REEF_DESIGNER_CHECK"], *arguments]
    printed = subprocess.run(command, capture_output=True, text=True, check=False).stdout
    with (HERE / "checks.txt").open("a") as checks:
        checks.write(printed)
    return printed


def wait_for(name: str) -> None:
    """Wait until the test makes the file ``name``."""
    while not (HERE / name).exists():
        time.sleep(0.02)


(Path("..") / "seen.json").write_text(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ)}))
exec(compile((HERE / "agent.py").read_text(), "agent.py", "exec"))
print(json.dumps(RESULT))
