"""The tasks and the results of Claude Code that the AutoEnvScaling tests use."""

from __future__ import annotations

import json
from pathlib import Path

from tests.support.task_service_stubs import DOCUMENT

from reef.core.tasks.harbor import HarborTask


def write_workspace_task(task_dir: Path, port: int) -> Path:
    """A task laid out file by file, the way the agent leaves it in ./task/."""
    document = json.loads(json.dumps(DOCUMENT).replace("8471", str(port)))
    files = {"instruction.md": document["instruction"], "hint.txt": document["hint"]}
    for label in ("environment", "tests", "solution"):
        files.update({f"{label}/{name}": text for name, text in document[label].items()})
    for name, text in files.items():
        (task_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (task_dir / name).write_text(text)
    return task_dir


def result_json(subtype: str = "success", is_error: bool = False, **fields: object) -> str:
    """What ``claude -p --output-format json`` prints at its end: a success carries its reply in ``result``, an
    error subtype its ``errors``."""
    document = {"type": "result", "subtype": subtype, "is_error": is_error, "num_turns": 3}
    return json.dumps({**({"result": "Done."} if subtype == "success" else {}), **document, **fields})


def seed_task(number: int) -> HarborTask:
    """A seed as the TMax converter writes one: its own image and fixture, and a solution that does nothing."""
    document = json.loads(json.dumps(DOCUMENT).replace("8471", str(9100 + number)))
    environment = {**document["environment"], "fixtures/data.txt": f"seed {number}\n"}
    return HarborTask(
        name=f"tmax-{number}",
        files={
            "instruction.md": document["instruction"],
            **{f"tests/{path}": text for path, text in document["tests"].items()},
            **{f"environment/{path}": text for path, text in environment.items()},
            "solution/solve.sh": "#!/bin/bash\nexit 0\n",
        },
        metadata={"tmax_task": f"TMax_{number}"},
    )
