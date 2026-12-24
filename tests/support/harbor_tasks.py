"""A Harbor task document for tests, a task made from it, and packed tasks."""

from __future__ import annotations

import base64
import gzip
import io
import json
import tarfile
from pathlib import Path

from reef.core.tasks.harbor import HarborTask, write_harbor_task

DOCUMENT = {
    "instruction": (
        "A service on this machine writes the port it listens on under /var/run. Find that file and write the "
        "port number, and nothing else, to /workspace/port.txt."
    ),
    "environment": {
        "Dockerfile": "FROM python:3.12-slim\nRUN apt-get update && apt-get install -y tmux && echo 8471 > /var/run/app.port\nWORKDIR /workspace\n"
    },
    "tests": {
        "test.sh": '#!/bin/sh\nmkdir -p /logs/verifier\ntest "$(cat /workspace/port.txt)" = 8471 && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n'
    },
    "solution": {"solve.sh": "#!/bin/sh\ncat /var/run/app.port > /workspace/port.txt\n"},
    "hint": "Look under /var/run for what the service left behind.",
}


def task_for(name: str, record_id: str, port: int, *, skill: str | None = None, hint: bool = True) -> HarborTask:
    """A valid Harbor task; ``port`` makes its content, and so its digest, distinct."""
    document = json.loads(json.dumps(DOCUMENT).replace("8471", str(port)))
    solution = dict(document["solution"])
    if hint:
        solution["hint.txt"] = document["hint"] + "\n"
    parts = name.split("-")
    metadata: dict[str, object] = (
        {"generation": int(parts[1]), "index": int(parts[2]), "step": 0}
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit()
        else {}
    )
    if skill is not None:
        metadata["skill"] = skill
    files = {"instruction.md": document["instruction"] + "\n"}
    for directory, tree in (
        ("tests", document["tests"]),
        ("environment", document["environment"]),
        ("solution", solution),
    ):
        files.update({f"{directory}/{path}": text for path, text in tree.items()})
    return HarborTask(
        name=name,
        files=files,
        metadata=metadata,
        source_agent_record_ids=(record_id,),
    )


def packed(root: Path, *names: str, port: int = 9000, mtime: int = 0, **files: str) -> str:
    """The base64 tar.gz of one Harbor task for each name, packed at ``mtime``; ``files`` maps a path of the archive to
    more text."""
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buffer, mode="wb", mtime=mtime) as unpacked,
        tarfile.open(fileobj=unpacked, mode="w") as tar,
    ):

        def stamped(info: tarfile.TarInfo) -> tarfile.TarInfo:
            info.mtime = mtime
            return info

        for name in names:
            tar.add(write_harbor_task(task_for(name, "record-1", port), root / str(port)), name, filter=stamped)
        for path, text in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    return base64.b64encode(buffer.getvalue()).decode()
