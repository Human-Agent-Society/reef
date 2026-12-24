"""The source records of a Harbor task that the generation service built.

The service knows a session by its folder in the source of its run. So a published task names these folders in
``metadata.reef.source_agent_record_ids`` of its ``task.toml``. The task that Reef keeps names the records.
"""

import base64
import hashlib
import json
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tomli_w


def name_source_records(directory: Path, records: Mapping[str, Sequence[str]]) -> None:
    """Name in the task ``directory`` the records of its sessions, in place of their source folders.

    ``records`` maps each source folder of the task's run to the IDs of its records. A name that is no folder of the run
    is dropped. The digest in ``metadata.reef`` covers the names, so it changes too. A task without this table names no
    source, and one whose ``task.toml`` is not TOML is refused by Reef: both stay as they are."""
    path = directory / "task.toml"
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    metadata = document.get("metadata")
    table = metadata.get("reef") if isinstance(metadata, dict) else None
    if not isinstance(metadata, dict) or not isinstance(table, dict):
        return
    named = table.get("source_agent_record_ids")
    folders = [name for name in named if isinstance(name, str)] if isinstance(named, list) else []
    ids = list(dict.fromkeys(record for folder in folders for record in records.get(folder, ())))
    own = {key: value for key, value in metadata.items() if key != "reef"}
    config = {key: value for key, value in document.items() if key not in ("version", "metadata")}
    reef = {"digest": task_digest(directory, config, own, ids), "source_agent_record_ids": ids}
    path.write_bytes(tomli_w.dumps({**document, "metadata": {**own, "reef": reef}}).encode())


def task_digest(directory: Path, config: Mapping[str, Any], metadata: Mapping[str, Any], ids: Sequence[str]) -> str:
    """The digest of the task ``directory`` as Reef computes it (``HarborTask.digest``): of its name, its files without
    ``task.toml``, its ``config``, its own ``metadata`` and the ``ids`` of its source records."""
    files: dict[str, Any] = {}
    for file in directory.rglob("*"):
        name = file.relative_to(directory).as_posix()
        if file.is_file() and name != "task.toml":
            data = file.read_bytes()
            try:
                files[name] = data.decode("utf-8")
            except UnicodeDecodeError:
                files[name] = {"base64": base64.b64encode(data).decode()}
    task = {"name": directory.name, "files": files, "config": config, "metadata": metadata}
    # Reef's own tasks hold no TOML date. A digest of one that does matches nothing, as before.
    text = json.dumps({**task, "source_agent_record_ids": ids}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()
