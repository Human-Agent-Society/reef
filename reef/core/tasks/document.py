"""The JSON form of a Harbor task: the document of its digest, which a client also sends.

It reads plain fields, so a client needs no Harbor loader.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from copy import deepcopy

#: In ``HarborTask.document()``, a binary file is ``{BINARY_FILE_KEY: <its bytes, base64 encoded>}``.
BINARY_FILE_KEY = "base64"


def task_document(
    name: str,
    files: Mapping[str, str | bytes],
    config: Mapping[str, object],
    metadata: Mapping[str, object],
    source_agent_record_ids: tuple[str, ...],
) -> dict[str, object]:
    """Encode the fields of a task for its digest, including tagged binary files.

    The result shares no list or table with ``config`` or ``metadata``, so a change to it does not change the task."""
    return {
        "name": name,
        "files": {
            path: content if isinstance(content, str) else {BINARY_FILE_KEY: base64.b64encode(content).decode()}
            for path, content in files.items()
        },
        "config": deepcopy(dict(config)),
        "metadata": deepcopy(dict(metadata)),
        "source_agent_record_ids": list(source_agent_record_ids),
    }
