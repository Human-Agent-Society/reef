"""Uploads of Harbor tasks to the data routes of owner ``s``."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from urllib.parse import urlencode

from aiohttp.test_utils import TestClient

from reef.core.tasks.harbor import write_harbor_task
from reef.storage.data.item_kinds import task_partition
from tests.support.harbor_tasks import task_for
from tests.support.trajectory_uploads import TOKEN

AUTH = {"Authorization": f"Bearer {TOKEN}"}
GZIP = {**AUTH, "Content-Type": "application/gzip"}


def tasks_url(split: str | None = "train", scenario: str = "s", **metadata: object) -> str:
    """The task create route of owner ``s``, with the metadata that uses the tasks in ``split`` of ``scenario``."""
    if split is not None:
        metadata = {"scenarios": {scenario: split}, **metadata}
    return f"/reef/namespaces/s/data/tasks?{urlencode({'metadata': json.dumps(metadata)})}"


async def create_scenario(client: TestClient) -> None:
    response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
    assert response.status in (200, 201), await response.text()


def archive(root: Path, *names: str, port: int = 9000) -> bytes:
    """A tar.gz of one Harbor task directory for each name."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for offset, name in enumerate(names):
            tar.add(write_harbor_task(task_for(name, "record-1", port + offset), root / str(port)), arcname=name)
    return buffer.getvalue()


def stored_task(dispatcher, root: Path, name: str, port: int = 9000) -> str:
    """Write one Harbor task directory into the partition of owner ``s`` in the task file store, as a client that
    writes the store itself does; return its files digest."""
    directory = write_harbor_task(task_for(name, "record-1", port), root / f"stored-{port}")
    return dispatcher.data.store.task_files.write(task_partition("s"), directory)
