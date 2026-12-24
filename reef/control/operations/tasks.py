"""Transport-independent handling of Harbor task archives and of a scenario's task listing.

A client creates task items from a gzip-compressed tar archive whose top-level entries are Harbor task
directories, one for each task, named by the task (``reef.control.operations.data``). ``unpack_task_archive`` unpacks and
checks such an archive. ``list_imported_tasks`` lists the tasks that a scenario uses. No aiohttp types appear
here. ``reef.control.api.routes.tasks`` adapts the listing to HTTP.
"""

from __future__ import annotations

import gzip
import io
import tarfile
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.core.errors import ScenarioNotFoundError
from reef.core.tasks.harbor import TASK_NAME_PATTERN
from reef.storage.data.local_tasks import task_limit_errors
from reef.storage.data.tasks import TaskStoreReads, check_task_store_name
from reef.storage.scenario.record_items import scenario_records_named

#: The most tasks in one upload.
MAX_TASKS_PER_UPLOAD = 1000
#: The default of ``data.max_task_archive_bytes``: the most bytes of the body of a task archive upload. The route
#: streams the body to a local file, so the limit bounds disk use, not memory.
DEFAULT_MAX_TASK_ARCHIVE_BYTES = 512 * 1024 * 1024
#: The most bytes that the files of one archive unpack to. A small gzip body can unpack to far more than its size,
#: and the route unpacks the whole archive to local disk. A larger task uses the reference form.
MAX_ARCHIVE_UNPACKED_BYTES = 8 * 1024**3


class LimitedGzipFile(gzip.GzipFile):
    """The unpacked stream of a gzip file, of which no byte after the first ``max_bytes`` is read.

    Values: ``path`` is a local file, and ``max_bytes`` an int from 0. ``read`` and ``seek`` are those of ``GzipFile``
    for an end within ``max_bytes``, and raise ``ValueError`` before they unpack anything for a later end. A read names
    its number of bytes. Purpose: ``unpack_task_archive`` gives it to ``tarfile``, which reads the headers of an
    archive into memory. A small gzip file can unpack to far more than its size.
    """

    def __init__(self, path: Path, max_bytes: int) -> None:
        super().__init__(path, "rb")
        self.max_bytes = max_bytes

    def check_end(self, end: int) -> None:
        if end > self.max_bytes:
            raise ValueError(
                f"the archive unpacks to more than {self.max_bytes} bytes; "
                "create larger tasks by reference to the task file store"
            )

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            raise io.UnsupportedOperation("a limited stream is read by a number of bytes")
        self.check_end(self.tell() + size)
        return super().read(size)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = super().seek(0, io.SEEK_CUR) if whence == io.SEEK_CUR else 0
        self.check_end(start + offset)
        return super().seek(offset, whence)


def unpack_task_archive(archive: Path, target: Path, *, max_unpacked_bytes: int | None = None) -> tuple[Path, ...]:
    """Unpack the tar.gz file ``archive`` into ``target`` and return its top-level task directories, in name order.

    Every entry is a regular file or a directory under a top-level directory whose name is a task name
    (``TASK_NAME_PATTERN``); a top-level file, a link, a device, an absolute path, a ``..`` component or another
    top-level name is refused with ``ValueError``, as is an archive of no task or of more than
    ``MAX_TASKS_PER_UPLOAD`` tasks, one that unpacks to more than ``max_unpacked_bytes``
    (``MAX_ARCHIVE_UNPACKED_BYTES`` without it), and a task that
    breaks a limit of ``reef.storage.data.local_tasks.task_limit_errors``.
    Nothing is unpacked then.
    """
    limit = MAX_ARCHIVE_UNPACKED_BYTES if max_unpacked_bytes is None else max_unpacked_bytes
    try:
        with LimitedGzipFile(archive, limit) as unpacked, tarfile.open(fileobj=unpacked, mode="r:") as tar:
            members = tar.getmembers()
            tasks: dict[str, list[tuple[str, int | None]]] = {}
            for member in members:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] in ("", "."):
                    raise ValueError(
                        f"the archive entry {member.name!r} is not a relative path under a task directory"
                    )
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"the archive entry {member.name!r} is not a file or a directory")
                if len(path.parts) == 1 and not member.isdir():
                    raise ValueError(f"the archive entry {member.name!r} is a file outside a task directory")
                entries = tasks.setdefault(path.parts[0], [])
                if len(path.parts) > 1:
                    entries.append(("/".join(path.parts[1:]), member.size if member.isfile() else None))
            if not tasks:
                raise ValueError("the archive holds no task")
            for name in sorted(tasks):
                if not TASK_NAME_PATTERN.fullmatch(name):
                    raise ValueError(f"{name!r} is not a task name: it must match {TASK_NAME_PATTERN.pattern}")
            if len(tasks) > MAX_TASKS_PER_UPLOAD:
                raise ValueError(f"an upload holds at most {MAX_TASKS_PER_UPLOAD} tasks")
            # A sparse file takes less of the stream than of the disk.
            unpacked.check_end(sum(member.size for member in members if member.isfile()))
            for name, entries in sorted(tasks.items()):
                errors = task_limit_errors(entries)
                if errors:
                    raise ValueError(f"task {name!r} breaks a limit: " + " ".join(error.message for error in errors))
            tar.extractall(target, filter="data")
    except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
        raise ValueError(f"the body is not a gzip-compressed tar archive: {exc}") from exc
    return tuple(target / name for name in sorted(tasks))


def list_imported_tasks(dispatcher: Dispatcher, scenario: str) -> dict[str, Any]:
    """The scenario's uses of imported tasks in the order that they began: ``{scenario, tasks: [{name, split,
    benchmark, files_digest, trained}]}``.

    ``benchmark`` is the held benchmark that gives the use, or null for the task's own mark; a task that the scenario
    uses more than once is listed once for each use (RFC #1420). ``trained`` is whether a committed job of any
    trainer of the scenario trained the task. The listing reads no task files.
    """
    return {
        "scenario": scenario,
        "tasks": [
            {
                "name": task.sample_id,
                "split": task.split,
                "benchmark": task.held_set,
                "files_digest": task.digest,
                "trained": bool(task.train_counts),
            }
            for task in dispatcher.records.listed_imported_tasks(scenario)
        ],
    }


@contextmanager
def opened_task_store(dispatcher: Dispatcher, scenario: str, name: str) -> Iterator[TaskStoreReads]:
    """The task store ``name`` of ``scenario``, read from a session of the scenario's storage that closes when the
    block ends; the scenario is not loaded. Raise ``ScenarioNotFoundError`` for an unknown scenario, and
    ``ValueError`` for an empty ``name``."""
    if not name:
        raise ValueError("name the task store, such as generated-tasks")
    check_task_store_name(name)
    if not dispatcher.scenarios.has(scenario):
        raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
    session = dispatcher.storage.open(scenario)
    try:
        yield session.tasks.open(name)
    finally:
        session.close()


def read_task_store(dispatcher: Dispatcher, scenario: str, name: str) -> dict[str, Any]:
    """The generations and published tasks of the task store ``name`` of ``scenario``: ``{scenario, store,
    generations, tasks}``. A generation is ``GenerationState.to_json``, in generation order; a task is
    ``StoredTask.to_json``, in publication order. A store that holds nothing yet is empty."""
    with opened_task_store(dispatcher, scenario, name) as store:
        return {
            "scenario": scenario,
            "store": name,
            "generations": [state.to_json() for state in store.generations()],
            "tasks": [task.to_json() for task in store.tasks()],
        }


def read_task_store_documents(
    dispatcher: Dispatcher, scenario: str, name: str, *, state: bool, prefix: str = ""
) -> dict[str, Any]:
    """The documents of the task store ``name`` of ``scenario`` whose keys start with ``prefix``, in increasing key
    order: ``{scenario, store, documents}``, ``documents`` mapping each key to its text. ``state`` reads the state
    documents (``S``) instead of the documents (``D``)."""
    with opened_task_store(dispatcher, scenario, name) as store:
        if state:
            found = {key: store.state_document(key) for key in store.state_document_keys(prefix=prefix)}
        else:
            found = {key: document for key, document in store.documents().items() if key.startswith(prefix)}
        documents = {key: found[key] for key in sorted(found) if found[key] is not None}
        return {"scenario": scenario, "store": name, "documents": documents}


#: The most record IDs that one read of ``read_trainer_records`` names.
MAX_RECORD_READS = 100


def read_trainer_records(dispatcher: Dispatcher, scenario: str, record_ids: Sequence[str]) -> dict[str, Any]:
    """The records ``record_ids`` of ``scenario`` as its trainers read them again (``scenario_records_named``): a
    record of the scenario, else a record item of another scenario that it uses. ``{scenario, records}``, each record
    as ``AgentRecord.to_json``, in the order of ``record_ids``, without the IDs that the scenario no longer holds. It
    reads from a session of the scenario's storage and does not load the scenario. Raise ``ScenarioNotFoundError``
    for an unknown scenario, and ``ValueError`` for no ID or more than ``MAX_RECORD_READS``."""
    if not record_ids or len(record_ids) > MAX_RECORD_READS:
        raise ValueError(f"name 1 to {MAX_RECORD_READS} record IDs")
    if not dispatcher.scenarios.has(scenario):
        raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
    session = dispatcher.storage.open(scenario)
    try:
        samples = dispatcher.storage.sample_store(scenario, session)
        ids = list(dict.fromkeys(record_ids))
        found = (
            session.records.read_many(scenario, ids)
            if samples is None
            else scenario_records_named(session.records, samples.data, samples.owner, scenario, ids)
        )
        return {
            "scenario": scenario,
            "records": [found[record_id].to_json() for record_id in ids if record_id in found],
        }
    finally:
        session.close()
