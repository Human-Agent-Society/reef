"""Transport-independent task-item creation, replacement, and directory validation (RFC #1028).

Shared item helpers and scenario-use checks live in ``reef.control.operations.data``.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harbor.models.task.task import Task as HarborTaskLoader

from reef.control.data_access import DataAccess
from reef.control.operations.data import check_uses, item_json, new_use, sync_touched, using_scenarios
from reef.control.operations.tasks import MAX_TASKS_PER_UPLOAD, unpack_task_archive
from reef.core.tasks.harbor import TASK_NAME_PATTERN
from reef.core.work.data import check_owner, check_set_instances
from reef.storage.data.item_kinds import TaskFilesReference
from reef.storage.data.items import NewItem
from reef.storage.data.metadata import check_scenarios, check_set_names
from reef.storage.data.sets import check_expected_instances


def create_task_items(
    data: DataAccess,
    owner: str,
    archive: Path,
    metadata: Mapping[str, Any],
    *,
    set_instances: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Create a task item for each Harbor task of the tar.gz ``archive``, each with ``metadata``; return them.
    ``set_instances`` is as in ``store_task_items``.

    Raise ``ValueError`` for an archive that ``unpack_task_archive`` refuses, and as ``create_task_directories``.
    """
    with tempfile.TemporaryDirectory(prefix="reef-task-items-") as work:
        directories = unpack_task_archive(archive, Path(work))
        return create_task_directories(data, owner, directories, metadata, set_instances=set_instances)


def create_task_references(data: DataAccess, owner: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """Create task items by reference from ``{"tasks": [{"name", "digest"}], "metadata": {...}, "set_instances":
    {...}}``; return them.

    The client wrote each task directory, named ``name``, into the owner's partition of the task file store itself.
    Each item gets the directory's ``digest`` (``TaskFilesReference``), and the store copies no file. ``metadata``
    is optional and is as in ``create_task_directories``. ``set_instances`` is optional and is as in
    ``store_task_items``. Harbor's task loader does not read the directories: the client that wrote the files
    checked them. The response is ``{owner, items, synced}``, in name order, as for an archive.

    Raise ``ValueError`` for a body of another form, for 0 or more than ``MAX_TASKS_PER_UPLOAD`` tasks, for a name
    that is not a task name or a digest that is not a files digest, and as ``store_task_items``. Raise
    ``TaskFilesNotFoundError`` for a task that the owner's partition does not hold. Nothing is stored then.
    """
    tasks = body.get("tasks")
    if not body.keys() <= {"tasks", "metadata", "set_instances"} or not isinstance(tasks, list):
        raise ValueError(
            "the body holds 'tasks', an array of {name, digest} objects, and optionally 'metadata' and 'set_instances'"
        )
    if not 1 <= len(tasks) <= MAX_TASKS_PER_UPLOAD:
        raise ValueError(f"a create by reference holds 1 to {MAX_TASKS_PER_UPLOAD} tasks")
    references: list[tuple[str, TaskFilesReference]] = []
    for task in tasks:
        if not isinstance(task, Mapping) or task.keys() != {"name", "digest"}:
            raise ValueError("each task holds only 'name' and 'digest'")
        name = task["name"]
        if not isinstance(name, str) or not TASK_NAME_PATTERN.fullmatch(name):
            raise ValueError(f"{name!r} is not a task name: it must match {TASK_NAME_PATTERN.pattern}")
        try:
            references.append((name, TaskFilesReference(task["digest"])))
        except ValueError as exc:
            raise ValueError(f"task {name!r}: {exc}") from exc
    # A key with null is refused: only a missing key checks nothing.
    set_instances = check_set_instances(body["set_instances"]) if "set_instances" in body else None
    return store_task_items(data, owner, sorted(references), body.get("metadata", {}), set_instances=set_instances)


def replace_task_item(
    data: DataAccess, owner: str, item_id: str, archive: Path, *, expected_digest: str | None = None
) -> dict[str, Any]:
    """Replace the files of the task item ``item_id`` of ``owner`` with the one task directory of the tar.gz
    ``archive``, then sync the scenarios that use it; return ``{owner, item, synced}``, without content.

    Each evaluation attempt reads the item's current files, so a retry and a new evaluation run the new ones.
    ``ItemNotFoundError`` for an unknown item; ``ValueError`` for an archive of no task or of several, for a directory
    that is not named ``item_id`` or that Harbor cannot load, and for an item of another kind. Nothing changes then.
    ``expected_digest`` is as in ``replace_task_files``.
    """
    with tempfile.TemporaryDirectory(prefix="reef-task-replace-") as work:
        directories = unpack_task_archive(archive, Path(work))
        if len(directories) != 1:
            raise ValueError(f"a task replace holds one task directory, not {len(directories)}")
        (directory,) = directories
        check_task_directories(directories)
        return replace_task_files(data, owner, item_id, directory, expected_digest=expected_digest)


def replace_task_reference(
    data: DataAccess, owner: str, item_id: str, body: Mapping[str, Any], *, expected_digest: str | None = None
) -> dict[str, Any]:
    """Replace the files of the task item ``item_id`` of ``owner`` by reference, from ``{"digest": ...}``; return
    ``{owner, item, synced}`` as ``replace_task_item`` does.

    The client wrote the new task directory, named ``item_id``, into the owner's partition of the task file store
    itself, and ``digest`` is its files digest. Harbor's task loader does not read it. ``ItemNotFoundError`` for an
    unknown item; ``TaskFilesNotFoundError`` for a directory that the partition does not hold; ``ValueError`` for a
    body of another form, a digest that is not a files digest, or an item of another kind. Nothing changes then.
    ``expected_digest`` is as in ``replace_task_files``.
    """
    if body.keys() != {"digest"}:
        raise ValueError("the body holds only 'digest', the files digest of the task directory")
    files = TaskFilesReference(body["digest"])
    return replace_task_files(data, owner, item_id, files, expected_digest=expected_digest)


def replace_task_files(
    data: DataAccess,
    owner: str,
    item_id: str,
    files: Path | TaskFilesReference,
    *,
    expected_digest: str | None = None,
) -> dict[str, Any]:
    """Give the task item ``item_id`` of ``owner`` the files ``files`` (``DataStore.replace_task``), then sync the
    scenarios that use it; return ``{owner, item, synced}``, without content.

    With ``expected_digest``, the digest that the caller read, an item that is absent or has other files raises
    ``ItemDigestConflictError``: nothing changes, and no scenario syncs."""
    store = data.require_store()
    # A store plugin whose replace_task lacks the keyword still serves a replace without a condition.
    if expected_digest is None:
        item = store.replace_task(owner, item_id, files)
    else:
        item = store.replace_task(owner, item_id, files, expected_digest=expected_digest)
    synced = sync_touched(data, owner, using_scenarios(store, owner, [item.metadata]))
    return {"owner": owner, "item": item_json(item, content=False), "synced": synced}


def check_task_directories(directories: Iterable[Path]) -> None:
    """Raise ``ValueError`` for a directory of ``directories`` that Harbor cannot load, naming it."""
    for directory in directories:
        try:
            HarborTaskLoader(directory)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{directory.name} is not a Harbor task: {exc}") from exc


def create_task_directories(
    data: DataAccess,
    owner: str,
    directories: Sequence[Path],
    metadata: Mapping[str, Any],
    *,
    set_instances: Mapping[str, Mapping[str, str]] | None = None,
    wait: bool = True,
) -> dict[str, Any]:
    """Create a task item for each Harbor task directory of ``directories``, named after it, each with ``metadata``;
    return ``{owner, items, synced}`` as ``create_items`` does. ``set_instances`` is as in ``store_task_items``.

    Raise ``ValueError`` for a directory that Harbor cannot load, and as ``store_task_items``; nothing is stored
    then.
    """
    check_task_directories(directories)
    tasks = [(directory.name, directory) for directory in directories]
    return store_task_items(data, owner, tasks, metadata, set_instances=set_instances, wait=wait)


def store_task_items(
    data: DataAccess,
    owner: str,
    tasks: Sequence[tuple[str, Path | TaskFilesReference]],
    metadata: Mapping[str, Any],
    *,
    set_instances: Mapping[str, Mapping[str, str]] | None = None,
    wait: bool = True,
) -> dict[str, Any]:
    """Create a task item for each ``(name, files)`` of ``tasks``, with the ID ``name``, the files ``files`` and
    ``metadata``; then sync the scenarios that use them. Return ``{owner, items, synced}`` as ``create_items`` does.

    ``metadata`` is the client's metadata for every task; its ``kind`` is ``task``. ``set_instances`` is None, or the
    instance ID that the client read for each of some benchmarks of ``metadata`` (``check_expected_instances``,
    RFC #2953): the store then stores the tasks only while each benchmark has that instance, else
    ``SetRevisionConflictError``. Raise ``ValueError`` for other metadata or ``set_instances``, for a scenario that
    cannot use the tasks (``check_uses``), and as ``DataStore.create``; nothing is stored then. ``wait`` is as in
    ``sync_touched``.
    """
    check_owner(owner)
    if not isinstance(metadata, Mapping) or metadata.get("kind", "task") != "task":
        raise ValueError("the metadata of task items is an object whose kind is task")
    if set_instances is None:
        expected = None
    else:
        # The sets of the metadata are checked before they are read; the store checks the rest of it.
        check_set_names({**metadata, "kind": "task"})
        expected = check_expected_instances(set_instances, [{**metadata, "kind": "task"}])
    scenarios = check_scenarios(metadata.get("scenarios", {}), "task")
    new_uses = {scenario: [new_use("task") for _ in tasks] for scenario in scenarios}
    check_uses(data, owner, new_uses)
    store = data.require_store()
    items = [NewItem(name, files, {**metadata, "kind": "task"}) for name, files in tasks]
    # A store plugin whose create lacks the keyword still serves a create without set_instances.
    if expected is None:
        stored = store.create(owner, items)
    else:
        stored = store.create(owner, items, expected_instance_ids=expected)
    used = using_scenarios(store, owner, [{**metadata, "kind": "task", "scenarios": scenarios}])
    synced = sync_touched(data, owner, used, wait=wait)
    return {"owner": owner, "items": [item_json(item, content=False) for item in stored], "synced": synced}
