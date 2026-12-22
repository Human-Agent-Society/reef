"""The tasks of a recipe round (RFC #2370 §5): ``src`` stores the Harbor tasks that it made, and both scripts read the
tasks of a benchmark.

``register_tasks`` writes a benchmark of the scenario's owner, which ``train`` takes as ``{"benchmark": <set>}``: of
new task items, or of task items that exist. The scenario holds it in a split only when the request names one: until
then no training and no evaluation of the scenario reads its tasks. ``list_tasks`` and ``task_archive`` read the
tasks that a script can reach: those that the scenario uses, and those that its run made.

The key, the plan and the fingerprint are those of ``register_set`` (``reef.control.operations.recipe_actions``).
"""

from __future__ import annotations

import base64
import hashlib
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.operations.collections import checked_hold, hold_set
from reef.control.operations.data import DataAccess, check_task_directories
from reef.control.operations.data_transfer import item_archive
from reef.control.operations.recipe_actions import ActionConflictError, action_key, permitted_run
from reef.control.operations.recipe_rounds import open_round, scenario_rounds
from reef.control.operations.tasks import MAX_TASKS_PER_UPLOAD, unpack_task_archive
from reef.control.recipe.round_store import TaskSetPlan, fingerprint_of
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.storage.data.items import ItemNotFoundError, NewItem, StoredItem
from reef.storage.data.local_tasks import files_digest
from reef.storage.data.sets import SetNotFoundError, StoredSet, check_set_attributes

#: The most bytes of the tar.gz of one ``register_tasks`` request, before its base64: the request body is in memory.
MAX_ROUND_ARCHIVE_BYTES = 32 * 1024 * 1024
#: The most bytes that this archive unpacks to.
MAX_ROUND_UNPACKED_BYTES = 256 * 1024 * 1024
#: The kind of the stored set that ``register_tasks`` writes.
BENCHMARK = "benchmark"
#: The metadata key of a task item that a run made: ``{scenario, run_id, key, name}``.
ROUND_KEY = "recipe_round"
#: The hexadecimal digits of a new task's ID before its name, and the most characters of the name after them. The ID
#: is a task name too (``TASK_NAME_PATTERN``): at most 100 characters.
ID_DIGEST_CHARACTERS = 24
ID_NAME_CHARACTERS = 75


@dataclass(frozen=True)
class TaskRequest:
    """A ``register_tasks`` request.

    Values: ``key`` is an action key (``action_key``), ``title`` a non-empty text, and ``split`` ``train``, ``eval`` or
    None. Exactly one of ``archive`` and ``item_ids`` is not None: ``archive`` is the bytes of a tar.gz of task
    directories, at most ``MAX_ROUND_ARCHIVE_BYTES``, and ``item_ids`` 1 to ``MAX_TASKS_PER_UPLOAD`` distinct item IDs,
    sorted. Purpose: ``register_tasks`` reads it from the request's body (``of``).
    """

    key: str
    title: str
    split: str | None
    archive: bytes | None
    item_ids: tuple[str, ...] | None

    @classmethod
    def of(cls, body: Mapping[str, JsonValue]) -> TaskRequest:
        """The request of ``body``; ``ValueError`` for another key or value, and HTTP 413 for a larger archive."""
        unknown = sorted(set(body) - {"key", "title", "split", "archive", "tasks"})
        if unknown:
            raise ValueError(f"register_tasks takes key, title, split, archive and tasks, not {unknown}")
        key = action_key(body.get("key"))
        title = key if body.get("title") is None else require_text(body.get("title"), "title")
        split, archive, tasks = body.get("split"), body.get("archive"), body.get("tasks")
        if split is not None and split not in ("train", "eval"):
            raise ValueError("split is train or eval, or left out")
        if (archive is None) == (tasks is None):
            raise ValueError("register_tasks takes an archive of new tasks or the item IDs of tasks, one of the two")
        return cls(
            key,
            title,
            None if split is None else str(split),
            None if archive is None else archive_bytes(archive),
            None if tasks is None else task_ids(tasks),
        )

    def fingerprint(self, names: Mapping[str, str]) -> str:
        """The fingerprint of the request, with ``names``: each task's name with the digest of its files, or its item
        ID. So two archives of the same files, packed at two times, are the same request."""
        source = "tasks" if self.archive is None else "archive"
        return fingerprint_of({"key": self.key, "title": self.title, "split": self.split, source: dict(names)})


def archive_bytes(value: JsonValue) -> bytes:
    """The bytes of the base64 text ``value``; ``ValueError`` for another value, HTTP 413 for more than
    ``MAX_ROUND_ARCHIVE_BYTES``."""
    if not isinstance(value, str):
        raise ValueError("archive is the base64 text of a tar.gz of task directories")
    try:
        archive = base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise ValueError(f"archive is not base64 text: {exc}") from exc
    if len(archive) > MAX_ROUND_ARCHIVE_BYTES:
        raise RequestStatusError(
            f"a tar.gz of tasks is at most {MAX_ROUND_ARCHIVE_BYTES} bytes: register the tasks in several requests",
            code="limit_exceeded",
            status=413,
            max_body_bytes=MAX_ROUND_ARCHIVE_BYTES,
        )
    return archive


def task_ids(value: JsonValue) -> tuple[str, ...]:
    """``value`` as the item IDs of a request, sorted: a benchmark has no order."""
    refusal = f"tasks lists 1 to {MAX_TASKS_PER_UPLOAD} distinct task item IDs"
    if not isinstance(value, list):
        raise ValueError(refusal)
    found = {item_id for item_id in value if isinstance(item_id, str) and item_id}
    if len(found) != len(value) or not 1 <= len(found) <= MAX_TASKS_PER_UPLOAD:
        raise ValueError(refusal)
    return tuple(sorted(found))


def round_task_id(credential: RoundCredential, key: str, name: str) -> str:
    """The item ID of the new task ``name`` that the run of ``credential`` registers with ``key``: a digest of the
    scenario, the run, the key and the name, then the name. Another scenario, run or key gives another ID, and a
    repeat of the request the same one."""
    made = canonical_json([credential.scenario, credential.run_id, key, name])
    return f"{hashlib.sha256(made.encode()).hexdigest()[:ID_DIGEST_CHARACTERS]}-{name[:ID_NAME_CHARACTERS]}"


def owner_data(dispatcher: Dispatcher, scenario: str) -> tuple[DataAccess, str]:
    """The data access of the deployment and the owner of ``scenario``, whose data store holds the tasks."""
    data = DataAccess.of(dispatcher)
    data.require_store()
    owner = dispatcher.settings.scenario_owner(scenario)
    if owner is None:
        raise ValueError(f"scenario {scenario!r} has no owner whose tasks it could use")
    return data, owner


def register_tasks(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Write the tasks that ``body`` gives as a benchmark of the scenario's owner; answer ``{set, tasks}``.

    ``body`` is ``{key, title?, split?, archive?, tasks?}`` (``TaskRequest``). ``archive`` makes a task item of each
    task directory (``unpack_task_archive``), with an ID of its own (``round_task_id``). ``tasks`` names task items
    that the script can reach (``reachable_tasks``), and the benchmark then has those items. With ``split``, the
    scenario holds the benchmark in it. ``set`` is the benchmark's name, and ``tasks`` maps the name of each task to its
    item ID: the name of its directory, or for a task that the request gives by its ID, that ID.

    The benchmark is the stored set of the source key ``recipe-round:<scenario>:<run_id>:<key>``. A request goes
    through four writes, each safe to send again:

    #. Its plan (``TaskSetPlan``), once the whole request is checked. A refused request writes nothing.
    #. The new items, or the membership of the existing ones, in one transaction.
    #. The scenario's hold, when the request has a split.
    #. The stored set, last.

    So a call with a key whose plan has another fingerprint is refused before it writes anything
    (``ActionConflictError``), a call whose set exists answers the plan's result, and any other call finishes what a
    stopped one left. The scenario's lock is held only for the round and the plan.
    """
    permitted_run(dispatcher, credential, "register_tasks")
    request = TaskRequest.of(body)
    if request.archive is None:
        names = {item_id: item_id for item_id in request.item_ids or ()}
        return write_task_set(dispatcher, credential, request, names, None)
    with tempfile.TemporaryDirectory(prefix="reef-round-tasks-") as work:
        archive, unpacked = Path(work) / "tasks.tar.gz", Path(work) / "tasks"
        archive.write_bytes(request.archive)
        directories = unpack_task_archive(archive, unpacked, max_unpacked_bytes=MAX_ROUND_UNPACKED_BYTES)
        check_task_directories(directories)
        digests = {directory.name: files_digest(directory) for directory in directories}
        # A task item's directory has the item's ID as its name.
        items = unpacked.parent / "items"
        items.mkdir()
        renamed = {
            directory.name: directory.rename(items / round_task_id(credential, request.key, directory.name))
            for directory in directories
        }
        return write_task_set(dispatcher, credential, request, digests, renamed)


def write_task_set(
    dispatcher: Dispatcher,
    credential: RoundCredential,
    request: TaskRequest,
    names: Mapping[str, str],
    directories: Mapping[str, Path] | None,
) -> dict[str, JsonValue]:
    """The four writes of ``register_tasks``. ``names`` is what the fingerprint has of each task
    (``TaskRequest.fingerprint``); ``directories`` is the directory of each new task by its name, itself named by its
    item ID, or None for a request that names existing items."""
    scenario, run_id, key = credential.scenario, credential.run_id, request.key
    data, owner = owner_data(dispatcher, scenario)
    store = data.require_store()
    fingerprint = request.fingerprint(names)
    conflict = f"the run used the key {key!r} for another register_tasks request"
    source_key = f"recipe-round:{scenario}:{run_id}:{key}"
    with dispatcher.registry.lock_for(scenario):
        plan = scenario_rounds(dispatcher, scenario, run_id).task_set_plan(key)
    if plan is not None and plan.request != fingerprint:
        raise ActionConflictError(conflict)
    if plan is not None and store.stored_sets.read(owner, BENCHMARK, source_key=source_key):
        # The set is made last: its tasks and its hold are there, or a person removed them since.
        return plan.result()
    if directories is None:
        reachable_tasks(data, credential, owner, tuple(names))
    if request.split is not None:
        checked_hold(data, owner, scenario, BENCHMARK, request.split)
    attributes: dict[str, Any] = {
        "title": request.title,
        "source": {
            "kind": "recipe_round",
            "scenario": scenario,
            "run_id": run_id,
            "key": key,
            "request": fingerprint,
        },
    }
    check_set_attributes(attributes)
    with dispatcher.registry.lock_for(scenario):
        # The round may have ended while the tasks were unpacked and checked.
        permitted_run(dispatcher, credential, "register_tasks")
        rounds = scenario_rounds(dispatcher, scenario, run_id)
        plan = rounds.task_set_plan(key)
        if plan is not None and plan.request != fingerprint:
            raise ActionConflictError(conflict)
        if plan is None:
            item_ids = {name: name if directories is None else directories[name].name for name in names}
            plan = TaskSetPlan(fingerprint, uuid.uuid4().hex, item_ids)
            rounds.write_task_set_plan(key, plan)
    if directories is None:
        store.join_set(owner, BENCHMARK, plan.set_name, list(plan.tasks.values()))
    else:
        made = {"scenario": scenario, "run_id": run_id, "key": key}
        store.create(
            owner,
            [
                NewItem(
                    directory.name,
                    directory,
                    {"kind": "task", "benchmarks": [plan.set_name], ROUND_KEY: {**made, "name": name}},
                )
                for name, directory in directories.items()
            ],
        )
    if request.split is not None:
        hold_set(data, owner, scenario, BENCHMARK, plan.set_name, {"split": request.split})
    store.stored_sets.create(owner, BENCHMARK, name=plan.set_name, source_key=source_key, attributes=attributes)
    return plan.result()


def made_by_run(source: object, credential: RoundCredential) -> bool:
    """Whether ``source``, the ``source`` of a stored set or the ``ROUND_KEY`` metadata of a task item, names the run of
    ``credential``."""
    return (
        isinstance(source, Mapping)
        and source.get("scenario") == credential.scenario
        and source.get("run_id") == credential.run_id
    )


def reachable_tasks(
    data: DataAccess, credential: RoundCredential, owner: str, item_ids: Sequence[str]
) -> tuple[StoredItem, ...]:
    """The task items ``item_ids``, without content, when the scripts of the run reach each one: the scenario uses it,
    by its own mark or by a benchmark that it holds, or the run made it. ``ItemNotFoundError`` for the first other ID:
    a script learns nothing of the owner's other items."""
    store = data.require_store()
    used = store.uses.splits(owner, credential.scenario, item_ids)
    found = {
        item.item_id: item
        for item in store.read_many(owner, item_ids, content=False)
        if item.kind == "task" and (item.item_id in used or made_by_run(item.metadata.get(ROUND_KEY), credential))
    }
    for item_id in item_ids:
        if item_id not in found:
            raise ItemNotFoundError(
                f"scenario {credential.scenario!r} uses no task {item_id!r}, nor did the run make it"
            )
    return tuple(found[item_id] for item_id in item_ids)


def task_name(item: StoredItem) -> str:
    """The name of the task ``item``: the name of the directory that a run registered it with, else the last part of
    its item ID."""
    made = item.metadata.get(ROUND_KEY)
    if isinstance(made, Mapping) and isinstance(made.get("name"), str):
        return made["name"]
    return item.item_id.rsplit("/", 1)[-1]


def list_tasks(
    dispatcher: Dispatcher, credential: RoundCredential, benchmark: str, *, after: int, limit: int
) -> dict[str, JsonValue]:
    """A page of the tasks of ``benchmark``, in the order stored: ``{benchmark, tasks: [{id, name, splits}], next}``.

    The scenario holds the benchmark, or the run registered it; ``SetNotFoundError`` for another one. ``splits`` lists
    the splits in which the scenario uses the task, by any benchmark: none for a task that it does not use. ``next`` is
    the ``after`` of the next page, or None after the last task.
    """
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
    data, owner = owner_data(dispatcher, credential.scenario)
    store = data.require_store()
    held = any(
        (hold.kind, hold.name) == (BENCHMARK, benchmark)
        for hold in store.holds.of_scenario(owner, credential.scenario)
    )
    stored: tuple[StoredSet, ...] = () if held else store.stored_sets.read(owner, BENCHMARK, names=[benchmark])
    if not held and not any(made_by_run(each.attributes.get("source"), credential) for each in stored):
        raise SetNotFoundError(
            f"scenario {credential.scenario!r} holds no benchmark {benchmark!r}, nor did the run register it"
        )
    page = store.query(owner, kind="task", benchmark=benchmark, after=after, limit=limit, content=False)
    splits = store.uses.splits(owner, credential.scenario, [item.item_id for item in page])
    tasks: list[JsonValue] = [
        {"id": item.item_id, "name": task_name(item), "splits": [*sorted(splits.get(item.item_id, ()))]}
        for item in page
    ]
    return {"benchmark": benchmark, "tasks": tasks, "next": page[-1].sequence if len(page) == limit else None}


def task_archive(
    dispatcher: Dispatcher, credential: RoundCredential, item_id: str, directory: Path
) -> tuple[Path, str]:
    """Write the tar.gz of the files of the task ``item_id``, below a directory of its name (``task_name``), into
    ``directory``; return the file and its media type (``item_archive``). ``ItemNotFoundError`` for a task that the
    scripts of the run do not reach (``reachable_tasks``)."""
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
    data, owner = owner_data(dispatcher, credential.scenario)
    (item,) = reachable_tasks(data, credential, owner, [item_id])
    return item_archive(data, owner, item_id, directory, name=task_name(item))
