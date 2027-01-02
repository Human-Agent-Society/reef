"""The tasks of a recipe round (RFC #2370 §5): ``src`` stores the Harbor tasks that it made, and both scripts read the
tasks of a benchmark.

``register_tasks`` writes a benchmark of the scenario's owner, which ``train`` takes as ``{"benchmark": <set>}``: of
new task items, or of task items that exist. The scenario holds it in a split only when the request names one: until
then no training and no evaluation of the scenario reads its tasks. ``list_tasks`` gives the names of a benchmark's
tasks. ``task_archive`` gives the files of a task that the script reaches (``reachable_tasks``): ``src`` does not reach
the tasks that the scenario holds out for evaluation.

The key, the plan and the fingerprint are those of ``register_set`` (``reef.control.operations.recipe_actions``).
"""

from __future__ import annotations

import base64
import hashlib
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from reef.control.data_access import DataAccess
from reef.control.dispatcher import Dispatcher
from reef.control.operations.collections import checked_hold
from reef.control.operations.data import sync_touched
from reef.control.operations.data_tasks import check_task_directories
from reef.control.operations.data_transfer import ItemArchive, item_archive
from reef.control.operations.recipe_actions import ActionConflictError, action_key, permitted_run
from reef.control.operations.recipe_rounds import open_round
from reef.control.operations.tasks import MAX_TASKS_PER_UPLOAD, unpack_task_archive
from reef.control.recipe.rounds.models import TaskSetPlan, fingerprint_of
from reef.control.recipe.rounds.store import scenario_recipe_rounds
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.tasks.harbor import TASK_NAME_PATTERN
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.storage.data.items import ItemNotFoundError, NewItem, StoredItem
from reef.storage.data.local_tasks import files_digest
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import RECIPE_ROUND_SOURCE_KEY_PREFIX, SetNotFoundError, StoredSet, check_set_attributes
from reef.storage.data.store import DataStore
from reef.storage.data.task_holds import TaskHolds, check_one_split
from reef.storage.data.tasks import SPLIT_NAMES

#: The most bytes of the tar.gz of one ``register_tasks`` request, before its base64: the request body is in memory.
MAX_ROUND_ARCHIVE_BYTES = 32 * 1024 * 1024
#: The most bytes that this archive unpacks to.
MAX_ROUND_UNPACKED_BYTES = 256 * 1024 * 1024
#: The answer to a ``tasks`` value that is not a list of item IDs.
TASKS_REFUSAL = f"tasks lists 1 to {MAX_TASKS_PER_UPLOAD} distinct task item IDs"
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

    def __post_init__(self) -> None:
        action_key(self.key)
        require_text(self.title, "title")
        if self.split is not None and self.split not in SPLIT_NAMES:
            raise ValueError("split is train or eval, or left out")
        if (self.archive is None) == (self.item_ids is None):
            raise ValueError("register_tasks takes an archive of new tasks or the item IDs of tasks, one of the two")
        if self.archive is not None and len(self.archive) > MAX_ROUND_ARCHIVE_BYTES:
            raise RequestStatusError(
                f"a tar.gz of tasks is at most {MAX_ROUND_ARCHIVE_BYTES} bytes: register the tasks in several requests",
                code="limit_exceeded",
                status=413,
                max_body_bytes=MAX_ROUND_ARCHIVE_BYTES,
            )
        if self.item_ids is not None and not 1 <= len(self.item_ids) <= MAX_TASKS_PER_UPLOAD:
            raise ValueError(TASKS_REFUSAL)

    @classmethod
    def of(cls, body: Mapping[str, JsonValue]) -> TaskRequest:
        """The request of ``body``; ``ValueError`` for another key or value, and HTTP 413 for a larger archive."""
        unknown = sorted(set(body) - {"key", "title", "split", "archive", "tasks"})
        if unknown:
            raise ValueError(f"register_tasks takes key, title, split, archive and tasks, not {unknown}")
        for name in ("title", "split"):
            if body.get(name) is not None:
                require_text(body[name], name)
        key = action_key(body.get("key"))
        title, split = body.get("title"), body.get("split")
        archive, tasks = body.get("archive"), body.get("tasks")
        return cls(
            key,
            key if title is None else str(title),
            None if split is None else str(split),
            None if archive is None else archive_bytes(archive),
            None if tasks is None else task_ids(tasks),
        )

    def fingerprint(self, identities: Mapping[str, str]) -> str:
        """The fingerprint of the request. ``identities`` maps the name of each task to the digest of its files, or to
        its item ID for a task that exists. Two archives of the same files are the same request, also when they were
        packed at different times."""
        source = "tasks" if self.archive is None else "archive"
        return fingerprint_of({"key": self.key, "title": self.title, "split": self.split, source: dict(identities)})


def archive_bytes(value: JsonValue) -> bytes:
    """The bytes of the base64 text ``value``; ``ValueError`` for another value."""
    if not isinstance(value, str):
        raise ValueError("archive is the base64 text of a tar.gz of task directories")
    try:
        return base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise ValueError(f"archive is not base64 text: {exc}") from exc


def task_ids(value: JsonValue) -> tuple[str, ...]:
    """``value`` as distinct item IDs, sorted: a benchmark has no order. ``ValueError`` for another value."""
    if not isinstance(value, list):
        raise ValueError(TASKS_REFUSAL)
    found = {item_id for item_id in value if isinstance(item_id, str) and item_id}
    if len(found) != len(value):
        raise ValueError(TASKS_REFUSAL)
    return tuple(sorted(found))


def round_task_id(credential: RoundCredential, key: str, name: str) -> str:
    """The item ID of the new task ``name`` that the run of ``credential`` registers with ``key``: a digest of the
    scenario, the run, the key and the name, then the name. Another scenario, run or key gives another ID, and a
    repeat of the request the same one."""
    made = canonical_json([credential.scenario, credential.run_id, key, name])
    return f"{hashlib.sha256(made.encode()).hexdigest()[:ID_DIGEST_CHARACTERS]}-{name[:ID_NAME_CHARACTERS]}"


def owner_data(dispatcher: Dispatcher, scenario: str) -> tuple[DataAccess, str]:
    """The data access of the deployment and the owner of ``scenario``, whose data store holds the tasks."""
    data = dispatcher.data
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
    that ``src`` reaches (``reachable_tasks``), and the benchmark then has those items. With ``split``, the
    scenario holds the benchmark in it; a task that the scenario uses in the other split is refused, so that no
    training reads an evaluated task. ``set`` is the benchmark's name, and ``tasks`` maps the name of each task to its
    item ID: the name of its directory, or for a task that the request gives by its ID, that ID.

    The benchmark is the stored set of the source key ``recipe-round:<scenario>:<run_id>:<key>``. A request goes
    through four writes, each safe to send again:

    #. Its plan (``TaskSetPlan``), once the whole request is checked. A refused request writes nothing.
    #. The scenario's hold of the benchmark, when the request has a split. It comes before the tasks, so no task of
       the benchmark is ever without its split.
    #. The new items, or the membership of the existing ones, in one transaction. Existing tasks and the hold are
       one write, which checks their splits again (``TaskHolds.hold_tasks``).
    #. The stored set, last.

    So a call with a key whose plan has another fingerprint is refused before it writes anything
    (``ActionConflictError``), a call whose set exists answers the plan's result, and any other call finishes what a
    stopped one left. The scenario's lock is held for the round, the plan and the hold, and no file is read or written
    under it. Another control instance does not see that lock. When it gives a task the other split at the same time,
    the store refuses one of the two requests, and the refused one keeps its key.
    """
    permitted_run(dispatcher, credential, "register_tasks")
    request = TaskRequest.of(body)
    if request.archive is None:
        identities = {item_id: item_id for item_id in request.item_ids or ()}
        return write_task_set(dispatcher, credential, request, identities, None)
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
    identities: Mapping[str, str],
    directories: Mapping[str, Path] | None,
) -> dict[str, JsonValue]:
    """The four writes of ``register_tasks``. ``identities`` is as in ``TaskRequest.fingerprint``. ``directories`` maps
    the name of each new task to its directory, which has the item ID as its name. It is None for a request that names
    existing items."""
    scenario, run_id, key = credential.scenario, credential.run_id, request.key
    data, owner = owner_data(dispatcher, scenario)
    store = data.require_store()
    fingerprint = request.fingerprint(identities)
    conflict = f"the run used the key {key!r} for another register_tasks request"
    source_key = f"{RECIPE_ROUND_SOURCE_KEY_PREFIX}{scenario}:{run_id}:{key}"
    with dispatcher.lifecycle.access.locked(scenario) as current:
        plan = scenario_recipe_rounds(current, run_id).task_set_plan(key)
    if plan is not None and plan.request != fingerprint:
        raise ActionConflictError(conflict)
    if plan is not None and store.stored_sets.read(owner, BENCHMARK, source_key=source_key):
        # The set is made last: its tasks and its hold are there, or a person removed them since.
        return plan.result()
    if request.split is not None:
        checked_hold(data, owner, scenario, BENCHMARK, request.split)
        if directories is None:
            required_task_holds(store)
    attributes: dict[str, JsonValue] = {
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
    with dispatcher.lifecycle.access.locked(scenario) as current:
        # The round may have ended while the tasks were unpacked and checked.
        permitted_run(dispatcher, credential, "register_tasks")
        rounds = scenario_recipe_rounds(current, run_id)
        plan = rounds.task_set_plan(key)
        if plan is not None and plan.request != fingerprint:
            raise ActionConflictError(conflict)
        if directories is None:
            reachable_tasks(data, credential, owner, tuple(identities))
            if request.split is not None:
                check_one_split(store.uses.splits(owner, scenario, tuple(identities)), scenario, request.split)
        if plan is None:
            item_ids = {name: name if directories is None else directories[name].name for name in identities}
            # The name follows from the request: two control instances that handle it at one time, the older one
            # after it lost the lease, make the same benchmark.
            name = hashlib.sha256(canonical_json([source_key, fingerprint]).encode()).hexdigest()[:32]
            plan = TaskSetPlan(fingerprint, name, item_ids)
            rounds.write_task_set_plan(key, plan)
        if directories is None:
            # Another control instance can give a task its other split after the check above, so the store checks again.
            tasks = list(plan.tasks.values())
            if request.split is None:
                store.join_set(owner, BENCHMARK, plan.set_name, tasks)
            else:
                required_task_holds(store).hold_tasks(owner, scenario, plan.set_name, request.split, tasks)
        elif request.split is not None:
            store.holds.hold(owner, scenario, BENCHMARK, plan.set_name, request.split)
    if directories is not None:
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
        sync_touched(data, owner, [scenario])
    store.stored_sets.create(owner, BENCHMARK, name=plan.set_name, source_key=source_key, attributes=attributes)
    return plan.result()


def required_task_holds(store: DataStore) -> TaskHolds:
    """The ``task_holds`` of ``store``; ``ValueError`` when it has none."""
    if store.task_holds is None:
        raise ValueError("this deployment's data store cannot put stored tasks in one split")
    return store.task_holds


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
    """The task items ``item_ids``, without content, when the script of ``credential`` reaches each one.

    Both scripts reach a task that the run made. ``src`` also reaches a task that the scenario uses in ``train`` and
    not in ``eval``: it learns nothing of the files of a held-out task, and cannot train on one. The tests also reach
    each task that the scenario uses. A scenario uses a task by the task's own mark or by a benchmark that it holds.
    ``ItemNotFoundError`` for the first other ID, whether or not the owner has such an item.
    """
    store = data.require_store()
    used = store.uses.splits(owner, credential.scenario, item_ids)
    found: dict[str, StoredItem] = {}
    for item in store.read_many(owner, item_ids, content=False):
        splits = used.get(item.item_id, frozenset())
        opened = splits == {"train"} if credential.phase == "src" else bool(splits)
        if item.kind == "task" and (opened or made_by_run(item.metadata.get(ROUND_KEY), credential)):
            found[item.item_id] = item
    for item_id in item_ids:
        if item_id not in found:
            raise ItemNotFoundError(f"{credential.phase} reaches no task {item_id!r} of {credential.scenario!r}")
    return tuple(found[item_id] for item_id in item_ids)


def task_name(item: StoredItem) -> str:
    """The name of the task ``item``: the name of the directory that a run registered it with, else the last part of
    its item ID. A client can write the metadata of an item too, so a text that is no task name does not count: the
    name becomes a path (``task_archive``)."""
    made = item.metadata.get(ROUND_KEY)
    name = made.get("name") if isinstance(made, Mapping) else None
    if isinstance(name, str) and TASK_NAME_PATTERN.fullmatch(name) and ".." not in name:
        return name
    return item.item_id.rsplit("/", 1)[-1]


def list_tasks(
    dispatcher: Dispatcher, credential: RoundCredential, benchmark: str, *, after: int, limit: int
) -> dict[str, JsonValue]:
    """A page of the tasks of ``benchmark``, in the order stored: ``{benchmark, tasks: [{id, name, splits}], next}``.

    The scenario holds the benchmark, or the run registered it; ``SetNotFoundError`` for another one. ``splits`` lists
    the splits in which the scenario uses the task, by any benchmark: none for a task that it does not use. ``next`` is
    the ``after`` of the next page, or None after a page of fewer than ``limit`` tasks.
    """
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
    data, owner = owner_data(dispatcher, credential.scenario)
    store = data.require_store()
    # A scenario holds a benchmark itself or through a collection that it holds.
    held = credential.scenario in store.holds.holders(owner, BENCHMARK, [benchmark])
    stored: tuple[StoredSet, ...] = () if held else store.stored_sets.read(owner, BENCHMARK, names=[benchmark])
    if not held and not any(made_by_run(each.attributes.get("source"), credential) for each in stored):
        raise SetNotFoundError(
            f"scenario {credential.scenario!r} holds no benchmark {benchmark!r}, nor did the run register it"
        )
    page = store.query(owner, ItemFilter(kind="task", benchmark=benchmark), after=after, limit=limit, content=False)
    splits = store.uses.splits(owner, credential.scenario, [item.item_id for item in page])
    tasks: list[JsonValue] = [
        {"id": item.item_id, "name": task_name(item), "splits": [*sorted(splits.get(item.item_id, ()))]}
        for item in page
    ]
    return {"benchmark": benchmark, "tasks": tasks, "next": page[-1].sequence if len(page) == limit else None}


def task_archive(dispatcher: Dispatcher, credential: RoundCredential, item_id: str, directory: Path) -> ItemArchive:
    """Write the tar.gz of the files of the task ``item_id``, below a directory of its name (``task_name``), into
    ``directory``, and return it (``item_archive``). ``ItemNotFoundError`` for a task that the
    script does not reach (``reachable_tasks``)."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
    data, owner = owner_data(dispatcher, credential.scenario)
    (item,) = reachable_tasks(data, credential, owner, [item_id])
    return item_archive(data, owner, item_id, directory, name=task_name(item))
