"""The work queues of a deployment's data (RFC #1028): the data service's queue, and control's sync queue.

- ``DATA_QUEUE``: the data service takes its items. An ``artifact_copy`` item makes the artifact items of one
  scenario, a ``data_import`` item
  imports the files at a URI, and a ``data_export`` item writes items to an archive at a URI.
- ``DATA_SYNC_QUEUE``: control takes its items. A ``data_sync`` item syncs one loaded scenario with the items of
  its owner, after the data service wrote them.

Each queue has one service that takes its items, so a worker of one service never waits behind the other's work.
``DATA_CONTRACT`` and ``DATA_SYNC_CONTRACT`` give the messages of their items.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self, get_args

from reef.core.messages import DeclarativeMessage, EmptyMessage, Message, message_field, read_text
from reef.core.work.queue import QueueContract, WorkKind
from reef.protocol.base import JsonValue, MessageError

ItemKind = Literal["trajectory", "task", "record", "artifact"]
ITEM_KINDS: tuple[ItemKind, ...] = get_args(ItemKind)
ExportSetKind = Literal["benchmark", "trajectory_set"]
EXPORT_SET_KINDS: tuple[ExportSetKind, ...] = get_args(ExportSetKind)

#: The most items in one create call, including one trajectory publication.
MAX_ITEMS_PER_CREATE = 1000

#: The most items that one query returns or one export selects by ID.
MAX_QUERY_LIMIT = 1000

#: The queue of the data service.
DATA_QUEUE = "data"
#: The queue of control's data syncs.
DATA_SYNC_QUEUE = "data_sync"

#: The ``DATA_QUEUE`` kind that makes the artifact items of one scenario's artifacts.
ARTIFACT_COPY_KIND = "artifact_copy"
#: The ``DATA_QUEUE`` kind that imports the files at a URI as items of one owner.
DATA_IMPORT_KIND = "data_import"
#: The claim-installed selection of a trajectory import. An empty object precedes selection and all item writes.
IMPORT_SNAPSHOT = "import_snapshot"
#: The ``DATA_QUEUE`` kind that writes items of one owner to a tar.gz at a URI.
DATA_EXPORT_KIND = "data_export"
#: Transfers are scoped to the data owner. An export can also filter by scenario.
OWNER_SCOPED_KINDS = (DATA_IMPORT_KIND, DATA_EXPORT_KIND)
#: The ``DATA_SYNC_QUEUE`` kind that syncs one scenario with the items of its owner.
DATA_SYNC_KIND = "data_sync"

#: The item kinds that an import creates.
IMPORT_ITEM_KINDS = ("task", "trajectory")
#: For each item kind of ``IMPORT_ITEM_KINDS``, the kind of its sets and the metadata key that lists the sets of an
#: item: the benchmarks of a task and the trajectory sets of a trajectory (``reef.storage.data.sets.SET_KEYS``).
IMPORT_SET_KEYS: Mapping[str, tuple[ExportSetKind, str]] = {
    "task": ("benchmark", "benchmarks"),
    "trajectory": ("trajectory_set", "trajectory_sets"),
}
#: The keys of an export request that can be missing or null.
EXPORT_OPTIONAL_KEYS = ("ids", "kind", "scenario")

URI_ERROR = "a transfer names a uri such as s3://bucket/prefix or file:///path"
IMPORT_KEYS_ERROR = "an import holds 'uri', 'metadata', an object, and optionally 'set_instances', an object"
IMPORT_KIND_ERROR = f"an import's metadata.kind is one of {', '.join(IMPORT_ITEM_KINDS)}"
EXPORT_KEYS_ERROR = "an export holds 'uri', and 'ids', 'set', or the query fields 'kind' and 'scenario'"
EXPORT_IDS_ERROR = f"an export's ids are 1 to {MAX_QUERY_LIMIT} item IDs, without query fields or 'set'"
EXPORT_KIND_ERROR = f"an export's kind is one of {', '.join(ITEM_KINDS)}"
EXPORT_SCENARIO_ERROR = "an export's scenario is a string or null"
EXPORT_SET_ERROR = (
    f"an export's set is an object with 'kind' in {', '.join(EXPORT_SET_KINDS)} and a non-empty string 'name'"
)
EXPORT_SET_CONFLICT_ERROR = "an export's set cannot be combined with 'ids', 'kind', or 'scenario'"

#: The form of the instance ID of a stored set (``StoredSet.instance_id``): letters, digits, ``_`` and ``-``.
INSTANCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def check_set_instances(value: object) -> dict[str, dict[str, str]]:
    """Return ``value`` as a dict if it gives the expected instance of each of some stored sets (RFC #2953).

    The value is a JSON object with at least one key. Each key is a set kind of ``EXPORT_SET_KINDS``. Each value is a
    JSON object with at least one key: a non-empty set name, mapped to the instance ID that the caller read for that
    set, a string that matches ``INSTANCE_ID_PATTERN``. An item write or an import sends it as ``set_instances``.

    Raises:
        MessageError: ``value`` is not of this form. The message names the first part that is wrong.
    """
    if not isinstance(value, Mapping) or not value:
        raise MessageError("set_instances is an object that names at least one set kind", key="set_instances")
    checked: dict[str, dict[str, str]] = {}
    for kind, names in value.items():
        if kind not in EXPORT_SET_KINDS:
            raise MessageError(
                f"a set kind of set_instances is one of {', '.join(EXPORT_SET_KINDS)}", key="set_instances"
            )
        if not isinstance(names, Mapping) or not names:
            raise MessageError(f"set_instances.{kind} is an object that names at least one set", key="set_instances")
        for name, instance_id in names.items():
            if not isinstance(name, str) or not name:
                raise MessageError(f"a set name of set_instances.{kind} is a non-empty string", key="set_instances")
            if not isinstance(instance_id, str) or not INSTANCE_ID_PATTERN.fullmatch(instance_id):
                raise MessageError(
                    f"set_instances.{kind}.{name} is an instance ID that matches {INSTANCE_ID_PATTERN.pattern}",
                    key="set_instances",
                )
        checked[kind] = dict(names)
    return checked


def transfer_uri(body: Mapping[str, JsonValue]) -> str:
    """The ``uri`` of a transfer request ``body``: a string that holds ``://``; else ``MessageError``."""
    uri = body.get("uri")
    if not isinstance(uri, str) or "://" not in uri:
        raise MessageError(URI_ERROR)
    return uri


def request_body(value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """The stored payload ``value`` of a transfer without its ``owner``: the request body that the client sent."""
    return {key: item for key, item in value.items() if key != "owner"}


@dataclass(frozen=True)
class ItemCount(DeclarativeMessage):
    """A count of data items: the result of an ``artifact_copy`` or ``data_import`` item, or a progress entry of a
    ``data_import`` item.

    Purpose: the data service's ``ArtifactCopy`` and ``DataImport`` store it; the transfer status route
    (``transfer_json``) shows the result and the last progress entry of an import.
    """

    items: int = message_field(
        "items",
        kind="int",
        doc_type="integer",
        description=(
            "the number of items, from 0: the artifact items that a copy stored, the items that an import stored, "
            "or, in a progress entry of a trajectory import, the items stored so far."
        ),
    )


@dataclass(frozen=True)
class DataImportRequest(Message):
    """The payload of a ``data_import`` item: an import of the files at a URI as items of one owner.

    The request body of ``POST /reef/namespaces/{owner}/data/imports`` is this object without ``owner``, and it holds
    no other key.

    JSON keys:

    - ``owner`` (string): the non-empty name of the owner whose items the import stores; the item's scenario holds it
      too. The data routes check it as an owner name.
    - ``uri`` (string): where the files are, such as ``s3://bucket/prefix`` or ``file:///path``; it holds ``://``.
    - ``metadata`` (object): the metadata of each item that the import stores. Its ``kind`` is ``"task"`` (each Harbor
      task directory becomes a task item) or ``"trajectory"`` (each line of a JSON Lines file becomes a trajectory
      item).
    - ``set_instances`` (object, optional): the instance ID that the client read for each of some stored sets of
      the items, by set kind and set name (``check_set_instances``, RFC #2953). Each named set is of the kind of
      the sets of the items (``IMPORT_SET_KEYS``), and its name is in the list of sets of ``metadata``.
      Each transaction of the import stores its items only when each named set exists with this instance ID. The
      key is absent when the client sent none.

    Purpose: the data service's routes make it in ``start_transfer`` (``of_body``); the data service's ``DataImport``
    runs it, and the transfer status route (``transfer_json``) shows its body.
    """

    owner: str
    uri: str
    metadata: dict[str, JsonValue]
    set_instances: dict[str, dict[str, str]] | None = None

    def __post_init__(self) -> None:
        read_text({"owner": self.owner}, "owner")
        if not isinstance(self.uri, str) or "://" not in self.uri:
            raise MessageError(URI_ERROR)
        if not isinstance(self.metadata, Mapping) or self.metadata.get("kind") not in IMPORT_ITEM_KINDS:
            raise MessageError(IMPORT_KIND_ERROR)
        if self.set_instances is not None:
            set_kind, key = IMPORT_SET_KEYS[self.kind]
            names = self.metadata.get(key, [])
            if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
                raise MessageError(f"metadata.{key} must be a list of non-empty strings", key=key)
            listed = set(names)
            for kind, expected in check_set_instances(self.set_instances).items():
                for name in expected:
                    if kind != set_kind or name not in listed:
                        raise MessageError(
                            f"set_instances names the {kind} {name!r}, which metadata.{key} does not list",
                            key="set_instances",
                        )

    @property
    def kind(self) -> str:
        """The kind of the items that the import stores: ``task`` or ``trajectory``."""
        return str(self.metadata["kind"])

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {"owner": self.owner, "uri": self.uri, "metadata": dict(self.metadata)}
        if self.set_instances is not None:
            value["set_instances"] = {kind: dict(names) for kind, names in self.set_instances.items()}
        return value

    def body(self) -> dict[str, JsonValue]:
        """The request body: ``to_json()`` without ``owner``."""
        return request_body(self.to_json())

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls.of_body(read_text(value, "owner"), request_body(value))

    @classmethod
    def of_body(cls, owner: str, body: Mapping[str, JsonValue]) -> Self:
        """The import of ``owner`` that the request ``body`` asks for.

        Raises:
            MessageError: ``body`` is not ``{uri, metadata, set_instances?}`` as the class docstring defines them.
                The message names the first check that fails: the ``uri``, the keys, the form of ``set_instances``,
                ``metadata.kind``, then the sets of ``set_instances`` in ``metadata``.
        """
        uri = transfer_uri(body)
        metadata = body.get("metadata")
        if body.keys() - {"set_instances"} != {"uri", "metadata"} or not isinstance(metadata, Mapping):
            raise MessageError(IMPORT_KEYS_ERROR)
        # A key with null is refused: only a missing key checks nothing.
        set_instances = check_set_instances(body["set_instances"]) if "set_instances" in body else None
        return cls(owner, uri, dict(metadata), set_instances)


@dataclass(frozen=True)
class ExportSet(Message):
    """The benchmark or trajectory set that a ``data_export`` request selects.

    Values: ``kind`` is ``"benchmark"`` or ``"trajectory_set"`` (``EXPORT_SET_KINDS``); ``name`` is a non-empty
    string naming that set. ``__post_init__`` checks both conditions and raises ``MessageError`` otherwise.

    JSON keys:

    - ``kind`` (string): ``"benchmark"`` or ``"trajectory_set"``.
    - ``name`` (string): the non-empty name of the set.

    Purpose: ``DataExportRequest`` holds it in ``set`` to export all items in one benchmark or trajectory set;
    ``run_export`` reads it to build the store query.
    """

    kind: ExportSetKind
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in EXPORT_SET_KINDS:
            raise MessageError(EXPORT_SET_ERROR)
        if not isinstance(self.name, str) or not self.name:
            raise MessageError(EXPORT_SET_ERROR)

    def to_json(self) -> dict[str, JsonValue]:
        """Return the JSON object ``{"kind": self.kind, "name": self.name}``."""
        return {"kind": self.kind, "name": self.name}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        """Build an ``ExportSet`` from a JSON mapping with exact keys ``kind`` and ``name``.

        Raises:
            MessageError: ``value`` is not a mapping with exact keys ``kind`` and ``name`` in the domain of
                ``ExportSet``.
        """
        if not isinstance(value, Mapping) or value.keys() != {"kind", "name"}:
            raise MessageError(EXPORT_SET_ERROR)
        raw_kind = value["kind"]
        kind = next((set_kind for set_kind in EXPORT_SET_KINDS if set_kind == raw_kind), None)
        if kind is None:
            raise MessageError(EXPORT_SET_ERROR)
        name = value["name"]
        if not isinstance(name, str) or not name:
            raise MessageError(EXPORT_SET_ERROR)
        return cls(kind, name)


@dataclass(frozen=True)
class DataExportRequest(Message):
    """The payload of a ``data_export`` item: an export of items of one owner to a tar.gz archive at a URI.

    The request body of ``POST /reef/namespaces/{owner}/data/exports`` is this object without ``owner``. A request
    with ``ids`` has no ``kind``, ``scenario``, or ``set`` key. A request with ``set`` has no ``ids``, ``kind``, or
    ``scenario`` key. Without ``ids`` or ``set``, the export writes every item of the owner that matches ``kind`` and
    ``scenario``.

    Values: ``owner`` passes ``check_owner``; ``uri`` is a string containing ``"://"``; ``ids`` is None or 1 to
    ``MAX_QUERY_LIMIT`` non-empty strings; ``kind`` is None or in ``ITEM_KINDS``; ``scenario`` is None or a string;
    ``null_keys`` is a sorted tuple of distinct keys in ``EXPORT_OPTIONAL_KEYS`` whose fields are None; ``set`` is
    None or an ``ExportSet``. ``ids`` excludes ``kind``, ``scenario``, and ``set`` (including in ``null_keys``).
    ``set`` excludes ``ids``, ``kind``, and ``scenario`` (including in ``null_keys``). ``__post_init__`` checks all
    conditions and raises ``MessageError`` otherwise.

    JSON keys:

    - ``owner`` (string): the name of the owner whose items the export writes, a name that ``check_owner`` takes;
      the item's scenario holds it too.
    - ``uri`` (string): where the archive goes, such as ``s3://bucket/key`` or ``file:///path``; it holds ``://``.
    - ``ids`` (list of string or null): the IDs of the items to write, 1 to ``MAX_QUERY_LIMIT`` non-empty IDs. Left
      out when null, except that a null that the request gave stays.
    - ``kind`` (string or null): without ``ids`` or ``set``, write only the items of this kind, one of
      ``ITEM_KINDS``. Left out when null, except that a null that the request gave stays.
    - ``scenario`` (string or null): without ``ids`` or ``set``, write only the items that this scenario uses. Left
      out when null, except that a null that the request gave stays.
    - ``set`` (object): without ``ids``, ``kind``, or ``scenario``, write only the items in this benchmark or
      trajectory set, ``{"kind": "benchmark" | "trajectory_set", "name": "<non-empty name>"}`` (``ExportSet``). Left
      out when absent; explicit null is rejected.

    Purpose: the data service's routes make it in ``start_transfer`` (``of_body``); the data service's ``DataExport``
    runs it, and the transfer status route (``transfer_json``) shows its body.
    """

    owner: str
    uri: str
    ids: tuple[str, ...] | None = None
    kind: ItemKind | None = None
    scenario: str | None = None
    null_keys: tuple[str, ...] = ()
    # Placed after null_keys so 6-argument positional callers keep working.
    set: ExportSet | None = None

    def __post_init__(self) -> None:
        # An owner is a name that ``check_owner`` takes, also for an item that code outside the data routes makes.
        try:
            check_owner(self.owner)
        except ValueError as error:
            raise MessageError(str(error), key="owner") from error
        if not isinstance(self.uri, str) or "://" not in self.uri:
            raise MessageError(URI_ERROR)
        if self.set is not None and not isinstance(self.set, ExportSet):
            raise MessageError(EXPORT_SET_ERROR)
        if self.null_keys != tuple(sorted(set(self.null_keys))) or not set(self.null_keys) <= set(
            EXPORT_OPTIONAL_KEYS
        ):
            raise MessageError(f"null_keys are sorted keys among {', '.join(EXPORT_OPTIONAL_KEYS)}")
        if any(self.optional_values()[key] is not None for key in self.null_keys):
            raise MessageError("the fields of null_keys are None")
        if self.ids is not None and (
            not 1 <= len(self.ids) <= MAX_QUERY_LIMIT
            or not all(isinstance(item_id, str) and item_id for item_id in self.ids)
            or self.kind is not None
            or self.scenario is not None
            or self.set is not None
            or {"kind", "scenario"} & set(self.null_keys)
        ):
            raise MessageError(EXPORT_IDS_ERROR)
        if self.kind is not None and self.kind not in ITEM_KINDS:
            raise MessageError(EXPORT_KIND_ERROR)
        if self.scenario is not None and not isinstance(self.scenario, str):
            raise MessageError(EXPORT_SCENARIO_ERROR)
        if self.set is not None and (
            self.ids is not None or self.kind is not None or self.scenario is not None or bool(self.null_keys)
        ):
            raise MessageError(EXPORT_SET_CONFLICT_ERROR)

    def optional_values(self) -> dict[str, JsonValue]:
        """Each key of ``EXPORT_OPTIONAL_KEYS`` with its JSON value; None for a key that is missing or null."""
        return {
            "ids": None if self.ids is None else list(self.ids),
            "kind": self.kind,
            "scenario": self.scenario,
        }

    def to_json(self) -> dict[str, JsonValue]:
        optional = {
            key: value for key, value in self.optional_values().items() if value is not None or key in self.null_keys
        }
        if self.set is not None:
            optional["set"] = self.set.to_json()
        return {"owner": self.owner, "uri": self.uri, **optional}

    def body(self) -> dict[str, JsonValue]:
        """The request body: ``to_json()`` without ``owner``."""
        return request_body(self.to_json())

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls.of_body(read_text(value, "owner"), request_body(value))

    @classmethod
    def of_body(cls, owner: str, body: Mapping[str, JsonValue]) -> Self:
        """The export of ``owner`` that the request ``body`` asks for.

        Raises:
            MessageError: ``body`` is not an export request as the class docstring defines it. The message names
                the first check that fails: the ``uri``, the keys, ``ids``, ``kind``, ``scenario``, then ``set``.
        """
        uri = transfer_uri(body)
        if not body.keys() <= {"uri", *EXPORT_OPTIONAL_KEYS, "set"}:
            raise MessageError(EXPORT_KEYS_ERROR)
        listed = body.get("ids")
        ids: tuple[str, ...] | None = None
        if listed is not None:
            items = listed if isinstance(listed, list) else []
            ids = tuple(item_id for item_id in items if isinstance(item_id, str) and item_id)
            if (
                not isinstance(listed, list)
                or len(ids) != len(listed)
                or not 1 <= len(ids) <= MAX_QUERY_LIMIT
                or body.keys() & {"kind", "scenario", "set"}
            ):
                raise MessageError(EXPORT_IDS_ERROR)
        named_kind = body.get("kind")
        kind = next((item_kind for item_kind in ITEM_KINDS if item_kind == named_kind), None)
        if named_kind is not None and kind is None:
            raise MessageError(EXPORT_KIND_ERROR)
        scenario = body.get("scenario")
        if scenario is not None and not isinstance(scenario, str):
            raise MessageError(EXPORT_SCENARIO_ERROR)
        export_set: ExportSet | None = None
        if "set" in body:
            if body.keys() & {"ids", "kind", "scenario"}:
                raise MessageError(EXPORT_SET_CONFLICT_ERROR)
            raw_set = body["set"]
            if not isinstance(raw_set, Mapping):
                raise MessageError(EXPORT_SET_ERROR)
            export_set = ExportSet.from_json(raw_set)
        null_keys = tuple(key for key in EXPORT_OPTIONAL_KEYS if key in body and body[key] is None)
        return cls(owner, uri, ids=ids, kind=kind, scenario=scenario, null_keys=null_keys, set=export_set)


@dataclass(frozen=True)
class ExportResult(DeclarativeMessage):
    """The result of a ``data_export`` item: what the export wrote.

    Purpose: the data service's ``DataExport`` stores it (``run_export``); the transfer status route
    (``transfer_json``) shows it.
    """

    items: int = message_field(
        "items",
        kind="int",
        doc_type="integer",
        description="the number of items in the archive, from 0.",
    )
    size_bytes: int = message_field(
        "bytes",
        kind="int",
        doc_type="integer",
        description="the size of the archive in bytes, from 0.",
    )


@dataclass(frozen=True)
class DataSyncRequest(DeclarativeMessage):
    """The payload of a ``data_sync`` item: a sync of the item's scenario with the items of one owner.

    Purpose: the data service stores it in ``request_data_sync`` after a data write; control's ``DataSyncWorker``
    reads it.
    """

    owner: str = message_field(
        "owner",
        kind="text",
        doc_type="string",
        description=(
            "the non-empty name of the owner whose items the scenario of the item reads. A scenario of another "
            "owner does not sync."
        ),
    )


@dataclass(frozen=True)
class ArtifactCopyRequest(Message):
    """Payload of an ``artifact_copy`` item.

    JSON keys:

    - ``artifact_ids`` (list of strings, optional): when present, copy only those non-empty artifact IDs from the
      scenario; when omitted or null, copy every artifact that the scenario lists (full repair pass).
    """

    artifact_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.artifact_ids is None:
            return
        if not isinstance(self.artifact_ids, tuple) or not self.artifact_ids:
            raise MessageError("artifact_ids must be a non-empty list of artifact IDs or null")
        if any(not isinstance(item, str) or not item for item in self.artifact_ids):
            raise MessageError("artifact_ids must contain non-empty strings")
        deduped = tuple(dict.fromkeys(self.artifact_ids))
        if deduped != self.artifact_ids:
            object.__setattr__(self, "artifact_ids", deduped)

    def to_json(self) -> dict[str, JsonValue]:
        if self.artifact_ids is None:
            return {}
        return {"artifact_ids": list(self.artifact_ids)}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if not isinstance(value, Mapping):
            raise MessageError("an artifact_copy payload must be a JSON object")
        unknown = sorted(set(value) - {"artifact_ids"})
        if unknown:
            raise MessageError(f"an artifact_copy payload takes no {unknown}")
        raw = value.get("artifact_ids")
        if raw is None:
            return cls(None)
        if not isinstance(raw, list) or not raw:
            raise MessageError("artifact_ids must be a non-empty list of non-empty strings")
        ids: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item:
                raise MessageError("artifact_ids must be a non-empty list of non-empty strings")
            ids.append(item)
        return cls(tuple(dict.fromkeys(ids)))


#: An ``artifact_copy`` item: ``{}`` copies every artifact of the scenario; ``artifact_ids`` targets specific ones.
ARTIFACT_COPY_KIND_CONTRACT = WorkKind(
    ARTIFACT_COPY_KIND,
    "Store an artifact item in the owner's data store for each artifact that the item's scenario lists.",
    ArtifactCopyRequest,
    ItemCount,
    EmptyMessage,
)
#: A ``data_import`` item. Its ``scenario`` field holds the owner, not a scenario.
DATA_IMPORT_KIND_CONTRACT = WorkKind(
    DATA_IMPORT_KIND,
    "Import the files at a URI as task or trajectory items of one owner; each progress entry of a trajectory import "
    "counts the items stored so far.",
    DataImportRequest,
    ItemCount,
    ItemCount,
)
#: A ``data_export`` item. Its ``scenario`` field holds the owner, not a scenario.
DATA_EXPORT_KIND_CONTRACT = WorkKind(
    DATA_EXPORT_KIND,
    "Write items of one owner, by ID, by set, or by kind and scenario, to a tar.gz archive at a URI.",
    DataExportRequest,
    ExportResult,
    EmptyMessage,
)
#: The queue of the data service.
DATA_CONTRACT = QueueContract(
    DATA_QUEUE,
    "Work on the data store that runs apart from control: artifact copies after a commit, imports and exports.",
    ("control", "data"),
    ("data",),
    (ARTIFACT_COPY_KIND_CONTRACT, DATA_IMPORT_KIND_CONTRACT, DATA_EXPORT_KIND_CONTRACT),
    metadata={
        IMPORT_SNAPSHOT: "A trajectory import's source manifest digest and optional Hub commit, fixed before the first batch."
    },
)
#: A ``data_sync`` item; its result is ``{}``.
DATA_SYNC_KIND_CONTRACT = WorkKind(
    DATA_SYNC_KIND,
    "Sync the item's scenario, when it is loaded and has the owner, with the owner's items, and wake its trainers.",
    DataSyncRequest,
    EmptyMessage,
    EmptyMessage,
)
#: The queue of control's data syncs.
DATA_SYNC_CONTRACT = QueueContract(
    DATA_SYNC_QUEUE,
    "The syncs that the data service asks control for after each data write, one for each scenario and owner.",
    ("data",),
    ("control",),
    (DATA_SYNC_KIND_CONTRACT,),
)


def check_import_snapshot(value: JsonValue) -> None:
    """Accept an empty selection marker or a verified manifest digest and optional Hub revision."""
    if value == {}:
        return
    if not isinstance(value, dict) or value.keys() - {"digest", "commit"}:
        raise ValueError("invalid import snapshot")
    digest = value.get("digest")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("invalid import snapshot digest")
    if "commit" in value:
        commit = value["commit"]
        if not isinstance(commit, str) or not re.fullmatch("[a-f0-9]{40}", commit):
            raise ValueError("invalid import snapshot commit")


def check_owner(owner: object) -> str:
    """Return ``owner`` if it is a valid owner: a non-empty string without ``/`` or NUL, other than ``.`` and ``..``.

    These are the rules of a scenario name. Raise ``ValueError`` otherwise.
    """
    if not isinstance(owner, str) or not owner or "/" in owner or owner in (".", ".."):
        raise ValueError(f"owner must be a non-empty name without '/', got {owner!r}")
    if "\0" in owner:
        raise ValueError(f"owner must not contain a NUL character, got {owner!r}")
    return owner


__all__ = [
    "ARTIFACT_COPY_KIND",
    "ARTIFACT_COPY_KIND_CONTRACT",
    "DATA_CONTRACT",
    "DATA_EXPORT_KIND",
    "DATA_EXPORT_KIND_CONTRACT",
    "DATA_IMPORT_KIND",
    "DATA_IMPORT_KIND_CONTRACT",
    "DATA_QUEUE",
    "DATA_SYNC_CONTRACT",
    "DATA_SYNC_KIND",
    "DATA_SYNC_KIND_CONTRACT",
    "DATA_SYNC_QUEUE",
    "EXPORT_SET_KINDS",
    "IMPORT_ITEM_KINDS",
    "IMPORT_SET_KEYS",
    "IMPORT_SNAPSHOT",
    "INSTANCE_ID_PATTERN",
    "ITEM_KINDS",
    "MAX_ITEMS_PER_CREATE",
    "MAX_QUERY_LIMIT",
    "OWNER_SCOPED_KINDS",
    "ArtifactCopyRequest",
    "DataExportRequest",
    "DataImportRequest",
    "DataSyncRequest",
    "ExportResult",
    "ExportSet",
    "ExportSetKind",
    "ItemCount",
    "ItemKind",
    "check_owner",
    "check_set_instances",
]
