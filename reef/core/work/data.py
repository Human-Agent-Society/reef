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

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self, get_args

from reef.core.messages import Message, MessageError, read_int, read_text
from reef.core.work.queue import EmptyMessage, QueueContract, WorkKind
from reef.protocol.base import JsonValue

ItemKind = Literal["trajectory", "task", "record", "artifact"]
ITEM_KINDS: tuple[ItemKind, ...] = get_args(ItemKind)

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
#: The ``DATA_QUEUE`` kind that writes items of one owner to a tar.gz at a URI.
DATA_EXPORT_KIND = "data_export"
#: Transfers are scoped to the data owner. An export can also filter by scenario.
OWNER_SCOPED_KINDS = (DATA_IMPORT_KIND, DATA_EXPORT_KIND)
#: The ``DATA_SYNC_QUEUE`` kind that syncs one scenario with the items of its owner.
DATA_SYNC_KIND = "data_sync"

#: The item kinds that an import creates.
IMPORT_ITEM_KINDS = ("task", "trajectory")
#: The keys of an export request that can be missing or null.
EXPORT_OPTIONAL_KEYS = ("ids", "kind", "scenario")

URI_ERROR = "a transfer names a uri such as s3://bucket/prefix or file:///path"
IMPORT_KEYS_ERROR = "an import holds only 'uri' and 'metadata', an object"
IMPORT_KIND_ERROR = f"an import's metadata.kind is one of {', '.join(IMPORT_ITEM_KINDS)}"
EXPORT_KEYS_ERROR = "an export holds 'uri', and 'ids' or the query fields 'kind' and 'scenario'"
EXPORT_IDS_ERROR = f"an export's ids are 1 to {MAX_QUERY_LIMIT} item IDs, without query fields"
EXPORT_KIND_ERROR = f"an export's kind is one of {', '.join(ITEM_KINDS)}"
EXPORT_SCENARIO_ERROR = "an export's scenario is a string or null"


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
class ItemCount(Message):
    """A count of data items: the result of an ``artifact_copy`` or ``data_import`` item, or a progress entry of a
    ``data_import`` item.

    JSON keys:

    - ``items`` (integer): the number of items, from 0: the artifact items that a copy stored, the items that an
      import stored, or, in a progress entry of a trajectory import, the items stored so far.

    Purpose: the data service's ``ArtifactCopy`` and ``DataImport`` store it; the transfer status route
    (``transfer_json``) shows the result and the last progress entry of an import.
    """

    items: int

    def __post_init__(self) -> None:
        read_int({"items": self.items}, "items")

    def to_json(self) -> dict[str, JsonValue]:
        return {"items": self.items}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(read_int(value, "items"))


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

    Purpose: the data service's routes make it in ``start_transfer`` (``of_body``); the data service's ``DataImport``
    runs it, and the transfer status route (``transfer_json``) shows its body.
    """

    owner: str
    uri: str
    metadata: dict[str, JsonValue]

    def __post_init__(self) -> None:
        read_text({"owner": self.owner}, "owner")
        if not isinstance(self.uri, str) or "://" not in self.uri:
            raise MessageError(URI_ERROR)
        if not isinstance(self.metadata, Mapping) or self.metadata.get("kind") not in IMPORT_ITEM_KINDS:
            raise MessageError(IMPORT_KIND_ERROR)

    @property
    def kind(self) -> str:
        """The kind of the items that the import stores: ``task`` or ``trajectory``."""
        return str(self.metadata["kind"])

    def to_json(self) -> dict[str, JsonValue]:
        return {"owner": self.owner, "uri": self.uri, "metadata": dict(self.metadata)}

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
            MessageError: ``body`` is not ``{uri, metadata}`` as the class docstring defines them. The message
                names the first check that fails: the ``uri``, the keys, then ``metadata.kind``.
        """
        uri = transfer_uri(body)
        metadata = body.get("metadata")
        if body.keys() != {"uri", "metadata"} or not isinstance(metadata, Mapping):
            raise MessageError(IMPORT_KEYS_ERROR)
        return cls(owner, uri, dict(metadata))


@dataclass(frozen=True)
class DataExportRequest(Message):
    """The payload of a ``data_export`` item: an export of items of one owner to a tar.gz archive at a URI.

    The request body of ``POST /reef/namespaces/{owner}/data/exports`` is this object without ``owner``. A request
    with ``ids`` has no ``kind`` and no ``scenario`` key. Without ``ids``, the export writes every item of the owner
    that matches ``kind`` and ``scenario``.

    JSON keys:

    - ``owner`` (string): the name of the owner whose items the export writes, a name that ``check_owner`` takes;
      the item's scenario holds it too.
    - ``uri`` (string): where the archive goes, such as ``s3://bucket/key`` or ``file:///path``; it holds ``://``.
    - ``ids`` (list of string or null): the IDs of the items to write, 1 to ``MAX_QUERY_LIMIT`` non-empty IDs. Left
      out when null, except that a null that the request gave stays.
    - ``kind`` (string or null): without ``ids``, write only the items of this kind, one of ``ITEM_KINDS``. Left out
      when null, except that a null that the request gave stays.
    - ``scenario`` (string or null): without ``ids``, write only the items that this scenario uses. Left out when
      null, except that a null that the request gave stays.

    Purpose: the data service's routes make it in ``start_transfer`` (``of_body``); the data service's ``DataExport``
    runs it, and the transfer status route (``transfer_json``) shows its body.
    """

    owner: str
    uri: str
    ids: tuple[str, ...] | None = None
    kind: ItemKind | None = None
    scenario: str | None = None
    null_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # An owner is a name that ``check_owner`` takes, also for an item that code outside the data routes makes.
        try:
            check_owner(self.owner)
        except ValueError as error:
            raise MessageError(str(error), key="owner") from error
        if not isinstance(self.uri, str) or "://" not in self.uri:
            raise MessageError(URI_ERROR)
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
            or {"kind", "scenario"} & set(self.null_keys)
        ):
            raise MessageError(EXPORT_IDS_ERROR)
        if self.kind is not None and self.kind not in ITEM_KINDS:
            raise MessageError(EXPORT_KIND_ERROR)
        if self.scenario is not None and not isinstance(self.scenario, str):
            raise MessageError(EXPORT_SCENARIO_ERROR)

    def optional_values(self) -> dict[str, JsonValue]:
        """Each key of ``EXPORT_OPTIONAL_KEYS`` with its JSON value; None for a key that is missing or null."""
        return {"ids": None if self.ids is None else list(self.ids), "kind": self.kind, "scenario": self.scenario}

    def to_json(self) -> dict[str, JsonValue]:
        optional = {
            key: value for key, value in self.optional_values().items() if value is not None or key in self.null_keys
        }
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
                the first check that fails: the ``uri``, the keys, ``ids``, ``kind``, then ``scenario``.
        """
        uri = transfer_uri(body)
        if not body.keys() <= {"uri", *EXPORT_OPTIONAL_KEYS}:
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
                or body.keys() & {"kind", "scenario"}
            ):
                raise MessageError(EXPORT_IDS_ERROR)
        named_kind = body.get("kind")
        kind = next((item_kind for item_kind in ITEM_KINDS if item_kind == named_kind), None)
        if named_kind is not None and kind is None:
            raise MessageError(EXPORT_KIND_ERROR)
        scenario = body.get("scenario")
        if scenario is not None and not isinstance(scenario, str):
            raise MessageError(EXPORT_SCENARIO_ERROR)
        null_keys = tuple(key for key in EXPORT_OPTIONAL_KEYS if key in body and body[key] is None)
        return cls(owner, uri, ids, kind, scenario, null_keys)


@dataclass(frozen=True)
class ExportResult(Message):
    """The result of a ``data_export`` item: what the export wrote.

    JSON keys:

    - ``items`` (integer): the number of items in the archive, from 0.
    - ``bytes`` (integer): the size of the archive in bytes, from 0.

    Purpose: the data service's ``DataExport`` stores it (``run_export``); the transfer status route
    (``transfer_json``) shows it.
    """

    items: int
    size_bytes: int

    def __post_init__(self) -> None:
        read_int({"items": self.items}, "items")
        read_int({"bytes": self.size_bytes}, "bytes")

    def to_json(self) -> dict[str, JsonValue]:
        return {"items": self.items, "bytes": self.size_bytes}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(read_int(value, "items"), read_int(value, "bytes"))


@dataclass(frozen=True)
class DataSyncRequest(Message):
    """The payload of a ``data_sync`` item: a sync of the item's scenario with the items of one owner.

    JSON keys:

    - ``owner`` (string): the non-empty name of the owner whose items the scenario of the item reads. A scenario of
      another owner does not sync.

    Purpose: the data service stores it in ``request_data_sync`` after a data write; control's ``DataSyncWorker``
    reads it.
    """

    owner: str

    def __post_init__(self) -> None:
        read_text({"owner": self.owner}, "owner")

    def to_json(self) -> dict[str, JsonValue]:
        return {"owner": self.owner}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(read_text(value, "owner"))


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
    "Write items of one owner, by ID or by kind and scenario, to a tar.gz archive at a URI.",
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
)
#: A ``data_sync`` item; its result is ``{}``.
DATA_SYNC_KIND_CONTRACT = WorkKind(
    DATA_SYNC_KIND,
    "Sync the item's scenario, when it is loaded and has the owner, with the owner's items: wake its trainers, "
    "whose record selections read the new and changed items.",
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


def check_owner(owner: object) -> str:
    """Return ``owner`` if it is a valid owner: a non-empty string without ``/``, other than ``.`` and ``..``.

    These are the rules of a scenario name. Raise ``ValueError`` otherwise.
    """
    if not isinstance(owner, str) or not owner or "/" in owner or owner in (".", ".."):
        raise ValueError(f"owner must be a non-empty name without '/', got {owner!r}")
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
    "IMPORT_ITEM_KINDS",
    "ITEM_KINDS",
    "MAX_QUERY_LIMIT",
    "OWNER_SCOPED_KINDS",
    "ArtifactCopyRequest",
    "DataExportRequest",
    "DataImportRequest",
    "DataSyncRequest",
    "ExportResult",
    "ItemCount",
    "ItemKind",
    "check_owner",
]
