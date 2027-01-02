"""The kinds of data items and the rules of each kind's content (RFC #1028).

An item's ``metadata.kind`` is one of ``ITEM_KINDS``. The content of an item of each kind follows the rules of that
kind (``ITEM_KIND_RULES``), and every data store checks them when it creates an item (``prepared_items``):

* ``trajectory``: an ATIF document (``TrajectorySample``).
* ``record``: an inference or a report that a scenario made, as ``copied_record`` reads it
  (``reef.storage.scenario.record_items``).
* ``artifact``: a reference to an artifact's files (``check_artifact_content``, ``reef.storage.data.artifact_items``).
* ``task``: a Harbor task directory named after the item, which the store copies into the owner's task file
  partition (``task_partition``), or a ``TaskFilesReference`` to such a directory that the partition already holds.

This module imports no store, so that each store and each kind's own module can import it.
"""

from __future__ import annotations

import hashlib
import pickle
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from reef.core.evaluation.policy import ARTIFACT_KINDS
from reef.core.records_types import stored_record_artifact_id
from reef.core.trajectory.atif_calls import call_shape
from reef.core.trajectory.index import RequestValues
from reef.core.values import check_finite_numbers
from reef.protocol.base import canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import FILES_DIGEST_PATTERN, TrajectorySample
from reef.storage.data.tasks import TaskFilesNotFoundError, TaskFileStore

#: Prefixes the task file partition of an owner. A scenario name never contains ``/``, so no scenario's partition
#: starts with it, and archiving a scenario never moves an owner's task files.
TASK_PARTITION_PREFIX = "data/"
#: The keys of a record item's content.
RECORD_CONTENT_KEYS = frozenset(
    {"agent_record_id", "request_type", "payload", "created_at", "references", "artifact_id"}
)
#: The keys of an artifact item's content.
ARTIFACT_CONTENT_KEYS = frozenset({"source_uri", "kind", "component"})


def json_digest(content: Mapping[str, Any]) -> str:
    """The SHA-256 of the canonical JSON of ``content``: sorted keys, no spaces, UTF-8."""
    encoded = canonical_json(content).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


#: The ``run.session`` of an evaluation call: ``<task_index>:<repeat>:<attempt>``, with ``:verifier`` for a verifier call.
EVALUATION_SESSION = re.compile(r"(0|[1-9][0-9]*):(0|[1-9][0-9]*):([1-9][0-9]*)(?::(verifier))?")


def evaluation_call_location(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The place and the summary of the evaluation call with ``metadata``, from either form of its origin
    (``check_record_origin``): ``evaluation_id`` and the fields of its ``EvaluationCallSummary``. A call kept before
    RFC #1293 has no ``caller`` and no ``label``."""
    origin = metadata["origin"]
    if "run" not in origin:
        return dict(origin["evaluation"])
    found = EVALUATION_SESSION.fullmatch(origin["run"]["session"])
    if found is None:
        raise ValueError(f"{origin['run']['session']!r} is no session of an evaluation call")
    task_index, repeat, attempt, caller = found.groups()
    return {
        "evaluation_id": origin["run"]["id"],
        "task_index": int(task_index),
        "repeat": int(repeat),
        "attempt": int(attempt),
        **origin["call"],
        "caller": caller or "agent",
    }


def evaluation_rollout_id_prefix(evaluation_id: str, task_index: int, repeat: int) -> str:
    """``<evaluation_id>:<task_index>:<repeat>:``, the start of the ID of each call and trajectory of one rollout of an
    evaluation, and of no other rollout's (``evaluation_call_id``, ``evaluation_trajectory_id``)."""
    return f"{evaluation_id}:{task_index}:{repeat}:"


def evaluation_call_id(
    evaluation_id: str, task_index: int, repeat: int, attempt: int, index: int, caller: str = "agent"
) -> str:
    """The record ID of a call of an evaluation rollout: ``<evaluation_id>:<task_index>:<repeat>:<attempt>:<index>``
    for an agent call, and ``<evaluation_id>:<task_index>:<repeat>:<attempt>:verifier:<index>`` for a verifier call."""
    attempt_id = f"{evaluation_rollout_id_prefix(evaluation_id, task_index, repeat)}{attempt}"
    return f"{attempt_id}:{index}" if caller == "agent" else f"{attempt_id}:{caller}:{index}"


def run_session_id_prefix(source: str, run_id: str, session: str) -> str:
    """``<source>:<run_id>:<session>:``, the start of the record ID of each call of one session of a run that is no
    evaluation (RFC #2246), and of no other session's: a ``run_id`` has no ``:``."""
    return f"{source}:{run_id}:{session}:"


def run_call_id(source: str, run_id: str, session: str, index: int) -> str:
    """The record ID of a model call of a run that is no evaluation: ``<source>:<run_id>:<session>:<index>``, with the
    source, the run and the session of the item's origin, and ``index``, an integer from 0 that no other call of the
    session has."""
    return f"{run_session_id_prefix(source, run_id, session)}{index}"


def evaluation_trajectory_id(evaluation_id: str, task_index: int, repeat: int, attempt: int, index: int) -> str:
    """The ID, after ``<scenario>/``, of a trajectory that the verifier of an evaluation rollout wrote:
    ``<evaluation_id>:<task_index>:<repeat>:<attempt>:verifier:trajectory:<index>``."""
    return f"{evaluation_rollout_id_prefix(evaluation_id, task_index, repeat)}{attempt}:verifier:trajectory:{index}"


def task_partition(owner: str) -> str:
    """The task file store partition that keeps the task directories of ``owner``."""
    return TASK_PARTITION_PREFIX + owner


@dataclass(frozen=True)
class TaskFilesReference:
    """The files of a task item that the owner's task file partition already holds.

    Values: ``digest`` is a string that matches ``FILES_DIGEST_PATTERN``: the ``files_digest`` of a task directory
    that a client wrote into the owner's partition (``task_partition``) of the task file store itself. The
    directory has the name of the item, so a reference names no directory name of its own.

    Purpose: the data service makes it from a create or a replace by reference. ``TaskRules`` reads it as the
    content of a task item, in place of a local task directory, and copies no file.
    """

    digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.digest, str) or not FILES_DIGEST_PATTERN.fullmatch(self.digest):
            raise ValueError("a task's files digest is 64 lowercase hexadecimal digits")


def copied_record(item_id: str, content: Mapping[str, Any], origin: str, scenario: str) -> AgentRecord:
    """The copy in ``scenario`` of the record item ``item_id`` with ``content``, made in the scenario ``origin``.

    The copy has the record ID ``item_id``, and the request type, payload, time and artifact ID of ``content``. Each
    reference ``x`` becomes ``<origin>/x``, and so does each entry of a ``references`` list in the payload. Raise
    ``ValueError`` unless ``content`` has the keys ``RECORD_CONTENT_KEYS`` with the types that ``record_item``
    gives them, for an inference or a report, and ``item_id`` is ``<origin>/<agent_record_id>``.
    """
    if not isinstance(content, Mapping) or set(content) != RECORD_CONTENT_KEYS:
        raise ValueError(f"a record item's content has exactly the keys {', '.join(sorted(RECORD_CONTENT_KEYS))}")
    record_id, request_type, payload = content["agent_record_id"], content["request_type"], content["payload"]
    created_at, references = content["created_at"], content["references"]
    if not isinstance(record_id, str) or item_id != f"{origin}/{record_id}":
        raise ValueError(f"a record item made in scenario {origin!r} has the ID {origin}/<agent_record_id>")
    if request_type not in (RequestType.INFERENCE.value, RequestType.REPORT.value):
        raise ValueError("a record item's request_type is 'inference' or 'report'")
    if not isinstance(payload, Mapping):
        raise ValueError("a record item's payload is an object")
    if isinstance(created_at, bool) or not isinstance(created_at, (int, float)):
        raise ValueError("a record item's created_at is a number")
    if not isinstance(references, list) or not all(isinstance(reference, str) for reference in references):
        raise ValueError("a record item's references is a list of strings")
    copied = tuple(f"{origin}/{reference}" for reference in references)
    payload = dict(payload)
    if isinstance(payload.get("references"), list):
        payload["references"] = [f"{origin}/{reference}" for reference in payload["references"]]
    return AgentRecord(
        agent_record_id=item_id,
        scenario=scenario,
        request_type=RequestType(request_type),
        payload=payload,
        created_at=float(created_at),
        references=copied,
        artifact_id=stored_record_artifact_id(content, payload),
    )


def check_artifact_content(content: Mapping[str, Any], *, made_by_scenario: bool) -> None:
    """Raise ``ValueError`` unless ``content`` is the content of an artifact item, as ``reef.storage.data.artifact_items``
    defines it.

    ``made_by_scenario`` is whether the item has an ``origin``. Every value is a non-empty string or null;
    ``kind`` is an ``ArtifactKind`` or null; a client's item has a ``source_uri`` and no ``component``, and an item
    that a scenario made has a ``component``.
    """
    if set(content) != ARTIFACT_CONTENT_KEYS:
        raise ValueError(f"an artifact item's content holds exactly {sorted(ARTIFACT_CONTENT_KEYS)}")
    for key in sorted(content):
        value = content[key]
        if value is not None and not (isinstance(value, str) and value):
            raise ValueError(f"an artifact item's content.{key} is a non-empty string or null")
    if content["kind"] not in (None, *ARTIFACT_KINDS):
        raise ValueError(f"an artifact item's content.kind is one of {ARTIFACT_KINDS} or null")
    if made_by_scenario and content["component"] is None:
        raise ValueError("the artifact item of a scenario's artifact names its component")
    if not made_by_scenario and (content["source_uri"] is None or content["component"] is not None):
        raise ValueError("a client's artifact item names its source_uri, and no component")


class ItemKindRules(ABC):
    """The content rules of one item kind.

    Values: ``kind`` is the kind, one of ``ITEM_KINDS``. ``stored_digest(owner, item_id, content, metadata,
    task_files)`` checks ``content``, the content of the new item ``item_id`` of ``owner`` with the created
    ``metadata``, against the kind's rules, and returns the digest of the content that the store keeps. It raises
    ``ValueError`` for content that breaks the rules. ``request_values`` is None, or the values that the store keeps
    of the calls that it wrote last; it changes the work of a record's digest, not the digest.

    Purpose: ``ITEM_KIND_RULES`` holds one per kind; ``prepared_items`` calls it for each item of a create.
    """

    @property
    @abstractmethod
    def kind(self) -> str: ...

    @abstractmethod
    def stored_digest(
        self,
        owner: str,
        item_id: str,
        content: object,
        metadata: Mapping[str, Any],
        task_files: TaskFileStore,
        request_values: RequestValues | None = None,
    ) -> str: ...


class JsonItemRules(ItemKindRules):
    """The rules of a kind whose content is a JSON object: its digest is ``json_digest``, after ``check_json``."""

    def stored_digest(
        self,
        owner: str,
        item_id: str,
        content: object,
        metadata: Mapping[str, Any],
        task_files: TaskFileStore,
        request_values: RequestValues | None = None,
    ) -> str:
        if not isinstance(content, Mapping):
            raise ValueError(f"{self.kind} item {item_id!r} needs a JSON object as its content")
        check_finite_numbers(content, f"{self.kind} item {item_id!r} content")
        self.check_json(item_id, content, metadata)
        return json_digest(content)

    @abstractmethod
    def check_json(self, item_id: str, content: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` unless ``content`` follows the kind's rules."""


class TrajectoryRules(JsonItemRules):
    """A trajectory's content is an ATIF document."""

    kind = "trajectory"

    def check_json(self, item_id: str, content: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        TrajectorySample(content)


class RecordRules(JsonItemRules):
    """A record's content and ID are what ``copied_record`` reads, for the scenario of its ``origin``. The record ID of
    an evaluation call is the ``evaluation_call_id`` of its place (``evaluation_call_location``). The record ID of a call of another
    run is a ``run_call_id`` of its ``origin.source`` and ``origin.run``.

    Its digest is ``json_digest`` of the content without ``created_at``, as the record store's retry fingerprint,
    so a client's retry with a new time matches.
    """

    kind = "record"

    def stored_digest(
        self,
        owner: str,
        item_id: str,
        content: object,
        metadata: Mapping[str, Any],
        task_files: TaskFileStore,
        request_values: RequestValues | None = None,
    ) -> str:
        if not isinstance(content, Mapping):
            raise ValueError(f"record item {item_id!r} needs a JSON object as its content")
        # A record is a call that has already run. Refusing its numbers here would lose the call.
        self.check_json(item_id, content, metadata)
        return record_digest(content, request_values)

    def check_json(self, item_id: str, content: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        origin = metadata["origin"]["scenario"]
        record = copied_record(item_id, content, origin, origin)
        is_evaluation = metadata["origin"].get("source") == "evaluation"
        location = evaluation_call_location(metadata) if is_evaluation else None
        if location is not None and record.agent_record_id != f"{origin}/" + evaluation_call_id(
            location["evaluation_id"],
            location["task_index"],
            location["repeat"],
            location["attempt"],
            location["index"],
            location.get("caller", "agent"),
        ):
            raise ValueError(
                f"an evaluation call has the ID {origin}/<evaluation_id>:<task_index>:<repeat>:<attempt>:<index>,"
                " with verifier: before the index of a verifier call"
            )
        run = None if is_evaluation else metadata["origin"].get("run")
        if run is not None:
            prefix = f"{origin}/" + run_session_id_prefix(metadata["origin"]["source"], run["id"], run["session"])
            if (
                record.request_type is not RequestType.INFERENCE
                or record.agent_record_id != f"{prefix}{metadata['origin']['call']['index']}"
            ):
                raise ValueError(
                    f"a call of a run is an inference with the ID {origin}/<source>:<run id>:<session>:<index>,"
                    " with the index of its summary"
                )


def record_digest(content: Mapping[str, Any], request_values: RequestValues | None = None) -> str:
    """The digest of a record item's ``content``: ``json_digest`` without ``created_at``.

    An agent sends its whole conversation again in each call. With ``request_values``, only the messages that they do
    not hold are encoded; the digest is the same either way, and so is the error for content that is no JSON."""
    digested = {key: value for key, value in content.items() if key != "created_at"}
    try:
        encoded = None if request_values is None else record_json(digested, request_values)
    except (TypeError, ValueError, AttributeError, LookupError, RecursionError):
        # ``json_digest`` judges content that is no JSON. A message without an ATIF form has a digest, and ``call_key``
        # reports it when the store links the record.
        encoded = None
    return json_digest(digested) if encoded is None else hashlib.sha256(b"".join(encoded)).hexdigest()


def value_json(value: object) -> list[bytes]:
    """The parts of the UTF-8 ``canonical_json`` of ``value``. The long lists of integers in the response of a call, its
    token IDs, are encoded by orjson, which writes them the same and about 8 times faster."""
    if type(value) is dict and all(type(key) is str for key in value):
        return object_json(value, {})
    if type(value) is list and len(value) > 100 and set(map(type, value)) == {int}:
        try:
            return [orjson.dumps(value)]
        except orjson.JSONEncodeError:
            pass  # An integer over 64 bits.
    return [canonical_json(value).encode("utf-8")]


def object_json(members: Mapping[str, Any], encoded: Mapping[str, Sequence[bytes]]) -> list[bytes]:
    """The parts, in order, of the UTF-8 ``canonical_json`` of ``members``, an object with string keys. ``encoded``
    holds the parts of some of its values by key; the others are encoded here."""
    parts = [b"{"]
    for position, key in enumerate(sorted(members)):
        parts.append(f"{',' if position else ''}{canonical_json(key)}:".encode())
        parts.extend(encoded[key] if key in encoded else value_json(members[key]))
    parts.append(b"}")
    return parts


def record_json(content: Mapping[str, Any], request_values: RequestValues) -> list[bytes] | None:
    """The parts of the UTF-8 ``canonical_json`` of the record content ``content``, with each request message encoded
    by ``request_values``. None when the payload has no message list, or holds something that ``canonical_json`` must
    judge itself: a payload that is no ``dict``, a key that is no string, or a message that is no JSON or is too deep
    for pickle."""
    payload = content.get("payload")
    # ``canonical_json`` takes only a ``dict`` as an object, and writes a key that is no string as a string.
    if not isinstance(payload, dict) or not all(
        isinstance(key, str) for members in (content, payload) for key in members
    ):
        return None
    shape = call_shape(payload)
    if shape is None:
        return None
    try:
        values = [request_values.value(message, shape.provider) for message in payload[shape.message_field]]
    except (TypeError, ValueError, pickle.PicklingError):
        return None
    message_list = [b"["]
    for value in values:
        if value.provider_json is None:
            return None
        message_list += (value.provider_json, b",")
    if values:
        message_list.pop()
    message_list.append(b"]")
    return object_json(content, {"payload": object_json(payload, {shape.message_field: message_list})})


class ArtifactRules(JsonItemRules):
    """An artifact's content is what ``check_artifact_content`` takes; a scenario made the item when it has an
    ``origin``."""

    kind = "artifact"

    def check_json(self, item_id: str, content: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
        check_artifact_content(content, made_by_scenario="origin" in metadata)


class TaskRules(ItemKindRules):
    """A task's content is a Harbor task directory named after the item, or a ``TaskFilesReference``.

    The store copies a directory into the owner's task file partition. For a reference, the partition must already
    hold a complete directory of the reference's digest, named after the item, and the store copies nothing. Either
    way, the digest names stored files. ``stored_digest`` raises ``TaskFilesNotFoundError`` for a reference to a
    directory that the partition does not hold.
    """

    kind = "task"

    def stored_digest(
        self,
        owner: str,
        item_id: str,
        content: object,
        metadata: Mapping[str, Any],
        task_files: TaskFileStore,
        request_values: RequestValues | None = None,
    ) -> str:
        if isinstance(content, TaskFilesReference):
            if not task_files.contains(task_partition(owner), content.digest, item_id):
                raise TaskFilesNotFoundError(
                    f"the task file store holds no task directory {item_id!r} with digest {content.digest} for"
                    f" {owner!r}"
                )
            task_files.reused(task_partition(owner), content.digest)
            return content.digest
        if not isinstance(content, Path) or not content.is_dir():
            raise ValueError(f"task item {item_id!r} needs a task directory or a reference as its content")
        if content.name != item_id:
            raise ValueError(f"task item {item_id!r} needs a task directory of the same name")
        return task_files.write(task_partition(owner), content)


#: The rules of each item kind.
ITEM_KIND_RULES: dict[str, ItemKindRules] = {
    rules.kind: rules for rules in (TrajectoryRules(), TaskRules(), RecordRules(), ArtifactRules())
}

__all__ = [
    "ARTIFACT_CONTENT_KEYS",
    "EVALUATION_SESSION",
    "ITEM_KIND_RULES",
    "RECORD_CONTENT_KEYS",
    "TASK_PARTITION_PREFIX",
    "ArtifactRules",
    "ItemKindRules",
    "JsonItemRules",
    "RecordRules",
    "TaskFilesReference",
    "TaskRules",
    "TrajectoryRules",
    "check_artifact_content",
    "copied_record",
    "evaluation_call_id",
    "evaluation_call_location",
    "evaluation_trajectory_id",
    "json_digest",
    "run_call_id",
    "run_session_id_prefix",
    "task_partition",
]
