"""Validate new data items and compute stored digests for creates and replacements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from reef.core.trajectory.index import RequestValues
from reef.core.work.data import check_owner
from reef.storage.data.item_kinds import ITEM_KIND_RULES, TaskFilesReference
from reef.storage.data.items import NewItem, StoredItem
from reef.storage.data.metadata import check_item_id, created_metadata
from reef.storage.data.tasks import TaskFileStore

#: The old spelling of the artifact kind ``harness`` that a create still takes from a client. The store keeps
#: ``harness``.
LEGACY_HARNESS_KIND = "harness_plugin"


def generation_origin(
    prepared: Sequence[tuple[NewItem, Mapping[str, Any], str]], generation: str | None
) -> str | None:
    """The origin scenario whose ``generation`` a ``create`` of ``prepared`` checks, or None without a generation.

    Raise ``ValueError`` unless every item is a record item of one origin scenario.
    """
    if generation is None:
        return None
    origins = {metadata["origin"]["scenario"] for _, metadata, _ in prepared if metadata["kind"] == "record"}
    if len(origins) != 1 or any(metadata["kind"] != "record" for _, metadata, _ in prepared):
        raise ValueError("a create with a generation writes record items of one origin scenario")
    return origins.pop()


def check_record_artifact(item: NewItem, metadata: Mapping[str, Any], digest: str, stored: StoredItem | None) -> None:
    """A mismatched origin is legal only for a retry of an unchanged record from an older release."""
    if metadata["kind"] != "record" or not isinstance(item.content, Mapping):
        return
    origin = metadata["origin"]
    if origin["artifact_id"] == item.content["artifact_id"]:
        return
    if (
        stored is not None
        and stored.kind == "record"
        and stored.digest == digest
        and stored.metadata["origin"] == origin
    ):
        return
    raise ValueError("a record must name the same artifact_id in metadata.origin and content")


def replaced_task_digest(
    owner: str, item: StoredItem, files: Path | TaskFilesReference, task_files: TaskFileStore
) -> str:
    """The digest of the task files ``files`` that ``replace_task`` gives the stored ``item``, after it copied a
    directory into the owner's task file partition, or checked that the partition holds the directory of a reference.
    Raise ``ValueError`` unless ``item`` is a task item and ``files`` is a directory named after it or a reference;
    raise ``TaskFilesNotFoundError`` for a reference that the partition does not hold."""
    if item.metadata["kind"] != "task":
        raise ValueError(
            f"item {item.item_id!r} is a {item.metadata['kind']} item; only a task's files can be replaced"
        )
    return ITEM_KIND_RULES["task"].stored_digest(owner, item.item_id, files, item.metadata, task_files)


def replaced_trajectory_digest(item: StoredItem, content: Mapping[str, Any], task_files: TaskFileStore) -> str:
    """The digest of the content ``content`` that ``replace_trajectory`` gives the stored ``item``. Raise
    ``ValueError`` unless ``item`` is a trajectory item and ``content`` follows the rules of a trajectory's content."""
    if item.metadata["kind"] != "trajectory":
        raise ValueError(
            f"item {item.item_id!r} is a {item.metadata['kind']} item; only a trajectory's content can be replaced"
        )
    rules = ITEM_KIND_RULES["trajectory"]
    return rules.stored_digest(item.owner, item.item_id, content, item.metadata, task_files)


def prepared_items(
    owner: str,
    items: Sequence[NewItem],
    task_files: TaskFileStore,
    request_values: RequestValues | None = None,
) -> list[tuple[NewItem, dict[str, Any], str]]:
    """Check a ``create`` call and return each item with its created metadata and digest.

    Each item's content follows the rules of its kind (``ITEM_KIND_RULES``). An artifact of the kind
    ``LEGACY_HARNESS_KIND`` gets the kind ``harness``, and its digest covers ``harness``. A task directory is copied
    into the owner's task file partition, so its digest names stored files. The copy happens before the store checks
    for conflicts; files are kept by digest, so a refused call leaves at most an unused copy. ``request_values`` is as in
    ``ItemKindRules``. Raise ``ValueError`` for
    an invalid owner, ID, metadata or content, or for an ID given twice, and ``TaskFilesNotFoundError`` for a task
    reference that the owner's partition does not hold.
    """
    check_owner(owner)
    prepared: list[tuple[NewItem, dict[str, Any], str]] = []
    seen: set[str] = set()
    for item in items:
        check_item_id(item.item_id)
        if item.item_id in seen:
            raise ValueError(f"item {item.item_id!r} is given twice")
        seen.add(item.item_id)
        metadata = created_metadata(owner, item.metadata)
        if (
            metadata["kind"] == "artifact"
            and isinstance(item.content, Mapping)
            and item.content.get("kind") == LEGACY_HARNESS_KIND
        ):
            item = replace(item, content={**item.content, "kind": "harness"})
        rules = ITEM_KIND_RULES[metadata["kind"]]
        digest = rules.stored_digest(owner, item.item_id, item.content, metadata, task_files, request_values)
        prepared.append((item, metadata, digest))
    return prepared
