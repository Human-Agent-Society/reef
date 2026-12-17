"""The queue that tells Control to clean up a deleted scenario and other services to drop local copies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.core.work.queue import EmptyMessage, QueueContract, WorkKind
from reef.protocol.base import JsonValue
from reef.protocol.message import Message, MessageError, read_bool, read_texts

#: The queue of the cleanup items of deleted scenarios. Control's sweep takes them.
DELETES_QUEUE = "scenario_deletes"
#: The kind of a cleanup item.
DELETE_KIND = "scenario_delete"


def cleanup_key(scenario: str) -> str:
    """The shared ordering key for cleanup requests for one scenario."""
    return f"scenario:{scenario}"


@dataclass(frozen=True)
class ScenarioCleanupResult(Message):
    """The result of a ``scenario_delete`` item: what the cleanup of a deleted scenario did.

    ``archived`` is present exactly when ``deleted`` is true.

    JSON keys:

    - ``deleted`` (boolean): whether the scenario was marked deleted, so that the cleanup removed it. False when the
      delete stopped before its mark: the scenario is whole, and the cleanup removed nothing.
    - ``archived`` (list of string): the non-empty archive locations of the scenario's storage. Left out when
      ``deleted`` is false.

    Purpose: control's sweep makes it in ``DeletedScenarioCleanup.clean_up_scenario`` and stores it in ``clean_up``;
    no service reads it.
    """

    deleted: bool
    archived: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        read_bool({"deleted": self.deleted}, "deleted")
        if self.deleted != (self.archived is not None):
            raise MessageError("a cleanup result names its archives exactly when the scenario was deleted")
        if self.archived is not None and (
            not isinstance(self.archived, tuple) or not all(isinstance(path, str) and path for path in self.archived)
        ):
            raise MessageError("archived must be a list of non-empty strings")

    def to_json(self) -> dict[str, JsonValue]:
        if self.archived is None:
            return {"deleted": self.deleted}
        return {"deleted": self.deleted, "archived": list(self.archived)}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        deleted = read_bool(value, "deleted")
        return cls(deleted, read_texts(value, "archived") if deleted else None)


#: A cleanup item: its payload is ``{}``, because the item's scenario names the deleted scenario.
SCENARIO_DELETE_KIND_CONTRACT = WorkKind(
    DELETE_KIND,
    "Remove what Reef keeps of the item's scenario once its delete marked it, and ask the training and samples "
    "services to remove what they keep.",
    EmptyMessage,
    ScenarioCleanupResult,
    EmptyMessage,
)
#: The queue of the cleanup items. Control's sweep takes them; every other process reads them to drop its copies.
SCENARIO_DELETES_CONTRACT = QueueContract(
    DELETES_QUEUE,
    "The cleanups of deleted scenarios, one queued item for each scenario; every service drops its copies of the "
    "scenario when it sees an item.",
    ("control",),
    ("control",),
    (SCENARIO_DELETE_KIND_CONTRACT,),
)
