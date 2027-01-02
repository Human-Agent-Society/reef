"""The queue that tells Control to clean up a deleted scenario and other services to drop local copies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self

from reef.core.message_fields import BOOLEAN, TEXT, listed
from reef.core.messages import DeclarativeMessage, EmptyMessage, message_field
from reef.core.work.queue import QueueContract, WorkKind
from reef.protocol.base import JsonValue, MessageError

#: The queue of the cleanup items of deleted scenarios. Control's sweep takes them.
DELETES_QUEUE = "scenario_deletes"
#: The kind of a cleanup item.
DELETE_KIND = "scenario_delete"


def cleanup_key(scenario: str) -> str:
    """The shared ordering key for cleanup requests for one scenario."""
    return f"scenario:{scenario}"


class ScenarioCleanupResult(DeclarativeMessage):
    """The result of a ``scenario_delete`` item: what the cleanup of a deleted scenario did.

    ``archived`` is present exactly when ``deleted`` is true.

    Purpose: control's sweep makes it in ``DeletedScenarioCleanup.clean_up_scenario`` and stores it in ``clean_up``;
    no service reads it.
    """

    deleted: bool = message_field(
        "deleted",
        BOOLEAN,
        "whether the scenario was marked deleted, so that the cleanup removed it. False when the delete stopped "
        "before its mark: the scenario is whole, and the cleanup removed nothing.",
    )
    archived: tuple[str, ...] | None = message_field(
        "archived",
        listed(TEXT),
        "the non-empty archive locations of the scenario's storage. Left out when ``deleted`` is false.",
        default=None,
        omit_default=True,
    )

    def check_values(self) -> None:
        if self.deleted != (self.archived is not None):
            raise MessageError("a cleanup result names its archives exactly when the scenario was deleted")

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        # A result that removed nothing has no archives, whatever else its object holds.
        return cls(False) if value.get("deleted") is False else super().from_json(value)


#: A cleanup item: its payload is ``{}``, because the item's scenario names the deleted scenario.
SCENARIO_DELETE_KIND_CONTRACT = WorkKind(
    DELETE_KIND,
    "Remove what Reef keeps of the item's scenario once its delete marked it, and ask the training "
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
