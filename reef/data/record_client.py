"""Control's record persistence and audit reads through the Data Service."""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import quote

from reef.core.errors import ScenarioNotFoundError
from reef.core.messages import read_bool
from reef.core.values import JsonValue
from reef.data.client import RemoteWorkQueue
from reef.protocol.http.data import object_value
from reef.protocol.http.records import record_from_json
from reef.protocol.http.resources import data_path
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.coordination.work_queue import WorkConflictError
from reef.storage.scenario.records import RecordAccess, RecordConflictError


class RemoteRecords(RecordAccess):
    """Record operations over an authenticated ``RemoteWorkQueue`` HTTP client.

    Values contain the transport of one service identity and deployment. Each write sends the original record
    IDs and timestamps. Data deduplicates identical IDs and content, including retries after a lost response.
    Control retains scenario creation and consumer wakeup; this adapter only persists and reads records.
    """

    def __init__(self, queue: RemoteWorkQueue) -> None:
        self.queue = queue

    def append(self, item: AgentRecord) -> tuple[AgentRecord, bool]:
        """Persist ``item``, returning the stored receipt and whether Data inserted it."""
        try:
            response = self.queue.request_json(
                "POST", data_path("records", "append"), {"record": item.to_json()}, missing_ok=True
            )
        except WorkConflictError as error:
            raise RecordConflictError(str(error)) from error
        if response is None:
            raise ScenarioNotFoundError(f"unknown scenario {item.scenario!r}")
        fields = object_value(response, "record response")
        return record_from_json(fields.get("record")), read_bool(fields, "inserted")

    def append_many(self, items: Sequence[AgentRecord]) -> tuple[tuple[AgentRecord, ...], bool]:
        """Persist one ordered batch atomically, returning its receipts and whether any record was new."""
        if not items:
            raise ValueError("a record batch must not be empty")
        try:
            response = self.queue.request_json(
                "POST",
                data_path("records", "append-batch"),
                {"records": [item.to_json() for item in items]},
                missing_ok=True,
            )
        except WorkConflictError as error:
            raise RecordConflictError(str(error)) from error
        if response is None:
            raise ScenarioNotFoundError(f"unknown scenario {items[0].scenario!r}")
        fields = object_value(response, "record batch response")
        records = fields.get("records")
        if not isinstance(records, list) or len(records) != len(items):
            raise ValueError("record batch response must contain one receipt per submitted record")
        return tuple(record_from_json(record) for record in records), read_bool(fields, "inserted")

    def read(self, scenario: str, record_id: str) -> dict[str, JsonValue] | None:
        """Read one retained record detail in ``scenario``, or None when it is absent."""
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("record_id must be a nonempty string")
        # Percent-encode dots too: an opaque receipt must never become a URL path traversal.
        encoded_id = quote(record_id, safe="").replace(".", "%2E")
        response = self.queue.request_json(
            "GET", data_path("records", "read", encoded_id), params={"scenario": scenario}, missing_ok=True
        )
        return None if response is None else object_value(response.get("record"), "record detail")

    def read_many(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 50, request_type: RequestType | None = None
    ) -> dict[str, JsonValue]:
        """Read one retained metadata page, preserving the public record listing response."""
        params: dict[str, str | int] = {"scenario": scenario, "after_sequence": after_sequence, "limit": limit}
        if request_type is not None:
            params["request_type"] = request_type.value
        response = self.queue.request_json("GET", data_path("records", "list"), params=params, missing_ok=True)
        if response is None:
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        fields = object_value(response, "record page")
        fields.pop("resume_after_sequence", None)
        return fields


__all__ = ["RemoteRecords", "record_from_json"]
