"""The messages of the ``data`` and ``data_sync`` queues keep the JSON that the code stored before them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from reef.core.work.data import (
    ARTIFACT_COPY_KIND,
    DATA_CONTRACT,
    DATA_EXPORT_KIND,
    DATA_IMPORT_KIND,
    DATA_SYNC_CONTRACT,
    DATA_SYNC_KIND,
    EXPORT_SET_KINDS,
    ITEM_KINDS,
    MAX_QUERY_LIMIT,
    DataExportRequest,
    DataImportRequest,
    DataSyncRequest,
    ExportResult,
    ExportSet,
    ItemCount,
)
from reef.core.work.queue import WorkItem
from reef.protocol.base import MessageError

URI = "s3://bucket/prefix"


def old_check(kind: str, body: Mapping[str, Any]) -> str | None:
    """The checks of ``start_transfer`` before the messages, which raised ``ValueError``: its message, or None."""
    uri = body.get("uri")
    if not isinstance(uri, str) or "://" not in uri:
        return "a transfer names a uri such as s3://bucket/prefix or file:///path"
    if kind == DATA_IMPORT_KIND:
        if body.keys() != {"uri", "metadata"} or not isinstance(body["metadata"], Mapping):
            return "an import holds only 'uri' and 'metadata', an object"
        if body["metadata"].get("kind") not in ("task", "trajectory"):
            return "an import's metadata.kind is one of task, trajectory"
        return None
    if not body.keys() <= {"uri", "ids", "kind", "scenario", "set"}:
        return "an export holds 'uri', and 'ids', 'set', or the query fields 'kind' and 'scenario'"
    ids = body.get("ids")
    if ids is not None and (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= MAX_QUERY_LIMIT
        or not all(isinstance(item_id, str) and item_id for item_id in ids)
        or body.keys() & {"kind", "scenario", "set"}
    ):
        return f"an export's ids are 1 to {MAX_QUERY_LIMIT} item IDs, without query fields or 'set'"
    if body.get("kind") is not None and body["kind"] not in ITEM_KINDS:
        return f"an export's kind is one of {', '.join(ITEM_KINDS)}"
    return None


IMPORT_BODIES = [
    {"uri": URI, "metadata": {"kind": "task"}},
    {"uri": URI, "metadata": {"kind": "trajectory", "scenarios": {"math": "train"}, "tags": ["a"]}},
    {"uri": "x", "metadata": {"kind": "task"}},
    {"metadata": {"kind": "task"}},
    {"uri": URI},
    {"uri": URI, "metadata": {"kind": "task"}, "owner": "other"},
    {"uri": URI, "metadata": ["task"]},
    {"uri": URI, "metadata": {"kind": "record"}},
    {"uri": URI, "metadata": {}},
]
EXPORT_BODIES = [
    {"uri": URI},
    {"uri": URI, "ids": ["t1", "t2"]},
    {"uri": URI, "ids": None},
    {"uri": URI, "ids": None, "kind": "task"},
    {"uri": URI, "kind": "trajectory", "scenario": "math"},
    {"uri": URI, "kind": None, "scenario": None},
    {"uri": URI, "scenario": ""},
    {"uri": 5},
    {"uri": URI, "owner": "other"},
    {"uri": URI, "ids": []},
    {"uri": URI, "ids": [""]},
    {"uri": URI, "ids": "t1"},
    {"uri": URI, "ids": ["t"] * (MAX_QUERY_LIMIT + 1)},
    {"uri": URI, "ids": ["t1"], "kind": None},
    {"uri": URI, "ids": ["t1"], "scenario": "math"},
    {"uri": URI, "kind": "model"},
    {"uri": URI, "kind": 5},
]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kind", "message_type", "body"),
    [(DATA_IMPORT_KIND, DataImportRequest, body) for body in IMPORT_BODIES]
    + [(DATA_EXPORT_KIND, DataExportRequest, body) for body in EXPORT_BODIES],
)
def test_a_transfer_request_checks_the_body_as_the_route_did_and_stores_the_same_payload(
    kind: str, message_type: type[DataImportRequest] | type[DataExportRequest], body: dict[str, Any]
) -> None:
    expected = old_check(kind, body)
    if expected is not None:
        with pytest.raises(MessageError) as raised:
            message_type.of_body("acme", body)
        assert str(raised.value) == expected
        return
    request = message_type.of_body("acme", body)
    # The route stored {"owner": owner, **body}.
    stored = {"owner": "acme", **body}
    assert request.to_json() == stored and request.body() == body
    assert message_type.from_json(stored) == request
    item = WorkItem("data", f"{kind}:1", "acme", kind, stored)
    assert DATA_CONTRACT.work_kind(kind).payload_of(item) == request


@pytest.mark.unit
@pytest.mark.parametrize("scenario", [5, ["math"], {"name": "math"}, True])
def test_an_export_refuses_a_scenario_that_is_not_a_string(scenario: object) -> None:
    # The route stored such a request; the data store then refused the scenario as an owner name when the export ran.
    with pytest.raises(MessageError, match="an export's scenario is a string or null"):
        DataExportRequest.of_body("acme", {"uri": URI, "scenario": scenario})


@pytest.mark.unit
def test_an_export_refuses_a_kind_that_the_old_check_could_not_compare() -> None:
    # The old check raised TypeError for an unhashable kind: ``[...] in KINDS``, a dict.
    with pytest.raises(MessageError, match="an export's kind is one of"):
        DataExportRequest.of_body("acme", {"uri": URI, "kind": ["task"]})


@pytest.mark.unit
def test_a_stored_transfer_payload_without_an_owner_or_with_another_key_is_refused() -> None:
    with pytest.raises(MessageError, match="owner must be a non-empty string"):
        DataImportRequest.from_json({"uri": URI, "metadata": {"kind": "task"}})
    with pytest.raises(MessageError, match="an export holds 'uri'"):
        DataExportRequest.from_json({"owner": "acme", "uri": URI, "limit": 5})
    with pytest.raises(MessageError, match="the fields of null_keys are None"):
        DataExportRequest("acme", URI, scenario="math", null_keys=("scenario",))
    with pytest.raises(MessageError, match="null_keys are sorted keys"):
        DataExportRequest("acme", URI, null_keys=("owner",))


@pytest.mark.unit
def test_the_results_and_the_progress_keep_their_json() -> None:
    assert ItemCount(3).to_json() == {"items": 3} and ItemCount.from_json({"items": 3}) == ItemCount(3)
    assert ExportResult(4, 1024).to_json() == {"items": 4, "bytes": 1024}
    assert ExportResult.from_json({"items": 4, "bytes": 1024}) == ExportResult(4, 1024)
    for malformed in ({}, {"items": -1}, {"items": "3"}, {"items": True}):
        with pytest.raises(MessageError, match="items must be an integer from 0"):
            ItemCount.from_json(malformed)
    with pytest.raises(MessageError, match="bytes must be an integer from 0"):
        ExportResult.from_json({"items": 4})
    stored = WorkItem(
        "data",
        "data_import:1",
        "acme",
        DATA_IMPORT_KIND,
        {"owner": "acme", "uri": URI, "metadata": {"kind": "trajectory"}},
        state="finished",
        ended_at=1.0,
        result={"items": 5},
        progress=({"items": 2}, {"items": 5}),
    )
    kind = DATA_CONTRACT.work_kind(DATA_IMPORT_KIND)
    assert kind.result_of(stored) == ItemCount(5)
    assert kind.progress_of(stored) == (ItemCount(2), ItemCount(5))
    copy = WorkItem("data", "c:1", "math", ARTIFACT_COPY_KIND, {}, state="finished", ended_at=1.0, result={"items": 0})
    assert DATA_CONTRACT.work_kind(ARTIFACT_COPY_KIND).result_of(copy) == ItemCount(0)


@pytest.mark.unit
def test_a_data_sync_request_keeps_its_owner() -> None:
    assert DataSyncRequest("acme").to_json() == {"owner": "acme"}
    item = WorkItem("data_sync", "data_sync:math:1", "math", DATA_SYNC_KIND, {"owner": "acme"})
    assert DATA_SYNC_CONTRACT.work_kind(DATA_SYNC_KIND).payload_of(item) == DataSyncRequest("acme")
    for malformed in ({}, {"owner": ""}, {"owner": 5}):
        with pytest.raises(MessageError, match="owner must be a non-empty string"):
            DataSyncRequest.from_json(malformed)


@pytest.mark.unit
def test_direct_exports_refuse_values_that_cannot_be_read_back() -> None:
    with pytest.raises(MessageError, match="item IDs"):
        DataExportRequest("owner", URI, ids=(1,))
    with pytest.raises(MessageError, match="scenario is a string"):
        DataExportRequest("owner", URI, scenario=5)


@pytest.mark.parametrize("owner", ["", "a/b", ".", "..", 7])
def test_an_export_request_refuses_an_owner_that_is_no_owner_name(owner: object) -> None:
    # Code outside the data routes can make the item through the contract, so the message checks the owner itself.
    with pytest.raises(MessageError, match="owner") as raised:
        DataExportRequest(owner, URI)  # type: ignore[arg-type]
    assert raised.value.key == "owner"


@pytest.mark.unit
@pytest.mark.parametrize(("kind", "name"), [("benchmark", "bench-a"), ("trajectory_set", "day/1")])
def test_an_export_set_and_request_round_trip(kind: str, name: str) -> None:
    export_set = ExportSet.from_json({"kind": kind, "name": name})
    assert export_set.kind in EXPORT_SET_KINDS
    assert export_set.to_json() == {"kind": kind, "name": name}
    body: dict[str, Any] = {"uri": URI, "set": {"kind": kind, "name": name}}
    request = DataExportRequest.of_body("acme", body)
    stored = {"owner": "acme", **body}
    assert request.set == export_set
    assert request.to_json() == stored and request.body() == body
    assert DataExportRequest.from_json(stored) == request
    item = WorkItem("data", f"{DATA_EXPORT_KIND}:1", "acme", DATA_EXPORT_KIND, stored)
    assert DATA_CONTRACT.work_kind(DATA_EXPORT_KIND).payload_of(item) == request


@pytest.mark.unit
def test_an_export_request_refuses_null_set_and_keeps_backwards_compatibility() -> None:
    without_set = {"owner": "acme", "uri": URI, "kind": "task", "scenario": "math"}
    parsed = DataExportRequest.from_json(without_set)
    assert parsed.set is None and parsed.null_keys == ()
    assert "set" not in parsed.to_json()
    assert parsed.to_json() == without_set

    with pytest.raises(MessageError, match="an export's set is an object"):
        DataExportRequest.of_body("acme", {"uri": URI, "set": None})

    with pytest.raises(MessageError, match="an export's set cannot be combined"):
        DataExportRequest.of_body("acme", {"uri": URI, "set": None, "kind": "task"})

    with pytest.raises(MessageError, match="null_keys are sorted keys"):
        DataExportRequest("acme", URI, null_keys=("set",))

    with pytest.raises(MessageError, match="an export's set cannot be combined"):
        DataExportRequest("acme", URI, set=ExportSet("benchmark", "math"), null_keys=("kind",))


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw_set",
    [
        "bench-a",
        ["benchmark", "bench-a"],
        {},
        {"kind": "benchmark"},
        {"name": "bench-a"},
        {"kind": "benchmark", "name": "bench-a", "extra": 1},
        {"kind": "collection", "name": "bench-a"},
        {"kind": ["benchmark"], "name": "bench-a"},
        {"kind": "benchmark", "name": ""},
        {"kind": "benchmark", "name": 5},
    ],
)
def test_an_export_refuses_an_invalid_set(raw_set: object) -> None:
    with pytest.raises(MessageError, match="an export's set is an object"):
        DataExportRequest.of_body("acme", {"uri": URI, "set": raw_set})


@pytest.mark.unit
def test_direct_export_set_refuses_invalid_values() -> None:
    with pytest.raises(MessageError, match="an export's set is an object"):
        ExportSet("collection", "bench-a")  # type: ignore[arg-type]
    with pytest.raises(MessageError, match="an export's set is an object"):
        ExportSet(["benchmark"], "bench-a")  # type: ignore[arg-type]
    with pytest.raises(MessageError, match="an export's set is an object"):
        ExportSet("benchmark", "")
    with pytest.raises(MessageError, match="an export's set is an object"):
        ExportSet("benchmark", 5)  # type: ignore[arg-type]
    with pytest.raises(MessageError, match="an export's set is an object"):
        DataExportRequest("acme", URI, set={"kind": "benchmark", "name": "bench-a"})  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "pattern"),
    [
        ({"uri": URI, "ids": ["t1"], "set": {"kind": "benchmark", "name": "b"}}, "without query fields or 'set'"),
        ({"uri": URI, "ids": ["t1"], "set": None}, "without query fields or 'set'"),
        ({"uri": URI, "set": {"kind": "benchmark", "name": "b"}, "ids": None}, "cannot be combined"),
        ({"uri": URI, "set": {"kind": "benchmark", "name": "b"}, "kind": "task"}, "cannot be combined"),
        ({"uri": URI, "set": {"kind": "benchmark", "name": "b"}, "kind": None}, "cannot be combined"),
        ({"uri": URI, "set": {"kind": "benchmark", "name": "b"}, "scenario": "math"}, "cannot be combined"),
        ({"uri": URI, "set": {"kind": "benchmark", "name": "b"}, "scenario": None}, "cannot be combined"),
    ],
)
def test_an_export_body_refuses_set_combined_with_other_selectors(body: dict[str, Any], pattern: str) -> None:
    with pytest.raises(MessageError, match=pattern):
        DataExportRequest.of_body("acme", body)


@pytest.mark.unit
def test_direct_export_request_refuses_set_combined_with_other_selectors() -> None:
    export_set = ExportSet("benchmark", "bench-a")
    with pytest.raises(MessageError, match="without query fields or 'set'"):
        DataExportRequest("acme", URI, ids=("t1",), set=export_set)
    with pytest.raises(MessageError, match="null_keys are sorted keys among ids, kind, scenario"):
        DataExportRequest("acme", URI, ids=("t1",), null_keys=("set",))
    with pytest.raises(MessageError, match="cannot be combined"):
        DataExportRequest("acme", URI, kind="task", set=export_set)
    with pytest.raises(MessageError, match="cannot be combined"):
        DataExportRequest("acme", URI, scenario="math", set=export_set)
    for key in ("ids", "kind", "scenario"):
        with pytest.raises(MessageError, match="cannot be combined"):
            DataExportRequest("acme", URI, null_keys=(key,), set=export_set)
    with pytest.raises(MessageError, match="null_keys are sorted keys among ids, kind, scenario"):
        DataExportRequest("acme", URI, null_keys=("set",), set=export_set)
    with pytest.raises(MessageError, match="an export's set is an object"):
        DataExportRequest("acme", URI, set={"kind": "benchmark", "name": "b"}, null_keys=("scenario",))  # type: ignore[arg-type]
