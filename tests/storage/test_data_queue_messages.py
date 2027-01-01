"""The messages of the ``data`` and ``data_sync`` queues keep the JSON that the code stored before them."""

from __future__ import annotations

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
    IMPORT_SET_KEYS,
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
from reef.storage.data.sets import HOLD_ITEM_KINDS, SET_KEYS

URI = "s3://bucket/prefix"


URI_ERROR = "a transfer names a uri such as s3://bucket/prefix or file:///path"
IMPORT_ERROR = "an import holds 'uri', 'metadata', an object, and optionally 'set_instances', an object"
IMPORT_KIND_ERROR = "an import's metadata.kind is one of task, trajectory"
EXPORT_ERROR = "an export holds 'uri', and 'ids', 'set', or the query fields 'kind' and 'scenario'"
IDS_ERROR = f"an export's ids are 1 to {MAX_QUERY_LIMIT} item IDs, without query fields or 'set'"
EXPORT_KIND_ERROR = f"an export's kind is one of {', '.join(ITEM_KINDS)}"
#: The body of each request, and its error, or None for a valid body.
IMPORT_BODIES: list[tuple[dict[str, Any], str | None]] = [
    ({"uri": URI, "metadata": {"kind": "task"}}, None),
    ({"uri": URI, "metadata": {"kind": "trajectory", "scenarios": {"math": "train"}, "tags": ["a"]}}, None),
    ({"uri": "x", "metadata": {"kind": "task"}}, URI_ERROR),
    ({"metadata": {"kind": "task"}}, URI_ERROR),
    ({"uri": URI}, IMPORT_ERROR),
    ({"uri": URI, "metadata": {"kind": "task"}, "owner": "other"}, IMPORT_ERROR),
    ({"uri": URI, "metadata": ["task"]}, IMPORT_ERROR),
    ({"uri": URI, "metadata": {"kind": "record"}}, IMPORT_KIND_ERROR),
    ({"uri": URI, "metadata": {}}, IMPORT_KIND_ERROR),
    (
        {
            "uri": URI,
            "metadata": {"kind": "task", "benchmarks": ["math"]},
            "set_instances": {"benchmark": {"math": "a1"}},
        },
        None,
    ),
    (
        {"uri": URI, "metadata": {"kind": "task"}, "set_instances": {"benchmark": {"math": "a1"}}},
        "set_instances names the benchmark 'math', which metadata.benchmarks does not list",
    ),
    (
        {"uri": URI, "metadata": {"kind": "task", "benchmarks": None}, "set_instances": {"benchmark": {"math": "a1"}}},
        "metadata.benchmarks must be a list of non-empty strings",
    ),
    (
        {
            "uri": URI,
            "metadata": {"kind": "task", "benchmarks": ["math", []]},
            "set_instances": {"benchmark": {"math": "a1"}},
        },
        "metadata.benchmarks must be a list of non-empty strings",
    ),
    (
        {
            "uri": URI,
            "metadata": {"kind": "trajectory", "trajectory_sets": ["math"]},
            "set_instances": {"benchmark": {"math": "a1"}},
        },
        "set_instances names the benchmark 'math', which metadata.trajectory_sets does not list",
    ),
    (
        {"uri": URI, "metadata": {"kind": "task"}, "set_instances": {}},
        "set_instances is an object that names at least one set kind",
    ),
    (
        {"uri": URI, "metadata": {"kind": "task"}, "set_instances": None},
        "set_instances is an object that names at least one set kind",
    ),
    (
        {"uri": URI, "metadata": {"kind": "task"}, "set_instances": {"group": {"math": "a1"}}},
        "a set kind of set_instances is one of benchmark, trajectory_set",
    ),
    (
        {"uri": URI, "metadata": {"kind": "task"}, "set_instances": {"benchmark": {"math": "a:1"}}},
        "set_instances.benchmark.math is an instance ID that matches ^[A-Za-z0-9_-]+$",
    ),
]
EXPORT_BODIES: list[tuple[dict[str, Any], str | None]] = [
    ({"uri": URI}, None),
    ({"uri": URI, "ids": ["t1", "t2"]}, None),
    ({"uri": URI, "ids": None}, None),
    ({"uri": URI, "ids": None, "kind": "task"}, None),
    ({"uri": URI, "kind": "trajectory", "scenario": "math"}, None),
    ({"uri": URI, "kind": None, "scenario": None}, None),
    ({"uri": URI, "scenario": ""}, None),
    ({"uri": 5}, URI_ERROR),
    ({"uri": URI, "owner": "other"}, EXPORT_ERROR),
    ({"uri": URI, "ids": []}, IDS_ERROR),
    ({"uri": URI, "ids": [""]}, IDS_ERROR),
    ({"uri": URI, "ids": "t1"}, IDS_ERROR),
    ({"uri": URI, "ids": ["t"] * (MAX_QUERY_LIMIT + 1)}, IDS_ERROR),
    ({"uri": URI, "ids": ["t1"], "kind": None}, IDS_ERROR),
    ({"uri": URI, "ids": ["t1"], "scenario": "math"}, IDS_ERROR),
    ({"uri": URI, "kind": "model"}, EXPORT_KIND_ERROR),
    ({"uri": URI, "kind": 5}, EXPORT_KIND_ERROR),
    # An unhashable kind is no kind either.
    ({"uri": URI, "kind": ["task"]}, EXPORT_KIND_ERROR),
]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("kind", "message_type", "body", "expected"),
    [(DATA_IMPORT_KIND, DataImportRequest, *case) for case in IMPORT_BODIES]
    + [(DATA_EXPORT_KIND, DataExportRequest, *case) for case in EXPORT_BODIES],
)
def test_a_transfer_request_checks_the_body_and_stores_the_payload_of_earlier_releases(
    kind: str,
    message_type: type[DataImportRequest] | type[DataExportRequest],
    body: dict[str, Any],
    expected: str | None,
) -> None:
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


@pytest.mark.property
@pytest.mark.parametrize("scenario", [5, ["math"], {"name": "math"}, True])
def test_an_export_refuses_a_scenario_that_is_not_a_string(scenario: object) -> None:
    # The route stored such a request; the data store then refused the scenario as an owner name when the export ran.
    with pytest.raises(MessageError, match="an export's scenario is a string or null"):
        DataExportRequest.of_body("acme", {"uri": URI, "scenario": scenario})
    with pytest.raises(MessageError, match="scenario is a string"):
        DataExportRequest("owner", URI, scenario=scenario)  # type: ignore[arg-type]
    with pytest.raises(MessageError, match="scenario is a string"):
        DataExportRequest.from_json({"owner": "acme", "uri": URI, "scenario": scenario})


@pytest.mark.integration
def test_a_stored_transfer_payload_without_an_owner_or_with_another_key_is_refused() -> None:
    with pytest.raises(MessageError, match="owner must be a non-empty string"):
        DataImportRequest.from_json({"uri": URI, "metadata": {"kind": "task"}})
    with pytest.raises(MessageError, match="an export holds 'uri'"):
        DataExportRequest.from_json({"owner": "acme", "uri": URI, "limit": 5})
    with pytest.raises(MessageError, match="item IDs"):
        DataExportRequest("owner", URI, ids=(1,))
    with pytest.raises(MessageError, match="the fields of null_keys are None"):
        DataExportRequest("acme", URI, scenario="math", null_keys=("scenario",))
    with pytest.raises(MessageError, match="null_keys are sorted keys"):
        DataExportRequest("acme", URI, null_keys=("owner",))


@pytest.mark.property
def test_the_sets_of_an_import_are_the_sets_of_its_items() -> None:
    assert {kind: IMPORT_SET_KEYS[item_kind] for kind, item_kind in HOLD_ITEM_KINDS.items()} == {
        kind: (kind, key) for kind, key in SET_KEYS.items()
    }


@pytest.mark.integration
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


@pytest.mark.integration
def test_a_data_sync_request_keeps_its_owner() -> None:
    assert DataSyncRequest("acme").to_json() == {"owner": "acme"}
    item = WorkItem("data_sync", "data_sync:math:1", "math", DATA_SYNC_KIND, {"owner": "acme"})
    assert DATA_SYNC_CONTRACT.work_kind(DATA_SYNC_KIND).payload_of(item) == DataSyncRequest("acme")
    for malformed in ({}, {"owner": ""}, {"owner": 5}):
        with pytest.raises(MessageError, match="owner must be a non-empty string"):
            DataSyncRequest.from_json(malformed)


@pytest.mark.parametrize("owner", ["", "a/b", ".", "..", 7])
def test_an_export_request_refuses_an_owner_that_is_no_owner_name(owner: object) -> None:
    # Code outside the data routes can make the item through the contract, so the message checks the owner itself.
    with pytest.raises(MessageError, match="owner") as raised:
        DataExportRequest(owner, URI)  # type: ignore[arg-type]
    assert raised.value.key == "owner"


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.property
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
    with pytest.raises(MessageError, match="an export's set is an object"):
        DataExportRequest.from_json({"owner": "acme", "uri": URI, "set": raw_set})
    if isinstance(raw_set, dict) and raw_set.keys() == {"kind", "name"}:
        with pytest.raises(MessageError, match="an export's set is an object"):
            ExportSet(raw_set["kind"], raw_set["name"])


@pytest.mark.property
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
    with pytest.raises(MessageError, match=pattern):
        DataExportRequest.from_json({"owner": "acme", **body})


@pytest.mark.property
def test_direct_export_request_refuses_set_combined_with_other_selectors() -> None:
    export_set = ExportSet("benchmark", "bench-a")
    with pytest.raises(MessageError, match="an export's set is an object"):
        DataExportRequest("acme", URI, set={"kind": "benchmark", "name": "bench-a"})  # type: ignore[arg-type]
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
