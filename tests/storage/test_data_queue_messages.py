"""The messages of the ``data`` and ``data_sync`` queues keep the JSON that the code stored before them."""

from __future__ import annotations

from contextlib import closing
from itertools import product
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
from reef.core.work.queue import NewWork, WorkItem
from reef.protocol.base import MessageError
from reef.storage.data.sets import HOLD_ITEM_KINDS, SET_KEYS
from tests.support.coordination import memory_coordination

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


def export_bodies():
    """An ID list excludes even null query keys. Omission of an ID list differs from an explicit null."""
    absent = object()
    for ids, kind, scenario in product(
        (absent, None, ["t1", "t2"], ["t"] * MAX_QUERY_LIMIT),
        (absent, None, *ITEM_KINDS),
        (absent, None, "", "math"),
    ):
        fields = {"ids": ids, "kind": kind, "scenario": scenario}
        body = {"uri": URI, **{key: value for key, value in fields.items() if value is not absent}}
        conflicts = isinstance(ids, list) and (kind is not absent or scenario is not absent)
        yield body, IDS_ERROR if conflicts else None
    for invalid in ([], [""], "t1", ["t"] * (MAX_QUERY_LIMIT + 1)):
        yield {"uri": URI, "ids": invalid}, IDS_ERROR
    for invalid in ("model", 5, ["task"]):
        yield {"uri": URI, "kind": invalid}, EXPORT_KIND_ERROR
    yield {"uri": 5}, URI_ERROR
    yield {"uri": URI, "owner": "other"}, EXPORT_ERROR


@pytest.mark.integration
@pytest.mark.parametrize(
    ("kind", "message_type"), [(DATA_IMPORT_KIND, DataImportRequest), (DATA_EXPORT_KIND, DataExportRequest)]
)
def test_the_stored_transfer_preserves_missing_null_and_supplied_fields(kind, message_type) -> None:
    bodies = IMPORT_BODIES if kind == DATA_IMPORT_KIND else export_bodies()
    contract = DATA_CONTRACT.work_kind(kind)
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        for index, (body, expected) in enumerate(bodies):
            if expected is not None:
                with pytest.raises(MessageError) as raised:
                    message_type.of_body("acme", body)
                assert str(raised.value) == expected, (index, body.keys())
                if "owner" not in body:
                    with pytest.raises(MessageError) as decoded:
                        message_type.from_json({"owner": "acme", **body})
                    assert str(decoded.value) == expected, index
                continue
            request = message_type.of_body("acme", body)
            stored = {"owner": "acme", **body}
            assert request.to_json() == stored and request.body() == body
            item_id = f"{kind}:{index}"
            queue.append(contract.new_work("data", item_id, "acme", kind, request))
            item = queue.take("data", "worker", [kind])
            assert item.id == item_id and item.payload == stored, index
            assert contract.payload_of(item) == request
            assert contract.result_of(item) is None
            result = ItemCount(5) if kind == DATA_IMPORT_KIND else ExportResult(4, 1024)
            if kind == DATA_IMPORT_KIND:
                for number, count in enumerate((2, 5)):
                    queue.append_progress("data", item_id, "worker", {"items": count}, number=number)
            queue.finish("data", item_id, "worker", result.to_json())
            finished = queue.read("data", item_id)
            assert contract.result_of(finished) == result
            assert contract.progress_of(finished) == ((ItemCount(2), ItemCount(5)) if kind == DATA_IMPORT_KIND else ())
            assert contract.payload_of(finished).body() == body, index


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
def test_the_import_set_must_match_both_the_item_kind_and_its_declared_names() -> None:
    assert {kind: IMPORT_SET_KEYS[item_kind] for kind, item_kind in HOLD_ITEM_KINDS.items()} == {
        kind: (kind, key) for kind, key in SET_KEYS.items()
    }
    for expected, item_kind in HOLD_ITEM_KINDS.items():
        for kind, name in product(SET_KEYS, ("first", "last", "missing")):
            body = {
                "uri": URI,
                "metadata": {"kind": item_kind, SET_KEYS[expected]: ["first", "last"]},
                "set_instances": {kind: {name: "a1"}},
            }
            if kind == expected and name != "missing":
                assert DataImportRequest.of_body("acme", body).body() == body
            else:
                with pytest.raises(MessageError, match="does not list"):
                    DataImportRequest.of_body("acme", body)


@pytest.mark.integration
def test_the_results_and_the_progress_keep_their_json() -> None:
    for items, size in product((0, 3, 4, 2**32), (0, 1024, 2**40)):
        assert ItemCount.from_json({"items": items}).to_json() == {"items": items}
        exported = {"items": items, "bytes": size}
        assert ExportResult.from_json(exported) == ExportResult(items, size)
        assert ExportResult(items, size).to_json() == exported
    for malformed in ({}, {"items": -1}, {"items": "3"}, {"items": True}):
        with pytest.raises(MessageError, match="items must be an integer from 0"):
            ItemCount.from_json(malformed)
    with pytest.raises(MessageError, match="bytes must be an integer from 0"):
        ExportResult.from_json({"items": 4})
    copy = WorkItem("data", "c:1", "math", ARTIFACT_COPY_KIND, {}, state="finished", ended_at=1.0, result={"items": 0})
    assert DATA_CONTRACT.work_kind(ARTIFACT_COPY_KIND).result_of(copy) == ItemCount(0)


@pytest.mark.integration
def test_a_data_sync_request_keeps_its_owner() -> None:
    contract = DATA_SYNC_CONTRACT.work_kind(DATA_SYNC_KIND)
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        for owner in ("acme", "another", "math"):
            work = contract.new_work("data_sync", owner, "math", DATA_SYNC_KIND, DataSyncRequest(owner))
            queue.append(work)
            claimed = queue.take("data_sync", "worker", [DATA_SYNC_KIND])
            assert claimed.scenario == "math" and claimed.payload == {"owner": owner}
            assert contract.payload_of(claimed) == DataSyncRequest(owner)
        for index, malformed in enumerate(({}, {"owner": ""}, {"owner": 5})):
            stored = queue.append(NewWork("data_sync", f"bad-{index}", "math", DATA_SYNC_KIND, malformed))
            with pytest.raises(MessageError, match="owner must be a non-empty string"):
                contract.payload_of(stored)


@pytest.mark.parametrize("owner", ["", "a/b", ".", "..", 7])
def test_an_export_request_refuses_an_owner_that_is_no_owner_name(owner: object) -> None:
    # Code outside the data routes can make the item through the contract, so the message checks the owner itself.
    with pytest.raises(MessageError, match="owner") as raised:
        DataExportRequest(owner, URI)  # type: ignore[arg-type]
    assert raised.value.key == "owner"


@pytest.mark.integration
def test_set_exports_round_trip_only_when_no_query_field_is_present() -> None:
    contract = DATA_CONTRACT.work_kind(DATA_EXPORT_KIND)
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        for kind, name in (("benchmark", "bench-a"), ("trajectory_set", "day/1")):
            selection = {"kind": kind, "name": name}
            export_set = ExportSet.from_json(selection)
            assert kind in EXPORT_SET_KINDS and export_set.to_json() == selection
            body = {"uri": URI, "set": selection}
            request = DataExportRequest.of_body("acme", body)
            assert request.set == export_set and request.body() == body
            stored = {"owner": "acme", **body}
            assert request.to_json() == stored
            queue.append(contract.new_work("data", kind, "acme", DATA_EXPORT_KIND, request))
            claim = queue.take("data", "worker", [DATA_EXPORT_KIND])
            assert claim.payload == stored and contract.payload_of(claim) == request
            queue.finish("data", kind, "worker", ExportResult(1, 50).to_json(), claim=claim)
            for key, value in (("ids", ["t1"]), ("kind", "task"), ("scenario", "math")):
                for candidate, query in product((selection, None), (value, None)):
                    # A supplied ID list excludes all query fields, even a null set.
                    message = IDS_ERROR if key == "ids" and query is not None else "an export's set cannot be combined"
                    with pytest.raises(MessageError, match=message):
                        DataExportRequest.of_body("acme", {"uri": URI, "set": candidate, key: query})
                with pytest.raises(MessageError, match="an export's set cannot be combined"):
                    DataExportRequest("acme", URI, set=export_set, null_keys=(key,))

    with pytest.raises(MessageError, match="an export's set is an object"):
        DataExportRequest.of_body("acme", {"uri": URI, "set": None})
    with pytest.raises(MessageError, match="null_keys are sorted keys"):
        DataExportRequest("acme", URI, null_keys=("set",))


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
        with pytest.raises(MessageError) as refused:
            ExportSet(raw_set["kind"], raw_set["name"])
        assert refused.value.key == ("kind" if raw_set["kind"] != "benchmark" else "name")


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
