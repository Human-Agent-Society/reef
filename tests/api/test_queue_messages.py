"""Typed queue messages across the authenticated Data Service transport.

Fixtures are canonical examples of the existing queue messages, copied here so
installed-package tests do not depend on documentation schemas or YAML tools.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import pytest
from aiohttp import ClientSession
from tests.support.queue_transport import headers, queue_server

from reef.core.http.data import log_line, parse_log_line, parse_time, task_incarnation, task_response, work_item
from reef.core.http.resources import RESOURCES
from reef.core.work.catalog import QUEUES
from reef.core.work.data import DataExportRequest, DataImportRequest, ExportSet
from reef.core.work.queue import WorkItem, WorkLogLine
from reef.data.wire import claim_for, verify_claim, verify_log_claim
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkLeaseLostError

MESSAGES: list[dict[str, JsonValue]] = [
    {
        "kind": "serve",
        "payload": {
            "artifact_id": "artifact-a1",
            "selection": {"weights": "artifact-a1"},
            "aliases": [],
            "beside": {},
            "serving_config": {},
        },
    },
    {
        "kind": "stop_serving",
        "payload": {
            "served": {"artifact_id": "artifact-a1", "url": "http://inference:8000", "model_name": "demo"},
            "stop_after": 1735689600,
        },
    },
    {"kind": "serve_artifact", "payload": {"selection": {"weights": "artifact-a1"}, "component": "weights"}},
    {"kind": "inference-owner", "payload": {}},
    {"kind": "record_selection", "payload": {"scenario": "demo", "component": "weights"}},
    {
        "kind": "make_samples",
        "payload": {
            "component": "weights",
            "trainer": "",
            "samples": "reef.samples.traces:InferenceSamples",
            "samples_config": {},
            "report_type": None,
            "sets": [{"set_id": "record-1", "kind": "trajectory", "record_ids": ["record-1"], "next_record_id": None}],
        },
    },
    {
        "kind": "generate_tasks",
        "payload": {
            "component": "weights",
            "trainer": "",
            "samples": "reef.samples.generated_tasks.samples:GeneratedTaskSamples",
            "samples_config": {},
            "report_type": None,
            "generation": 0,
            "source_record_ids": [],
            "generation_settings": None,
        },
    },
    {
        "kind": "training_request:demo",
        "payload": {"text": "Improve the explanation.", "session": "", "artifact_id": "artifact-a1", "requires": []},
    },
    {
        "kind": "training_job:tinker",
        "payload": {
            "backend": "tinker",
            "start": 'snapshot:{"revision":"artifact-a1","root":null}',
            "data": {
                "data_id": "demo:data:1",
                "uri": "s3://reef-example/job-data",
                "key": "demo/data/1",
                "sample_count": 1,
                "kind": "trajectory",
            },
            "parameters": {},
            "request": None,
            "component": "weights",
            "previous_job_id": None,
            "train_from_artifact_id": "artifact-a1",
            "model": None,
        },
    },
    {
        "kind": "training_check:tinker",
        "payload": {
            "check": "job",
            "job_id": "job-1",
            "job": {
                "backend": "tinker",
                "start": 'snapshot:{"revision":"artifact-a1","root":null}',
                "data": {
                    "data_id": "demo:data:1",
                    "uri": "s3://reef-example/job-data",
                    "key": "demo/data/1",
                    "sample_count": 1,
                    "kind": "trajectory",
                },
                "parameters": {},
                "request": None,
                "component": "weights",
                "previous_job_id": None,
                "train_from_artifact_id": "artifact-a1",
                "model": None,
            },
        },
    },
    {
        "kind": "evaluation_rollout",
        "payload": {
            "scenario": "demo",
            "evaluation_id": "eval-1",
            "artifact_id": "artifact-a1",
            "component": "weights",
            "task_index": 0,
            "task_name": "example-task",
            "repeat": 0,
            "model": {"name": "demo", "adapter": None},
            "agent": {"name": "example-agent"},
            "sandbox": "docker",
            "selection": {"weights": "artifact-a1"},
            "tree": None,
            "log_probs": False,
            "owner": None,
            "requires_prepared_templates": False,
        },
    },
    {
        "kind": "evaluation_task_template",
        "payload": {
            "scenario": "demo",
            "evaluation_id": "eval-1",
            "artifact_id": "artifact-a1",
            "component": "weights",
            "task_index": 0,
            "task_name": "example-task",
            "repeat": 0,
            "model": {"name": "demo", "adapter": None},
            "agent": {"name": "example-agent"},
            "sandbox": "e2b",
            "selection": {"weights": "artifact-a1"},
            "tree": None,
            "log_probs": False,
            "owner": "example",
            "requires_prepared_templates": True,
        },
    },
    {"kind": "artifact_copy", "payload": {}},
    {
        "kind": "data_import",
        "payload": {"owner": "example", "uri": "s3://reef-example/trajectories", "metadata": {"kind": "trajectory"}},
    },
    {
        "kind": "data_export",
        "payload": {"owner": "example", "uri": "s3://reef-example/export.tar.gz", "ids": ["item-1"]},
    },
    {
        "kind": "data_export",
        "payload": DataExportRequest("example", "s3://reef-example/export.tar.gz", null_keys=("scenario",)).to_json(),
    },
    {
        "kind": "data_export",
        "payload": DataExportRequest(
            "example", "s3://reef-example/export.tar.gz", scenario="filtered-scenario"
        ).to_json(),
    },
    {
        "kind": "data_export",
        "payload": DataExportRequest(
            "example", "s3://reef-example/export.tar.gz", set=ExportSet("benchmark", "bench-a")
        ).to_json(),
    },
    {"kind": "data_sync", "payload": {"owner": "example"}},
    {
        "kind": "harness_sync",
        "payload": {"files": {"rules.md": "Use concise answers."}, "base_artifact_id": "artifact-h1"},
    },
    {
        "kind": "recipe_round",
        "payload": {
            "run_id": "a" * 32,
            "round": 0,
            "attempt": 1,
            "source": "b" * 64,
            "config": {"lr": 1e-5},
            "start_artifact": "M0",
            "serving_artifact": "M0",
            "history": [],
            "carry": None,
            "expires_at": 2_000_000_000,
        },
    },
    {"kind": "scenario_delete", "payload": {}},
    {"kind": "serve", "payload": {}},
    {"kind": "training_check:tinker", "payload": {"check": "artifact", "names": {"model": "example/model"}}},
    {"kind": "training_check:tinker", "payload": {"check": "archive"}},
    {
        "kind": "generate_tasks",
        "payload": {
            "component": "weights",
            "trainer": "",
            "samples": "reef.samples.generated_tasks.samples:GeneratedTaskSamples",
            "samples_config": {},
            "report_type": None,
            "generation": None,
            "source_record_ids": [],
            "generation_settings": None,
        },
    },
]


@pytest.mark.parametrize("message", MESSAGES, ids=[str(message["kind"]) for message in MESSAGES])
def test_registered_messages_cross_the_http_boundary(tmp_path: Path, message: dict[str, JsonValue]) -> None:
    """Every registered family survives submit/read and claim without changing its canonical payload."""
    kind = str(message["kind"])
    contract = next(queue for queue in QUEUES if any(work.matches(kind) for work in queue.kinds))
    payload = message["payload"]
    assert isinstance(payload, dict)
    work = contract.work_kind(kind)
    parsed = work.payload.from_json(payload)
    scenario = parsed.owner if isinstance(parsed, DataImportRequest | DataExportRequest) else "demo"
    if kind == "inference-owner":
        scenario = "inference"
    producer = {"stop_serving": "inference", "serve_artifact": "evaluation"}.get(kind, contract.producers[0])
    consumer = "samples" if kind in {"make_samples", "generate_tasks"} else contract.consumers[0]
    resource = RESOURCES[contract.name]
    item_id = f"resource:{kind}"
    path = f"/internal/v1{resource.path}"

    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue), ClientSession() as client:
            response = await client.post(
                server.make_url(path),
                headers=headers(producer, "submit"),
                json=resource.submission(
                    kind,
                    scenario,
                    parsed.to_json(),
                    item_id=None if contract.name == "evaluations" or kind == "inference-owner" else item_id,
                    serial_key="inference-owner" if kind == "inference-owner" else None,
                    available_at=None,
                    max_attempts=queue.attempts_allowed(contract.name),
                ),
            )
            if kind == "serve":
                # Route publication needs domain checks. Generic submission must not bypass them;
                # the Data API can still read and deliver existing domain-created requests.
                assert response.status == 403, await response.text()
                assert queue.read(contract.name, item_id) is None
                queue.append(work.new_work(contract.name, item_id, scenario, kind, parsed))
                response = await client.get(
                    server.make_url(f"{path}/{quote(item_id, safe='')}"), headers=headers(consumer)
                )
            else:
                assert response.status == (200 if kind == "inference-owner" else 202), await response.text()
            encoded = await response.json()
            assert encoded[resource.input_field] == parsed.to_json()
            assert encoded["operation"] == resource.operation(kind)
            assert not {"queue", "task", "task_id", "message", "kind", "reef", "lease"} & encoded.keys()
            assert work_item(encoded) == queue.read(contract.name, work_item(encoded).id)

            claimed = await client.post(
                server.make_url(f"{path}/claim"),
                headers=headers(consumer, "claim"),
                json={"worker_id": "worker-1", resource.filter_field: [resource.operation(kind)]},
            )
            assert claimed.status == 200, await claimed.text()
            assignments = (await claimed.json())["assignments"]
            assert len(assignments) == 1
            assignment = assignments[0]
            item = work_item(assignment)
            assert item.payload == payload
            assert item.state == "assigned"
            assert item == queue.read(contract.name, item.id)
            assert assignment["lease"]["incarnation"] == task_incarnation(item)
            assert len(assignment["lease"]["token"]) == 64

    asyncio.run(run())


def test_catalog_covers_each_registered_queue_kind() -> None:
    for queue in QUEUES:
        for kind in queue.kinds:
            assert any(kind.matches(str(message["kind"])) for message in MESSAGES), (queue.name, kind.kind)


def test_wire_round_trip_preserves_legacy_times_progress_and_metadata() -> None:
    item = WorkItem(
        queue="data",
        id="import:one",
        scenario="example",
        kind="data_import",
        payload={"owner": "example"},
        state="failed",
        available_at=0.123456789,
        created_at=0.000000019,
        started_at=None,
        ended_at=1.234567891,
        attempt_count=2,
        stopped_attempt_count=1,
        error="network\nfailed",
        progress=({"nested": [None, False, 1.5]},),
        metadata={"label": "中文", "nested": {"ready": True}},
        created_sequence=7,
        changed_sequence=23,
        serial_key="example:sync",
        submission_mode="coalesce",
    )
    response = task_response(item, max_attempts=4)
    assert work_item(response) == item
    assert response["created_at"] == item.created_at
    assert response["started_at"] is None
    assert response["error"] == item.error
    assert response["progress"] == list(item.progress)
    assert response["metadata"] == item.metadata
    assert not {"queue", "task", "task_id", "message", "kind", "reef", "serial_key"} & response.keys()
    altered = {**response, "revision": 24}
    with pytest.raises(ValueError, match="projection"):
        work_item(altered)


def test_a_decoded_resource_takes_each_field_of_the_response_or_refuses_it() -> None:
    """The decode compares only the fields that it derives from the item, and gives the item the input, the result,
    the metadata and the progress of the response. So no change of a field of a response is lost: it changes the
    item, or the decode refuses the response."""
    item = WorkItem(
        queue="evaluations",
        id="evaluation_rollout:s:e1:0:0",
        scenario="s",
        kind="evaluation_rollout",
        payload={"tree": {"files": {"a.md": "text"}}},
        state="finished",
        created_at=1.5,
        available_at=1.5,
        started_at=2.0,
        ended_at=3.0,
        attempt_count=1,
        result={"score": 1.0},
        progress=({"step": 1},),
        metadata={"agent_calls": {"1": 2}},
        created_sequence=5,
        changed_sequence=9,
    )
    response = json.loads(json.dumps(task_response(item)))
    decoded = work_item(response)
    assert decoded == item
    carried = [name for name in response if response[name] in (item.payload, item.result, item.metadata)]
    assert len(carried) == 3
    for name in (*carried, "progress"):
        changed = [{"other": 1}] if name == "progress" else {"other": 1}
        assert work_item({**response, name: changed}) != item
        with pytest.raises(ValueError, match=r"JSON object|array"):
            work_item({**response, name: "text"})
    with pytest.raises(ValueError, match="progress entry must be a JSON object"):
        work_item({**response, "progress": ["text"]})
    for name, value in response.items():
        if name in carried or name == "progress":
            continue
        # ``max_attempts`` belongs to the queue and not to the item, so a budget with other charged attempts is tried.
        for other in ("another", 77, None, {"max_attempts": 9, "charged_attempts": 5}):
            if other == value:
                continue
            with contextlib.suppress(ValueError):
                assert work_item({**response, name: other}) != item, name
    # The item holds copies: a later change of the response does not reach it.
    response[carried[0]]["tree"]["files"]["a.md"] = "changed"
    response["progress"][0]["step"] = 2
    assert decoded == item


def test_resource_decoding_rejects_ambiguous_identity_and_legacy_wrappers() -> None:
    item = WorkItem(queue="jobs", id="job:1", scenario="demo", kind="training_job:tinker", payload={})
    encoded = task_response(item)
    with pytest.raises(ValueError, match="exactly one registered resource"):
        work_item({**encoded, "check_id": "check:1"})
    with pytest.raises(ValueError, match="exactly one registered resource"):
        work_item({"task": {}, "reef": {}})
    with pytest.raises(ValueError, match="invalid object fields"):
        work_item({**encoded, "message": {"kind": item.kind, "payload": {}}})
    with pytest.raises(ValueError, match="unsupported operation"):
        work_item({**task_response(WorkItem("data", "transfer:1", "demo", "data_import", {})), "operation": "tinker"})
    # JSON integers and fractional Unix seconds both retain their numerical meaning.
    assert work_item({**encoded, "created_at": 0}) == item


def test_raw_resource_endpoints_reject_generic_queue_envelopes(tmp_path: Path) -> None:
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, queue), ClientSession() as client:
            old = {
                "mode": "append",
                "task_id": "legacy",
                "scenario": "demo",
                "message": {
                    "kind": "record_selection",
                    "payload": {"scenario": "demo", "component": "weights"},
                },
            }
            response = await client.post(
                server.make_url("/internal/v1/queues/samples/tasks"),
                headers={**headers("control", "old-path"), "Authorization": "Bearer public-secret"},
                json=old,
            )
            assert response.status == 404
            response = await client.post(
                server.make_url("/internal/v1/samples/generations"), headers=headers("control", "old-body"), json=old
            )
            assert response.status == 422, await response.text()
            assert queue.items("samples") == ()

    asyncio.run(run())


def test_claims_are_bound_to_principal_allocation_worker_and_attempt() -> None:
    item = WorkItem(
        queue="data",
        id="import:one",
        scenario="example",
        kind="data_import",
        payload={},
        state="assigned",
        attempt_count=1,
        worker_id="worker-1",
        lease_expires_at=100,
        started_at=1,
        created_sequence=5,
        changed_sequence=6,
    )
    secret = "server-only-principal-key"
    claim = claim_for(item, secret)
    verify_claim(item, claim, secret)
    assert verify_log_claim(item, claim, secret) == ("worker-1", 1)
    for changed, signing_key in (
        (item, "another-principal-key"),
        (replace(item, created_sequence=7, changed_sequence=8), secret),
        (replace(item, worker_id="worker-2"), secret),
        (replace(item, attempt_count=2), secret),
    ):
        with pytest.raises(WorkLeaseLostError):
            verify_claim(changed, claim, signing_key)
    completed = replace(item, state="finished", worker_id=None, lease_expires_at=None, result={"items": 1}, ended_at=2)
    assert verify_log_claim(completed, claim, secret) == ("worker-1", 1)
    with pytest.raises(WorkLeaseLostError):
        verify_claim(completed, claim, secret)
    with pytest.raises(WorkLeaseLostError):
        verify_claim(item, {"token": "incomplete"}, secret)
    with pytest.raises(ValueError):
        parse_log_line({"number": 0})


@pytest.mark.parametrize("value", [True, 12.5, "2026-01-01", "2026-01-01T00:00:00+00:00", "2026-02-30T00:00:00Z"])
def test_request_times_require_real_utc_rfc3339(value: object) -> None:
    with pytest.raises(ValueError):
        parse_time(value, "available_at")


@pytest.mark.parametrize("logger", ["reef.worker ", " reef.worker", "", " "])
def test_log_logger_names_round_trip_without_normalization(logger: str) -> None:
    line = WorkLogLine(0, 1.5, "INFO", logger, "Completed")
    assert parse_log_line(log_line(line)) == line


@pytest.mark.parametrize("logger", [None, 1, False, [], {}])
def test_log_logger_names_must_be_strings(logger: object) -> None:
    line = WorkLogLine(0, 1.5, "INFO", "reef.worker", "Completed")
    with pytest.raises(ValueError, match="log logger must be a string"):
        parse_log_line({**log_line(line), "logger": logger})
    with pytest.raises(ValueError, match="log logger must be a string"):
        log_line(replace(line, logger=logger))


def test_data_routes_and_legacy_resources_share_one_definition() -> None:
    from reef.core.http.resources import DATA_ROUTES
    from reef.core.http.resources import RESOURCES as HTTP_RESOURCES
    from reef.core.http.resources import check_resources
    from reef.core.http.routes import Route, check_routes

    assert RESOURCES is HTTP_RESOURCES
    assert (
        Route("GET", "/internal/v1/evaluations/{evaluation_id}/results"),
        "evaluations",
        "read-results",
    ) in DATA_ROUTES
    with pytest.raises(ValueError, match="duplicate route"):
        check_routes([Route("GET", "/jobs/{job_id}"), Route("GET", "/jobs/{id}")])
    with pytest.raises(ValueError, match="operation family"):
        check_resources({**HTTP_RESOURCES, "jobs": replace(HTTP_RESOURCES["jobs"], prefix="other:")})
    with pytest.raises(ValueError, match="wrong operations"):
        check_resources({**HTTP_RESOURCES, "evaluations": replace(HTTP_RESOURCES["evaluations"], operations={})})


def test_data_client_paths_match_every_server_action() -> None:
    from reef.core.http import data
    from reef.core.http.resources import DATA_ROUTES, ROOT, data_path

    for endpoint, name, action in DATA_ROUTES:
        if "{" in endpoint.path:
            identifier = endpoint.path.split("{")[1].split("}")[0]
            assert ROOT + data_path(name, action, "a%2Fb") == endpoint.path.format(**{identifier: "a%2Fb"})
            with pytest.raises(ValueError, match="escaped identifier"):
                data_path(name, action, "a/b")
        else:
            assert ROOT + data_path(name, action) == endpoint.path
    assert data.response_schemas()["Claim"]["required"] == ["incarnation", "attempt", "worker_id", "token"]


def test_data_access_requires_public_command_admission_and_separates_sample_consumers() -> None:
    from reef.core.http.resources import data_access
    from reef.core.work.samples import MAKE_SAMPLES_KIND, RECORD_SELECTION_KIND

    assert not data_access("control", "jobs", "unknown", {})
    assert not data_access("training", "records", "list", {})
    assert data_access("control", "records", "list", {})
    for role, allowed, refused in (
        ("control", RECORD_SELECTION_KIND, MAKE_SAMPLES_KIND),
        ("samples", MAKE_SAMPLES_KIND, RECORD_SELECTION_KIND),
    ):
        assert data_access(role, "samples", "claims", {"operations": [allowed]})
        assert not data_access(role, "samples", "claims", {"operations": [allowed, refused]})
