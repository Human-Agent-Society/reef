"""Record REST resources retain atomic ingestion and route split Control through Data."""

from __future__ import annotations

import asyncio
from contextlib import closing
from dataclasses import replace

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.queue_transport import DEPLOYMENT, TOKENS, headers, remote
from tests.support.record_import import imported

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.settings import ServiceSettings
from reef.control.api.request_handling import RequestHandling
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.control.workers.served_models import ServedModelsPublisher
from reef.core.http.web import service_application
from reef.core.records_types import AgentRecord, RequestType
from reef.data.record_client import RemoteRecords
from reef.data.records import record_operation
from reef.data.routes import register_internal_routes
from reef.deploy.server import startup
from reef.execution.workers import ServiceWorkers
from reef.storage.scenario.task_import import DataScenarioStorage
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@pytest.fixture
def record_dispatchers(tmp_path):
    """Separate Control and Data registries share durable scenario and record state."""
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatchers = []
    try:
        for component in ("control", "data"):
            storage = SQLiteScenarioStorage(tmp_path / "records")
            data = SQLiteDataStore(tmp_path / "data", storage.task_files)
            dispatcher = Dispatcher(
                factory,
                live=LiveObjects(data_store=data),
                scenario_storage=DataScenarioStorage(storage, data),
                record_storage=storage,
                coordination=memory_coordination(),
                components=frozenset({component}),
            )
            dispatchers.append(dispatcher)
        yield tuple(dispatchers)
    finally:
        for dispatcher in reversed(dispatchers):
            dispatcher.close()


def record_app(dispatcher):
    app = service_application("public-secret")
    assert isinstance(dispatcher.queue, SQLWorkQueue)
    register_internal_routes(app, dispatcher.queue, deployment=DEPLOYMENT, tokens=TOKENS, dispatcher=dispatcher)
    return app


def record(record_id, *, scenario="s", references=()):
    return AgentRecord.create(
        scenario=scenario,
        agent_record_id=record_id,
        request_type=RequestType.REPORT if references else RequestType.INFERENCE,
        payload={"score": 1, "references": list(references)} if references else {"messages": []},
        created_at=123.0,
        references=references,
    )


@pytest.mark.parametrize(
    "component,use_http", (("control", True), ("control", False), ("samples", True), ("data", False))
)
def test_assembly_selects_record_access_for_remote_control_only(tmp_path, monkeypatch, component, use_http):
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        task_file_dir=str(tmp_path / "tasks"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "record-access"},
        },
    )
    environment = (
        {
            "REEF_QUEUE_URL": "https://data.example.test",
            "REEF_QUEUE_DEPLOYMENT": DEPLOYMENT,
            "REEF_QUEUE_TOKEN": TOKENS[component],
        }
        if use_http
        else {}
    )
    # Assembly installs collaborators before workers start; the HTTP paths are exercised below.
    monkeypatch.setattr(ServiceWorkers, "start", lambda self: None)
    monkeypatch.setattr(ServedModelsPublisher, "start", lambda self: None)
    dispatcher = startup.build_dispatcher(settings, environ=environment, components=frozenset({component}))
    try:
        if component == "control" and use_http:
            assert isinstance(dispatcher.record_access, RemoteRecords)
            assert dispatcher.record_access.queue is dispatcher.queue
        else:
            assert dispatcher.record_access is None
    finally:
        dispatcher.close()


def test_record_resources_validate_roles_and_retry_atomically(record_dispatchers, monkeypatch):
    control, data = record_dispatchers
    control.get_or_create_scenario("s")
    assert data.publisher is None

    def unexpected_control_work(current):
        pytest.fail("Data must not schedule Control work after appending a record")

    monkeypatch.setattr(data, "process_accepted_records", unexpected_control_work)

    async def run():
        async with TestClient(TestServer(record_app(data))) as client:
            item = record("first")
            denied = await client.post(
                "/internal/v1/records", headers=headers("samples"), json={"record": item.to_json()}
            )
            assert denied.status == 403
            no_auth = await client.get("/internal/v1/records", params={"scenario": "s"})
            assert no_auth.status == 401
            for submitted, inserted in ((item, True), (replace(item, created_at=999.0), False)):
                response = await client.post(
                    "/internal/v1/records",
                    headers=headers(key=str(submitted.created_at)),
                    json={"record": submitted.to_json()},
                )
                assert response.status == 200, await response.text()
                assert await response.json() == {"record": item.to_json(), "inserted": inserted}
            conflict = replace(item, payload={"changed": True})
            response = await client.post(
                "/internal/v1/records/batch",
                headers=headers(key="atomic-conflict"),
                json={"records": [record("not-inserted").to_json(), conflict.to_json()]},
            )
            assert response.status == 409, await response.text()
            missing = await client.get(
                "/internal/v1/records/not-inserted", headers=headers(), params={"scenario": "s"}
            )
            assert missing.status == 404
            for records in ([], [record("a").to_json(), record("b", scenario="other").to_json()]):
                invalid = await client.post("/internal/v1/records/batch", headers=headers(), json={"records": records})
                assert invalid.status == 422
            incomplete = item.to_json()
            incomplete.pop("created_at")
            invalid = await client.post("/internal/v1/records", headers=headers(), json={"record": incomplete})
            assert invalid.status == 422
            unknown = await client.post(
                "/internal/v1/records",
                headers=headers(),
                json={"record": record("unknown", scenario="other").to_json()},
            )
            assert unknown.status == 404
            assert not data.has_scenario("other")

    asyncio.run(run())


def test_record_pages_resume_filter_and_isolate_scenarios(record_dispatchers):
    control, data = record_dispatchers
    control.get_or_create_scenario("s")
    control.get_or_create_scenario("other")

    async def run():
        async with TestServer(record_app(data)) as server:
            with closing(remote(server, "control")) as transport:
                records = RemoteRecords(transport)
                stored, inserted = await asyncio.to_thread(
                    records.append_many, [record("inference"), record("feedback", references=("inference",))]
                )
                assert inserted
                retried, inserted = await asyncio.to_thread(records.append_many, stored)
                assert retried == stored and not inserted
                with closing(remote(server, "control")) as reader:
                    page = await asyncio.to_thread(
                        reader.request_json, "GET", "/records", params={"scenario": "s", "limit": 1}
                    )
                    assert [item["agent_record_id"] for item in page["records"]] == ["inference"]
                    after = page["resume_after_sequence"]
                    assert page["next_after_sequence"] == after
                    last = await asyncio.to_thread(
                        reader.request_json, "GET", "/records", params={"scenario": "s", "after_sequence": after}
                    )
                    assert [item["agent_record_id"] for item in last["records"]] == ["feedback"]
                    assert last["next_after_sequence"] is None
                    empty = await asyncio.to_thread(
                        reader.request_json,
                        "GET",
                        "/records",
                        params={"scenario": "s", "after_sequence": last["resume_after_sequence"]},
                    )
                    assert empty["records"] == []
                    assert empty["resume_after_sequence"] == last["resume_after_sequence"]
                    filtered = await asyncio.to_thread(
                        RemoteRecords(reader).read_many, "s", request_type=RequestType.REPORT
                    )
                    assert [item["agent_record_id"] for item in filtered["records"]] == ["feedback"]
                    assert await asyncio.to_thread(records.read, "other", "inference") is None
                    detail = await asyncio.to_thread(records.read, "s", "feedback")
                    assert detail["payload"] == {"score": 1, "references": ["inference"]}
            await asyncio.to_thread(control.delete_scenario, "s")
            async with TestClient(server) as client:
                for path in ("/internal/v1/records", "/internal/v1/records/inference"):
                    deleted = await client.get(path, headers=headers(), params={"scenario": "s"})
                    assert deleted.status == 404
                late_write = await client.post(
                    "/internal/v1/records", headers=headers(), json={"record": record("late").to_json()}
                )
                assert late_write.status == 404

    asyncio.run(run())


@pytest.mark.parametrize("record_id", ("../opaque/记录", " first "))
def test_record_ids_keep_their_exact_opaque_value(record_dispatchers, record_id):
    control, data = record_dispatchers
    control.get_or_create_scenario("s")

    async def run():
        async with TestServer(record_app(data)) as server:
            with closing(remote(server, "control")) as transport:
                records = RemoteRecords(transport)
                await asyncio.to_thread(records.append, record(record_id))
                detail = await asyncio.to_thread(records.read, "s", record_id)
                assert detail["agent_record_id"] == record_id

    asyncio.run(run())


def test_record_retry_after_lost_response_keeps_one_stored_record(record_dispatchers, monkeypatch):
    control, data = record_dispatchers
    control.get_or_create_scenario("s")

    async def run():
        async with TestServer(record_app(data)) as server:
            with closing(remote(server, "control")) as transport:
                request = transport.client.request
                lost = False

                def lose_first_response(*args, **kwargs):
                    nonlocal lost
                    response = request(*args, **kwargs)
                    if not lost:
                        lost = True
                        response.close()
                        raise httpx.ReadError("the response was lost after Data committed")
                    return response

                monkeypatch.setattr(transport.client, "request", lose_first_response)
                records = RemoteRecords(transport)
                item = record("retry")
                stored, inserted = await asyncio.to_thread(records.append, item)
                assert stored == item and not inserted
                page = await asyncio.to_thread(records.read_many, "s")
                assert [row["agent_record_id"] for row in page["records"]] == ["retry"]

    asyncio.run(run())


def test_split_control_imports_and_reads_use_data_http(record_dispatchers, monkeypatch):
    control, data = record_dispatchers
    handled = []
    original = record_operation

    def observed(dispatcher, action, body):
        assert dispatcher is data
        handled.append(action)
        return original(dispatcher, action, body)

    monkeypatch.setattr("reef.data.routes.record_operation", observed)
    wakeups = []
    monkeypatch.setattr(control, "process_accepted_records", lambda current: wakeups.append(current.name))

    async def run():
        async with TestServer(record_app(data)) as server:
            with closing(remote(server, "control")) as transport:
                control.record_access = RemoteRecords(transport)
                try:
                    handling = RequestHandling(control)
                    first = await asyncio.to_thread(
                        handling.import_record, {"x-reef-scenario": "s"}, imported("first")
                    )
                    assert data.has_scenario("s")
                    retried = await asyncio.to_thread(
                        handling.import_record, {"x-reef-scenario": "s"}, imported("first")
                    )
                    assert retried == first
                    await asyncio.to_thread(
                        handling.import_records,
                        {"x-reef-scenario": "s"},
                        {
                            "records": [
                                imported("second"),
                                imported("feedback", {"score": 1, "references": ["second"]}, "report"),
                            ]
                        },
                    )
                    detail = await asyncio.to_thread(control.read_record, "s", "first")
                    assert detail["agent_record_id"] == first.agent_record_id
                    page = await asyncio.to_thread(control.read_records, "s")
                    assert len(page["records"]) == 3
                    assert "resume_after_sequence" not in page
                    assert handled == ["append", "append", "append-batch", "read", "list"]
                    assert wakeups == ["s", "s"]
                finally:
                    control.record_access = None

    asyncio.run(run())


def test_shared_record_headers_and_receipts_keep_their_legacy_imports() -> None:
    from reef.core import AgentRecord, RequestType
    from reef.core.http import wire
    from reef.data.record_client import record_from_json
    from reef.protocol import records
    from reef.protocol.http import headers
    from reef.protocol.http.records import record_from_json as decode

    assert record_from_json is decode
    assert records.AgentRecord is AgentRecord
    assert records.RequestType is RequestType
    assert wire.ReportPayload is headers.ReportPayload
    assert wire.RequestHeaders is headers.RequestHeaders
    parsed = headers.parse_request_headers(
        {"X-Reef-Scenario": " example ", "X-Reef-Parent": "parent"}, RequestType.INFERENCE
    )
    assert parsed.scenario == "example"
    assert headers.with_request_tags({}, parsed) == {"metadata": {"parent": "parent"}}
    record = AgentRecord.create(
        scenario="example", request_type=RequestType.REPORT, payload={"references": ["parent"]}
    )
    assert decode(record.to_json()) == record
