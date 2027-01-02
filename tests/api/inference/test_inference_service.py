"""The inference service: requests answered from ``served_models`` and recorded in the shared record store."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import ClientConnectionError, ClientResponse, ClientSession, ConnectionTimeoutError, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.http.wire import ARTIFACT_HEADER, ATTEMPT_HEADER, BINDING_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.work.inference import ACTIVE, SERVING_KIND, SERVING_QUEUE, WITHDRAWAL, ScenarioModel
from reef.inference.connections import REQUEST_SENDS_ONCE
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import EngineClients, FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.http import HttpInferenceHandler, UpstreamCallPolicy
from reef.inference.replicas import (
    EngineReplica,
    EngineReplicaLoad,
    EngineReplicas,
    EngineReplicaState,
    StartupStep,
    StartupSteps,
)
from reef.protocol.records import RequestType
from reef.storage.scenario.commits import CommitRecord
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.call_policy_plugin import CallLimit
from tests.support.coordination import memory_coordination
from tests.support.delegating_handlers import DelegatingHandler, LazyStreamHandler
from tests.support.inference_app import build_inference_app
from tests.support.polling import WAIT_SECONDS
from tests.support.serving import serve_payload, take_inference_owner
from tests.support.tokenizers import FakeTokenizer

TOKEN = "service-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": "math", "x-reef-tag-session": "s1"}
CHAT = "/v1/chat/completions"
STATUS = "/reef/scenarios/math/inference/status"
BODY = {"model": "any", "messages": [{"role": "user"}]}


def engine_app() -> web.Application:
    """An engine that answers as the model name of the request."""
    app = web.Application()

    async def complete(request: web.Request) -> web.Response:
        body = await request.json()
        return web.json_response(
            {"model": body["model"], "choices": [{"message": {"role": "assistant", "content": "4"}}]}
        )

    app.router.add_post("/v1/chat/completions", complete)
    return app


class Engines(EngineClients):
    """An HTTP handler for each engine URL.

    ``call_policy`` is None or an ``UpstreamCallPolicy``. Each handler that ``handler`` returns gets this same policy
    instance, so the calls of all served artifacts share it.
    """

    def __init__(self, call_policy: UpstreamCallPolicy | None = None) -> None:
        self.call_policy = call_policy

    def handler(self, served: ServedArtifact) -> InferenceHandler:
        return HttpInferenceHandler(served.url, call_policy=self.call_policy)


class UnreachableEngine(HttpInferenceHandler):
    """An HTTP handler whose every send raises ``failure("no connection")`` and opens no connection.

    ``failure`` is an aiohttp connection error type. The handler has no other state.
    """

    def __init__(self, failure: type[ClientConnectionError]) -> None:
        super().__init__("http://engine.invalid")
        self.failure = failure

    async def send(self, session: ClientSession, arguments: Mapping[str, Any]) -> ClientResponse:
        raise self.failure("no connection")


def commit(revision: str) -> CommitRecord:
    return CommitRecord(
        scenario="math",
        commit_number=1,
        snapshot=SnapshotRef(revision, "base"),
        checkpoint=True,
        algorithm_state={},
        consumed_ids=frozenset(),
        high_water_sequence=0,
        high_water_offset=0,
        recorded_at=1000.0,
    )


def inference_records(records, scenario="math"):
    return tuple(item for item in records.replay(scenario) if item.request_type is RequestType.INFERENCE)


@contextmanager
def service_store():
    """Keep generated histories isolated, including SQL state between examples."""
    with TemporaryDirectory() as root:
        storage = SQLiteScenarioStorage(Path(root) / "records")
        coordination = memory_coordination()
        try:
            yield coordination, storage, coordination.control_lease.acquire("control").number
        finally:
            storage.close()
            coordination.close()


@asynccontextmanager
async def chat_client(engine, engines=None):
    with service_store() as (coordination, storage, lease):
        store = storage.open("math")
        store.append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        async with TestServer(engine) as server:
            table = coordination.served_models

            def publish(revision=1):
                served = ServedArtifact(f"artifact-{revision}", str(server.make_url("/")), f"math-v{revision}")
                table.write(ScenarioModel("math", ACTIVE), served, control_lease_number=lease)
                return served

            app = build_inference_app(coordination, storage, engines or Engines(), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:
                yield client, store.records, publish, table


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    revisions=st.lists(st.integers(1, 5), min_size=1, max_size=5),
    session=st.from_regex("key-[a-z]{5,20}", fullmatch=True),
)
@example(revisions=[1], session="private-key")
@example(revisions=[1, 2, 1], session="private-key")
def test_each_route_change_reads_config_once_off_loop_and_records_the_answered_revision(revisions, session):
    async def run():
        async with chat_client(engine_app()) as (client, records, publish, table):
            assert (await client.post(CHAT, headers=HEADERS, json=BODY)).status == 404
            assert inference_records(records) == ()
            readers, configs = set(), []
            sequence, config = table.changed_sequence, table.read_serving_config

            def read_sequence():
                readers.add(threading.get_ident())
                return sequence()

            def read_config(scenario):
                configs.append((scenario, threading.get_ident()))
                return config(scenario)

            table.changed_sequence = read_sequence
            table.read_serving_config = read_config
            seen = set()
            for index, revision in enumerate(revisions, 1):
                served = publish(revision)
                response = await client.post(CHAT, headers={**HEADERS, "x-reef-session-key": session}, json=BODY)
                assert response.status == 200 and (await response.json())["model"] == served.model_name
                assert readers and threading.get_ident() not in readers
                assert len(configs) == index and configs[-1][0] == "math" and configs[-1][1] != threading.get_ident()
                assert response.headers[RECORD_HEADER] not in seen
                seen.add(response.headers[RECORD_HEADER])
                items = inference_records(records)
                assert {item.agent_record_id for item in items} == seen and len(items) == index
                item = items[-1]
                assert item.agent_record_id == response.headers[RECORD_HEADER]
                assert item.artifact_id == response.headers[ARTIFACT_HEADER] == served.artifact_id
                assert item.payload["metadata"]["tags"] == {"session": "s1"}
                assert item.payload["response"]["model"] == served.model_name
                assert item.payload["metadata"]["session_key_sha256"] == hashlib.sha256(session.encode()).hexdigest()
                assert session not in str(item.payload)

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("fault", ["full", "locked"])
def test_transport_and_storage_failures_leave_no_record_and_the_same_replica_recovers(fault):
    from sqlalchemy.exc import OperationalError

    async def run():
        with service_store() as (coordination, storage, lease):
            records = storage.open("math").records
            async with TestServer(engine_app()) as engine:
                served = ServedArtifact("artifact-1", str(engine.make_url("/")), "math-v1")
                table = coordination.served_models
                key = ScenarioModel("math", ACTIVE)
                table.write(key, replace(served, url="http://127.0.0.1:9"), control_lease_number=lease)
                app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
                async with TestClient(TestServer(app)) as client:
                    assert (await client.post(CHAT, headers=HEADERS, json=BODY)).status == 502
                    table.write(key, served, control_lease_number=lease)

                    def full(record):
                        if fault == "locked":
                            raise OperationalError("INSERT", {}, Exception("database is locked"))
                        raise OSError("the disk is full")

                    with pytest.MonkeyPatch.context() as patch:
                        patch.setattr(storage, "append_record", full)
                        refused = await client.post(CHAT, headers=HEADERS, json=BODY)
                        assert refused.status == 503 and RECORD_HEADER not in refused.headers
                    assert inference_records(records) == ()
                    answer = await client.post(CHAT, headers=HEADERS, json=BODY)
                    assert answer.status == 200
                    (item,) = inference_records(records)
                    assert item.agent_record_id == answer.headers[RECORD_HEADER]

    asyncio.run(run())


#: An engine's refusal of a prompt that fills the model's context window, in Tinker's words.
CONTEXT_ERROR = (
    "context_length_exceeded: the prompt exceeds this model's maximum context length. "
    "66527 prompt tokens fill the context window of 65536"
)


def refusing_engine_app(status: int, message: str) -> web.Application:
    """An engine that answers every request with ``status`` and the error ``message``."""
    app = web.Application()

    async def refuse(request: web.Request) -> web.Response:
        return web.json_response({"error": {"message": message}}, status=status)

    app.router.add_post("/v1/chat/completions", refuse)
    return app


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(status=st.integers(400, 599).filter(lambda status: status != 421), stream=st.booleans())
@example(status=400, stream=True)
@example(status=400, stream=False)
@example(status=410, stream=True)
@example(status=429, stream=True)
@example(status=500, stream=True)
@example(status=500, stream=False)
def test_provider_rejections_preserve_client_errors_and_never_create_a_record(status, stream):
    # A 421 is a binding mismatch with its own recovery path.
    async def run():
        message = CONTEXT_ERROR if status < 500 else "the engine ran out of memory"
        async with chat_client(refusing_engine_app(status, message)) as (client, records, publish, _):
            publish()
            response = await client.post(CHAT, headers=HEADERS, json={**BODY, "stream": stream})
            relayed = {400, 401, 402, 403, 404, 408, 409, 422, 429}
            assert response.status == (status if status in relayed else 400 if status < 500 else 502)
            assert message in await response.text()
            assert RECORD_HEADER not in response.headers and inference_records(records) == ()

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(failures=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=6))
@example(failures=[(False, False), (True, True), (False, True), (True, False)])
def test_connection_errors_only_affect_the_failed_call_and_timeouts_take_precedence(failures):
    class Intermittent(Engines):
        failure = None

        def handler(self, served):
            return UnreachableEngine(self.failure) if self.failure else super().handler(served)

    async def run():
        engines = Intermittent()
        async with chat_client(engine_app(), engines) as (client, records, publish, _):
            publish()
            for stream, timeout in failures:
                # ConnectionTimeoutError is both a TimeoutError and a ClientError.
                engines.failure = ConnectionTimeoutError if timeout else ClientConnectionError
                response = await client.post(CHAT, headers=HEADERS, json={**BODY, "stream": stream})
                assert response.status == (504 if timeout else 502)
                assert RECORD_HEADER not in response.headers and inference_records(records) == ()
            engines.failure = None
            answer = await client.post(CHAT, headers=HEADERS, json=BODY)
            assert answer.status == 200 and len(inference_records(records)) == 1

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(blocked=st.lists(st.booleans(), min_size=1, max_size=6))
@example(blocked=[False, True])
def test_policy_rejections_do_not_leak_admission_slots_or_write_answers(blocked):
    async def run():
        policy = CallLimit(0)
        async with chat_client(engine_app(), Engines(policy)) as (client, records, publish, _):
            publish()
            for stream in blocked:
                response = await client.post(CHAT, headers=HEADERS, json={**BODY, "stream": stream})
                assert (response.status, response.headers["Retry-After"]) == (429, "1")
                assert "concurrent calls is reached" in await response.text()
                assert policy.active == 0 and inference_records(records) == ()
            policy.limit = 1
            assert (await client.post(CHAT, headers=HEADERS, json=BODY)).status == 200
            assert policy.active == 0 and len(inference_records(records)) == 1

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(old_route=st.booleans(), retries=st.integers(0, 2), fails=st.booleans())
@example(old_route=False, retries=1, fails=False)
@example(old_route=False, retries=0, fails=True)
@example(old_route=True, retries=2, fails=False)
@example(old_route=True, retries=0, fails=True)
def test_status_and_chat_follow_the_selected_generation_through_retries_failure_and_withdrawal(
    old_route, retries, fails
):
    async def check():
        queue = coordination.work_queue
        requests = coordination.serving_requests
        routes = coordination.served_models
        artifact = "artifact-2" if old_route else "artifact-1"
        alias = artifact + ":weights"
        async with TestServer(engine_app()) as engine:
            url = str(engine.make_url("/"))
            if old_route:
                routes.write(
                    ScenarioModel("math", ACTIVE),
                    ServedArtifact("artifact-1", url, "math-v1"),
                    control_lease_number=lease,
                )
            item = requests.request(
                "math", serve_payload(artifact, aliases=(alias,), beside=("artifact-0",)), control_lease_number=lease
            )
            app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:

                async def status():
                    response = await client.get(STATUS, headers=HEADERS)
                    assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
                    return await response.json()

                assert (await client.get(STATUS)).status == 401
                before = requests.current_request("math")
                previous = "artifact-1" if old_route else None
                pending = {
                    "artifact_id": artifact,
                    "requested_artifact_id": artifact,
                    "served_artifact_id": previous,
                    "generation": item.created_sequence,
                    "state": "pending",
                    "error": None,
                    "engine": None,
                    "engine_detail": None,
                    "engine_replicas": None,
                    # RFC #1283: the prepare phase begins when the selection is requested.
                    "startup": {
                        "steps": [
                            {"phase": "prepare", "started_at": before.created_at, "ended_at": None, "detail": None}
                        ],
                        "estimate_seconds": None,
                    },
                }
                assert await status() == pending
                assert requests.current_request("math") == before
                alias_response = await client.get(STATUS + "?model=" + alias, headers=HEADERS)
                assert (await alias_response.json())["artifact_id"] == artifact
                beside = await client.get(STATUS + "?model=artifact-0", headers=HEADERS)
                assert (await beside.json())["artifact_id"] == "artifact-0"
                assert (await client.get(STATUS + "?model=unknown", headers=HEADERS)).status == 404

                async def chat_while_waiting():
                    response = await client.post(CHAT, headers=HEADERS, json=BODY)
                    if old_route:
                        assert response.status == 200 and response.headers[ARTIFACT_HEADER] == previous
                        assert (await response.json())["model"] == "math-v1"
                    else:
                        assert response.status == 503 and response.headers["Retry-After"] == "30"
                        assert (await response.json())["error"]["type"] == "inference_starting"

                await chat_while_waiting()
                for attempt in range(retries + 1):
                    taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
                    assert taken.id == item.id and taken.attempt_count == attempt + 1
                    current = await status()
                    assert current["state"] == "starting" and current["generation"] == item.created_sequence
                    assert current["served_artifact_id"] == previous
                    queue.start(SERVING_QUEUE, taken.id, "worker")
                    if attempt < retries:
                        queue.fail(SERVING_QUEUE, taken.id, "worker", "temporary failure", retryable=True)
                        assert requests.current_request("math").state == "queued"
                        assert (await status())["state"] == "starting"
                        await chat_while_waiting()
                if fails:
                    queue.fail(SERVING_QUEUE, taken.id, "worker", "private startup diagnostic", retryable=False)
                    error = "The inference engine did not start. Check the service logs."
                    assert await status() == {**pending, "state": "failed", "error": error, "startup": None}
                    response = await client.post(CHAT, headers=HEADERS, json=BODY)
                    if old_route:
                        assert response.status == 200 and response.headers[ARTIFACT_HEADER] == previous
                    else:
                        assert response.status == 503 and "Retry-After" not in response.headers
                        assert (await response.json())["error"]["type"] == "inference_start_failed"
                else:
                    requests.complete_request(
                        taken,
                        "worker",
                        {ACTIVE: ServedArtifact(artifact, url, "new")},
                        owner=take_inference_owner(queue, "worker"),
                        serving_config={},
                        stop_delay_seconds=60,
                    )
                    assert await status() == {
                        **pending,
                        "state": "ready",
                        "served_artifact_id": artifact,
                        "startup": None,
                    }
                    response = await client.post(CHAT, headers=HEADERS, json=BODY)
                    assert response.status == 200 and response.headers[ARTIFACT_HEADER] == artifact
                    assert (await response.json())["model"] == "new"
                withdrawal = requests.request("math", WITHDRAWAL, control_lease_number=lease)
                assert withdrawal.created_sequence > item.created_sequence
                assert await status() == {
                    **pending,
                    "artifact_id": None,
                    "requested_artifact_id": None,
                    "served_artifact_id": None,
                    "generation": withdrawal.created_sequence,
                    "state": "not_serving",
                    "startup": None,
                }
                assert (await client.post(CHAT, headers=HEADERS, json=BODY)).status == 404

    with service_store() as (coordination, storage, lease):
        asyncio.run(check())


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    sides=st.lists(st.sampled_from(["artifact-0", "artifact-2", "artifact-3", "artifact-4"]), min_size=1, unique=True)
)
@example(sides=["artifact-0", "artifact-2"])
def test_side_artifacts_cannot_inherit_the_active_route_or_disrupt_its_answers(sides):
    async def check():
        table, queue = coordination.served_models, coordination.work_queue
        async with TestServer(engine_app()) as engine:
            served = ServedArtifact("artifact-1", str(engine.make_url("/")), "math-v1")
            table.write(ScenarioModel("math", ACTIVE), served, control_lease_number=lease)
            item = coordination.serving_requests.request(
                "math", serve_payload(served.artifact_id, beside=tuple(sides)), control_lease_number=lease
            )
            app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:

                async def check_routes(expected):
                    active = await (await client.get(STATUS, headers=HEADERS)).json()
                    assert active["state"] == "ready" and active["served_artifact_id"] == served.artifact_id
                    for artifact in sides:
                        side = await client.get(STATUS + "?model=" + artifact, headers=HEADERS)
                        assert side.status == 200
                        payload = await side.json()
                        assert payload["generation"] == item.created_sequence
                        assert payload["state"] == expected
                        assert payload["requested_artifact_id"] == artifact and payload["served_artifact_id"] is None
                    response = await client.post(CHAT, headers=HEADERS, json=BODY)
                    assert response.status == 200 and response.headers[ARTIFACT_HEADER] == served.artifact_id

                await check_routes("pending")
                taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
                queue.start(SERVING_QUEUE, taken.id, "worker")
                await check_routes("starting")
                queue.fail(SERVING_QUEUE, taken.id, "worker", "the beside engine did not start", retryable=False)
                await check_routes("failed")

    with service_store() as (coordination, storage, lease):
        asyncio.run(check())


@pytest.mark.integration
def test_registration_recovers_from_cached_misses_and_unavailable_stores_without_disclosing_diagnostics(
    tmp_path, monkeypatch
):
    from reef.artifact.artifact import Artifact, ArtifactSourceError
    from reef.artifact.memory import InMemoryRepositoryBackend
    from reef.inference.api.startup_status import RegisteredScenarios

    async def check():
        artifacts = InMemoryRepositoryBackend.factory()
        assert not artifacts.has_registration("math")
        app = build_inference_app(
            coordination, storage, Engines(), tokens=TOKEN, scenarios=RegisteredScenarios(artifacts)
        )
        async with TestClient(TestServer(app)) as client:
            assert (await client.get(STATUS, headers=HEADERS)).status == 404
            # A second process persists the registration while the first still caches a miss.
            artifacts.build_backend("math").register(Artifact.local(tmp_path), metadata={})
            monkeypatch.setattr(artifacts, "has_persisted_registration", lambda scenario: scenario == "math")
            response = await client.get(STATUS, headers=HEADERS)
            assert response.status == 200
            known = await response.json()
            assert (known["state"], known["generation"], known["requested_artifact_id"]) == ("not_serving", None, None)
            response = await client.get(STATUS.replace("math", "typo"), headers=HEADERS)
            assert response.status == 404 and (await response.json())["error"]["code"] == "scenario_not_found"
            for name in ("math", "typo"):
                response = await client.post(CHAT, headers={**HEADERS, "x-reef-scenario": name}, json=BODY)
                assert response.status == 404
                assert await response.text() == f"scenario {name!r} has no inference startup request"

            def unavailable(scenario):
                raise OSError("private database diagnostic")

            def missing_source(scenario):
                raise ArtifactSourceError("git ls-remote ssh://secret-host failed: permission denied")

            async def expect_outage():
                response = await client.get(STATUS, headers=HEADERS)
                assert response.status == 503
                assert (await response.json())["error"]["message"] == "Inference startup status is unavailable."
                assert "secret-host" not in await response.text() and "private" not in await response.text()

            with monkeypatch.context() as outage:
                outage.setattr(coordination.serving_requests, "current_request", unavailable)
                await expect_outage()
            with monkeypatch.context() as outage:
                outage.setattr(artifacts, "has_persisted_registration", missing_source)
                await expect_outage()
                response = await client.post(CHAT, headers=HEADERS, json=BODY)
                assert response.status == 404 and "has no inference startup request" in await response.text()
            assert await (await client.get(STATUS, headers=HEADERS)).json() == known
            item = coordination.serving_requests.request(
                "math", serve_payload("artifact-1"), control_lease_number=lease
            )
            pending = await (await client.get(STATUS, headers=HEADERS)).json()
            assert pending["generation"] == item.created_sequence and pending["state"] == "pending"

    with service_store() as (coordination, storage, lease):
        asyncio.run(check())


@pytest.mark.property
def test_named_replicas_must_agree_with_each_state_count() -> None:
    from itertools import product

    valid_states: tuple[EngineReplicaState, ...] = ("starting", "serving")
    for size in range(1, 5):
        for states in product(valid_states, repeat=size):
            replicas = tuple(EngineReplica(str(i), state) for i, state in enumerate(states))
            serving, starting = states.count("serving"), states.count("starting")
            assert EngineReplicas(serving, starting, replicas).to_json() == {
                "serving": serving,
                "starting": starting,
                "replicas": [r.to_json() for r in replicas],
            }
            for count in range(size + 1):
                if count != serving:
                    with pytest.raises(ValueError, match="match"):
                        EngineReplicas(count, size - count, replicas)


@pytest.mark.property
def test_replica_load_is_finite_non_negative_and_only_for_serving_replicas() -> None:
    load = EngineReplicaLoad(1, 0, 10.0, 1.0)
    replica = EngineReplica("a", "serving", started_at=0, load=load)
    assert replica.to_json()["load"] == load.to_json()
    for field in load.to_json():
        for value in (-1, True, float("inf"), float("nan")):
            with pytest.raises(ValueError):
                EngineReplicaLoad(**{**load.to_json(), field: value})
    invalid_counts: tuple[Any, ...] = (-1, True, 0.5)
    for count in invalid_counts:
        with pytest.raises(ValueError):
            EngineReplicas(count, 0)
        with pytest.raises(ValueError):
            EngineReplicas(0, count)
    for change in ({"id": ""}, {"state": "idle"}, {"started_at": -1.0}, {"state": "starting"}):
        with pytest.raises(ValueError):
            replace(replica, **change)


class ColdHandler(HttpInferenceHandler):
    """A handler whose engine scales to zero: it reports a state and never calls the engine."""

    state: Any = "idle"
    adding = False

    def engine_state(self, served: ServedArtifact) -> Any:
        return self.state

    def engine_detail(self, served: ServedArtifact) -> str:
        return "Loading weights · 0:42"

    def engine_replicas(self, served: ServedArtifact) -> EngineReplicas:
        if self.adding:
            # A warm engine names its replicas: one serves, and one starts with its own phases.
            return EngineReplicas(
                1,
                1,
                (
                    EngineReplica("ta-1", "serving", started_at=50.0, load=EngineReplicaLoad(3, 1, 412.5, 120.0)),
                    EngineReplica("ta-2", "starting", started_at=100.0, startup=self.engine_steps(served)),
                ),
            )
        return EngineReplicas(serving=int(self.state == "warm"), starting=int(self.state == "starting"))

    def engine_steps(self, served: ServedArtifact) -> StartupSteps:
        return StartupSteps((StartupStep("start", 100.0, 108.0), StartupStep("load", 108.0, detail="5 of 6")), 60.0)


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(states=st.lists(st.sampled_from(["idle", "starting", "warm"]), min_size=1, max_size=8))
@example(states=["idle", "starting", "warm"])
def test_engine_state_and_replica_detail_follow_scale_changes_without_changing_the_route(states):
    """RFC #1269: a ready artifact's status names its engine's state, and the read asks the handler only."""

    async def check():
        queue = coordination.work_queue
        item = coordination.serving_requests.request("math", serve_payload("artifact-1"), control_lease_number=lease)
        taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
        queue.start(SERVING_QUEUE, taken.id, "worker")
        served = ServedArtifact("artifact-1", "http://127.0.0.1:9", "math")
        coordination.serving_requests.complete_request(
            taken,
            "worker",
            {ACTIVE: served},
            owner=take_inference_owner(queue, "worker"),
            serving_config={},
            stop_delay_seconds=60,
        )
        handler = ColdHandler(served.url)
        app = build_inference_app(coordination, storage, FixedEngineClients(handler), tokens=TOKEN)
        async with TestClient(TestServer(app)) as client:
            for state in [*states, "warm"]:
                handler.state = state
                response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
                status = await response.json()
                assert status["state"] == "ready" and status["generation"] == item.created_sequence
                assert status["served_artifact_id"] == served.artifact_id and status["engine"] == state
                # Only a starting engine says what it does now.
                assert status["engine_detail"] == ("Loading weights · 0:42" if state == "starting" else None)
                # The replicas come in every engine state: a warm engine can add replicas.
                assert status["engine_replicas"] == {
                    "serving": int(state == "warm"),
                    "starting": int(state == "starting"),
                    "replicas": [],
                }
                # RFC #1283: and its phases, with their times.
                load = {"phase": "load", "started_at": 108.0, "ended_at": None, "detail": "5 of 6"}
                start = {"phase": "start", "started_at": 100.0, "ended_at": 108.0, "detail": None}
                expected = {"steps": [start, load], "estimate_seconds": 60.0}
                assert status["startup"] == (expected if state == "starting" else None)
            # A warm engine that adds a replica gives the replica's step and phases, and the serving one its load.
            served_load = {
                "running_requests": 3,
                "waiting_requests": 1,
                "output_tokens_per_second": 412.5,
                "measured_at": 120.0,
            }
            handler.adding = True
            response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
            status = await response.json()
            assert (status["engine"], status["engine_detail"]) == ("warm", "Loading weights · 0:42")
            assert status["engine_replicas"] == {
                "serving": 1,
                "starting": 1,
                "replicas": [
                    {"id": "ta-1", "state": "serving", "started_at": 50.0, "startup": None, "load": served_load},
                    {"id": "ta-2", "state": "starting", "started_at": 100.0, "startup": expected, "load": None},
                ],
            }
            assert status["startup"] == expected
            handler.state, handler.adding = "idle", False
            idle = await (await client.get(STATUS, headers=HEADERS)).json()
            assert idle["state"] == "ready" and idle["engine"] == "idle"
            assert idle["engine_detail"] is None and idle["startup"] is None
            assert idle["engine_replicas"] == {"serving": 0, "starting": 0, "replicas": []}

    with service_store() as (coordination, storage, lease):
        asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize("tracked", [False, True])
def test_a_disconnect_releases_only_the_cancelled_request_and_leaves_the_next_answer_recordable(
    monkeypatch, tracked
) -> None:
    """An embedding runner may disable handler cancellation. The replica still watches the connection."""
    monkeypatch.setattr("reef.inference.api.service.CLIENT_CHECK_SECONDS", 0.05)
    monkeypatch.setattr(HttpInferenceHandler, "tracks_requests", tracked)

    async def check() -> None:
        store = storage.open("math")
        store.append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        engine_called = asyncio.Event()
        engine_cancelled = asyncio.Event()

        async def generate(request: web.Request) -> web.Response:
            if (await request.json())["messages"][0].get("content") != "wait":
                return web.json_response({"choices": [{"message": {"role": "assistant", "content": "recovered"}}]})
            engine_called.set()
            try:
                await asyncio.Future()
            finally:
                engine_cancelled.set()
            return web.json_response({})

        engine_app = web.Application()
        engine_app.router.add_post("/v1/chat/completions", generate)
        async with TestServer(engine_app, handler_cancellation=True) as engine:
            served = ServedArtifact("artifact-1", str(engine.make_url("/")), "math-v1")
            coordination.served_models.write(ScenarioModel("math", ACTIVE), served, control_lease_number=number)
            # The default AppRunner, unlike TestServer and ``reef serve``, leaves handler cancellation off.
            runner = web.AppRunner(build_inference_app(coordination, storage, Engines(), tokens=TOKEN))
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            try:
                async with ClientSession() as session:
                    call = asyncio.ensure_future(
                        session.post(
                            f"http://127.0.0.1:{port}/v1/chat/completions",
                            headers=HEADERS,
                            json={"model": "any", "messages": [{"role": "user", "content": "wait"}]},
                        )
                    )
                    await asyncio.wait_for(engine_called.wait(), timeout=30)
                    assert coordination.served_models.has_requests(served) is tracked
                    call.cancel()
                    await asyncio.wait({call})
                await asyncio.wait_for(engine_cancelled.wait(), timeout=30)
                async with asyncio.timeout(WAIT_SECONDS):
                    while coordination.served_models.has_requests(served):
                        await asyncio.sleep(0.01)
                assert inference_records(store.records) == ()
                async with ClientSession() as second:
                    answer = await second.post(f"http://127.0.0.1:{port}" + CHAT, headers=HEADERS, json=BODY)
                    assert (
                        answer.status == 200
                        and (await answer.json())["choices"][0]["message"]["content"] == "recovered"
                    )
                    (record,) = inference_records(store.records)
                    assert record.agent_record_id == answer.headers[RECORD_HEADER]
            finally:
                await runner.cleanup()
        assert not coordination.served_models.has_requests(served)

    with service_store() as (coordination, storage, number):
        asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize("wrapper", [None, DelegatingHandler, LazyStreamHandler])
def test_direct_and_wrapped_handlers_reuse_idle_connections_through_streams_and_isolate_replicas(
    monkeypatch, wrapper
) -> None:
    # An idle connection stays open for the whole test, so only the shutdown can close it.
    monkeypatch.setattr("reef.inference.connections.PROVIDER_KEEPALIVE_SECONDS", 600.0)

    async def check() -> None:
        storage.open("math").append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        table = coordinator.served_models
        transport_by_call: list[asyncio.Transport] = []
        provider_cancelled = asyncio.Event()

        async def provider(request: web.Request) -> web.StreamResponse:
            assert request.transport is not None
            transport_by_call.append(request.transport)
            assert "provider" not in request.cookies
            body = await request.json()
            text = body["messages"][0]["content"]
            if text == "redirect" and request.path != "/follow":
                redirect = web.HTTPTemporaryRedirect(location="/follow")
                redirect.set_cookie("provider", "redirect")
                raise redirect
            if text == "error":
                return web.json_response({"error": "test rejection"}, status=400)
            if not body.get("stream"):
                reply = web.json_response({"choices": [{"message": {"role": "assistant", "content": "4"}}]})
                reply.set_cookie("provider", "local")
                return reply
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"content":"4"}}]}\n\n')
            if text == "wait":
                try:
                    await asyncio.Future()
                finally:
                    provider_cancelled.set()
            await response.write(b"data: [DONE]\n\n")
            return response

        engine_app = web.Application()
        engine_app.router.add_post("/v1/chat/completions", provider)
        engine_app.router.add_post("/follow", provider)
        async with TestServer(engine_app, handler_cancellation=True) as engine:
            url = str(engine.make_url("/").with_host("localhost"))
            table.write(
                ScenarioModel("math", ACTIVE),
                ServedArtifact("artifact-1", url, "math-v1"),
                control_lease_number=lease,
            )
            engines = Engines() if wrapper is None else FixedEngineClients(wrapper(HttpInferenceHandler(url)))
            app = build_inference_app(coordinator, storage, engines, tokens=TOKEN)
            async with TestClient(TestServer(app, handler_cancellation=True)) as client:

                async def ask(text: str, *, stream: bool = False):
                    result = await client.post(
                        "/v1/chat/completions",
                        headers=HEADERS,
                        json={"model": "any", "messages": [{"role": "user", "content": text}], "stream": stream},
                    )

                    assert result.status == (400 if text == "error" else 200)
                    return result

                assert (await (await ask("first")).json())["choices"]
                assert "[DONE]" in await (await ask("stream", stream=True)).text()
                refused = await ask("error", stream=wrapper is None)
                assert refused.status == 400
                assert "test rejection" in await refused.text()
                assert "[DONE]" in await (await ask("another stream", stream=True)).text()
                assert (await (await ask("again")).json())["choices"]
                assert (await (await ask("redirect")).json())["choices"]
                assert len(transport_by_call) == 7 and len(set(transport_by_call)) == 1

                pending = await ask("wait", stream=True)
                assert b"delta" in await pending.content.readline()
                assert (await (await ask("while streaming")).json())["choices"]
                assert transport_by_call[-1] is not transport_by_call[-2]
                idle = transport_by_call[-1]
                pending.close()
                await asyncio.wait_for(provider_cancelled.wait(), timeout=30)
                assert (await (await ask("after cancellation")).json())["choices"]
                assert transport_by_call[-1] is idle
                assert not idle.is_closing()

                other_app = build_inference_app(coordinator, storage, Engines(), tokens=TOKEN)
                async with TestClient(TestServer(other_app)) as other:
                    response = await other.post(
                        "/v1/chat/completions",
                        headers=HEADERS,
                        json={"model": "any", "messages": [{"role": "user", "content": "other"}]},
                    )
                    assert (await response.json())["choices"]
                    assert transport_by_call[-1] is not idle
                assert not idle.is_closing()

            async with asyncio.timeout(30):
                while not idle.is_closing():
                    await asyncio.sleep(0.01)

    with service_store() as (coordinator, storage, lease):
        asyncio.run(check())


BINDING_CHANGES = (
    "none",
    "replaced",
    "removed",
    "scenario",
    "missing-header",
    "stream",
    "route",
    "config",
    "database",
    "changing",
    "invalid-attempt",
    "protocol",
)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(history=st.lists(st.sampled_from(BINDING_CHANGES), min_size=1, max_size=5))
@example(history=["none", "replaced", "removed", "scenario"])
@example(history=["missing-header", "invalid-attempt", "stream", "route", "protocol"])
@example(history=["config", "database", "changing"])
def test_only_the_current_binding_can_execute_or_write_a_record_across_model_reloads(history):
    async def check():
        calls = []

        async def complete(request):
            calls.append(await request.json())
            return web.json_response(
                {"choices": [{"message": {"content": "4"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
            )

        engine = web.Application()
        engine.router.add_post(CHAT, complete)
        table = coordination.served_models
        store = storage.open("math")
        store.append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        async with TestServer(engine) as upstream:
            app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:
                target_path = "/reef/scenarios/math/inference/target"
                route = "/reef/scenarios/math/artifacts/artifact-1/v1/chat/completions/attempt"
                assert (await client.get(target_path)).status == 401
                assert (await client.get(target_path + "?model=missing", headers=HEADERS)).status == 404
                previous = None
                # Each reload gets a fresh binding. End with a successful attempt even after a failed read.
                for index, change in enumerate([*history, "none"], 1):
                    calls.clear()
                    served = ServedArtifact("artifact-1", str(upstream.make_url("/")), f"load-{index}")
                    for scenario in ("math", "other"):
                        for name in (ACTIVE, "artifact-1"):
                            table.write(ScenarioModel(scenario, name), served, control_lease_number=lease)
                    selected = await client.get(target_path + "?model=artifact-1", headers=HEADERS)
                    target = await selected.json()
                    assert selected.headers["Cache-Control"] == "no-store"
                    assert target == {
                        "contract_version": 1,
                        "model": "artifact-1",
                        "artifact_id": "artifact-1",
                        "binding_id": target["binding_id"],
                        "protocol": "openai_chat_completions",
                        "streaming": False,
                    }
                    assert len(target["binding_id"]) == 64

                    binding = target["binding_id"]
                    attempt = f"attempt-{index}"
                    headers = {**HEADERS, BINDING_HEADER: binding, ATTEMPT_HEADER: attempt}
                    path = route
                    body = {"model": "ignored", "messages": [{"role": "user", "content": "2+2"}]}
                    assert (await client.post(route, headers=HEADERS, json=body)).status == 400
                    if previous:
                        assert binding != previous
                        stale = {**headers, BINDING_HEADER: previous}
                        assert (await client.post(route, headers=stale, json=body)).status == 409
                    assert not calls
                    previous = binding
                    with pytest.MonkeyPatch.context() as monkeypatch:
                        expected = 200
                        if change == "replaced":
                            table.write(
                                ScenarioModel("math", "artifact-1"),
                                replace(served, model_name="replacement"),
                                control_lease_number=lease,
                            )
                            expected = 409
                        elif change == "removed":
                            table.delete(ScenarioModel("math", "artifact-1"), control_lease_number=lease)
                            expected = 404
                        elif change == "scenario":
                            path = path.replace("/math/", "/other/")
                            expected = 409
                        elif change == "missing-header":
                            headers.pop(ATTEMPT_HEADER)
                            expected = 400
                        elif change == "stream":
                            body["stream"] = True
                            expected = 400
                        elif change == "route":
                            path = "/v1/chat/completions"
                            expected = 400
                        elif change == "invalid-attempt":
                            headers[ATTEMPT_HEADER] = "two attempts"
                            expected = 400
                        elif change == "protocol":
                            path = path.replace("chat/completions", "responses")
                            expected = 404
                        elif change == "config":
                            monkeypatch.setattr(table, "read_serving_config", lambda scenario: {"temperature": 0.5})
                            expected = 409
                        elif change == "database":
                            # Populate the normal cache first; strict calls must not reuse it on read failure.
                            assert (
                                await client.post(path.removesuffix("/attempt"), headers=HEADERS, json=body)
                            ).status == 200
                            assert len(calls) == 1
                            calls.clear()

                            def unavailable(scenario: str):
                                raise OSError("database unavailable")

                            monkeypatch.setattr(table, "read_scenario", unavailable)
                            expected = 503
                        elif change == "changing":

                            def changing(scenario: str, served=served):
                                table.write(
                                    ScenarioModel("math", "artifact-1"),
                                    replace(served, model_name="replacement"),
                                    control_lease_number=lease,
                                )
                                return {}

                            monkeypatch.setattr(table, "read_serving_config", changing)
                            expected = 503
                        else:
                            assert change == "none"
                            # A new active model does not change the retained artifact's binding.
                            table.write(
                                ScenarioModel("math", ACTIVE),
                                ServedArtifact("artifact-2", served.url, "load-2"),
                                control_lease_number=lease,
                            )

                        before = inference_records(store.records)
                        response = await client.post(path, headers=headers, json=body)
                        assert response.status == expected, await response.text()
                    after = inference_records(store.records)
                    if expected == 200:
                        assert response.headers[ARTIFACT_HEADER] == "artifact-1"
                        assert response.headers[BINDING_HEADER] == binding
                        assert response.headers[ATTEMPT_HEADER] == attempt
                        assert (await response.json())["usage"] == {"prompt_tokens": 3, "completion_tokens": 1}
                        assert len(calls) == 1 and calls[0]["model"] == served.model_name
                        assert (
                            len(after) == len(before) + 1
                            and after[-1].agent_record_id == response.headers[RECORD_HEADER]
                        )
                    else:
                        assert not calls and after == before

    with service_store() as (coordination, storage, lease):
        asyncio.run(check())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(outcomes=st.lists(st.sampled_from(["ok", "abort", "mismatch"]), min_size=1, max_size=6))
@example(outcomes=["ok", "mismatch", "abort", "ok"])
def test_bound_attempts_send_once_even_on_engine_errors_and_ordinary_requests_reset_the_policy(outcomes):
    observed = []

    class SendsOnceRecorder(DelegatingHandler):
        async def inference(self, artifact, path, payload):
            observed.append(REQUEST_SENDS_ONCE.get())
            return await super().inference(artifact, path, payload)

    async def check():
        calls = []

        async def complete(request):
            content = (await request.json())["messages"][0]["content"]
            calls.append(content)
            if content == "mismatch":
                return web.json_response({"error": {"message": "binding changed"}}, status=421)
            if content == "abort":
                return web.json_response({"choices": [{"finish_reason": "abort"}]})
            return web.json_response({"choices": [{"message": {"role": "assistant", "content": "4"}}]})

        engine = web.Application()
        engine.router.add_post(CHAT, complete)
        async with TestServer(engine) as upstream:
            url = str(upstream.make_url("/"))
            coordination.served_models.write(
                ScenarioModel("math", "artifact-1"),
                ServedArtifact("artifact-1", url, "load-1"),
                control_lease_number=lease,
            )
            handler = SendsOnceRecorder(HttpInferenceHandler(url))
            app = build_inference_app(coordination, storage, FixedEngineClients(handler), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:
                target = await (
                    await client.get("/reef/scenarios/math/inference/target?model=artifact-1", headers=HEADERS)
                ).json()
                base = "/reef/scenarios/math/artifacts/artifact-1"

                def body(text):
                    return {"messages": [{"role": "user", "content": text}]}

                expected_calls = []
                for index, outcome in enumerate(outcomes, 1):
                    assert (await client.post(base + CHAT, headers=HEADERS, json=body("ordinary"))).status == 200
                    headers = {**HEADERS, BINDING_HEADER: target["binding_id"], ATTEMPT_HEADER: f"attempt-{index}"}
                    route = base + ("" if outcome == "ok" else "/evaluation") + CHAT + "/attempt"
                    response = await client.post(route, headers=headers, json=body(outcome))
                    assert response.status == {"ok": 200, "mismatch": 503, "abort": 409}[outcome]
                    expected_calls.extend(["ordinary", outcome])
                    assert calls == expected_calls and observed == [False, True] * index
                    assert not REQUEST_SENDS_ONCE.get()

    with service_store() as (coordination, storage, lease):
        asyncio.run(check())


@pytest.mark.integration
def test_an_inflight_attempt_keeps_its_target_until_completion_and_a_new_binding_reaches_the_replacement() -> None:
    async def check() -> None:
        started, finish = asyncio.Event(), asyncio.Event()
        calls = []

        async def complete(request: web.Request) -> web.Response:
            calls.append(await request.json())
            started.set()
            await finish.wait()
            return web.json_response({"choices": [{"message": {"content": "old answer"}}]})

        engine = web.Application()
        engine.router.add_post("/v1/chat/completions", complete)
        table = coordination.served_models
        async with TestServer(engine) as upstream:
            served = ServedArtifact("artifact-1", str(upstream.make_url("/")), "load-1")
            table.write(ScenarioModel("math", ACTIVE), served, control_lease_number=lease)
            app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:
                target = await (await client.get("/reef/scenarios/math/inference/target", headers=HEADERS)).json()
                headers = {**HEADERS, BINDING_HEADER: target["binding_id"], ATTEMPT_HEADER: "attempt-1"}
                path = "/reef/scenarios/math/artifacts/active/evaluation/v1/chat/completions/attempt"
                request = asyncio.create_task(client.post(path, headers=headers, json={"messages": []}))
                await asyncio.wait_for(started.wait(), 30)
                table.write(
                    ScenarioModel("math", ACTIVE),
                    ServedArtifact("artifact-2", served.url, "load-2"),
                    control_lease_number=lease,
                )
                finish.set()
                response = await asyncio.wait_for(request, WAIT_SECONDS)
                assert response.status == 200
                assert response.headers[ARTIFACT_HEADER] == "artifact-1"
                assert len(calls) == 1 and calls[0]["model"] == "load-1"
                assert (await client.post(path, headers=headers, json={"messages": []})).status == 409
                assert len(calls) == 1
                replacement = await (await client.get("/reef/scenarios/math/inference/target", headers=HEADERS)).json()
                assert replacement["binding_id"] != target["binding_id"]
                next_headers = {**HEADERS, BINDING_HEADER: replacement["binding_id"], ATTEMPT_HEADER: "attempt-2"}
                second = await client.post(path, headers=next_headers, json={"messages": []})
                assert second.status == 200 and second.headers[ARTIFACT_HEADER] == "artifact-2"
                assert [call["model"] for call in calls] == ["load-1", "load-2"]

    with service_store() as (coordination, storage, lease):
        asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize("has_runtime", [False, True])
def test_deployment_replica_uses_its_timeout_and_only_the_upstream_key_reaches_the_engine(has_runtime):
    from reef.core.http.web import service_application
    from reef.inference.api.app import add_inference_routes, deployment_replica
    from reef.inference.engine_clients import DeploymentEngineClients
    from reef.inference.null import NullInferenceRuntime

    async def run():
        received = []

        async def answer(request):
            received.append((request.headers.get("Authorization"), (await request.json())["model"]))
            return web.json_response({"choices": [{"message": {"content": "4"}}]})

        engine = web.Application()
        engine.router.add_post(CHAT, answer)
        async with TestServer(engine) as upstream:
            runtime = NullInferenceRuntime(inference_timeout_s=7.0) if has_runtime else None
            replica = deployment_replica(
                coordination,
                storage,
                runtime,
                upstream_api_key="upstream-key",
                inference_timeout_s=12.0,
                stream_rewrites=(),
            )
            engines = replica.engines
            assert isinstance(engines, DeploymentEngineClients)
            assert replica.timeout_seconds == engines.timeout_seconds == (7.0 if has_runtime else 12.0)
            assert engines.provider_key == "upstream-key"
            url = str(upstream.make_url("/"))
            coordination.served_models.write(
                ScenarioModel("math", ACTIVE), ServedArtifact("a", url, "model-v1"), control_lease_number=lease
            )
            app = service_application(TOKEN)
            add_inference_routes(app, replica)
            async with TestClient(TestServer(app)) as client:
                assert (await client.post(CHAT, json=BODY)).status == 401
                assert not received
                answer = await client.post(CHAT, headers=HEADERS, json=BODY)
                assert answer.status == 200 and answer.headers[ARTIFACT_HEADER] == "a"
                assert received == [("Bearer upstream-key", "model-v1")]

    with service_store() as (coordination, storage, lease):
        asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    arguments=st.one_of(st.none(), st.one_of(st.integers(), st.text(), st.lists(st.integers())).map(json.dumps)),
    invalid=st.integers(0, 4),
)
@example(arguments=None, invalid=0)
@example(arguments="{not-json", invalid=0)
@example(arguments="[]", invalid=0)
def test_invalid_requests_never_reach_sglang_and_unusable_answers_never_reach_the_record_store(arguments, invalid):
    class UnusableToolParser:
        @staticmethod
        def has_tool_call(text: str) -> bool:
            return True

        @staticmethod
        def parse_non_stream(text: str) -> tuple[str, list[SimpleNamespace]]:
            return "", [SimpleNamespace(name="bash", parameters=arguments)]

    class UnusableToolClient(SGLangGenerateClient):
        def tool_parser(self, tools, parser_name, tokenizer):
            return UnusableToolParser()

    async def run():
        calls = []

        async def generate(request):
            calls.append(await request.json())
            if arguments is None:
                return web.json_response({"text": "The answer is 5."})
            return web.json_response(
                {
                    "text": "call",
                    "meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.5, 20]]},
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            url = str(server.make_url(""))
            body = {"model": "served-model", "messages": [{"role": "user", "content": "what is 2+3?"}]}
            if arguments is None:
                name, path = "math", CHAT
                backend = SGLangInferenceHandler(url.rstrip("/"), model_path="model", tokenizer=FakeTokenizer())
                bad = {**body, "n": invalid + 2}
            else:
                name, path = "tools", "/v1/messages"
                body.update(tools=[{"name": "bash", "input_schema": {"type": "object"}}], max_tokens=2)
                bad = {**body, "max_tokens": -invalid}
                backend = SGLangInferenceHandler(
                    url.rstrip("/"),
                    model_path="model",
                    tokenizer=FakeTokenizer(),
                    tool_call_parser="qwen25",
                    client=UnusableToolClient(),
                )
            records = storage.open(name).records
            coordination.served_models.write(
                ScenarioModel(name, ACTIVE),
                ServedArtifact("artifact", url, "served-model"),
                control_lease_number=lease,
            )
            replica = build_inference_app(coordination, storage, FixedEngineClients(backend), tokens=None)
            async with TestClient(TestServer(replica)) as client:
                headers = {"x-reef-scenario": name}
                assert (await client.post(path, json=body, headers=headers)).status == 502
                assert len(calls) == 1
                assert (await client.post(path, json=bad, headers=headers)).status == 400
                assert len(calls) == 1 and inference_records(records, name) == ()

    with service_store() as (coordination, storage, lease):
        asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    names=st.lists(st.sampled_from(["math", "code"]), min_size=2, max_size=8),
    override=st.sampled_from(["math", "code"]),
)
@example(names=["math", "code"], override="math")
def test_header_order_and_path_precedence_select_matching_engines_and_record_stores(names, override):
    from multidict import CIMultiDict

    async def run():
        async with TestServer(engine_app()) as engine:
            url = str(engine.make_url("/"))
            records = {}
            expected = {"math": [], "code": []}
            for name, artifact in (("math", "m1"), ("code", "c1")):
                records[name] = storage.open(name).records
                served = ServedArtifact(artifact, url, f"{name}-v1")
                coordination.served_models.write(ScenarioModel(name, ACTIVE), served, control_lease_number=lease)
            app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:
                repeated = CIMultiDict([("Authorization", f"Bearer {TOKEN}")])
                for i, name in enumerate(names):
                    repeated.add("x-reef-scenario" if i % 2 == 0 else "X-Reef-Scenario", name)

                async def routed(path, name):
                    response = await client.post(path, headers=repeated, json=BODY)
                    assert response.status == 200
                    assert (await response.json())["model"] == f"{name}-v1"
                    expected[name].append(response.headers[RECORD_HEADER])

                await routed(CHAT, names[-1])
                await routed(f"/reef/scenarios/{override}" + CHAT, override)
                padded = await client.post(
                    f"/reef/scenarios/%20{override}" + CHAT, headers={"Authorization": f"Bearer {TOKEN}"}, json=BODY
                )
                assert padded.status == 400 and "whitespace" in await padded.text()
                for name, store in records.items():
                    assert [item.agent_record_id for item in inference_records(store, name)] == expected[name]

    with service_store() as (coordination, storage, lease):
        asyncio.run(run())


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(readers=st.integers(2, 7), revisions=st.integers(2, 4))
@example(readers=4, revisions=2)
def test_concurrent_refreshes_coalesce_per_revision_without_blocking_other_scenarios(readers, revisions):
    from reef.inference.api.served_models import ServedModelsCache

    with service_store() as (coordination, _, lease):
        table = coordination.served_models
        cache = ServedModelsCache(table)
        calls = []
        entered, release = threading.Event(), threading.Event()
        read = table.read_scenario

        def slow_read(scenario):
            if scenario == "math":
                calls.append(scenario)
                entered.set()
                assert release.wait(60)
            return read(scenario)

        table.read_scenario = slow_read
        peer = ServedArtifact("peer", "http://engine", "code-v1")
        table.write(ScenarioModel("code", ACTIVE), peer, control_lease_number=lease)
        with ThreadPoolExecutor(max_workers=readers + 1) as pool:
            for revision in range(1, revisions + 1):
                served = ServedArtifact(f"artifact-{revision}", "http://engine", f"math-v{revision}")
                table.write(ScenarioModel("math", ACTIVE), served, control_lease_number=lease)
                entered.clear()
                release.clear()
                try:
                    pending = [pool.submit(cache.serving, "math") for _ in range(readers)]
                    assert entered.wait(30)
                    assert pool.submit(cache.serving, "code").result(timeout=30).rows[ACTIVE] == peer
                    assert not any(call.done() for call in pending)
                finally:
                    release.set()
                results = [call.result(timeout=30) for call in pending]
                assert all(result.rows[ACTIVE] == served for result in results)
                assert len(calls) == revision


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(parts=st.lists(st.text(min_size=1, max_size=16), min_size=1, max_size=5), width=st.integers(1, 64))
@example(parts=["The answer."], width=64)
@example(parts=["雪", " and ", "☀"], width=1)
def test_unrelayed_stream_records_reassembled_text_across_event_and_transport_boundaries(parts, width):
    async def run():
        async def plain_sse(request):
            # The service forwards text/plain without an SSE relay.
            response = web.StreamResponse(headers={"Content-Type": "text/plain"})
            await response.prepare(request)
            events = []
            for text in parts:
                data = {"choices": [{"index": 0, "delta": {"content": text}}]}
                events.append("data: " + json.dumps(data, ensure_ascii=False) + "\n\n")
            raw = ("".join(events) + "data: [DONE]\n\n").encode()
            for start in range(0, len(raw), width):
                await response.write(raw[start : start + width])
            return response

        engine = web.Application()
        engine.router.add_post(CHAT, plain_sse)
        async with chat_client(engine) as (client, records, publish, _):
            publish()
            response = await client.post(
                CHAT, headers={**HEADERS, "x-reef-session-key": "stream-key"}, json={**BODY, "stream": True}
            )
            assert response.status == 200 and "[DONE]" in await response.text()
            (item,) = inference_records(records)
            assert item.payload["response"]["message"] == {"role": "assistant", "content": "".join(parts)}
            assert item.payload["metadata"]["session_key_sha256"] == hashlib.sha256(b"stream-key").hexdigest()

    asyncio.run(run())


def tool_message(arguments):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}],
    }


@dataclass(frozen=True)
class ChatCase:
    fields: dict[str, Any] | None = None
    message: dict[str, Any] | None = None
    split: bool = False
    tagged: bool = False
    latin: bool = False
    surrogate: str | None = None


USER = {"role": "user", "content": "hi"}
DIGIT_LOOP = tool_message('{"n": ' + "3" * 5000)
LONE_SURROGATE = st.integers(0xD800, 0xDFFF).map(chr)


@st.composite
def malformed_chat(draw):
    split = draw(st.booleans())
    kind = draw(st.sampled_from(["request", "reply", "metadata", "tags", "tool", "history"]))
    if kind in ("request", "reply"):
        marker = draw(LONE_SURROGATE)
        content = draw(st.text(max_size=12)) + marker
        if kind == "request":
            return ChatCase(fields={"messages": [{"role": "user", "content": content}]}, split=split, surrogate=marker)
        return ChatCase(message={"role": "assistant", "content": content}, split=split, surrogate=marker)
    if kind in ("metadata", "tags"):
        bad = draw(st.one_of(st.text(), st.lists(st.text(max_size=4), max_size=6), st.integers()))
        return ChatCase(fields={"metadata": bad if kind == "metadata" else {"tags": bad}}, split=split, tagged=True)
    malformed = draw(st.sampled_from(["3", "["])) * draw(st.integers(1, 12500))
    tool = tool_message('{"n": ' + malformed)
    if kind == "history":
        return ChatCase(fields={"messages": [USER, tool, USER]}, split=split)
    return ChatCase(message=tool, split=split)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(case=malformed_chat())
@example(case=ChatCase(message=DIGIT_LOOP))
@example(case=ChatCase(fields={"messages": [USER, DIGIT_LOOP, USER]}))
@example(case=ChatCase(message=tool_message('{"n": ' + "[" * 12000)))
@example(case=ChatCase(message={"role": "assistant", "content": "a\ud83d"}, surrogate="\ud83d"))
@example(case=ChatCase(fields={"messages": [{"role": "user", "content": "a\ud83d"}]}, surrogate="\ud83d", split=True))
@example(case=ChatCase(fields={"metadata": "x"}, split=True))
@example(case=ChatCase(fields={"metadata": "x"}, tagged=True))
@example(case=ChatCase(fields={"metadata": ["ab", "cd"]}, tagged=True))
@example(case=ChatCase(fields={"metadata": {"tags": ["x"]}}, tagged=True))
@example(case=ChatCase(fields={"metadata": {"tags": "prod"}}, tagged=True))
@example(case=ChatCase(fields={"references": "x"}))
@example(case=ChatCase(fields={"references": [1, 2]}))
@example(case=ChatCase(message={"role": "assistant", "content": None, "tool_calls": "bad"}))
@example(
    case=ChatCase(
        message={
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c", "type": "function", "function": "bad"}],
        }
    )
)
@example(case=ChatCase(latin=True))
def test_buffered_and_streamed_answers_survive_malformed_bodies_with_distinct_matching_receipts(case):
    message = case.message or {"role": "assistant", "content": "ok"}
    scenario = "split" if case.split else "plain"

    async def run():
        calls = 0

        async def chat_engine(request: web.Request) -> web.StreamResponse:
            nonlocal calls
            calls += 1
            if not (await request.json()).get("stream"):
                answer = {
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                }
                return web.Response(text=json.dumps(answer), content_type="application/json")
            chunk = {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}],
            }
            region = b"x-region: S\xe3o Paulo\r\n" if case.latin else b""
            head = b"HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-type: text/event-stream\r\n" + region + b"\r\n"
            assert request.transport is not None
            request.transport.write(head + f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            request.transport.close()
            return web.Response()

        engine = web.Application()
        engine.router.add_post(CHAT, chat_engine)
        records = storage.open(scenario).records
        async with TestServer(engine) as server:
            for row in (ACTIVE, "a1", "a2"):
                served = ServedArtifact("a2" if row == "a2" else "a1", str(server.make_url("/")), "m")
                coordination.served_models.write(ScenarioModel(scenario, row), served, control_lease_number=lease)
            if case.split:
                coordination.served_models.write_traffic_weights(
                    scenario, {"a1": 50, "a2": 50}, control_lease_number=lease
                )
            app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
            headers = {"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": scenario}
            if case.tagged:
                headers["x-reef-tag-k"] = "v"
            async with TestClient(TestServer(app)) as client:
                for count, stream in enumerate((False, True), 1):
                    fields = {"messages": [USER], **(case.fields or {})}
                    response = await client.post(
                        CHAT, headers=headers, json={"model": "m", **fields, "stream": stream}
                    )
                    raw = await response.read()
                    assert response.status == 200 and calls == count
                    items = inference_records(records, scenario)
                    assert len(items) == count
                    stored = items[-1]
                    assert stored.artifact_id == response.headers[ARTIFACT_HEADER]
                    if stream:
                        assert b"data: [DONE]" in raw and b"agent_record_id" in raw
                        assert stored.agent_record_id.encode() in raw
                        events = [
                            json.loads(line[6:])
                            for line in raw.decode().split("\n")
                            if line.startswith("data: ") and line != "data: [DONE]"
                        ]
                        assert [event["choices"][0]["delta"] for event in events if event.get("choices")] == [message]
                    else:
                        assert stored.agent_record_id == response.headers[RECORD_HEADER]
                        assert json.loads(raw)["choices"][0]["message"] == message
                    if case.surrogate:
                        fallback = stored.payload["raw_record"]
                        assert fallback["encoding"] == "ascii_json" and stored.payload["response"] == {}
                        escaped = json.dumps(case.surrogate)[1:-1]
                        assert escaped in fallback["request_json"] + fallback["response_json"]
                    else:
                        assert "raw_record" not in stored.payload
                    if case.tagged:
                        assert stored.payload["metadata"]["tags"] == {"k": "v"}
                    if case.latin and stream:
                        assert stored.payload["response"]["headers"]["x-region"] == "São Paulo"
                assert items[0].agent_record_id != items[1].agent_record_id
                assert items[0].artifact_id == items[1].artifact_id
                if case.split:
                    assert items[0].payload["metadata"]["traffic"] == items[1].payload["metadata"]["traffic"]

    with service_store() as (coordination, storage, lease):
        asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(marker=LONE_SURROGATE, tool=st.booleans())
@example(marker="\ud83d", tool=True)
@example(marker="\ud83d", tool=False)
def test_messages_preserve_lone_surrogates_in_tool_inputs_and_text_for_both_transports(marker, tool):
    value = "a" + marker
    content = [
        (
            {"type": "tool_use", "id": "t1", "name": "f", "input": {"x": value}}
            if tool
            else {"type": "text", "text": value}
        )
    ]

    async def run():
        calls = 0
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": content,
            "stop_reason": "end_turn",
        }

        async def messages_engine(request: web.Request) -> web.StreamResponse:
            nonlocal calls
            calls += 1
            if not (await request.json()).get("stream"):
                return web.Response(text=json.dumps(body), content_type="application/json")
            block = content[0]
            events: tuple[tuple[str, dict[str, Any]], ...]
            if block["type"] == "text":
                events = (
                    (
                        "content_block_start",
                        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": block["text"]},
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                )
            else:
                events = (
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block}),
                    ("message_stop", {"type": "message_stop"}),
                )
            raw = "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(raw)
            return response

        engine = web.Application()
        engine.router.add_post("/v1/messages", messages_engine)
        async with chat_client(engine) as (client, records, publish, _):
            publish()
            for count, stream in enumerate((False, True), 1):
                response = await client.post(
                    "/v1/messages",
                    headers=HEADERS,
                    json={"model": "m", "max_tokens": 32, "messages": [USER], "stream": stream},
                )
                raw = await response.read()
                assert response.status == 200 and calls == count
                items = inference_records(records)
                assert len(items) == count
                stored = items[-1]
                if stream:
                    events = [json.loads(line[6:]) for line in raw.decode().split("\n") if line.startswith("data: ")]
                    assert any(event.get("type") == "message_stop" for event in events)
                    if tool:
                        assert [
                            event["content_block"] for event in events if event.get("type") == "content_block_start"
                        ] == content
                    else:
                        assert [
                            event["delta"]["text"] for event in events if event.get("type") == "content_block_delta"
                        ] == [value]
                else:
                    assert json.loads(raw)["content"] == content
                    assert stored.agent_record_id == response.headers[RECORD_HEADER]
                escaped = json.dumps(marker)[1:-1]
                if stream and tool:
                    # Raw SSE bytes escape the tool input, so the record can store the stream directly.
                    assert stored.payload["response"]["complete"] is True
                    assert escaped in stored.payload["response"]["body"]
                else:
                    assert stored.payload["raw_record"]["encoding"] == "ascii_json"
                    assert stored.payload["response"] == {}
                    assert escaped in stored.payload["raw_record"]["response_json"]
            assert items[0].agent_record_id != items[1].agent_record_id

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(stream=st.booleans(), accent=st.sampled_from("éÆØåçñö"), prefix=st.text(alphabet="abcdXYZ", max_size=6))
@example(stream=False, accent="é", prefix="")
@example(stream=True, accent="é", prefix="")
def test_latin1_and_utf8_wire_headers_resolve_to_the_same_scenario_tags_and_parent(stream, accent, prefix):
    async def engine(request: web.Request) -> web.StreamResponse:
        if not (await request.json()).get("stream"):
            return web.json_response({"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]})
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            b'data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,'
            b'"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        )
        return response

    async def run() -> None:
        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", engine)
        scenario = prefix + accent + "quipe"
        jose = "Jos" + accent + prefix
        with service_store() as (coordination, storage, lease):
            store = storage.open(scenario)
            async with TestServer(upstream) as engine_server:
                served = ServedArtifact("artifact-1", str(engine_server.make_url("/")), "m")
                coordination.served_models.write(ScenarioModel(scenario, ACTIVE), served, control_lease_number=lease)
                app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
                async with TestServer(app) as app_server:
                    payload = json.dumps(
                        {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": stream}
                    ).encode("utf-8")
                    for encoding in ("latin-1", "utf-8"):
                        before = inference_records(store.records, scenario)
                        reader, writer = await asyncio.open_connection(app_server.host, app_server.port)
                        raw_request = (
                            b"POST /v1/chat/completions HTTP/1.1\r\n"
                            b"Host: localhost\r\n"
                            b"Authorization: Bearer " + TOKEN.encode("ascii") + b"\r\n"
                            b"Content-Type: application/json\r\n"
                            b"x-reef-scenario: " + scenario.encode(encoding) + b"\r\n"
                            b"x-reef-tag-user: " + jose.encode(encoding) + b"\r\n"
                            b"x-reef-parent: " + jose.encode(encoding) + b"\r\n"
                            b"Content-Length: " + str(len(payload)).encode("ascii") + b"\r\n"
                            b"Connection: close\r\n\r\n" + payload
                        )
                        writer.write(raw_request)
                        await writer.drain()
                        reply = await reader.read()
                        writer.close()
                        await writer.wait_closed()
                        assert reply.startswith(b"HTTP/1.1 200 OK"), reply[:200]
                        if stream:
                            assert b"data: [DONE]" in reply and b"agent_record_id" in reply
                        after = inference_records(store.records, scenario)
                        assert len(after) == len(before) + 1
                        assert after[-1].agent_record_id.encode() in reply
                        assert after[-1].artifact_id == served.artifact_id
                        metadata = after[-1].payload["metadata"]
                        assert metadata["tags"] == {"user": jose}
                        assert metadata["parent"] == jose
                    first, second = inference_records(store.records, scenario)
                    assert first.agent_record_id != second.agent_record_id
                    assert first.payload["metadata"] == second.payload["metadata"]

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(power=st.integers(309, 900), negative=st.booleans())
@example(power=400, negative=True)
def test_overflowing_logprobs_roundtrip_exactly_in_the_wire_and_fallback_record(power, negative):
    huge = (-1 if negative else 1) * 10**power
    answer = {
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
                "logprobs": {"content": [{"token": "ok", "logprob": huge}]},
            }
        ],
    }

    async def run():
        async def engine(request):
            return web.Response(text=json.dumps(answer), content_type="application/json")

        upstream = web.Application()
        upstream.router.add_post(CHAT, engine)
        async with chat_client(upstream) as (client, records, publish, _):
            publish()
            response = await client.post(CHAT, headers=HEADERS, json=BODY)
            assert response.status == 200 and await response.json() == answer
            (stored,) = inference_records(records)
            assert stored.agent_record_id == response.headers[RECORD_HEADER]
            fallback = stored.payload["raw_record"]
            assert fallback["encoding"] == "ascii_json" and "OverflowError" in fallback["reason"]
            assert json.loads(fallback["response_json"]) == answer
            assert stored.payload["response"] == {}

    asyncio.run(run())


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(batch=st.lists(st.tuples(st.integers(0, 3), st.booleans(), st.text()), min_size=1, max_size=6))
@example(batch=[(1, False, "done")])
@example(batch=[(3, True, "lost"), (0, False, "kept"), (1, False, "also lost"), (0, True, "failure")])
def test_queued_writes_settle_once_in_order_despite_independent_cancellations_and_failures(batch):
    from reef.inference.api.call_records import write_record

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release = threading.Event()
        writes = []

        def append(index, marker, fails):
            writes.append((index, marker))
            if fails:
                raise OSError("cannot persist")
            return marker

        # Keep the sole worker busy until each submitted write has weathered its cancellations.
        blocked = loop.run_in_executor(None, release.wait, 30)
        tasks = [
            asyncio.create_task(write_record(append, i, marker, fails)) for i, (_, fails, marker) in enumerate(batch)
        ]
        try:
            await asyncio.sleep(0)
            for round_number in range(max(n for n, _, _ in batch)):
                for task, (count, _, _) in zip(tasks, batch, strict=True):
                    if count > round_number:
                        task.cancel()
                await asyncio.sleep(0)
                assert not writes and not any(task.done() for task in tasks)
        finally:
            release.set()
        await blocked
        for index, (task, (count, fails, marker)) in enumerate(zip(tasks, batch, strict=True)):
            if count:
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif fails:
                with pytest.raises(OSError, match="cannot persist"):
                    await task
            else:
                assert await task == marker
            assert writes[index] == (index, marker)
        assert writes == [(index, marker) for index, (_, _, marker) in enumerate(batch)]

    asyncio.run(run())
