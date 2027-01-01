"""The inference service: requests answered from ``served_models`` and recorded in the shared record store."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import ClientConnectionError, ClientResponse, ClientSession, ConnectionTimeoutError, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.call_policy_plugin import CallLimit
from tests.support.coordination import memory_coordination
from tests.support.delegating_handlers import DelegatingHandler, LazyStreamHandler
from tests.support.inference_app import build_inference_app
from tests.support.serving import serve_payload, take_inference_owner
from tests.support.tokenizers import FakeTokenizer

from reef.core.http.wire import ARTIFACT_HEADER, ATTEMPT_HEADER, BINDING_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.work.inference import ACTIVE, SERVING_KIND, SERVING_QUEUE, WITHDRAWAL, ScenarioModel
from reef.inference.api.startup_status import KnownScenarios
from reef.inference.connections import REQUEST_SENDS_ONCE
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import EngineClients, FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.http import HttpInferenceHandler, UpstreamCallPolicy
from reef.inference.replicas import EngineReplica, EngineReplicaLoad, EngineReplicas, StartupStep, StartupSteps
from reef.inference.types import InferenceArtifact
from reef.protocol.records import RequestType
from reef.storage.scenario.commits import CommitRecord
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

TOKEN = "service-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": "math", "x-reef-tag-session": "s1"}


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


def inference_records(records: Any) -> tuple[Any, ...]:
    return tuple(item for item in records.replay("math") if item.request_type is RequestType.INFERENCE)


async def ask(
    tmp_path: Path,
    engine: web.Application,
    *,
    storage_type: type[SQLiteScenarioStorage] = SQLiteScenarioStorage,
    engine_url: str | None = None,
    write: bool = True,
    stream: bool = False,
    engines: EngineClients | None = None,
    session: str = "",
) -> tuple[int, dict[str, Any], str, Any]:
    """Send one chat request and return the status, the headers, the text and the record store. ``engine`` answers
    it, or nothing at ``engine_url``. ``write`` False writes no served model. ``engines`` gives the handler of the
    served model, and is ``Engines()`` when None."""
    storage = storage_type(tmp_path / "records")
    store = storage.open("math")
    store.append_commit(expected_commit_number=0, commit=commit("artifact-1"))
    coordination = memory_coordination()
    number = coordination.control_lease.acquire("control-1").number
    async with TestServer(engine) as server:
        if write:
            served = ServedArtifact("artifact-1", engine_url or str(server.make_url("/")), "math-v1")
            coordination.served_models.write(ScenarioModel("math", ACTIVE), served, control_lease_number=number)
        app = build_inference_app(coordination, storage, engines if engines is not None else Engines(), tokens=TOKEN)
        async with TestClient(TestServer(app)) as client:
            body = {"model": "any", "messages": [{"role": "user"}], "stream": stream}
            headers = {**HEADERS, "x-reef-session-key": session} if session else HEADERS
            response = await client.post("/v1/chat/completions", headers=headers, json=body)
            return response.status, dict(response.headers), await response.text(), store.records


@pytest.mark.integration
def test_a_request_goes_to_the_served_artifact_and_its_record_joins_the_record_store(tmp_path: Path) -> None:
    status, headers, _, records = asyncio.run(ask(tmp_path, engine_app(), session="private-key"))
    assert status == 200
    assert headers[ARTIFACT_HEADER] == "artifact-1"
    (item,) = inference_records(records)
    assert item.agent_record_id == headers[RECORD_HEADER]
    assert item.artifact_id == "artifact-1"
    assert item.payload["metadata"]["tags"] == {"session": "s1"}
    assert item.payload["response"]["model"] == "math-v1"
    assert item.payload["metadata"]["session_key_sha256"] == hashlib.sha256(b"private-key").hexdigest()
    assert "private-key" not in str(item.payload)


@pytest.mark.integration
def test_a_request_reads_the_served_models_table_off_the_event_loop(tmp_path: Path) -> None:
    async def run() -> set[int]:
        storage = SQLiteScenarioStorage(tmp_path / "records")
        storage.open("math").append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        coordination = memory_coordination()
        table = coordination.served_models
        number = coordination.control_lease.acquire("control-1").number
        read_sequence, readers = table.changed_sequence, set()

        def changed_sequence() -> int:
            readers.add(threading.get_ident())
            return read_sequence()

        table.changed_sequence = changed_sequence
        async with TestServer(engine_app()) as engine:
            served = ServedArtifact("artifact-1", str(engine.make_url("/")), "math-v1")
            table.write(ScenarioModel("math", ACTIVE), served, control_lease_number=number)
            async with TestClient(
                TestServer(build_inference_app(coordination, storage, Engines(), tokens=TOKEN))
            ) as client:
                body = {"model": "any", "messages": [{"role": "user"}]}
                assert (await client.post("/v1/chat/completions", headers=HEADERS, json=body)).status == 200
        assert readers
        return readers & {threading.get_ident()}

    # A read on the loop's thread holds every stream of the replica for one round trip to the table.
    assert asyncio.run(run()) == set()


@pytest.mark.integration
def test_a_scenario_without_a_served_model_is_not_found(tmp_path: Path) -> None:
    status, _, _, records = asyncio.run(ask(tmp_path, engine_app(), write=False))
    assert status == 404
    assert inference_records(records) == ()


class BrokenStorage(SQLiteScenarioStorage):
    """A record store that refuses every record."""

    def append_record(self, record):
        raise OSError("the disk is full")


@pytest.mark.integration
def test_an_answer_without_its_record_is_never_returned_and_a_dead_engine_is_a_bad_gateway(tmp_path: Path) -> None:
    assert asyncio.run(ask(tmp_path / "records", engine_app(), storage_type=BrokenStorage))[0] == 503
    assert asyncio.run(ask(tmp_path / "engine", engine_app(), engine_url="http://127.0.0.1:9"))[0] == 502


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


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_an_engine_that_refuses_a_request_answers_with_its_own_status_and_one_that_fails_is_a_bad_gateway(
    tmp_path: Path, stream: bool
) -> None:
    # An agent reads the refusal to repair its run: Harbor's terminus-2 ends or compacts on a context error.
    refusing = refusing_engine_app(400, CONTEXT_ERROR)
    status, _, body, _ = asyncio.run(ask(tmp_path / "refused", refusing, stream=stream))
    assert status == 400 and "context_length_exceeded" in body
    failing = refusing_engine_app(500, "the engine ran out of memory")
    status, _, body, _ = asyncio.run(ask(tmp_path / "failed", failing, stream=stream))
    assert status == 502 and "the engine ran out of memory" in body


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("failure", "status"),
    # ConnectionTimeoutError is both a TimeoutError and a ClientError; the timeout wins.
    [(ConnectionTimeoutError, 504), (ClientConnectionError, 502)],
)
def test_an_engine_whose_connection_times_out_is_a_gateway_timeout_and_a_lost_one_a_bad_gateway(
    tmp_path: Path, stream: bool, failure: type[ClientConnectionError], status: int
) -> None:
    engines = FixedEngineClients(UnreachableEngine(failure))
    assert asyncio.run(ask(tmp_path, engine_app(), stream=stream, engines=engines))[0] == status


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_a_call_that_the_call_policy_refuses_answers_429_with_the_wait(tmp_path: Path, stream: bool) -> None:
    status, headers, body, records = asyncio.run(
        ask(tmp_path, engine_app(), stream=stream, engines=Engines(CallLimit(0)))
    )
    assert (status, headers["Retry-After"]) == (429, "1") and "concurrent calls is reached" in body
    assert inference_records(records) == ()


@pytest.mark.integration
def test_startup_status_follows_work_and_a_retry_remains_starting(tmp_path: Path) -> None:
    async def check() -> None:
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        queue = coordination.work_queue
        lease = coordination.control_lease.acquire("control")
        item = coordination.serving_requests.request(
            "math",
            serve_payload("artifact-1", aliases=("artifact-1:weights",), beside=("artifact-0",)),
            control_lease_number=lease.number,
        )
        app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
        try:
            async with TestClient(TestServer(app)) as client:
                path = "/reef/scenarios/math/inference/status"
                assert (await client.get(path)).status == 401
                before = coordination.serving_requests.current_request("math")
                response = await client.get(path, headers=HEADERS)
                assert await response.json() == {
                    "artifact_id": "artifact-1",
                    "requested_artifact_id": "artifact-1",
                    "served_artifact_id": None,
                    "generation": before.created_sequence,
                    "state": "pending",
                    "error": None,
                    "engine": None,
                    "engine_detail": None,
                    "engine_replicas": None,
                    # RFC #1283: a startup that waits is in its prepare phase from the request.
                    "startup": {
                        "steps": [
                            {"phase": "prepare", "started_at": before.created_at, "ended_at": None, "detail": None}
                        ],
                        "estimate_seconds": None,
                    },
                }
                assert response.headers["Cache-Control"] == "no-store"
                assert coordination.serving_requests.current_request("math") == before
                alias = await client.get(path + "?model=artifact-1:weights", headers=HEADERS)
                assert (await alias.json())["artifact_id"] == "artifact-1"
                beside = await client.get(path + "?model=artifact-0", headers=HEADERS)
                assert (await beside.json())["artifact_id"] == "artifact-0"
                assert (await client.get(path + "?model=unknown", headers=HEADERS)).status == 404

                response = await client.post("/v1/chat/completions", headers=HEADERS, json={"model": "any"})
                assert response.status == 503
                assert response.headers["Retry-After"] == "30"
                assert (await response.json())["error"]["type"] == "inference_starting"

                taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
                assert taken.id == item.id
                assert (await (await client.get(path, headers=HEADERS)).json())["state"] == "starting"
                queue.start(SERVING_QUEUE, taken.id, "worker")
                queue.fail(SERVING_QUEUE, taken.id, "worker", "temporary failure", retryable=True)
                assert coordination.serving_requests.current_request("math").state == "queued"
                assert (await (await client.get(path, headers=HEADERS)).json())["state"] == "starting"

                taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
                queue.start(SERVING_QUEUE, taken.id, "worker")
                coordination.serving_requests.complete_request(
                    taken,
                    "worker",
                    {ACTIVE: ServedArtifact("artifact-1", "http://engine", "math")},
                    owner=take_inference_owner(queue, "worker"),
                    serving_config={},
                    stop_delay_seconds=60,
                )
                response = await client.get(path, headers=HEADERS)
                # The plain HTTP handler cannot tell its engine's state.
                assert await response.json() == {
                    "artifact_id": "artifact-1",
                    "requested_artifact_id": "artifact-1",
                    "served_artifact_id": "artifact-1",
                    "generation": item.created_sequence,
                    "state": "ready",
                    "error": None,
                    "engine": None,
                    "engine_detail": None,
                    "engine_replicas": None,
                    "startup": None,
                }
        finally:
            storage.close()
            coordination.close()

    asyncio.run(check())


@pytest.mark.integration
def test_startup_failure_is_safe_and_withdrawal_is_not_starting(tmp_path: Path) -> None:
    async def check() -> None:
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        queue = coordination.work_queue
        lease = coordination.control_lease.acquire("control")
        coordination.serving_requests.request("math", serve_payload("artifact-1"), control_lease_number=lease.number)
        taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
        queue.fail(SERVING_QUEUE, taken.id, "worker", "private startup diagnostic", retryable=False)
        app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
        try:
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
                status = await response.json()
                assert status == {
                    "artifact_id": "artifact-1",
                    "requested_artifact_id": "artifact-1",
                    "served_artifact_id": None,
                    "generation": coordination.serving_requests.current_request("math").created_sequence,
                    "state": "failed",
                    "error": "The inference engine did not start. Check the service logs.",
                    "engine": None,
                    "engine_detail": None,
                    "engine_replicas": None,
                    "startup": None,
                }
                response = await client.post("/v1/chat/completions", headers=HEADERS, json={"model": "any"})
                assert response.status == 503
                assert "Retry-After" not in response.headers
                assert (await response.json())["error"]["type"] == "inference_start_failed"
                withdrawal = coordination.serving_requests.request(
                    "math", WITHDRAWAL, control_lease_number=lease.number
                )
                # A scenario that serves nothing is no missing scenario: the read answers its state.
                response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
                assert response.status == 200
                assert await response.json() == {
                    "artifact_id": None,
                    "requested_artifact_id": None,
                    "served_artifact_id": None,
                    "generation": withdrawal.created_sequence,
                    "state": "not_serving",
                    "error": None,
                    "engine": None,
                    "engine_detail": None,
                    "engine_replicas": None,
                    "startup": None,
                }
                # The model routes answer such a scenario as before.
                response = await client.post("/v1/chat/completions", headers=HEADERS, json={"model": "any"})
                assert response.status == 404
        finally:
            storage.close()
            coordination.close()

    asyncio.run(check())


@pytest.mark.integration
def test_an_artifact_that_serves_already_stays_ready_while_another_one_starts_or_fails(tmp_path: Path) -> None:
    """One request serves the active artifact and each beside one: the start of a beside artifact, and its failure,
    do not change the state of the active artifact that a route serves already."""

    async def check() -> None:
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        table, queue = coordination.served_models, coordination.work_queue
        lease = coordination.control_lease.acquire("control")
        table.write(
            ScenarioModel("math", ACTIVE),
            ServedArtifact("artifact-1", "http://127.0.0.1:9", "math-v1"),
            control_lease_number=lease.number,
        )
        coordination.serving_requests.request(
            "math", serve_payload("artifact-1", beside=("artifact-0",)), control_lease_number=lease.number
        )
        app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
        try:
            async with TestClient(TestServer(app)) as client:
                path = "/reef/scenarios/math/inference/status"

                async def states() -> tuple[str, str]:
                    active = await (await client.get(path, headers=HEADERS)).json()
                    beside = await (await client.get(path + "?model=artifact-0", headers=HEADERS)).json()
                    return active["state"], beside["state"]

                assert await states() == ("ready", "pending")
                taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
                queue.start(SERVING_QUEUE, taken.id, "worker")
                assert await states() == ("ready", "starting")
                queue.fail(SERVING_QUEUE, taken.id, "worker", "the beside engine did not start", retryable=False)
                assert await states() == ("ready", "failed")
        finally:
            storage.close()
            coordination.close()

    asyncio.run(check())


@pytest.mark.integration
def test_startup_status_does_not_guess_readiness_when_the_store_fails(tmp_path: Path, monkeypatch) -> None:
    async def check() -> None:
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")

        def unavailable(scenario: str):
            raise OSError("private database diagnostic")

        monkeypatch.setattr(coordination.serving_requests, "current_request", unavailable)
        app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
        try:
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
                assert response.status == 503
                assert (await response.json())["error"]["message"] == "Inference startup status is unavailable."
        finally:
            storage.close()
            coordination.close()

    asyncio.run(check())


class KnownMath(KnownScenarios):
    """A deployment that holds the scenario ``math`` alone."""

    def has(self, scenario: str) -> bool:
        return scenario == "math"


@pytest.mark.integration
def test_an_unknown_scenario_is_not_found_and_a_known_one_without_a_request_is_not_serving(tmp_path: Path) -> None:
    async def check() -> None:
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN, scenarios=KnownMath())
        try:
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
                assert response.status == 200
                body = await response.json()
                assert (body["state"], body["generation"], body["requested_artifact_id"]) == (
                    "not_serving",
                    None,
                    None,
                )

                response = await client.get("/reef/scenarios/typo/inference/status", headers=HEADERS)
                assert response.status == 404
                assert (await response.json())["error"]["code"] == "scenario_not_found"

                # A model call keeps the model routes' answer for both.
                for scenario in ("math", "typo"):
                    response = await client.post(
                        "/v1/chat/completions", headers={**HEADERS, "x-reef-scenario": scenario}, json={"model": "m"}
                    )
                    assert response.status == 404
                    assert await response.text() == f"scenario {scenario!r} has no inference startup request"
        finally:
            storage.close()
            coordination.close()

    asyncio.run(check())


@pytest.mark.integration
def test_a_ready_old_route_does_not_make_its_replacement_ready(tmp_path: Path) -> None:
    async def check() -> None:
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        table = coordination.served_models
        lease = coordination.control_lease.acquire("control")
        try:
            async with TestServer(engine_app()) as engine:
                table.write(
                    ScenarioModel("math", ACTIVE),
                    ServedArtifact("artifact-1", str(engine.make_url("/")), "math-v1"),
                    control_lease_number=lease.number,
                )
                coordination.serving_requests.request(
                    "math", serve_payload("artifact-2"), control_lease_number=lease.number
                )
                app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
                async with TestClient(TestServer(app)) as client:
                    response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
                    created_at = coordination.serving_requests.current_request("math").created_at
                    prepare = {"phase": "prepare", "started_at": created_at, "ended_at": None, "detail": None}
                    assert await response.json() == {
                        "artifact_id": "artifact-2",
                        "requested_artifact_id": "artifact-2",
                        # The old route still serves its artifact while the new one starts.
                        "served_artifact_id": "artifact-1",
                        "generation": coordination.serving_requests.current_request("math").created_sequence,
                        "state": "pending",
                        "error": None,
                        "engine": None,
                        "engine_detail": None,
                        "engine_replicas": None,
                        "startup": {"steps": [prepare], "estimate_seconds": None},
                    }
                    response = await client.post("/v1/chat/completions", headers=HEADERS, json={"model": "any"})
                    assert response.status == 200
                    assert response.headers[ARTIFACT_HEADER] == "artifact-1"
        finally:
            storage.close()
            coordination.close()

    asyncio.run(check())


@pytest.mark.property
def test_named_replicas_must_agree_with_each_state_count() -> None:
    from itertools import product

    for size in range(1, 5):
        for states in product(("starting", "serving"), repeat=size):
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
    for count in (-1, True, 0.5):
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


@pytest.mark.integration
def test_a_ready_status_names_the_engine_state_that_its_handler_reports(tmp_path: Path) -> None:
    """RFC #1269: a ready artifact's status names its engine's state, and the read asks the handler only."""

    class ColdEngines(EngineClients):
        def handler(self, served: ServedArtifact) -> InferenceHandler:
            return ColdHandler(served.url)

    async def check() -> None:
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        queue = coordination.work_queue
        lease = coordination.control_lease.acquire("control")
        coordination.serving_requests.request("math", serve_payload("artifact-1"), control_lease_number=lease.number)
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
        app = build_inference_app(coordination, storage, ColdEngines(), tokens=TOKEN)
        try:
            async with TestClient(TestServer(app)) as client:
                for state in ("idle", "starting", "warm"):
                    ColdHandler.state = state
                    response = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
                    status = await response.json()
                    assert status["engine"] == state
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
                ColdHandler.adding = True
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
        finally:
            ColdHandler.state, ColdHandler.adding = "idle", False
            storage.close()
            coordination.close()

    asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize("tracked", [False, True])
def test_a_client_that_disconnects_cancels_the_engine_call_and_leaves_no_record(
    tmp_path: Path, monkeypatch, tracked
) -> None:
    """An embedding runner may disable handler cancellation. The replica still watches the connection."""
    monkeypatch.setattr("reef.inference.api.service.CLIENT_CHECK_SECONDS", 0.05)
    monkeypatch.setattr(HttpInferenceHandler, "tracks_requests", tracked)

    async def check() -> None:
        storage = SQLiteScenarioStorage(tmp_path / "records")
        store = storage.open("math")
        store.append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        coordination = memory_coordination()
        number = coordination.control_lease.acquire("control-1").number
        engine_called = asyncio.Event()
        engine_cancelled = asyncio.Event()

        async def generate(request: web.Request) -> web.Response:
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
                async with asyncio.timeout(5):
                    while coordination.served_models.has_requests(served):
                        await asyncio.sleep(0.01)
            finally:
                await runner.cleanup()
        assert inference_records(store.records) == ()
        storage.close()
        coordination.close()

    asyncio.run(check())


@pytest.mark.integration
def test_inference_reuses_provider_connections_and_closes_them_at_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An idle connection stays open for the whole test, so only the shutdown can close it.
    monkeypatch.setattr("reef.inference.connections.PROVIDER_KEEPALIVE_SECONDS", 600.0)

    async def check() -> None:
        coordinator = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        storage.open("math").append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        table = coordinator.served_models
        lease = coordinator.control_lease.acquire("control")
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
                response = web.json_response({"choices": [{"message": {"role": "assistant", "content": "4"}}]})
                response.set_cookie("provider", "local")
                return response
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
        try:
            async with TestServer(engine_app, handler_cancellation=True) as engine:
                table.write(
                    ScenarioModel("math", ACTIVE),
                    ServedArtifact("artifact-1", str(engine.make_url("/").with_host("localhost")), "math-v1"),
                    control_lease_number=lease.number,
                )
                app = build_inference_app(coordinator, storage, Engines(), tokens=TOKEN)
                async with TestClient(TestServer(app, handler_cancellation=True)) as client:

                    async def ask(text: str, *, stream: bool = False):
                        return await client.post(
                            "/v1/chat/completions",
                            headers=HEADERS,
                            json={"model": "any", "messages": [{"role": "user", "content": text}], "stream": stream},
                        )

                    assert (await (await ask("first")).json())["choices"]
                    assert "[DONE]" in await (await ask("stream", stream=True)).text()
                    refused = await ask("error", stream=True)
                    assert refused.status == 400
                    assert "test rejection" in await refused.text()
                    assert (await (await ask("again")).json())["choices"]
                    assert (await (await ask("redirect")).json())["choices"]
                    assert len(set(transport_by_call)) == 1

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
        finally:
            storage.close()
            coordinator.close()

    asyncio.run(check())


@pytest.mark.integration
def test_a_handler_that_wraps_an_http_handler_reuses_the_provider_connections(tmp_path: Path) -> None:
    """The wrapper keeps the default ``use_connections``, which does nothing."""

    async def check() -> None:
        transports: list[asyncio.Transport | None] = []

        async def complete(request: web.Request) -> web.Response:
            transports.append(request.transport)
            body = await request.json()
            if body["messages"][0]["content"] == "error":
                return web.json_response({"error": "test rejection"}, status=400)
            if body["stream"]:
                return web.Response(
                    body=b'data: {"choices":[{"delta":{"content":"4"}}]}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"choices": [{"message": {"role": "assistant", "content": "4"}}]})

        engine_app = web.Application()
        engine_app.router.add_post("/v1/chat/completions", complete)
        coordination = memory_coordination()
        storage = SQLiteScenarioStorage(tmp_path / "records")
        storage.open("math").append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        number = coordination.control_lease.acquire("control-1").number
        try:
            async with TestServer(engine_app) as engine:
                url = str(engine.make_url("/"))
                coordination.served_models.write(
                    ScenarioModel("math", ACTIVE),
                    ServedArtifact("artifact-1", url, "math-v1"),
                    control_lease_number=number,
                )
                inner = HttpInferenceHandler(url)
                for handler in (DelegatingHandler(inner), LazyStreamHandler(inner)):
                    app = build_inference_app(coordination, storage, FixedEngineClients(handler), tokens=TOKEN)
                    transports.clear()
                    async with TestClient(TestServer(app)) as client:
                        for text, stream, status in (
                            ("first", False, 200),
                            ("stream", True, 200),
                            ("error", False, 400),
                            ("another stream", True, 200),
                            ("last", False, 200),
                        ):
                            response = await client.post(
                                "/v1/chat/completions",
                                headers=HEADERS,
                                json={"messages": [{"role": "user", "content": text}], "stream": stream},
                            )
                            assert response.status == status, await response.text()
                            assert ("[DONE]" in await response.text()) is stream
                    assert len(transports) == 5 and len(set(transports)) == 1, type(handler).__name__
        finally:
            storage.close()
            coordination.close()

    asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize(
    "change",
    [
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
    ],
)
def test_bound_chat_checks_target_before_execution(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def check() -> None:
        calls = []

        async def complete(request: web.Request) -> web.Response:
            calls.append(await request.json())
            return web.json_response(
                {"choices": [{"message": {"content": "4"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
            )

        engine = web.Application()
        engine.router.add_post("/v1/chat/completions", complete)
        coordination = memory_coordination()
        table = coordination.served_models
        lease = coordination.control_lease.acquire("control").number
        storage = SQLiteScenarioStorage(tmp_path / "records")
        storage.open("math").append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        async with TestServer(engine) as upstream:
            served = ServedArtifact("artifact-1", str(upstream.make_url("/")), "load-1")
            for scenario in ("math", "other"):
                for name in (ACTIVE, "artifact-1"):
                    table.write(ScenarioModel(scenario, name), served, control_lease_number=lease)
            async with TestClient(
                TestServer(build_inference_app(coordination, storage, Engines(), tokens=TOKEN))
            ) as client:
                target_path = "/reef/scenarios/math/inference/target"
                assert (await client.get(target_path)).status == 401
                assert (await client.get(target_path + "?model=missing", headers=HEADERS)).status == 404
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
                assert not calls
                headers = {**HEADERS, BINDING_HEADER: target["binding_id"], ATTEMPT_HEADER: "attempt-1"}
                path = "/reef/scenarios/math/artifacts/artifact-1/v1/chat/completions/attempt"
                body = {"model": "ignored", "messages": [{"role": "user", "content": "2+2"}]}
                expected = 200
                if change == "replaced":
                    table.write(
                        ScenarioModel("math", "artifact-1"),
                        ServedArtifact("artifact-1", served.url, "load-2"),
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
                    assert (await client.post(path.removesuffix("/attempt"), headers=HEADERS, json=body)).status == 200
                    calls.clear()

                    def unavailable(scenario: str):
                        raise OSError("database unavailable")

                    monkeypatch.setattr(table, "read_scenario", unavailable)
                    expected = 503
                elif change == "changing":

                    def changing(scenario: str):
                        table.write(
                            ScenarioModel("math", "artifact-1"),
                            ServedArtifact("artifact-1", served.url, "load-2"),
                            control_lease_number=lease,
                        )
                        return {}

                    monkeypatch.setattr(table, "read_serving_config", changing)
                    expected = 503
                else:
                    # A new active model does not change the retained artifact's binding.
                    table.write(
                        ScenarioModel("math", ACTIVE),
                        ServedArtifact("artifact-2", served.url, "load-2"),
                        control_lease_number=lease,
                    )
                assert (
                    await client.post(
                        "/reef/scenarios/math/artifacts/artifact-1/v1/chat/completions/attempt",
                        headers=HEADERS,
                        json=body,
                    )
                ).status == 400
                response = await client.post(path, headers=headers, json=body)
                assert response.status == expected, await response.text()
                if expected == 200:
                    assert response.headers[ARTIFACT_HEADER] == "artifact-1"
                    assert response.headers[BINDING_HEADER] == target["binding_id"]
                    assert response.headers[ATTEMPT_HEADER] == "attempt-1"
                    assert (await response.json())["usage"] == {"prompt_tokens": 3, "completion_tokens": 1}
                    assert len(calls) == 1 and calls[0]["model"] == "load-1"
                else:
                    assert calls == []
        coordination.close()

    asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["mismatch", "abort"])
def test_bound_chat_does_not_retry_engine_execution(tmp_path: Path, failure: str) -> None:
    async def check() -> None:
        calls = []

        async def complete(request: web.Request) -> web.Response:
            calls.append(await request.json())
            if failure == "mismatch":
                return web.json_response({"error": {"message": "binding changed"}}, status=421)
            return web.json_response({"choices": [{"finish_reason": "abort"}]})

        engine = web.Application()
        engine.router.add_post("/v1/chat/completions", complete)
        coordination = memory_coordination()
        table = coordination.served_models
        lease = coordination.control_lease.acquire("control").number
        async with TestServer(engine) as upstream:
            table.write(
                ScenarioModel("math", "artifact-1"),
                ServedArtifact("artifact-1", str(upstream.make_url("/")), "load-1"),
                control_lease_number=lease,
            )
            app = build_inference_app(
                coordination, SQLiteScenarioStorage(tmp_path / "records"), Engines(), tokens=TOKEN
            )
            async with TestClient(TestServer(app)) as client:
                target = await (
                    await client.get("/reef/scenarios/math/inference/target?model=artifact-1", headers=HEADERS)
                ).json()
                response = await client.post(
                    "/reef/scenarios/math/artifacts/artifact-1/evaluation/v1/chat/completions/attempt",
                    headers={**HEADERS, BINDING_HEADER: target["binding_id"], ATTEMPT_HEADER: "attempt-1"},
                    json={"messages": [{"role": "user", "content": "2+2"}]},
                )
                assert response.status == (503 if failure == "mismatch" else 409), await response.text()
                assert len(calls) == 1
        coordination.close()

    asyncio.run(check())


@pytest.mark.integration
def test_a_bound_attempt_asks_every_handler_of_its_call_to_send_it_once(tmp_path: Path) -> None:
    """A wrapped HTTP handler shares the service's connections, so it must also keep the attempt's at-most-once rule
    after a lost idle connection (``REQUEST_SENDS_ONCE``)."""

    class SendsOnceRecorder(DelegatingHandler):
        sends_once: list[bool] = []

        async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
            self.sends_once.append(REQUEST_SENDS_ONCE.get())
            return await super().inference(artifact, path, payload)

    async def check() -> None:
        async def complete(request: web.Request) -> web.Response:
            return web.json_response({"choices": [{"message": {"role": "assistant", "content": "4"}}]})

        engine = web.Application()
        engine.router.add_post("/v1/chat/completions", complete)
        coordination = memory_coordination()
        lease = coordination.control_lease.acquire("control").number
        async with TestServer(engine) as upstream:
            url = str(upstream.make_url("/"))
            coordination.served_models.write(
                ScenarioModel("math", "artifact-1"),
                ServedArtifact("artifact-1", url, "load-1"),
                control_lease_number=lease,
            )
            handler = SendsOnceRecorder(HttpInferenceHandler(url))
            app = build_inference_app(
                coordination, SQLiteScenarioStorage(tmp_path / "records"), FixedEngineClients(handler), tokens=TOKEN
            )
            async with TestClient(TestServer(app)) as client:
                target = await (
                    await client.get("/reef/scenarios/math/inference/target?model=artifact-1", headers=HEADERS)
                ).json()
                path = "/reef/scenarios/math/artifacts/artifact-1/v1/chat/completions"
                body = {"messages": [{"role": "user", "content": "2+2"}]}
                assert (await client.post(path, headers=HEADERS, json=body)).status == 200
                bound = {**HEADERS, BINDING_HEADER: target["binding_id"], ATTEMPT_HEADER: "attempt-1"}
                response = await client.post(f"{path}/attempt", headers=bound, json=body)
                assert response.status == 200, await response.text()
        coordination.close()
        assert SendsOnceRecorder.sends_once == [False, True]

    asyncio.run(check())


@pytest.mark.integration
def test_bound_request_keeps_its_target_during_activation(tmp_path: Path) -> None:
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
        coordination = memory_coordination()
        table = coordination.served_models
        lease = coordination.control_lease.acquire("control").number
        async with TestServer(engine) as upstream:
            served = ServedArtifact("artifact-1", str(upstream.make_url("/")), "load-1")
            table.write(ScenarioModel("math", ACTIVE), served, control_lease_number=lease)
            app = build_inference_app(
                coordination, SQLiteScenarioStorage(tmp_path / "records"), Engines(), tokens=TOKEN
            )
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
                response = await asyncio.wait_for(request, 5)
                assert response.status == 200
                assert response.headers[ARTIFACT_HEADER] == "artifact-1"
                assert len(calls) == 1 and calls[0]["model"] == "load-1"
                assert (await client.post(path, headers=headers, json={"messages": []})).status == 409
                assert len(calls) == 1
        coordination.close()

    asyncio.run(check())


@pytest.mark.integration
def test_a_deployment_replica_waits_the_runtimes_timeout_and_its_proxies_send_the_upstream_key(tmp_path):
    from reef.inference.api.app import deployment_replica
    from reef.inference.engine_clients import DeploymentEngineClients
    from reef.inference.null import NullInferenceRuntime

    storage = SQLiteScenarioStorage(tmp_path / "records")
    coordination = memory_coordination()
    try:
        for runtime, timeout_seconds in ((None, 12.0), (NullInferenceRuntime(inference_timeout_s=7.0), 7.0)):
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
            assert replica.timeout_seconds == engines.timeout_seconds == timeout_seconds
            assert engines.provider_key == "upstream-key"
    finally:
        coordination.close()
        storage.close()


@pytest.mark.integration
def test_the_service_answers_502_for_an_engine_answer_without_the_sample_and_400_for_a_bad_request(tmp_path) -> None:
    """Through the inference service, the engine's unusable answer is 502 and the caller's bad request is 400."""

    async def run() -> None:
        async def generate(request):
            return web.json_response({"text": "The answer is 5."})

        app = web.Application()
        app.router.add_post("/generate", generate)
        server = TestServer(app)
        await server.start_server()
        try:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            storage = SQLiteScenarioStorage(tmp_path / "records")
            coordination = memory_coordination()
            lease = coordination.control_lease.acquire("control")
            coordination.served_models.write(
                ScenarioModel("math", ACTIVE),
                ServedArtifact("artifact", str(server.make_url("/")), "served-model"),
                control_lease_number=lease.number,
            )
            replica = build_inference_app(coordination, storage, FixedEngineClients(backend), tokens=None)
            async with TestClient(TestServer(replica)) as client:
                headers = {"x-reef-scenario": "math"}
                body = {"model": "served-model", "messages": [{"role": "user", "content": "what is 2+3?"}]}
                assert (await client.post("/v1/chat/completions", json=body, headers=headers)).status == 502
                assert (
                    await client.post("/v1/chat/completions", json={**body, "n": 2}, headers=headers)
                ).status == 400
        finally:
            await server.close()

    asyncio.run(run())


@pytest.mark.integration
def test_inference_answer_normalizes_repeated_scenario_headers_and_path_override(tmp_path: Path) -> None:
    from multidict import CIMultiDict

    async def run() -> None:
        storage = SQLiteScenarioStorage(tmp_path / "records")
        coordination = memory_coordination()
        number = coordination.control_lease.acquire("control-1").number
        async with TestServer(engine_app()) as engine:
            url = str(engine.make_url("/"))
            coordination.served_models.write(
                ScenarioModel("math", ACTIVE), ServedArtifact("m1", url, "math-v1"), control_lease_number=number
            )
            coordination.served_models.write(
                ScenarioModel("code", ACTIVE), ServedArtifact("c1", url, "code-v1"), control_lease_number=number
            )
            app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
            async with TestClient(TestServer(app)) as client:
                body = {"model": "any", "messages": [{"role": "user"}]}
                repeated = CIMultiDict(
                    [
                        ("Authorization", f"Bearer {TOKEN}"),
                        ("x-reef-scenario", "math"),
                        ("X-Reef-Scenario", "code"),
                    ]
                )
                reply = await client.post("/v1/chat/completions", headers=repeated, json=body)
                assert reply.status == 200
                assert (await reply.json())["model"] == "code-v1"
                override_headers = CIMultiDict([("Authorization", f"Bearer {TOKEN}"), ("X-Reef-Scenario", "code")])
                overridden = await client.post(
                    "/reef/scenarios/math/v1/chat/completions", headers=override_headers, json=body
                )
                assert overridden.status == 200
                assert (await overridden.json())["model"] == "math-v1"
                padded = await client.post(
                    "/reef/scenarios/%20math/v1/chat/completions",
                    headers={"Authorization": f"Bearer {TOKEN}"},
                    json=body,
                )
                assert padded.status == 400
                assert "whitespace" in await padded.text()

    asyncio.run(run())


@pytest.mark.integration
def test_startup_status_fresh_registration_sanitized_error_and_side_artifact_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.artifact.artifact import Artifact, ArtifactSourceError
    from reef.artifact.memory import InMemoryRepositoryBackend
    from reef.inference.api.startup_status import RegisteredScenarios

    class FlakyScenarios(KnownScenarios):
        def has(self, scenario: str) -> bool:
            raise ArtifactSourceError("git ls-remote ssh://secret-host failed: permission denied")

    async def run() -> None:
        storage = SQLiteScenarioStorage(tmp_path / "records")
        coordination = memory_coordination()
        lease = coordination.control_lease.acquire("control")
        # 1. Cached negative miss in ArtifactBackend does not cause a 404 after registration.
        artifacts = InMemoryRepositoryBackend.factory()
        assert artifacts.has_registration("math") is False
        # Simulate another process persisting a registration while this factory still caches the miss.
        backend = artifacts.build_backend("math")
        backend.register(Artifact.local(tmp_path), metadata={})
        original_has_persisted = artifacts.has_persisted_registration
        monkeypatch.setattr(
            artifacts,
            "has_persisted_registration",
            lambda scenario: scenario == "math" or original_has_persisted(scenario),
        )
        registered_app = build_inference_app(
            coordination, storage, Engines(), tokens=TOKEN, scenarios=RegisteredScenarios(artifacts)
        )
        async with TestClient(TestServer(registered_app)) as client:
            status = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
            assert status.status == 200
            assert (await status.json())["state"] == "not_serving"

        # 2. A failing registration check returns a sanitized 503 on status, and still 404 on model fallback.
        flaky_app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN, scenarios=FlakyScenarios())
        async with TestClient(TestServer(flaky_app)) as client:
            status = await client.get("/reef/scenarios/math/inference/status", headers=HEADERS)
            assert status.status == 503
            body = await status.text()
            assert "Inference startup status is unavailable." in body and "secret-host" not in body
            model = await client.post(
                "/v1/chat/completions", headers=HEADERS, json={"model": "any", "messages": [{"role": "user"}]}
            )
            assert model.status == 404
            assert "has no inference startup request" in await model.text()

        # 3. A side artifact with no published route does not report the active artifact as served_artifact_id.
        coordination.served_models.write(
            ScenarioModel("math", ACTIVE),
            ServedArtifact("artifact-1", "http://127.0.0.1:1", "math-v1"),
            control_lease_number=lease.number,
        )
        coordination.serving_requests.request(
            "math", serve_payload("artifact-1", beside=("artifact-2",)), control_lease_number=lease.number
        )
        async with TestClient(
            TestServer(build_inference_app(coordination, storage, Engines(), tokens=TOKEN))
        ) as client:
            side = await client.get("/reef/scenarios/math/inference/status?model=artifact-2", headers=HEADERS)
            assert side.status == 200
            payload = await side.json()
            assert payload["requested_artifact_id"] == "artifact-2"
            assert payload["served_artifact_id"] is None
        coordination.close()
        storage.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("arguments", ["{not-json", "[]"])
def test_the_service_answers_502_for_malformed_anthropic_tool_calls_and_400_for_bad_requests(
    tmp_path, arguments: str
) -> None:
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

    async def run() -> None:
        async def generate(request):
            return web.json_response(
                {
                    "text": "call",
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "output_token_logprobs": [[-0.5, 20]],
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            backend = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"),
                model_path="model",
                tokenizer=FakeTokenizer(),
                tool_call_parser="qwen25",
                client=UnusableToolClient(),
            )
            storage = SQLiteScenarioStorage(tmp_path / "records")
            coordination = memory_coordination()
            lease = coordination.control_lease.acquire("control")
            coordination.served_models.write(
                ScenarioModel("tools", ACTIVE),
                ServedArtifact("artifact", str(server.make_url("/")), "served-model"),
                control_lease_number=lease.number,
            )
            replica = build_inference_app(coordination, storage, FixedEngineClients(backend), tokens=None)
            async with TestClient(TestServer(replica)) as client:
                headers = {"x-reef-scenario": "tools"}
                body = {
                    "model": "served-model",
                    "messages": [{"role": "user", "content": "run"}],
                    "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
                    "max_tokens": 2,
                }
                assert (await client.post("/v1/messages", json=body, headers=headers)).status == 502
                assert (
                    await client.post("/v1/messages", json={**body, "max_tokens": 0}, headers=headers)
                ).status == 400

    asyncio.run(run())


@pytest.mark.integration
def test_served_models_cache_singleflights_concurrent_refreshes(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from reef.inference.api.served_models import ServedModelsCache

    coordination = memory_coordination()
    number = coordination.control_lease.acquire("control-1").number
    coordination.served_models.write(
        ScenarioModel("math", ACTIVE),
        ServedArtifact("artifact-1", "http://engine", "math-v1"),
        control_lease_number=number,
    )
    reads = 0
    read_lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()
    original_read = coordination.served_models.read_scenario

    def slow_read(scenario: str):
        nonlocal reads
        with read_lock:
            reads += 1
            entered.set()
        assert release.wait(60.0)
        return original_read(scenario)

    coordination.served_models.read_scenario = slow_read  # type: ignore[method-assign]
    cache = ServedModelsCache(coordination.served_models)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(cache.serving, "math") for _ in range(4)]
            assert entered.wait(30.0)
            release.set()
            results = [future.result(timeout=30.0) for future in futures]
    finally:
        coordination.close()
    assert reads == 1
    assert all(result.rows["active"].artifact_id == "artifact-1" for result in results)


@pytest.mark.integration
def test_answer_reads_served_models_config_once_per_request(tmp_path: Path) -> None:
    async def run() -> int:
        storage = SQLiteScenarioStorage(tmp_path / "records")
        storage.open("math").append_commit(expected_commit_number=0, commit=commit("artifact-1"))
        coordination = memory_coordination()
        table = coordination.served_models
        number = coordination.control_lease.acquire("control-1").number
        calls = 0
        original_config = table.read_serving_config

        def counted_config(scenario: str):
            nonlocal calls
            calls += 1
            return original_config(scenario)

        table.read_serving_config = counted_config  # type: ignore[method-assign]
        async with TestServer(engine_app()) as engine:
            table.write(
                ScenarioModel("math", ACTIVE),
                ServedArtifact("artifact-1", str(engine.make_url("/")), "math-v1"),
                control_lease_number=number,
            )
            async with TestClient(
                TestServer(build_inference_app(coordination, storage, Engines(), tokens=TOKEN))
            ) as client:
                body = {"model": "any", "messages": [{"role": "user"}]}
                assert (await client.post("/v1/chat/completions", headers=HEADERS, json=body)).status == 200
        storage.close()
        coordination.close()
        return calls

    assert asyncio.run(run()) == 1


@pytest.mark.integration
def test_a_complete_stream_that_no_relay_reads_keeps_its_text_in_the_record(tmp_path: Path) -> None:
    async def plain_sse(request: web.Request) -> web.StreamResponse:
        # SSE data under another content type: the service forwards it, and no SSE relay reads it.
        response = web.StreamResponse(headers={"Content-Type": "text/plain"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"index":0,"delta":{"content":"The answer."}}]}\n\n')
        await response.write(b"data: [DONE]\n\n")
        return response

    engine = web.Application()
    engine.router.add_post("/v1/chat/completions", plain_sse)
    status, _, text, records = asyncio.run(ask(tmp_path, engine, stream=True, session="stream-key"))
    assert status == 200 and "[DONE]" in text
    (item,) = inference_records(records)
    assert item.payload["response"]["message"] == {"role": "assistant", "content": "The answer."}
    assert item.payload["metadata"]["session_key_sha256"] == hashlib.sha256(b"stream-key").hexdigest()


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_answered_calls_are_recorded_for_every_malformed_or_unencodable_body(tmp_path: Path, stream: bool) -> None:
    from sqlalchemy.exc import OperationalError

    user = {"role": "user", "content": "hi"}
    ok = {"role": "assistant", "content": "ok"}

    def tool_call(arguments: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": arguments}}],
        }

    digit_loop = tool_call('{"n": ' + "3" * 5000)
    bracket_loop = tool_call('{"n": ' + "[" * 12000)
    cases: list[tuple[str, str, str, dict[str, Any], dict[str, str], dict[str, Any], bool, bool]] = [
        ("digit-loop", "plain", "/v1/chat/completions", {"messages": [user]}, {}, digit_loop, False, False),
        (
            "digit-loop-history",
            "plain",
            "/v1/chat/completions",
            {"messages": [user, digit_loop, user]},
            {},
            ok,
            False,
            False,
        ),
        ("bracket-loop", "plain", "/v1/chat/completions", {"messages": [user]}, {}, bracket_loop, False, False),
        (
            "half-emoji-reply",
            "plain",
            "/v1/chat/completions",
            {"messages": [user]},
            {},
            {"role": "assistant", "content": "a\ud83d"},
            False,
            True,
        ),
        (
            "half-emoji-request",
            "split",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "a\ud83d"}]},
            {},
            ok,
            False,
            True,
        ),
        (
            "metadata-str-split",
            "split",
            "/v1/chat/completions",
            {"messages": [user], "metadata": "x"},
            {},
            ok,
            False,
            False,
        ),
        (
            "metadata-str-tag",
            "plain",
            "/v1/chat/completions",
            {"messages": [user], "metadata": "x"},
            {"x-reef-tag-k": "v"},
            ok,
            False,
            False,
        ),
        (
            "metadata-list-pairs-tag",
            "plain",
            "/v1/chat/completions",
            {"messages": [user], "metadata": ["ab", "cd"]},
            {"x-reef-tag-k": "v"},
            ok,
            False,
            False,
        ),
        (
            "metadata-tags-list",
            "plain",
            "/v1/chat/completions",
            {"messages": [user], "metadata": {"tags": ["x"]}},
            {"x-reef-tag-k": "v"},
            ok,
            False,
            False,
        ),
        (
            "metadata-tags-str",
            "plain",
            "/v1/chat/completions",
            {"messages": [user], "metadata": {"tags": "prod"}},
            {"x-reef-tag-k": "v"},
            ok,
            False,
            False,
        ),
        (
            "references-str",
            "plain",
            "/v1/chat/completions",
            {"messages": [user], "references": "x"},
            {},
            ok,
            False,
            False,
        ),
        (
            "references-non-str",
            "plain",
            "/v1/chat/completions",
            {"messages": [user], "references": [1, 2]},
            {},
            ok,
            False,
            False,
        ),
        (
            "tool-calls-str",
            "plain",
            "/v1/chat/completions",
            {"messages": [user]},
            {},
            {"role": "assistant", "content": None, "tool_calls": "bad"},
            False,
            False,
        ),
        (
            "function-str",
            "plain",
            "/v1/chat/completions",
            {"messages": [user]},
            {},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": "bad"}]},
            False,
            False,
        ),
        (
            "latin1-provider-header",
            "plain",
            "/v1/chat/completions",
            {"messages": [user]},
            {},
            ok,
            True,
            False,
        ),
    ]

    class ToggleStorage(SQLiteScenarioStorage):
        is_down = False

        def append_record(self, record):
            if self.is_down:
                raise OperationalError("INSERT", {}, Exception("database is locked"))
            return super().append_record(record)

    async def run() -> None:
        now: dict[str, Any] = {"calls": 0, "message": ok, "latin": False, "anthropic_body": None}

        async def chat_engine(request: web.Request) -> web.StreamResponse:
            now["calls"] += 1
            if not (await request.json()).get("stream"):
                answer = {
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": now["message"], "finish_reason": "stop"}],
                }
                return web.Response(text=json.dumps(answer), content_type="application/json")
            chunk = {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": now["message"], "finish_reason": "stop"}],
            }
            region = b"x-region: S\xe3o Paulo\r\n" if now["latin"] else b""
            head = b"HTTP/1.1 200 OK\r\nconnection: close\r\ncontent-type: text/event-stream\r\n" + region + b"\r\n"
            assert request.transport is not None
            request.transport.write(head + f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            request.transport.close()
            return web.Response()

        async def messages_engine(request: web.Request) -> web.StreamResponse:
            now["calls"] += 1
            body = now["anthropic_body"]
            if not (await request.json()).get("stream"):
                return web.Response(text=json.dumps(body), content_type="application/json")
            block = body["content"][0]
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
        engine.router.add_post("/v1/chat/completions", chat_engine)
        engine.router.add_post("/v1/messages", messages_engine)
        storage = ToggleStorage(tmp_path / "records")
        coordination = memory_coordination()
        lease = coordination.control_lease.acquire("control").number
        try:
            async with TestServer(engine) as server:
                stores = {}
                for scenario in ("plain", "split"):
                    stores[scenario] = storage.open(scenario)
                    for row in (ACTIVE, "a1", "a2"):
                        served = ServedArtifact("a2" if row == "a2" else "a1", str(server.make_url("/")), "m")
                        coordination.served_models.write(
                            ScenarioModel(scenario, row), served, control_lease_number=lease
                        )
                coordination.served_models.write_traffic_weights(
                    "split", {"a1": 50, "a2": 50}, control_lease_number=lease
                )
                app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
                async with TestClient(TestServer(app)) as client:
                    for name, scenario, path, fields, extra_headers, message, latin, expect_fallback in cases:
                        now.update(message=message, latin=latin)
                        before_calls = now["calls"]
                        before_records = tuple(
                            item
                            for item in stores[scenario].records.replay(scenario)
                            if item.request_type is RequestType.INFERENCE
                        )
                        headers = {"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": scenario, **extra_headers}
                        response = await client.post(
                            path, headers=headers, json={"model": "m", **fields, "stream": stream}
                        )
                        raw_response = await response.read()
                        assert now["calls"] == before_calls + 1, name
                        assert response.status == 200, (name, raw_response)
                        if stream:
                            assert b"data: [DONE]" in raw_response and b"agent_record_id" in raw_response, name
                            events = [
                                json.loads(line.removeprefix("data: "))
                                for line in raw_response.decode("utf-8").splitlines()
                                if line.startswith("data: ") and line != "data: [DONE]"
                            ]
                            deltas = [event["choices"][0]["delta"] for event in events if event.get("choices")]
                            assert deltas == [message], name
                        else:
                            assert json.loads(raw_response)["choices"][0]["message"] == message, name
                        after_records = tuple(
                            item
                            for item in stores[scenario].records.replay(scenario)
                            if item.request_type is RequestType.INFERENCE
                        )
                        assert len(after_records) == len(before_records) + 1, name
                        stored = after_records[-1]
                        if expect_fallback:
                            assert stored.payload["raw_record"]["encoding"] == "ascii_json", name
                            assert stored.payload["response"] == {}, name
                            assert r"\ud83d" in (
                                stored.payload["raw_record"]["request_json"]
                                + stored.payload["raw_record"]["response_json"]
                            ), name
                        else:
                            assert "raw_record" not in stored.payload, name
                        if "x-reef-tag-k" in extra_headers:
                            assert stored.payload["metadata"]["tags"] == {"k": "v"}, name
                        if latin and stream:
                            assert stored.payload["response"]["headers"]["x-region"] == "S\u00e3o Paulo"

                    # /v1/messages with lone surrogate in tool_use.input and response text.
                    for name, content in (
                        (
                            "messages-tool-use-surrogate",
                            [{"type": "tool_use", "id": "t1", "name": "f", "input": {"x": "a\ud83d"}}],
                        ),
                        ("messages-text-surrogate", [{"type": "text", "text": "a\ud83d"}]),
                    ):
                        now["anthropic_body"] = {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "content": content,
                            "stop_reason": "end_turn",
                        }
                        before_records = tuple(
                            item
                            for item in stores["plain"].records.replay("plain")
                            if item.request_type is RequestType.INFERENCE
                        )
                        response = await client.post(
                            "/v1/messages",
                            headers={"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": "plain"},
                            json={"model": "m", "max_tokens": 32, "messages": [user], "stream": stream},
                        )
                        raw_response = await response.read()
                        assert response.status == 200, (name, raw_response)
                        if stream:
                            events = [
                                json.loads(line.removeprefix("data: "))
                                for line in raw_response.decode("utf-8").splitlines()
                                if line.startswith("data: ")
                            ]
                            assert any(event.get("type") == "message_stop" for event in events), name
                            if content[0]["type"] == "tool_use":
                                starts = [
                                    event["content_block"]
                                    for event in events
                                    if event.get("type") == "content_block_start"
                                ]
                                assert starts == content, name
                            else:
                                deltas = [
                                    event["delta"]["text"]
                                    for event in events
                                    if event.get("type") == "content_block_delta"
                                ]
                                assert deltas == [content[0]["text"]], name
                        else:
                            assert json.loads(raw_response)["content"] == content, name
                        after_records = tuple(
                            item
                            for item in stores["plain"].records.replay("plain")
                            if item.request_type is RequestType.INFERENCE
                        )
                        assert len(after_records) == len(before_records) + 1, name
                        stored = after_records[-1]
                        if stream and name == "messages-tool-use-surrogate":
                            # Raw SSE bytes escape the surrogate as ASCII ``\ud83d``, so the stream stores directly.
                            assert stored.payload["response"]["complete"] is True, name
                            assert r"\ud83d" in stored.payload["response"]["body"], name
                        else:
                            assert stored.payload["raw_record"]["encoding"] == "ascii_json", name
                            assert stored.payload["response"] == {}, name
                            assert r"\ud83d" in stored.payload["raw_record"]["response_json"], name

                    # A genuine store outage must still fail with 503 and persist no record.
                    if not stream:
                        storage.is_down = True
                        before_records = tuple(
                            item
                            for item in stores["plain"].records.replay("plain")
                            if item.request_type is RequestType.INFERENCE
                        )
                        response = await client.post(
                            "/v1/chat/completions",
                            headers={"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": "plain"},
                            json={"model": "m", "messages": [user]},
                        )
                        assert response.status == 503
                        assert len(
                            tuple(
                                item
                                for item in stores["plain"].records.replay("plain")
                                if item.request_type is RequestType.INFERENCE
                            )
                        ) == len(before_records)
        finally:
            storage.close()
            coordination.close()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_latin1_scenario_tag_and_parent_headers_decode_cleanly(tmp_path: Path, stream: bool) -> None:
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
        storage = SQLiteScenarioStorage(tmp_path / "records")
        coordination = memory_coordination()
        lease = coordination.control_lease.acquire("control").number
        scenario = "\u00e9quipe"
        jose = "Jos\u00e9"
        try:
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
                        before = len(
                            [
                                item
                                for item in store.records.replay(scenario)
                                if item.request_type is RequestType.INFERENCE
                            ]
                        )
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
                        after = tuple(
                            item
                            for item in store.records.replay(scenario)
                            if item.request_type is RequestType.INFERENCE
                        )
                        assert len(after) == before + 1
                        metadata = after[-1].payload["metadata"]
                        assert metadata["tags"] == {"user": jose}
                        assert metadata["parent"] == jose
        finally:
            storage.close()
            coordination.close()

    asyncio.run(run())


@pytest.mark.integration
def test_answered_call_with_huge_integer_logprob_stores_fallback_record(tmp_path: Path) -> None:
    huge = -(10**400)

    async def engine(request: web.Request) -> web.StreamResponse:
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
        return web.Response(text=json.dumps(answer), content_type="application/json")

    async def run() -> None:
        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", engine)
        storage = SQLiteScenarioStorage(tmp_path / "records")
        coordination = memory_coordination()
        lease = coordination.control_lease.acquire("control").number
        try:
            store = storage.open("plain")
            async with TestServer(upstream) as engine_server:
                served = ServedArtifact("artifact-1", str(engine_server.make_url("/")), "m")
                coordination.served_models.write(ScenarioModel("plain", ACTIVE), served, control_lease_number=lease)
                app = build_inference_app(coordination, storage, Engines(), tokens=TOKEN)
                async with TestClient(TestServer(app)) as client:
                    response = await client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {TOKEN}", "x-reef-scenario": "plain"},
                        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    raw_response = await response.read()
                    assert response.status == 200, raw_response
                    records = tuple(
                        item for item in store.records.replay("plain") if item.request_type is RequestType.INFERENCE
                    )
                    assert len(records) == 1
                    stored = records[0]
                    assert stored.payload["raw_record"]["encoding"] == "ascii_json"
                    assert "OverflowError" in stored.payload["raw_record"]["reason"]
                    assert stored.payload["response"] == {}
        finally:
            storage.close()
            coordination.close()

    asyncio.run(run())


@pytest.mark.unit
@settings(max_examples=9, deadline=None)
@given(cancellations=st.integers(1, 3), fails=st.booleans(), marker=st.text())
@example(cancellations=1, fails=False, marker="done")
def test_a_queued_record_write_finishes_before_disconnect_releases_the_handler(cancellations, fails, marker):
    from reef.inference.api.call_records import write_record

    writes = []

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release = threading.Event()

        def append(value: str) -> str:
            writes.append(value)
            if fails:
                raise OSError("cannot persist")
            return value

        blocked = loop.run_in_executor(None, release.wait, 10)
        task = asyncio.create_task(write_record(append, marker))
        try:
            # The sole worker is busy, so the submitted write has not entered the store yet.
            await asyncio.sleep(0)
            for _ in range(cancellations):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
        finally:
            release.set()
        await blocked
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert writes == [marker]
