"""A model call that the engine refuses, as during a weight load: the replica holds it until the engine accepts it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.http.wire import ARTIFACT_HEADER, RECORD_HEADER
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.http import HttpInferenceHandler
from reef.protocol.records import AgentRecord
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app

HEADERS = {"x-reef-scenario": "math"}
CHAT = "/v1/chat/completions"
BODY = {"model": "active", "messages": [{"role": "user", "content": "2+2"}]}
HOLD = "reef.inference.api.service.REFUSAL_HOLD_SECONDS"


class PausingEngine:
    """An engine whose answers follow a script, in front of a replica that serves scenario ``math``.

    Values: ``script`` holds the outcome of each next call: ``refuse`` (421), ``abort`` or ``ok``; the last one
    repeats. An ``abort`` comes after ``abort_seconds``. During call number ``load_ends_at_call``, when set, ``artifact-2`` becomes active. ``third_call`` is set
    when the third call arrives. ``models`` holds the model name of each call.

    Purpose: the tests start it with ``replica`` and call the replica.
    """

    def __init__(self, root: Path) -> None:
        self.script = ["ok"]
        self.abort_seconds = 0.0
        self.load_ends_at_call: int | None = None
        self.third_call = asyncio.Event()
        self.models: list[str] = []
        self.coordination = memory_coordination()
        self.storage = SQLiteScenarioStorage(root / "records")
        lease = self.coordination.control_lease.acquire("control")
        assert lease is not None
        self.lease_number = lease.number
        self.url = ""

    def close(self) -> None:
        self.storage.close()
        self.coordination.close()

    def serve(self, number: int) -> None:
        row = ServedArtifact(f"artifact-{number}", self.url, f"load-{number}")
        self.coordination.served_models.write(
            ScenarioModel("math", ACTIVE), row, control_lease_number=self.lease_number
        )

    def records(self) -> list[AgentRecord]:
        with closing(self.storage.open("math")) as store:
            return list(store.records.replay("math"))

    async def complete(self, request: web.Request) -> web.Response:
        payload = await request.json()
        self.models.append(payload["model"])
        if len(self.models) == self.load_ends_at_call:
            self.serve(2)
        if len(self.models) == 3:
            self.third_call.set()
        outcome = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if outcome == "refuse":
            return web.json_response({"error": {"message": "the binding is unavailable"}}, status=421)
        if outcome == "abort":
            await asyncio.sleep(self.abort_seconds)
            return web.json_response({"choices": [{"message": {"content": ""}, "finish_reason": "abort"}]})
        if payload.get("stream") is True:
            return web.Response(
                body=b'data: {"choices":[{"index":0,"delta":{"content":"4"}}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )
        return web.json_response({"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}]})

    @asynccontextmanager
    async def replica(self, *, timeout_seconds: float = 30.0) -> AsyncIterator[str]:
        """The URL of a replica whose active row names this engine's ``load-1``."""
        app = web.Application()
        app.router.add_post(CHAT, self.complete)
        async with TestServer(app) as upstream:
            self.url = str(upstream.make_url("")).rstrip("/")
            self.serve(1)
            engines = FixedEngineClients(HttpInferenceHandler(self.url))
            replica = build_inference_app(
                self.coordination, self.storage, engines, tokens=None, timeout_seconds=timeout_seconds
            )
            # The default AppRunner leaves handler cancellation off, so only the replica can see a disconnect.
            runner = web.AppRunner(replica)
            await runner.setup()
            try:
                await web.TCPSite(runner, "127.0.0.1", 0).start()
                yield f"http://127.0.0.1:{runner.addresses[0][1]}"
            finally:
                await runner.cleanup()


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[PausingEngine]:
    made = PausingEngine(tmp_path)
    try:
        yield made
    finally:
        made.close()


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_a_call_that_arrives_during_a_weight_load_is_answered_by_the_new_weights(
    engine: PausingEngine, stream: bool
) -> None:
    engine.script = ["refuse"] * 4 + ["ok"]
    engine.load_ends_at_call = 4

    async def check() -> None:
        async with engine.replica() as url, ClientSession() as client:
            answer = await client.post(url + CHAT, headers=HEADERS, json={**BODY, "stream": stream})
            body = await answer.read()
            assert answer.status == 200, body
            assert answer.headers[ARTIFACT_HEADER] == "artifact-2"
            assert engine.models == ["load-1"] * 4 + ["load-2"]
            (record,) = engine.records()
            assert record.artifact_id == "artifact-2"
            if stream:
                assert record.agent_record_id.encode() in body and b"data: [DONE]" in body
            else:
                assert answer.headers[RECORD_HEADER] == record.agent_record_id

    asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize(("bound", "timeout_seconds"), [(0.5, 30.0), (60.0, 2.0)])
def test_a_refusal_that_outlasts_the_hold_or_the_time_limit_of_the_call_is_503(
    engine: PausingEngine, monkeypatch: pytest.MonkeyPatch, bound: float, timeout_seconds: float
) -> None:
    monkeypatch.setattr(HOLD, bound)
    engine.script = ["refuse"]

    async def check() -> None:
        async with engine.replica(timeout_seconds=timeout_seconds) as url, ClientSession() as client:
            started = asyncio.get_running_loop().time()
            async with asyncio.timeout(20):
                answer = await client.post(url + CHAT, headers=HEADERS, json=BODY)
            held = asyncio.get_running_loop().time() - started
            assert (answer.status, answer.headers["Retry-After"]) == (503, "1")
            assert held >= 0.9 * min(bound, timeout_seconds)
            assert len(engine.models) > 2
            assert not engine.records()

    asyncio.run(check())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "status"),
    [
        (["refuse", "refuse", "abort", "ok"], 200),
        (["abort", "refuse", "refuse", "ok"], 200),
        (["refuse", "abort", "refuse", "abort", "ok"], 409),
    ],
)
def test_an_aborted_answer_keeps_its_one_retry_beside_the_hold(
    engine: PausingEngine, script: list[str], status: int
) -> None:
    engine.script = list(script)

    async def check() -> None:
        async with engine.replica() as url, ClientSession() as client:
            answer = await client.post(url + CHAT, headers=HEADERS, json=BODY)
            assert answer.status == status
            assert len(engine.models) == 4
            assert len(engine.records()) == (status == 200)

    asyncio.run(check())


@pytest.mark.integration
def test_the_replica_stops_trying_a_held_call_when_its_client_disconnects(engine: PausingEngine) -> None:
    engine.script = ["refuse"]

    async def check() -> None:
        async with engine.replica() as url:
            async with ClientSession() as client:
                call = asyncio.ensure_future(client.post(url + CHAT, headers=HEADERS, json=BODY))
                await asyncio.wait_for(engine.third_call.wait(), timeout=30)
                call.cancel()
                await asyncio.wait({call})
            # One retry may already be on its way. Without the check, the replica tries about once a second.
            await asyncio.sleep(0.2)
            tries = len(engine.models)
            await asyncio.sleep(1.5)
            assert len(engine.models) == tries

    asyncio.run(check())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(refusals=st.lists(st.integers(0, 2), min_size=1, max_size=3))
@example(refusals=[1, 1])
def test_each_pause_has_its_own_hold_when_an_aborted_generation_outlasts_the_first(refusals: list[int]) -> None:
    """``refusals`` counts the refusals before each generation. Every generation but the last is aborted after a time
    longer than a whole hold, as by the next weight load."""
    outcomes = [outcome for count in refusals for outcome in ["refuse"] * count + ["abort"]]

    async def check(engine: PausingEngine) -> tuple[int, int, int]:
        async with engine.replica() as url, ClientSession() as client:
            answer = await client.post(url + CHAT, headers=HEADERS, json=BODY)
            return answer.status, len(engine.models), len(engine.records())

    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setattr(HOLD, 0.6)
        engine = PausingEngine(Path(root))
        engine.script, engine.abort_seconds = [*outcomes[:-1], "ok"], 0.7
        try:
            observed = asyncio.run(check(engine))
        finally:
            engine.close()
    # Two generations at most, and no refusal ends the call.
    calls = sum(refusals[:2]) + min(len(refusals), 2)
    assert observed == ((409, calls, 0) if len(refusals) > 2 else (200, calls, 1))


@pytest.mark.integration
def test_held_calls_do_not_read_the_whole_serving_state_again_for_each_retry(
    engine: PausingEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full reads take the scenario's lock in turn, so many held calls would starve the other scenarios' requests."""
    engine.script = ["refuse"] * 60 + ["ok"]
    table = engine.coordination.served_models
    full_reads: list[str] = []
    read_scenario = table.read_scenario

    def count_read(scenario: str) -> dict[str, ServedArtifact]:
        full_reads.append(scenario)
        return dict(read_scenario(scenario))

    monkeypatch.setattr(table, "read_scenario", count_read)

    async def check() -> None:
        async with engine.replica() as url, ClientSession() as client:
            answers = await asyncio.gather(*(client.post(url + CHAT, headers=HEADERS, json=BODY) for _ in range(20)))
            assert [answer.status for answer in answers] == [200] * 20
            assert len(engine.models) == 80
            assert len(full_reads) < 10

    asyncio.run(check())
