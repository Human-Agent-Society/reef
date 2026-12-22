"""The ``src`` script of a recipe's round calls the model that its scenario serves (RFC #2370): with its round token,
only while its round runs it, and without a record."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.openai_stub import StubOpenAI
from tests.support.round_scripts import TOKEN, ServedReef, run_round
from tests.support.serving import wait_for_serving

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_rounds import scenario_rounds, scenario_runs
from reef.core.http.auth import RoundCredential, round_token_for
from reef.inference.api.app import build_inference_app
from reef.inference.contracts import FixedEngineClients
from reef.inference.http import HttpInferenceHandler

CALL = "/reef/scenarios/s/evaluation/v1/chat/completions"
BODY = {"model": "active", "messages": [{"role": "user", "content": "Are you ready?"}]}

#: A recipe whose src script asks the served model with the OpenAI client and keeps the answer in its state.
MANIFEST = """\
schema: reef.recipe/1
name: asks
version: "1"
src: {entry: src/run.py, timeout_sec: 60}
"""
SCRIPT = """\
import os

from openai import OpenAI
from reef_client.recipe import Reef

client = OpenAI(base_url=os.environ["REEF_MODEL_GATEWAY_URL"] + "/v1", api_key=os.environ["REEF_RECIPE_TOKEN"])
answer = client.chat.completions.create(model="active", messages=[{"role": "user", "content": "Are you ready?"}])
Reef.from_env().state.set("answer", answer.choices[0].message.content)
"""


@pytest.fixture
def engine() -> Iterator[StubOpenAI]:
    server = StubOpenAI()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def reef(tmp_path: Path, engine: StubOpenAI) -> Iterator[ServedReef]:
    """A Reef app whose scenario ``s`` serves the model of ``engine``."""
    served = ServedReef(tmp_path, model_url=f"http://127.0.0.1:{engine.server_port}")
    try:
        served.dispatcher.lifecycle.registry.get_or_create("s")
        wait_for_serving(served.dispatcher, "s")
        yield served
    finally:
        served.close()


def src_headers(run_id: str) -> dict[str, str]:
    """The header of the round token of ``src`` for the first attempt of round 0 of the run ``run_id`` of ``s``."""
    credential = RoundCredential("s", run_id, 0, 1, "src", int(time.time()) + 600)
    return {"Authorization": f"Bearer {round_token_for(TOKEN, credential)}"}


def inference_service(reef: ServedReef, engine: StubOpenAI) -> web.Application:
    """The app of a separate inference service on the stores of ``reef``, which loads no scenario."""
    handler = HttpInferenceHandler(f"http://127.0.0.1:{engine.server_port}")
    dispatcher = reef.dispatcher
    return build_inference_app(
        dispatcher.coordination, dispatcher.record_storage, FixedEngineClients(handler), tokens=TOKEN
    )


@pytest.mark.integration
def test_a_round_script_asks_the_served_model_with_an_openai_client(
    reef: ServedReef, engine: StubOpenAI, tmp_path: Path
) -> None:
    pytest.importorskip("openai")
    recipe = tmp_path / "asks"
    for name, text in {
        "recipe.yml": MANIFEST,
        "environment/Dockerfile": "FROM python:3.12-slim\n",
        "src/run.py": SCRIPT,
    }.items():
        (recipe / name).parent.mkdir(parents=True, exist_ok=True)
        (recipe / name).write_text(text)

    run_id = run_round(tmp_path, reef, recipe, {})

    with reef.dispatcher.lifecycle.registry.lock_for("s"):
        assert scenario_rounds(reef.dispatcher, "s", run_id).read_state("state", "answer") == "READY"
        # The call made no record, so the recipe cannot train on it.
        assert reef.dispatcher.lifecycle.registry.require("s").records.count("s") == 0
    ((path, authorization, body),) = engine.requests
    assert path == "/v1/chat/completions" and json.loads(body)["messages"] == BODY["messages"]
    # The engine never sees the round token.
    assert authorization is None or "reef-round." not in authorization


@pytest.mark.integration
def test_src_calls_its_scenarios_model_without_a_record(reef: ServedReef, engine: StubOpenAI) -> None:
    dispatcher = reef.dispatcher
    with dispatcher.lifecycle.registry.lock_for("s"):
        run = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {})
        scenario_rounds(dispatcher, "s", run.run_id).open(0, 1, None, None)
    src = src_headers(run.run_id)

    async def check() -> None:
        async with TestClient(TestServer(inference_service(reef, engine))) as client:
            for path in (CALL, CALL.replace("chat/completions", "messages")):
                answer = await client.post(path, headers=src, json=BODY)
                assert answer.status == 200, await answer.text()
                assert "x-reef-agent-record-id" not in answer.headers
            # The path names the scenario; a header cannot name another one, which serves nothing here.
            other = await client.post(CALL, headers={**src, "X-Reef-Scenario": "other"}, json=BODY)
            assert other.status == 200, await other.text()
            stream = await client.post(CALL, headers=src, json={**BODY, "stream": True})
            assert stream.status == 400
            # A route below the same path that is no model call.
            assert (await client.post(CALL + "/attempt", headers=src, json=BODY)).status == 404

    asyncio.run(check())
    assert dispatcher.lifecycle.registry.require("s").records.count("s") == 0


def next_stage(dispatcher: Dispatcher, run_id: str) -> None:
    rounds = scenario_rounds(dispatcher, "s", run_id)
    record = rounds.current()
    assert record is not None
    rounds.advance(record, "tests")


def next_attempt(dispatcher: Dispatcher, run_id: str) -> None:
    scenario_rounds(dispatcher, "s", run_id).open(0, 2, None, None)


def stopped_run(dispatcher: Dispatcher, run_id: str) -> None:
    runs = scenario_runs(dispatcher, "s")
    run = runs.read(run_id)
    assert run is not None
    runs.end(run, "stopped", "a person stopped the run")


@pytest.mark.integration
@pytest.mark.parametrize("close", [next_stage, next_attempt, stopped_run])
def test_a_src_token_of_a_closed_round_calls_no_model(
    reef: ServedReef, engine: StubOpenAI, close: Callable[[Dispatcher, str], None]
) -> None:
    dispatcher = reef.dispatcher
    with dispatcher.lifecycle.registry.lock_for("s"):
        run = scenario_runs(dispatcher, "s").start("0" * 64, "weights", {})
        scenario_rounds(dispatcher, "s", run.run_id).open(0, 1, None, None)
    src = src_headers(run.run_id)

    async def check() -> None:
        async with TestClient(TestServer(inference_service(reef, engine))) as client:
            assert (await client.post(CALL, headers=src, json=BODY)).status == 200
            with dispatcher.lifecycle.registry.lock_for("s"):
                close(dispatcher, run.run_id)
            closed = await client.post(CALL, headers=src, json=BODY)
            assert closed.status == 403 and "round_closed" in await closed.text()

    asyncio.run(check())
    assert len(engine.requests) == 1
