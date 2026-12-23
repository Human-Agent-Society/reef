"""The ``src`` script of a recipe's round calls the model that its scenario serves (RFC #2370), and the models that
``inference.models`` names: with its round token, only while its round runs it, and without a record."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.inference_app import build_inference_app
from tests.support.openai_stub import StubOpenAI
from tests.support.round_scripts import TOKEN, ServedReef, bearer, run_round
from tests.support.serving import wait_for_serving

from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.scenario.scenario import Scenario
from reef.core.http.auth import evaluation_token_for
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.http import HttpInferenceHandler
from reef.inference.named_models import NamedModels

CALL = "/reef/scenarios/s/evaluation/v1/chat/completions"
NAMED_CALL = "/reef/scenarios/s/models/judge/v1/chat/completions"
PROVIDER_KEY = "sk-provider-key"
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
#: The same call to the model ``judge`` of ``inference.models``.
NAMED_SCRIPT = SCRIPT.replace('REEF_MODEL_GATEWAY_URL"] + "/v1"', 'REEF_MODELS_URL"] + "/judge/v1"')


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


def named_models(engine: StubOpenAI) -> NamedModels:
    entry = {"url": f"http://127.0.0.1:{engine.server_port}", "model": "gpt-judge", "api-key-env": "JUDGE_KEY"}
    return NamedModels.from_config({"judge": entry}, {"JUDGE_KEY": PROVIDER_KEY})


@pytest.fixture
def reef(tmp_path: Path, engine: StubOpenAI) -> Iterator[ServedReef]:
    """A Reef app whose scenario ``s`` serves the model of ``engine``. ``judge`` names a provider at the same address."""
    served = ServedReef(
        tmp_path, model_url=f"http://127.0.0.1:{engine.server_port}", named_models=named_models(engine)
    )
    try:
        served.dispatcher.lifecycle.create_scenario("s")
        wait_for_serving(served.dispatcher, "s")
        yield served
    finally:
        served.close()


def inference_service(reef: ServedReef, engine: StubOpenAI) -> web.Application:
    """The app of a separate inference service on the stores of ``reef``, which loads no scenario."""
    handler = HttpInferenceHandler(f"http://127.0.0.1:{engine.server_port}")
    dispatcher = reef.dispatcher
    return build_inference_app(
        dispatcher.coordination,
        dispatcher.storage,
        FixedEngineClients(handler),
        tokens=TOKEN,
        named_models=named_models(engine),
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "key"), [(SCRIPT, None), (NAMED_SCRIPT, PROVIDER_KEY)], ids=["served model", "named model"]
)
def test_a_round_script_asks_a_model_with_an_openai_client(
    reef: ServedReef, engine: StubOpenAI, tmp_path: Path, script: str, key: str | None
) -> None:
    pytest.importorskip("openai")
    recipe = tmp_path / "asks"
    for name, text in {
        "recipe.yml": MANIFEST,
        "environment/Dockerfile": "FROM python:3.12-slim\n",
        "src/run.py": script,
    }.items():
        (recipe / name).parent.mkdir(parents=True, exist_ok=True)
        (recipe / name).write_text(text)

    run_id = run_round(tmp_path, reef, recipe, {})

    with reef.dispatcher.lifecycle.access.locked("s") as current:
        assert scenario_recipe_rounds(current, run_id).read_state("state", "answer") == "READY"
        # The call made no record, so the recipe cannot train on it.
        assert current.records.count("s") == 0
    ((path, authorization, body),) = engine.requests
    assert path == "/v1/chat/completions" and json.loads(body)["messages"] == BODY["messages"]
    # Neither the engine nor the provider sees the round token.
    assert authorization is None or "reef-round." not in authorization
    if key is not None:
        assert authorization == f"Bearer {key}" and json.loads(body)["model"] == "gpt-judge"


@pytest.mark.integration
def test_src_calls_its_scenarios_model_without_a_record(reef: ServedReef, engine: StubOpenAI) -> None:
    dispatcher = reef.dispatcher
    with dispatcher.lifecycle.access.locked("s") as current:
        run = scenario_recipe_runs(current).start("0" * 64, "weights", {})
        scenario_recipe_rounds(current, run.run_id).open(0, 1, None, None)
    src = bearer(run.run_id, "src")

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
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.records.count("s") == 0


@pytest.mark.integration
@pytest.mark.parametrize("layout", ["one process", "inference service"])
def test_only_src_of_the_scenario_and_a_service_token_call_a_named_model(
    reef: ServedReef, engine: StubOpenAI, layout: str
) -> None:
    dispatcher = reef.dispatcher
    with dispatcher.lifecycle.access.locked("s") as current:
        run = scenario_recipe_runs(current).start("0" * 64, "weights", {})
        scenario_recipe_rounds(current, run.run_id).open(0, 1, None, None)
    src = bearer(run.run_id, "src")

    async def check(client: ClientSession, base: str) -> None:
        for headers in (src, {"Authorization": f"Bearer {TOKEN}"}):
            answer = await client.post(base + NAMED_CALL, headers=headers, json=BODY)
            assert answer.status == 200, await answer.text()
            assert "x-reef-agent-record-id" not in answer.headers and PROVIDER_KEY not in await answer.text()
        unknown = await client.post(base + NAMED_CALL.replace("judge", "other"), headers=src, json=BODY)
        assert unknown.status == 404 and "it has: judge" in await unknown.text()
        other_scenario = NAMED_CALL.replace("/s/", "/other/")
        evaluation = {"Authorization": f"Bearer {evaluation_token_for((TOKEN,))}"}
        for path, headers in (
            (NAMED_CALL, bearer(run.run_id, "tests")),
            (NAMED_CALL, evaluation),
            (NAMED_CALL, {}),
            (other_scenario, src),
        ):
            assert (await client.post(base + path, headers=headers, json=BODY)).status == 401

    async def run_checks() -> None:
        if layout == "one process":
            async with ClientSession() as session:
                await check(session, f"http://127.0.0.1:{reef.served.port}")
            return
        async with TestServer(inference_service(reef, engine)) as server, ClientSession() as session:
            await check(session, str(server.make_url("")).rstrip("/"))

    asyncio.run(run_checks())
    assert [authorization for _, authorization, _ in engine.requests] == [f"Bearer {PROVIDER_KEY}"] * 2
    with dispatcher.lifecycle.access.locked("s") as current:
        assert current.records.count("s") == 0


def next_stage(current: Scenario, run_id: str) -> None:
    rounds = scenario_recipe_rounds(current, run_id)
    record = rounds.current()
    assert record is not None
    rounds.advance(record, "tests")


def next_attempt(current: Scenario, run_id: str) -> None:
    scenario_recipe_rounds(current, run_id).open(0, 2, None, None)


def stopped_run(current: Scenario, run_id: str) -> None:
    runs = scenario_recipe_runs(current)
    run = runs.read(run_id)
    assert run is not None
    runs.end(run, "stopped", "a person stopped the run")


@pytest.mark.integration
@pytest.mark.parametrize("call", [CALL, NAMED_CALL], ids=["served model", "named model"])
@pytest.mark.parametrize("close", [next_stage, next_attempt, stopped_run])
def test_a_src_token_of_a_closed_round_calls_no_model(
    reef: ServedReef, engine: StubOpenAI, close: Callable[[Scenario, str], None], call: str
) -> None:
    dispatcher = reef.dispatcher
    with dispatcher.lifecycle.access.locked("s") as current:
        run = scenario_recipe_runs(current).start("0" * 64, "weights", {})
        scenario_recipe_rounds(current, run.run_id).open(0, 1, None, None)
    src = bearer(run.run_id, "src")

    async def check() -> None:
        async with TestClient(TestServer(inference_service(reef, engine))) as client:
            assert (await client.post(call, headers=src, json=BODY)).status == 200
            with dispatcher.lifecycle.access.locked("s") as current:
                close(current, run.run_id)
            closed = await client.post(call, headers=src, json=BODY)
            assert closed.status == 403 and "round_closed" in await closed.text()

    asyncio.run(check())
    assert len(engine.requests) == 1
