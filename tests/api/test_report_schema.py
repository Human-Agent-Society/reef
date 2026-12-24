"""``POST /reef/report`` checks a report against the JSON Schema that the running recipe names (``report`` of
``recipe.yml``), and ``GET .../contract`` shows it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from reef_client.client import ReportCheckError, check_schema_value
from tests.api.test_domain_records import control_client, record_app, record_dispatchers
from tests.api.test_recipe_directory_runs import AUTH, MANIFEST, RUNS, deployment
from tests.support.recipe_sources import tar_gz
from tests.support.record_import import LearningRecipe, dispatcher_for, imported

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.settings import ServiceSettings
from reef.control.api.app import create_app
from reef.control.recipe.rounds.models import RUN_KEY_PREFIX
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.recipe.sources import source_digest
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.recipe_rounds.report_schema import check_report_body, read_report_schema, request_body_schema
from reef.data.record_client import RemoteRecords
from reef.deploy.server import startup as assembly
from reef.protocol.reports import ReportValidationError
from reef.storage.sql.scenario.tasks import SQLTaskStore

__all__ = ["record_dispatchers"]
REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIO = {**AUTH, "x-reef-scenario": "a"}
CONTRACT = "/reef/scenarios/a/contract"
SCHEMA = {"type": "object", "required": ["score"], "properties": {"score": {"type": "number"}}}


def source(schema: object | None = SCHEMA) -> bytes:
    """The source of a recipe directory whose ``report`` names ``schema``, or that has no ``report`` for None."""
    files = {"recipe.yml": MANIFEST, "environment/Dockerfile": b"FROM scratch\n", "src/run.sh": b"#!/bin/bash\n"}
    if schema is not None:
        files |= {"recipe.yml": MANIFEST + b"report: r.json\n", "r.json": json.dumps(schema).encode()}
    return tar_gz(files)


async def start(client: TestClient, data: bytes) -> str:
    """Start a run of the recipe source ``data`` on the scenario ``a``, and return its ID."""
    digest = source_digest(data)
    assert (await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=data)).status == 200
    started = await client.post(RUNS, headers=AUTH, json={"source": digest})
    assert started.status == 201, await started.text()
    return (await started.json())["run_id"]


async def report(client: TestClient, body: dict) -> tuple[int, dict]:
    """The status and the answer of ``POST /reef/report`` with ``body`` on the scenario ``a``."""
    response = await client.post("/reef/report", headers=SCENARIO, json=body)
    return response.status, await response.json()


async def report_schema(client: TestClient) -> Any:
    return (await (await client.get(CONTRACT, headers=AUTH)).json())["report_schema"]


def serve(settings: ServiceSettings, test: Callable[[TestClient], Awaitable[None]]) -> None:
    """Run ``test`` with a client of a new Reef process of ``settings``, whose rounds never run."""

    async def run() -> None:
        app = assembly.build_app(settings, environ={})
        async with TestClient(TestServer(app)) as client:
            await test(client)

    asyncio.run(run())


@pytest.mark.integration
def test_a_running_recipes_schema_checks_reports_from_its_start_to_its_end(tmp_path: Path) -> None:
    async def run(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
        early = {"agent_record_id": "early", "feedback": "no score"}
        assert await report_schema(client) is None
        assert (await report(client, early))[0] == 200

        run_id = await start(client, source())
        assert await report_schema(client) == SCHEMA
        for body, message in (
            ({}, "score is required"),
            ({"scores": 1}, "score is required"),
            ({"score": None}, "score must be a number"),
        ):
            status, answer = await report(client, body)
            assert (status, answer["error"]["message"]) == (400, message)
        status, answer = await report(client, {"agent_record_id": "good", "score": 1, "extra": 2})
        # A key that the schema does not name passes, and Reef still names what it dropped.
        assert (status, answer["agent_record_id"], answer["ignored_fields"]) == (200, "good", ["extra"])
        # A retry of a stored report is not checked again; the same ID with other content is still a conflict.
        assert (await report(client, early))[0] == 200
        assert (await report(client, {**early, "feedback": "other"}))[0] == 409
        # An import is not a report of the run's client.
        body = imported("import", {"feedback": "no score"}, "report")
        assert (await client.post("/reef/records", headers=SCENARIO, json=body)).status == 200

        assert (await client.post(f"{RUNS}/{run_id}/stop", headers=AUTH)).status == 200
        assert await report_schema(client) is None
        assert (await report(client, {}))[0] == 200
        # The next run has its own schema, and a recipe without one takes every report.
        closed = {"properties": {"metadata": {}}, "additionalProperties": False}
        run_id = await start(client, source(closed))
        status, answer = await report(client, {"agent_record_id": "x", "scores": 1})
        assert (status, answer["error"]["message"]) == (400, "scores is not allowed")
        # The ID of the record is no part of the report that the schema describes. The contract names it, so that the
        # check of ReefClient takes the same bodies.
        body_schema = await report_schema(client)
        assert body_schema["properties"] == {"metadata": {}, "agent_record_id": {"type": "string"}}
        check_schema_value({"agent_record_id": "x", "metadata": {"a": 1}}, body_schema, "")
        with pytest.raises(ReportCheckError, match="scores is not allowed"):
            check_schema_value({"agent_record_id": "x", "scores": 1}, body_schema, "")
        assert (await report(client, {"agent_record_id": "x", "metadata": {"a": 1}}))[0] == 200
        assert (await client.post(f"{RUNS}/{run_id}/stop", headers=AUTH)).status == 200
        await start(client, source(None))
        assert await report_schema(client) is None
        assert (await report(client, {}))[0] == 200

    serve(deployment(tmp_path), run)


@pytest.mark.integration
def test_a_restarted_reef_checks_reports_and_reads_the_runs_once(tmp_path: Path, monkeypatch) -> None:
    settings = deployment(tmp_path)

    async def first(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
        await start(client, source())

    async def second(client: TestClient) -> None:
        assert (await report(client, {}))[0] == 400
        reads: list[str] = []
        read = SQLTaskStore.state_document
        monkeypatch.setattr(SQLTaskStore, "state_document", lambda store, key: reads.append(key) or read(store, key))
        for _ in range(5):
            assert (await report(client, {}))[0] == 400
            assert (await report(client, {"score": 1}))[0] == 200
        assert [key for key in reads if key.count("/") == 1] == []

    # The round loop reads the runs too; it is not part of this test.
    monkeypatch.setattr("reef.control.recipe.rounds.loop.RoundLoop.start", lambda self: None)
    # A repository on disk: the second process finds the scenario of the first.
    monkeypatch.setattr(assembly, "build_artifact_backend", shared_backend(tmp_path))
    serve(settings, first)
    serve(settings, second)


def shared_backend(tmp_path: Path):
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    return lambda settings: repository


@pytest.mark.integration
def test_a_run_of_an_older_reef_and_a_refused_schema_check_nothing(tmp_path: Path) -> None:
    async def run(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
        refused = source({"required": ["score"], "minProperties": 1})
        digest = source_digest(refused)
        assert (await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=refused)).status == 200
        answer = await client.post(RUNS, headers=AUTH, json={"source": digest})
        assert answer.status == 400 and "['minProperties'], which Reef does not check" in await answer.text()
        assert (await (await client.get(RUNS, headers=AUTH)).json())["runs"] == []
        assert (await report(client, {}))[0] == 200

    serve(deployment(tmp_path), run)

    dispatcher = dispatcher_for(tmp_path / "older", LearningRecipe())
    with closing(dispatcher):
        dispatcher.lifecycle.round_loop.stop()
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert current is not None
        with dispatcher.lifecycle.access.locked("s") as current:
            runs = scenario_recipe_runs(current)
            started = runs.start("0" * 64, "weights", {}, report_schema=SCHEMA)
            stored = started.document()
            assert stored.pop("report_schema") == SCHEMA
            runs.store.write_state_document(key=f"{RUN_KEY_PREFIX}{started.run_id}", document=json.dumps(stored))
            older = runs.read(started.run_id)
            assert older is not None and older.report_schema is None and older.state == "running"


@pytest.mark.integration
def test_a_report_type_and_a_running_recipe_both_check(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, LearningRecipe())
    dispatcher.lifecycle.round_loop.stop()
    needs_step = {"required": ["metadata"], "properties": {"metadata": {"required": ["step"]}}}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            current = await asyncio.to_thread(dispatcher.lifecycle.registry.get_or_create, "s")
            assert current is not None and current.report_type is not None
            with dispatcher.lifecycle.access.locked("s") as current:
                scenario_recipe_runs(current).start("0" * 64, "weights", {}, report_schema=needs_step)
            contract = await (await client.get("/reef/scenarios/s/contract")).json()
            assert contract["report_schema"] == {"allOf": [current.report_type.json_schema(), needs_step]}
            for body, message in (
                ({"score": 1}, "metadata.step is required"),
                ({"metadata": {"step": 1}}, "score is"),
            ):
                answer = await client.post("/reef/report", headers={"x-reef-scenario": "s"}, json=body)
                assert answer.status == 400 and message in await answer.text()

    with closing(dispatcher):
        asyncio.run(run())


@pytest.mark.integration
def test_control_checks_and_data_shows_the_schema_when_they_run_apart(record_dispatchers) -> None:
    control, data = record_dispatchers
    control.lifecycle.round_loop.stop()
    control.lifecycle.registry.get_or_create("s")

    async def run() -> None:
        async with TestServer(record_app(data)) as server, TestClient(TestServer(create_app(control))) as client:
            with closing(control_client(server)) as transport:
                control.records.record_access = RemoteRecords(transport)
                headers = {"x-reef-scenario": "s"}

                async def send(body: dict) -> tuple[int, str]:
                    response = await client.post("/reef/report", headers=headers, json=body)
                    return response.status, await response.text()

                async def shown() -> object:
                    contract = await asyncio.to_thread(data.settings.scenario_contract, "s")
                    return contract["report_schema"]

                try:
                    early = {"agent_record_id": "early", "feedback": "no score"}
                    assert (await send(early))[0] == 200
                    assert await shown() is None
                    with control.lifecycle.access.locked("s") as current:
                        started = scenario_recipe_runs(current).start("0" * 64, "weights", {}, report_schema=SCHEMA)
                    # Data shows what control stored, although data loaded the scenario before the run.
                    assert await shown() == SCHEMA
                    status, text = await send({"scores": 1})
                    assert status == 400 and "score is required" in text
                    assert (await send(early))[0] == 200
                    assert (await send({"score": 1}))[0] == 200
                    page = await asyncio.to_thread(control.records.read_records, "s")
                    assert len(page["records"]) == 2
                    with control.lifecycle.access.locked("s") as current:
                        scenario_recipe_runs(current).end(started, "stopped", "test")
                    assert await shown() is None
                    assert (await send({"scores": 1}))[0] == 200
                finally:
                    control.records.record_access = None

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("recipe", ["sao", "sdpo", "tttd", "minimal", "beta/coral"])
def test_the_recipes_that_train_on_a_score_require_it(tmp_path: Path, recipe: str) -> None:
    directory = REPO_ROOT / "recipes" / recipe / "recipe"
    schema = read_report_schema(directory, read_recipe_manifest(directory))
    assert schema is not None

    async def run(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "a"})).status == 201
        await start(client, source(schema))
        status, answer = await report(client, {"metadata": {"step": 0}})
        assert (status, answer["error"]["message"]) == (400, "score is required")
        assert (await report(client, {"score": 0, "metadata": {"step": 0}}))[0] == 200

    serve(deployment(tmp_path), run)


@pytest.mark.unit
def test_an_integer_that_has_no_float_is_a_refusal() -> None:
    schema = {"properties": {"metadata": {"properties": {"n": {"type": "integer"}}}}}
    check_report_body({"metadata": {"n": 10**300}}, schema)
    with pytest.raises(ReportValidationError, match="an integer holds a number that is too large"):
        check_report_body({"metadata": {"n": 10**309}}, schema)


@pytest.mark.unit
def test_the_options_of_a_body_take_the_record_id_too() -> None:
    closed = {"properties": {"score": {"type": "number"}}, "additionalProperties": False}
    body = request_body_schema({"anyOf": [closed, {"required": ["feedback"]}]})
    check_schema_value({"agent_record_id": "x", "score": 1}, body, "")
    assert "agent_record_id" not in closed["properties"]
