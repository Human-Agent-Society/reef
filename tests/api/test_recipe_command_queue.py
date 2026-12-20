"""Data reads and admits recipe commands with no Control service running in the HTTP process."""

from __future__ import annotations

import asyncio
import json
from contextlib import closing
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.queue_transport import DEPLOYMENT, TOKENS, headers, remote

from reef.artifact import InMemoryRepositoryBackend
from reef.control.api.routes.recipe_commands import MAX_PENDING_COMMANDS
from reef.control.dispatcher import Dispatcher
from reef.core.recipe_commands import CommandStatus, RecipeCommandResult, RecipeSnapshot
from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMANDS
from reef.data.app import create_data_app
from reef.storage.data.tasks import TaskStoreError
from reef.storage.scenario.store import ScenarioSettings, recipe_sha256
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.storage.sql.scenario.tasks import SQLTaskStorage, SQLTaskStore

pytestmark = pytest.mark.integration
AUTH = {"Authorization": "Bearer public-secret"}
ROOT = "/reef/scenarios/demo"
SNAPSHOT = f"{ROOT}/recipe/snapshot"
QUEUE = f"{ROOT}/recipe/commands/queue"
MOUNT = {"implementation": "example:Procedure"}
COMMAND = {
    "idempotency_key": "user-1:request-1",
    "command": "stop",
    "arguments": {},
    "expected_version": 1,
    "expected_recipe_sha256": recipe_sha256(MOUNT),
}
PUBLISHED = {"state": {"status": "running"}, "version": 1, "updated_at": 42, "recipe_sha256": recipe_sha256(MOUNT)}


def data_dispatcher(tmp_path: Path) -> Dispatcher:
    dispatcher = Dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repo"),
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        components=frozenset({"data"}),
    )
    dispatcher.create_scenario("demo", serves=False)
    return dispatcher


def publish(dispatcher: Dispatcher, scenario: str, name: str = "recipe-journal", **changes: object) -> None:
    dispatcher.storage.write_settings(scenario, ScenarioSettings(recipe=MOUNT))
    with closing(dispatcher.storage.open(scenario)) as session:
        assert isinstance(session.tasks, SQLTaskStorage)
        SQLTaskStore(session.tasks, name).write_state_document(
            key="snapshot", document=json.dumps({**PUBLISHED, "epoch": 1, **changes})
        )


def test_admission_requires_public_auth_and_a_snapshot_and_keeps_the_journal_private(tmp_path):
    async def run() -> None:
        with closing(data_dispatcher(tmp_path)) as dispatcher:
            server = TestServer(create_data_app(dispatcher, tokens="public-secret"))
            async with TestClient(server) as client:
                assert (await client.get(SNAPSHOT)).status == 401
                assert (await client.post(QUEUE, json=COMMAND)).status == 401
                assert (await client.get(f"{QUEUE}/unknown")).status == 401
                assert (await client.get(SNAPSHOT, headers=AUTH)).status == 404
                assert (await client.post(QUEUE, headers=AUTH, json=COMMAND)).status == 409
                publish(dispatcher, "demo", "weights/recipe-journal", private="internal")
                assert (await client.post(QUEUE, headers=AUTH, json=COMMAND)).status == 409
                response = await client.get(SNAPSHOT + "?component=weights", headers=AUTH)
                snapshot = await response.json()
                assert snapshot == {**PUBLISHED, "stale": True}
                assert RecipeSnapshot.from_json(snapshot).to_json() == snapshot
                assert response.headers["Cache-Control"] == "no-store"
                assert dispatcher.coordination.control_lease.acquire("controller") is not None
                response = await client.get(SNAPSHOT + "?component=weights", headers=AUTH)
                assert await response.json() == {**PUBLISHED, "stale": False}
                publish(dispatcher, "demo", "weights/recipe-journal", epoch=0)
                response = await client.get(SNAPSHOT + "?component=weights", headers=AUTH)
                assert (await response.json())["stale"]
                with closing(dispatcher.storage.open("demo")) as session:
                    for name in ("recipe-journal", "weights/recipe-journal"):
                        with pytest.raises(TaskStoreError, match="reserved"):
                            session.tasks.open(name)
                for path in ("", "/documents", "/state-documents"):
                    for name in ("recipe-journal", "weights%2Frecipe%2Djournal"):
                        response = await client.get(f"{ROOT}/task-store{path}?name={name}", headers=AUTH)
                        assert response.status == 400 and "reserved" in await response.text()
                body = {**COMMAND, "component": "weights"}
                for invalid in (
                    {"expected_recipe_sha256": "bad"},
                    {"expected_version": False},
                    {"expected_version": -1},
                    {"command": ""},
                    {"arguments": []},
                    {"idempotency_key": " "},
                    {"component": "bad/name"},
                    {"replay_only": "true"},
                    {"replay_only": 1},
                    {"extra": True},
                ):
                    response = await client.post(QUEUE, headers=AUTH, json={**body, **invalid})
                    assert response.status == 400, await response.text()
                overflow = {**body, "arguments": {"text": "x" * (4 * 1024 * 1024)}}
                assert (await client.post(QUEUE, headers=AUTH, json=overflow)).status == 413
                response = await client.post(QUEUE, headers=AUTH, json=body)
                assert response.status == 202, await response.text()
                command_id = (await response.json())["command_id"]
                dispatcher.registry.archive_registration("demo")
                assert (await client.get(SNAPSHOT + "?component=weights", headers=AUTH)).status == 404
                assert (await client.post(QUEUE, headers=AUTH, json=body)).status == 404
                assert (await client.get(f"{QUEUE}/{command_id}", headers=AUTH)).status == 404

    asyncio.run(run())


def test_duplicate_admission_scenario_isolation_and_control_delivery_over_http(tmp_path):
    async def run() -> None:
        with closing(data_dispatcher(tmp_path)) as dispatcher:
            dispatcher.create_scenario("other", serves=False)
            for scenario in ("demo", "other"):
                publish(dispatcher, scenario)
            app = create_data_app(dispatcher, tokens="public-secret", internal_api=(DEPLOYMENT, TOKENS))
            server = TestServer(app)
            async with TestClient(server) as client:

                async def submit(**changes: object) -> dict:
                    response = await client.post(QUEUE, headers=AUTH, json={**COMMAND, **changes})
                    assert response.status == 202, await response.text()
                    return await response.json()

                async def status(command_id: str) -> dict:
                    response = await client.get(f"{QUEUE}/{command_id}", headers=AUTH)
                    assert response.status == 200, await response.text()
                    reply = await response.json()
                    assert CommandStatus.from_json(reply).to_json() == reply
                    return reply

                first, duplicate = await asyncio.gather(submit(), submit())
                command_id = first["command_id"]
                # The same request must find receipts written before the protocol move.
                assert command_id == "83476fac21888dfa4b8b80743949b8c057f603e9b2a96b5078cb80bf3c66b871"
                assert first == duplicate == {"command_id": command_id, "status": "queued"}
                assert await status(command_id) == first
                publish(dispatcher, "demo", version=2, recipe_sha256="b" * 64)
                assert (await client.get(SNAPSHOT, headers=AUTH)).status == 404
                assert await submit() == first
                assert await submit(replay_only=True) == first
                publish(dispatcher, "demo", version=3)
                # A gateway can recover a lost POST after a remount without admitting a new command.
                lookup = {**COMMAND, "replay_only": True}
                other_body = {**lookup, "arguments": {"changed": True}}
                assert (await client.post(QUEUE, headers=AUTH, json=other_body)).status == 409
                unused = {**lookup, "idempotency_key": "user-1:request-2"}
                assert (await client.post(QUEUE, headers=AUTH, json=unused)).status == 404
                assert dispatcher.queue.counts(RECIPE_COMMANDS, scenario="demo")["queued"] == 1
                conflict = await client.post(QUEUE, headers=AUTH, json={**COMMAND, "command": "start"})
                assert conflict.status == 409, await conflict.text()
                other = QUEUE.replace("/demo/", "/other/")
                assert (await client.get(f"{other}/{command_id}", headers=AUTH)).status == 404
                assert (await client.post(other, headers=AUTH, json=lookup)).status == 404
                second = await submit(idempotency_key="user-1:request-2")
                denied = await client.post("/internal/v1/recipe/commands/claim", headers=headers("samples"), json={})
                assert denied.status == 403, await denied.text()
                with closing(remote(server, "control")) as control:

                    async def take():
                        return await asyncio.to_thread(control.take, RECIPE_COMMANDS, "worker", [RECIPE_COMMAND.kind])

                    claimed = await take()
                    assert claimed is not None and claimed.id == command_id and claimed.serial_key == "demo"
                    assert "idempotency_key" not in claimed.payload
                    assert (await status(command_id))["status"] == "processing"
                    assert await take() is None
                    rejected = RecipeCommandResult(2, error="version mismatch").to_json()
                    await asyncio.to_thread(
                        control.finish, RECIPE_COMMANDS, claimed.id, "worker", rejected, claim=claimed
                    )
                    assert await status(command_id) == {"command_id": command_id, "status": "rejected", **rejected}
                    claimed = await take()
                    assert claimed is not None and claimed.id == second["command_id"]
                    applied = RecipeCommandResult(
                        3, result={"scenario": "demo", "status": {"procedure": {}}}
                    ).to_json()
                    expected = {"command_id": claimed.id, "status": "applied", **applied}
                    # Lose the acknowledgement after committing the command, on the last attempt.
                    with closing(dispatcher.storage.open("demo")) as session:
                        SQLTaskStore(session.tasks, "recipe-journal").write_state_document(
                            key=claimed.id, document=json.dumps(applied)
                        )
                    assert await status(claimed.id) == expected
                    await asyncio.to_thread(
                        control.fail,
                        RECIPE_COMMANDS,
                        claimed.id,
                        "worker",
                        "worker lost",
                        retryable=False,
                        claim=claimed,
                    )
                    assert await status(claimed.id) == expected
                    response = await client.post(other, headers=AUTH, json=COMMAND)
                    assert response.status == 202 and (await response.json())["command_id"] != command_id
                    claimed = await take()
                    assert claimed is not None and claimed.scenario == "other"
                    await asyncio.to_thread(
                        control.fail,
                        RECIPE_COMMANDS,
                        claimed.id,
                        "worker",
                        "worker failed",
                        retryable=False,
                        claim=claimed,
                    )
                    response = await client.get(f"{other}/{claimed.id}", headers=AUTH)
                    assert await response.json() == {
                        "command_id": claimed.id,
                        "status": "failed",
                        "error": "Control could not complete the recipe command",
                    }

    asyncio.run(run())


def test_control_completion_must_match_the_committed_command_of_the_selected_trainer(tmp_path):
    async def run() -> None:
        with closing(data_dispatcher(tmp_path)) as dispatcher:
            publish(dispatcher, "demo", "weights/recipe-journal")
            app = create_data_app(dispatcher, tokens="public-secret", internal_api=(DEPLOYMENT, TOKENS))
            async with TestClient(TestServer(app)) as client:
                response = await client.post(QUEUE, headers=AUTH, json={**COMMAND, "component": "weights"})
                assert response.status == 202
                command_id = (await response.json())["command_id"]
                commands = "/internal/v1/recipe/commands"
                item = f"{commands}/{command_id}"
                for path in (
                    commands,
                    f"{commands}/cancel-batch",
                    f"{item}/cancel",
                    f"{item}/retry",
                    f"{item}/failure-annotation",
                    f"{item}/metadata",
                ):
                    assert (await client.post(path, headers=headers(), json={})).status == 403
                response = await client.post(f"{commands}/claim", headers=headers(), json={"worker_id": "control-1"})
                [assignment] = (await response.json())["assignments"]
                claim = {name: value for name, value in assignment["lease"].items() if name != "expires_at"}
                metadata = await client.post(
                    f"{item}/metadata", headers=headers(), json={"claim": claim, "updates": {}}
                )
                assert metadata.status == 200

                async def complete(decision: dict):
                    body = {"claim": claim, "result": decision}
                    return await client.post(f"{item}/complete", headers=headers(), json=body)

                applied = RecipeCommandResult(2, result={"scenario": "demo", "status": {"number": 1}}).to_json()
                assert (await complete(applied)).status == 409
                with closing(dispatcher.storage.open("demo")) as session:
                    SQLTaskStore(session.tasks, "recipe-journal").write_state_document(
                        key=command_id, document=json.dumps(applied)
                    )
                    assert (await complete(applied)).status == 409
                    status = await client.get(f"{QUEUE}/{command_id}", headers=AUTH)
                    assert (await status.json())["status"] == "processing"
                    journal = SQLTaskStore(session.tasks, "weights/recipe-journal")
                    journal.write_state_document(key=command_id, document=json.dumps(applied))
                    for conflicting in (
                        {**applied, "version": 3},
                        RecipeCommandResult(2, result={"scenario": "demo", "status": {"number": True}}).to_json(),
                        RecipeCommandResult(1, error="version mismatch").to_json(),
                    ):
                        assert (await complete(conflicting)).status == 409
                    response = await complete(applied)
                    assert response.status == 200, await response.text()
                    # A lost acknowledgement can be retried after the redundant journal copy is gone.
                    journal.delete_state_document(key=command_id)
                    assert await (await complete(applied)).json() == await response.json()
                status = await client.get(f"{QUEUE}/{command_id}", headers=AUTH)
                assert await status.json() == {"command_id": command_id, "status": "applied", **applied}

    asyncio.run(run())


def test_pending_limit_is_atomic_across_data_requests_and_does_not_block_retries(tmp_path):
    async def run() -> None:
        with closing(data_dispatcher(tmp_path)) as dispatcher:
            publish(dispatcher, "demo")
            server = TestServer(create_data_app(dispatcher, tokens="public-secret"))
            async with TestClient(server) as client:

                async def submit(index: int):
                    return await client.post(QUEUE, headers=AUTH, json={**COMMAND, "idempotency_key": str(index)})

                first = await submit(0)
                assert first.status == 202
                held = dispatcher.queue.take(RECIPE_COMMANDS, "worker", [RECIPE_COMMAND.kind])
                assert held is not None
                for index in range(1, MAX_PENDING_COMMANDS - 1):
                    assert (await submit(index)).status == 202
                attempts = (MAX_PENDING_COMMANDS - 1, MAX_PENDING_COMMANDS)
                responses = await asyncio.gather(*(submit(index) for index in attempts))
                assert sorted(response.status for response in responses) == [202, 429]
                assert await (await submit(0)).json() == await first.json()
                dispatcher.queue.fail(RECIPE_COMMANDS, held.id, "worker", "failed", retryable=False, claim=held)
                refused = next(
                    index for index, response in zip(attempts, responses, strict=True) if response.status == 429
                )
                assert (await submit(refused)).status == 202

    asyncio.run(run())


def test_expired_admission_key_cannot_return_an_old_receipt_for_another_payload(tmp_path, monkeypatch):
    async def run() -> None:
        with closing(data_dispatcher(tmp_path)) as dispatcher:
            dispatcher.work_retention_seconds = 30
            publish(dispatcher, "demo")
            now = 100.0
            monkeypatch.setattr("reef.storage.sql.coordination.work_queue.clock", lambda _now: now)
            async with TestClient(TestServer(create_data_app(dispatcher, tokens="public-secret"))) as client:
                response = await client.post(QUEUE, headers=AUTH, json=COMMAND)
                first = (await response.json())["command_id"]
                claim = dispatcher.queue.take(RECIPE_COMMANDS, "worker", [RECIPE_COMMAND.kind])
                assert claim is not None
                decision = RecipeCommandResult(2, result={"scenario": "demo", "status": {"procedure": {}}}).to_json()
                with closing(dispatcher.storage.open("demo")) as session:
                    SQLTaskStore(session.tasks, "recipe-journal").write_state_document(
                        key=first, document=json.dumps(decision)
                    )
                dispatcher.queue.finish(RECIPE_COMMANDS, first, "worker", decision, claim=claim)
                changed = {**COMMAND, "command": "restart"}
                now = 129.0
                assert (await client.post(QUEUE, headers=AUTH, json=changed)).status == 409
                now = 131.0
                dispatcher.queue.maintenance.delete_final(finished_before=now - dispatcher.work_retention_seconds)
                assert (await client.get(f"{QUEUE}/{first}", headers=AUTH)).status == 404
                assert (await client.post(QUEUE, headers=AUTH, json={**COMMAND, "replay_only": True})).status == 404
                response = await client.post(QUEUE, headers=AUTH, json=changed)
                assert response.status == 202
                second = (await response.json())["command_id"]
                assert second != first
                assert dispatcher.queue.take(RECIPE_COMMANDS, "worker", [RECIPE_COMMAND.kind]) is not None
                response = await client.get(f"{QUEUE}/{second}", headers=AUTH)
                assert (await response.json())["status"] == "processing"

    asyncio.run(run())
