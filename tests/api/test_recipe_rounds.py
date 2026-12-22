"""The round routes of a recipe (RFC #2370): what each script of a round may read and write with its round token."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.round_store import RoundStoreError, scenario_recipe_rounds, scenario_recipe_runs
from reef.core.http.auth import RoundCredential, round_token_for

TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUND = "/reef/scenarios/s/rounds/v1"


def bearer(run_id: str, phase: str, *, round: int = 0, attempt: int = 1) -> dict[str, str]:
    """The header of the round token of ``phase`` for ``attempt`` of ``round`` of the run ``run_id`` of ``s``."""
    credential = RoundCredential("s", run_id, round, attempt, phase, int(time.time()) + 600)  # type: ignore[arg-type]
    return {"Authorization": f"Bearer {round_token_for(TOKEN, credential)}"}


@pytest.mark.integration
def test_src_writes_its_state_and_proposes_and_the_tests_read_them(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, Recipe()))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
            active = next(row for row in artifacts["artifacts"] if row["active"])
            artifact_id = active["artifact_id"]
            with dispatcher.lifecycle.access.locked("s") as current:
                # The run trains the component of the scenario's active artifact.
                run = scenario_recipe_runs(current).start("0" * 64, active["component"], {})
                rounds = scenario_recipe_rounds(current, run.run_id)
                rounds.open(0, 1, artifact_id, artifact_id)
            src, tests = bearer(run.run_id, "src"), bearer(run.run_id, "tests")

            response = await client.get(f"{ROUND}/round", headers=src)
            assert response.status == 200
            assert (await response.json())["stage"] == "src"

            assert (await client.put(f"{ROUND}/state/src/lr", headers=src, json={"value": 1e-5})).status == 200
            assert (await client.put(f"{ROUND}/state/tests/best", headers=src, json={"value": 1})).status == 403
            assert (await client.get(f"{ROUND}/state/tests", headers=src)).status == 403
            assert (await client.put(f"{ROUND}/state/src/..x", headers=src, json={"value": 1})).status in (400, 404)
            nested = "[" * 100_000 + "]" * 100_000
            deep = await client.put(
                f"{ROUND}/state/src/x",
                headers={**src, "Content-Type": "application/json"},
                data='{"value": ' + nested + "}",
            )
            assert deep.status == 400
            proposed = await client.post(f"{ROUND}/propose", headers=src, json={"artifact_id": artifact_id})
            assert (await proposed.json())["candidates"] == [artifact_id]
            unknown = await client.post(f"{ROUND}/propose", headers=src, json={"artifact_id": "no-such-artifact"})
            assert unknown.status == 404

            with dispatcher.lifecycle.access.locked("s") as current:
                current = rounds.current()
                assert current is not None and current.candidates == (artifact_id,)
            # The tests run after src ended: their first call moves the round to tests.
            assert (await (await client.get(f"{ROUND}/round", headers=tests)).json())["stage"] == "tests"
            with dispatcher.lifecycle.access.locked("s") as current:
                record = rounds.current()
            # src's token closes when the round moves on: round_closed comes before what src may not do.
            for path in ("state/src/lr", "state/tests"):
                closed = await client.get(f"{ROUND}/{path}", headers=src)
                assert closed.status == 403 and "round_closed" in await closed.text(), path
            assert (await (await client.get(f"{ROUND}/state/src/lr", headers=tests)).json())["value"] == 1e-5
            assert (await client.put(f"{ROUND}/state/src/lr", headers=tests, json={"value": 2})).status == 403
            assert (await client.put(f"{ROUND}/state/tests/best", headers=tests, json={"value": 0.7})).status == 200
            keys = await (await client.get(f"{ROUND}/state/tests", headers=tests)).json()
            assert keys == {"keys": ["best"]}
            assert (await (await client.get(f"{ROUND}/round", headers=tests)).json())["candidates"] == [artifact_id]
            assert (
                await client.post(f"{ROUND}/propose", headers=tests, json={"artifact_id": artifact_id})
            ).status == 403

            with dispatcher.lifecycle.access.locked("s") as current:
                rounds.advance(record, "decided")
                rounds.open(1, 1, artifact_id, artifact_id)
            # A token of an earlier round opens nothing, and the state carries over to the next round.
            assert (await client.get(f"{ROUND}/round", headers=tests)).status == 403
            next_src = bearer(run.run_id, "src", round=1)
            assert (await (await client.get(f"{ROUND}/state/src/lr", headers=next_src)).json())["value"] == 1e-5
            # The service token is no round token.
            assert (await client.get(f"{ROUND}/round", headers=AUTH)).status == 403
            # A stopped run's tokens open nothing, and the next run starts with empty states.
            with dispatcher.lifecycle.access.locked("s") as current:
                runs = scenario_recipe_runs(current)
                runs.end(run, "stopped", "test")
                second = runs.start("0" * 64, "weights", {})
                scenario_recipe_rounds(current, second.run_id).open(0, 1, None, None)
            assert (await client.get(f"{ROUND}/state/src/lr", headers=next_src)).status == 403
            fresh = await client.get(f"{ROUND}/state/src/lr", headers=bearer(second.run_id, "src"))
            assert (await fresh.json())["value"] is None

    asyncio.run(run())


@pytest.mark.integration
def test_rounds_open_in_order(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, Recipe()))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
        with dispatcher.lifecycle.access.locked("s") as current:
            rounds = scenario_recipe_rounds(
                current, scenario_recipe_runs(current).start("0" * 64, "weights", {}).run_id
            )
            with pytest.raises(RoundStoreError, match="round 0, attempt 1"):
                rounds.open(1, 1, None, None)
            record = rounds.open(0, 1, None, None)
            # An attempt that did not decide runs again as the next attempt of the same round.
            with pytest.raises(RoundStoreError, match="round 0, attempt 2"):
                rounds.open(1, 1, None, None)
            rounds.open(0, 2, None, None)
            with pytest.raises(RoundStoreError, match="cannot move"):
                rounds.advance(record, "tests")

    asyncio.run(run())
