"""Client-supplied agent_record_id on /reef/report.

reef-protocols.md has always promised "clients choose any unique string";
these tests pin the HTTP behavior: echo, retry-dedup, content conflict, and
validation.
"""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination

from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

HEADERS = {"x-reef-scenario": "idempotency"}


def _report(**extra):
    return {"score": 1.0, "feedback": "ok", "references": [], **extra}


@pytest.mark.unit
def test_report_accepts_and_echoes_client_agent_record_id(dispatcher_stack) -> None:
    async def run() -> None:
        dispatcher = dispatcher_stack.enter_context(
            assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
        )
        client = TestClient(TestServer(create_app(dispatcher)))
        await client.start_server()

        first = await client.post("/reef/report", json=_report(agent_record_id="grader:turn-1"), headers=HEADERS)
        assert first.status == 200
        assert (await first.json())["agent_record_id"] == "grader:turn-1"

        # Identical retry (fresh timestamp) dedups onto the stored record.
        retry = await client.post("/reef/report", json=_report(agent_record_id="grader:turn-1"), headers=HEADERS)
        assert retry.status == 200
        assert (await retry.json())["agent_record_id"] == "grader:turn-1"

        # Same id, different content: conflict, nothing overwritten.
        conflict = await client.post(
            "/reef/report", json=_report(score=-1.0, agent_record_id="grader:turn-1"), headers=HEADERS
        )
        assert conflict.status == 409

        for bad in (123, "", "   ", None):
            response = await client.post("/reef/report", json=_report(agent_record_id=bad), headers=HEADERS)
            assert response.status == 400, bad
        [stored] = dispatcher.lifecycle.registry.get("idempotency").records.replay("idempotency")
        assert (stored.agent_record_id, stored.payload["score"]) == ("grader:turn-1", 1.0)

        await client.close()

    asyncio.run(run())
