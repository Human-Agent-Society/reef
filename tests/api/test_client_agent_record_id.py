"""Client-supplied record IDs make report retries idempotent."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import create_app


@pytest.mark.integration
def test_retries_compare_only_the_fields_reef_stores(idle_dispatcher) -> None:
    dispatcher = idle_dispatcher.start()
    scenario, record_id = "idempotency", "grader:turn-1"
    headers = {"x-reef-scenario": scenario}
    payload = {"score": 1.0, "feedback": "ok"}
    report = {**payload, "agent_record_id": record_id}
    receipt = {"scenario": scenario, "agent_record_id": record_id, "request_type": "report"}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            # Repeating a request, writing an empty list of references, and adding ignored fields
            # all give the same record. Only the last response should name ignored fields.
            ignored = {"scores": 1.0, "artifact_id": "a-1"}
            for body in (report, report, {**report, "references": []}, {**report, **ignored}):
                response = await client.post("/reef/report", json=body, headers=headers)
                assert response.status == 200, await response.text()
                expected = {**receipt, "ignored_fields": sorted(ignored)} if "scores" in body else receipt
                assert await response.json() == expected

            for change in ({"score": -1.0}, {"feedback": "changed"}):
                conflict = await client.post("/reef/report", json={**report, **change}, headers=headers)
                assert conflict.status == 409
            for bad in (123, "", "   ", None):
                invalid = {**report, "agent_record_id": bad}
                response = await client.post("/reef/report", json=invalid, headers=headers)
                assert response.status == 400, bad

    asyncio.run(run())
    (stored,) = dispatcher.lifecycle.registry.get(scenario).records.replay(scenario)
    assert stored.agent_record_id == record_id
    assert stored.payload == payload
