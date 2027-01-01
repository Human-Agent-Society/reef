"""Route handlers that wait for a scenario's lock do so off the event loop."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import create_app
from tests.support.artifact_versions import dispatcher as artifact_dispatcher


@pytest.mark.integration
def test_an_unblocked_catalog_finishes_before_the_locked_catalog_and_neither_leaks_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit holds the scenario's lock for as long as it takes; other routes answer meanwhile."""
    dispatcher, _, _ = artifact_dispatcher(tmp_path)
    held = threading.Event()
    release = threading.Event()
    expired = threading.Event()
    catalog_started = threading.Event()
    list_artifacts = dispatcher.artifacts.list_artifacts

    def read_catalog(scenario: str) -> tuple[dict[str, object], ...]:
        catalog_started.set()
        return list_artifacts(scenario)

    monkeypatch.setattr(dispatcher.artifacts, "list_artifacts", read_catalog)

    def hold() -> None:
        with dispatcher.lifecycle.registry.lock_for("math"):
            held.set()
            if not release.wait(60):
                expired.set()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client, asyncio.TaskGroup() as requests:
            catalog = requests.create_task(client.get("/reef/scenarios/math/artifacts"))
            try:
                assert await asyncio.to_thread(catalog_started.wait, 30), "the catalog did not start reading"
                assert not catalog.done()
                other = await asyncio.wait_for(client.get("/reef/scenarios/other/artifacts"), 30)
                assert other.status == 200
                assert (await other.json())["artifacts"] == expected_other
                assert not catalog.done()
                health = await asyncio.wait_for(client.get("/healthz"), 30)
                assert not expired.is_set(), "health did not answer before the lock holder timed out"
                assert health.status == 200
            finally:
                release.set()
            response = await asyncio.wait_for(catalog, 30)
            assert response.status == 200
            assert (await response.json())["artifacts"] == expected_math

    holder = threading.Thread(target=hold, daemon=True)
    try:
        assert dispatcher.lifecycle.registry.get_or_create("math") is not None
        assert dispatcher.lifecycle.registry.get_or_create("other") is not None
        expected_math = list(list_artifacts("math"))
        expected_other = list(list_artifacts("other"))
        assert expected_math != expected_other
        holder.start()
        try:
            assert held.wait(30)
            asyncio.run(run())
        finally:
            release.set()
            holder.join(30)
    finally:
        dispatcher.close()
