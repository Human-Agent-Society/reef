"""Route handlers that wait for a scenario's lock do so off the event loop."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.artifact_versions import dispatcher as artifact_dispatcher

from reef.control.api.app import create_app


@pytest.mark.integration
def test_a_catalog_read_waiting_for_the_scenario_lock_leaves_the_loop_free(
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
                health = await asyncio.wait_for(client.get("/healthz"), 30)
                assert not expired.is_set(), "health did not answer before the lock holder timed out"
                assert health.status == 200
            finally:
                release.set()
            assert (await asyncio.wait_for(catalog, 30)).status == 200

    holder = threading.Thread(target=hold, daemon=True)
    try:
        assert dispatcher.lifecycle.registry.get_or_create("math") is not None
        holder.start()
        try:
            assert held.wait(30)
            asyncio.run(run())
        finally:
            release.set()
            holder.join(30)
    finally:
        dispatcher.close()
