"""The fixtures of the cookbook tests. The terminus adapter is installed for them (``register_terminus``)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from aiohttp import web

from tests.support.round_scripts import ServedReef
from tests.support.served_app import Served
from tests.support.terminus_adapter import register_terminus

register_terminus()


@pytest.fixture
def reef(tmp_path: Path) -> Iterator[ServedReef]:
    """A Reef app with a stub trainer, served on a port of this host, with its files under ``tmp_path / "reef"``."""
    served = ServedReef(tmp_path / "reef")
    try:
        yield served
    finally:
        served.close()


@pytest.fixture
def exercise_artifact_wait(monkeypatch: pytest.MonkeyPatch) -> Callable[[ModuleType], None]:
    """Run a container-side script's polling loop against a changing scenario over HTTP."""

    def exercise(script: ModuleType) -> None:
        stale = {"state": "ready", "artifact_id": "v1"}
        answers = [
            (200, stale),
            (503, {}),
            (200, stale),
            (200, {"state": "loading", "artifact_id": "v2"}),
            (200, {"state": "ready", "artifact_id": "v2"}),
            (401, {}),
        ]
        auth = []
        delays = []

        async def status(request: web.Request) -> web.Response:
            auth.append(request.headers.get("Authorization"))
            code, body = answers.pop(0)
            return web.json_response(body, status=code)

        app = web.Application()
        app.router.add_get("/reef/scenarios/course/inference/status", status)
        server = Served(app)
        try:
            monkeypatch.setattr(script, "SERVICE_URL", f"http://127.0.0.1:{server.port}")
            monkeypatch.setattr(script, "SCENARIO", "course")
            monkeypatch.setattr(script, "TOKEN", "learner")
            monkeypatch.setattr(script, "time", SimpleNamespace(time=time.time, sleep=delays.append))
            with pytest.raises(TimeoutError, match="no artifact after v1"):
                script.wait_for_artifact("v1", -1)
            assert script.wait_for_artifact("v1", 60) == "v2"
            assert delays == [5.0] * 3
            with pytest.raises(RuntimeError, match="is gone or rejects"):
                script.wait_for_artifact("v2", 60)
            assert auth == ["Bearer learner"] * 6
        finally:
            server.close()
        with pytest.raises(RuntimeError, match="is gone or rejects"):
            script.wait_for_artifact(None, 60)

    return exercise
