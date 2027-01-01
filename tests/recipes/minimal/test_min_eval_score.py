"""The ``tests`` script of the page "Write a recipe" (``min_eval_score.py``), run against stand-in round routes."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest
from aiohttp import web
from reef_client.recipe import Reef
from tests.support.served_app import Served

from reef.core.recipe_rounds.manifest import RecipeBudget
from reef.core.recipe_rounds.round_task import RoundContext

SCRIPT = Path(__file__).with_name("min_eval_score.py")


@pytest.mark.integration
@pytest.mark.parametrize(
    "candidates, score, activate",
    [(["old", "new"], 0.5, "new"), (["new"], 0.49, None), (["new"], None, None), ([], None, None)],
)
def test_a_candidate_serves_when_its_mean_score_is_high_enough(
    monkeypatch, tmp_path: Path, candidates: list[str], score: float | None, activate: str | None
) -> None:
    calls = []

    async def respond(request: web.Request) -> web.Response:
        payload = await request.json() if request.can_read_body else None
        calls.append((request.method, request.path, request.headers.get("Authorization"), payload))
        if request.path == "/round":
            return web.json_response({"candidates": candidates})
        return web.json_response({"evaluation_id": "e", "state": "finished", "error": None, "mean_score": score})

    app = web.Application()
    app.router.add_get("/round", respond)
    app.router.add_post("/evaluations", respond)
    app.router.add_get("/evaluations/round-2", respond)
    context = RoundContext("strict", "1", 2, 1, "base", "base", {"min_eval_score": 0.5}, RecipeBudget())
    round_file = tmp_path / "round.json"
    round_file.write_text(json.dumps(context.document(for_tests=True)))
    monkeypatch.setenv("REEF_RECIPE_TOKEN", "token")
    monkeypatch.setenv("REEF_ROUND_FILE", str(round_file))
    monkeypatch.setitem(Reef.decide.__kwdefaults__, "logs_dir", tmp_path / "logs")
    server = Served(app)
    try:
        monkeypatch.setenv("REEF_RECIPE_API_URL", f"http://127.0.0.1:{server.port}")
        runpy.run_path(str(SCRIPT), run_name="__main__")
    finally:
        server.close()
    assert calls[0] == ("GET", "/round", "Bearer token", None)
    assert all(call[2] == "Bearer token" for call in calls)
    if candidates:
        assert calls[1] == (
            "POST",
            "/evaluations",
            "Bearer token",
            {
                "artifact_id": candidates[-1],
                "key": "round-2",
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
            },
        )
        assert calls[2:] and all(call[:2] == ("GET", "/evaluations/round-2") for call in calls[2:])
    else:
        assert len(calls) == 1
    assert json.loads((tmp_path / "logs" / "decision.json").read_text())["activate"] == activate
    assert json.loads((tmp_path / "logs" / "reward.json").read_text()) == {"reward": score or 0.0}
