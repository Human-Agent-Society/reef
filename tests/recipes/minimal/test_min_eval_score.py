"""The ``tests`` script of the page "Write a recipe" (``min_eval_score.py``), run against stand-in round routes."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest
from reef_client.recipe import Reef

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
    evaluated = []

    def request(self: Reef, method: str, path: str, body: dict | None = None) -> dict:
        if path == "/round":
            return {"candidates": candidates}
        if method == "POST":
            assert body is not None
            evaluated.append(body["artifact_id"])
            return {"evaluation_id": "e"}
        return {"evaluation_id": "e", "state": "finished", "error": None, "mean_score": score}

    context = RoundContext("strict", "1", 2, 1, "base", "base", {"min_eval_score": 0.5}, RecipeBudget())
    round_file = tmp_path / "round.json"
    round_file.write_text(json.dumps(context.document(for_tests=True)))
    monkeypatch.setenv("REEF_RECIPE_API_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("REEF_RECIPE_TOKEN", "token")
    monkeypatch.setenv("REEF_ROUND_FILE", str(round_file))
    monkeypatch.setattr(Reef, "request", request)
    monkeypatch.setitem(Reef.decide.__kwdefaults__, "logs_dir", tmp_path / "logs")
    runpy.run_path(str(SCRIPT), run_name="__main__")

    assert evaluated == candidates[-1:]
    assert json.loads((tmp_path / "logs" / "decision.json").read_text())["activate"] == activate
    assert json.loads((tmp_path / "logs" / "reward.json").read_text()) == {"reward": score or 0.0}
