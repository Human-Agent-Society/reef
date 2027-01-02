"""The verifier waits for the submission that the judge still scores."""

from __future__ import annotations

import io
import json
import re
import runpy
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

TASKS = sorted((Path(__file__).resolve().parents[3] / "recipes/tttd/examples/tttd/harbor").glob("*/task.toml"))


def scoring_limit(task: Path) -> int:
    """The seconds that the task's judge lets one submitted program run."""
    (limit,) = re.findall(r"^TIMEOUT_SEC = (\d+)$", (task / "environment/score.py").read_text(), re.MULTILINE)
    return int(limit)


@pytest.mark.property
@pytest.mark.parametrize("task", [path.parent for path in TASKS], ids=lambda task: task.name)
@given(st.data())
def test_the_verifier_gets_the_best_score_however_long_the_last_submission_runs(
    task: Path, data: st.DataObject
) -> None:
    wait = data.draw(st.integers(0, scoring_limit(task)), label="seconds until the judge answers")
    final = {"reward": 2.63, "reason": "ok", "submissions": [{"t": 1.0, "score": 2.63}]}

    def urlopen(url: str, timeout: float | None = None) -> io.BytesIO:
        if timeout is not None and timeout < wait:
            raise TimeoutError("timed out")
        return io.BytesIO(json.dumps(final).encode())

    with patch("urllib.request.urlopen", urlopen):
        assert runpy.run_path(str(task / "tests/grade.py"))["finalize"]("http://judge:8082") == final
    # Nothing else bounds the wait, so the task's own limit must leave room for it.
    assert wait < tomllib.loads((task / "task.toml").read_text())["verifier"]["timeout_sec"]
