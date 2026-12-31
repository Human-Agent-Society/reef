"""The example clients of the minimal recipe wait until the new version serves, and stop when it does not start."""

import runpy
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import reef_client
from hypothesis import given, settings
from hypothesis import strategies as st

EXAMPLES = Path(__file__).resolve().parents[3] / "recipes" / "minimal" / "examples"


def status(state: str, artifact_id: str, error: str | None = None) -> dict[str, str | None]:
    return {"state": state, "artifact_id": artifact_id, "error": error}


@pytest.mark.unit
@pytest.mark.parametrize("script", ["client.py", "agent.py"])
@pytest.mark.parametrize("starts", [True, False])
def test_a_client_waits_until_the_new_version_serves(monkeypatch, capsys, script: str, starts: bool) -> None:
    last = status("ready", "a2") if starts else status("failed", "a2", "no GPU is free")
    # The first version starts and serves; the second is asked for, starts, and serves or fails.
    statuses = [status("starting", "a1"), status("ready", "a1"), status("ready", "a1"), status("starting", "a2"), last]
    reports = []

    class StandInClient:
        """Answers each question correctly, and gives the statuses above one after another."""

        def __init__(self, url, *, token, timeout_s):
            assert token == "client-token"

        def post(self, path, scenario, payload):
            pass

        def get(self, path):
            assert path == "/reef/scenarios/demo/inference/status"
            return statuses.pop(0)

        def inference_with_record(self, scenario, path, request):
            left = int(request["messages"][0]["content"].split()[2])
            return {"choices": [{"message": {"content": str(left + 2)}}]}, "receipt"

        def report(self, scenario, payload, *, references):
            reports.append(payload["score"])

    monkeypatch.setattr(reef_client, "ReefClient", StandInClient)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setenv("REEF_TOKEN", "client-token")
    if starts:
        runpy.run_path(str(EXAMPLES / script), run_name="__main__")
    else:
        with pytest.raises(SystemExit, match="no GPU is free"):
            runpy.run_path(str(EXAMPLES / script), run_name="__main__")
    assert statuses == []
    assert reports == [1.0] * 4
    assert ("a new version serves: a2" in capsys.readouterr().out) == starts


# Fixes: 3e5083f7e
@pytest.mark.unit
@pytest.mark.parametrize("script", ["client.py", "agent.py"])
@settings(max_examples=12, deadline=None)
@given(polls=st.integers(0, 25), message=st.text("abcxyz", min_size=1, max_size=16))
def test_clients_stop_at_the_first_startup_failure(script, polls, message):
    answers = [status("starting", "a1")] * polls + [status("failed", "a1", message)]
    stand_in = Mock()
    stand_in.get.side_effect = answers
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reef_client, "ReefClient", Mock(return_value=stand_in))
        patch.setattr(time, "sleep", lambda seconds: None)
        patch.setenv("REEF_TOKEN", "fixture")
        with pytest.raises(SystemExit, match=message):
            runpy.run_path(str(EXAMPLES / script), run_name="__main__")
    assert stand_in.get.call_count == polls + 1
    stand_in.inference_with_record.assert_not_called()
