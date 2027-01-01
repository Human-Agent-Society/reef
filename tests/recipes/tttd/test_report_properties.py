"""A fresh final call must not qualify a stale earlier rollout for a TTTD step."""

import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.recipe import Reef

SCRIPT = Path(__file__).resolve().parents[3] / "recipes/tttd/recipe/src/run.py"


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.lists(st.booleans(), min_size=2, max_size=12), st.integers(0, 3))
@example([True, False], 0)
@example([False, False], 1)
def test_every_rollout_must_have_an_eligible_call_before_the_step_trains(stale, lag):
    grid = {"groups_per_step": 1, "rollouts_per_group": len(stale) + 1}
    reports, records = [], {}
    for i, old in enumerate([*stale, False]):
        call, report = f"c{i}", f"r{i}"
        records[call] = {"artifact_id": f"v{3 - lag}" if old else "v4"}
        records[report] = {"payload": {"metadata": dict(grid, step=0, group=0, rollout=i)}}
        reports.append({"agent_record_id": report, "sequence": i + 1, "score": i, "references": [call]})
    state = {"versions": [f"v{i}" for i in range(4)]}
    reef = Mock(
        state=SimpleNamespace(get=state.get, set=state.__setitem__, update=state.update),
        config=dict(grid, max_artifact_lag=lag),
        round=SimpleNamespace(round=4, serving_artifact="v4"),
    )
    reef.record.side_effect = records.__getitem__
    reef.records.return_value = reports
    reef.register_set.return_value = SimpleNamespace(trajectory_count=len(reports))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Reef, "from_env", lambda: reef)
        runpy.run_path(str(SCRIPT))
    if any(stale):
        assert state["training"] is None
        reef.register_set.assert_not_called()
        reef.train.assert_not_called()
        reef.resume_when.assert_called_once_with(
            new_records=sum(stale), after_sequence=len(reports), request_type="report"
        )
    else:
        assert state["training"] == "round-4-job"
        reef.resume_when.assert_called_once_with(done=state["training"])
        reef.train.assert_called_once()
        assert reef.train.call_args.kwargs["key"] == state["training"]
        assert reef.train.call_args.kwargs["objective"] == "tttd"
        assert [row["calls"] for row in reef.register_set.call_args.args[0]] == [
            report["references"] for report in reports
        ]
