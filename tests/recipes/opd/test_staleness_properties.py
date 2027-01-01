"""The OPD script chooses reports by the versions that served, then advances its cursor."""

import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reef_client.recipe import Reef

SCRIPT = Path(__file__).resolve().parents[3] / "recipes/opd/recipe/src/run.py"


# Fixes: 0a467b0f0
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(-1, 5), min_size=1, max_size=20), st.integers(0, 4), st.integers(1, 5))
def test_stale_reports_do_not_fill_the_next_job(ages, lag, count):
    rows = [
        {"sequence": i + 1, "agent_record_id": f"r{i}", "references": [f"c{i}"], "payload": {}}
        for i in range(len(ages))
    ]
    records = {row["agent_record_id"]: row for row in rows}
    records.update({f"c{i}": {"artifact_id": None if age < 0 else f"a{5 - age}"} for i, age in enumerate(ages)})
    state = {"versions": [f"a{i}" for i in range(5)]}
    reef = Mock(
        state=SimpleNamespace(get=state.get, set=state.__setitem__, update=state.update),
        config={"job_samples": count, "max_teacher_tokens": 50, "max_artifact_lag": lag, "job_parameters": {}},
        round=SimpleNamespace(round=5, serving_artifact="a5"),
    )
    reef.record.side_effect = records.__getitem__
    reef.records.return_value = rows
    reef.register_set.return_value = SimpleNamespace(trajectory_count=count)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Reef, "from_env", lambda: reef)
        runpy.run_path(str(SCRIPT))
    wanted = [i for i, age in enumerate(ages) if 0 <= age <= lag][:count]
    if len(wanted) < count:
        reef.train.assert_not_called()
        reef.resume_when.assert_called_once_with(
            new_records=count - len(wanted), after_sequence=len(ages), request_type="report"
        )
        assert state["training"] is None
        assert state["through"] == 0
    else:
        reef.train.assert_called_once()
        assert reef.train.call_args.kwargs["objective"] == "opd"
        assert reef.train.call_args.kwargs["key"] == state["training"] == "round-5-job"
        assert reef.train.call_args.kwargs["sets"] == [reef.register_set.return_value]
        assert [sample["agent_record_id"] for sample in reef.register_set.call_args.args[0]] == [
            f"r{i}" for i in wanted
        ]
        assert state["through"] == wanted[-1] + 1
