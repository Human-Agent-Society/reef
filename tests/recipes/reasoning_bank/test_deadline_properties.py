"""A ReasoningBank model call gets a single deadline."""

import importlib
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reef_client.recipe import Reef

from recipes.reasoning_bank.recipe.src import models


# Fixes: f7cfef154
@pytest.mark.property
@given(st.integers(1, 750), st.booleans())
def test_deadline_is_armed_once_and_always_cleared(seconds, expires):
    timer = Mock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models, "signal", timer)

        def ask():
            with models.deadline(seconds):
                assert timer.signal.call_args.args[0] == timer.SIGALRM
                timer.setitimer.assert_called_once_with(timer.ITIMER_REAL, seconds)
                if expires:
                    timer.signal.call_args.args[1]()

        if expires:
            with pytest.raises(models.OutOfTimeError, match=f"whole reply in {seconds} seconds") as error:
                ask()
            assert not isinstance(error.value, OSError)
        else:
            ask()
        assert timer.setitimer.call_args_list == [call(timer.ITIMER_REAL, seconds), call(timer.ITIMER_REAL, 0)]
        timer.setitimer.reset_mock()
        with pytest.raises(ValueError, match="bad reply"), models.deadline(seconds):
            raise ValueError("bad reply")
        assert timer.setitimer.call_args_list == [call(timer.ITIMER_REAL, seconds), call(timer.ITIMER_REAL, 0)]


# Fixes: 231b3e499
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(2, 8), st.integers(1, 4))
def test_rounds_resume_at_the_first_unfinished_run(total, per_round):
    script = Path(models.__file__).with_name("run.py")
    records = [f"run-{i}" for i in range(total)]
    state = {"progress": {"waiting": records}}
    read = Mock(return_value=None)
    reef = SimpleNamespace(
        config={"job_samples": total},
        token="fixture",
        model_url="http://local",
        round=SimpleNamespace(round=0, serving_artifact="seed"),
        state=SimpleNamespace(get=state.get, set=state.__setitem__, keys=state.keys),
        artifact_tree=lambda _: SimpleNamespace(files={}),
        records=lambda **kwargs: [],
        resume_when=Mock(),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Reef, "from_env", lambda: reef)
        for name in ("bank", "models", "runs", "algorithm"):
            module = importlib.import_module("recipes.reasoning_bank.recipe.src." + name)
            patch.setitem(sys.modules, name, module)
        # A run no longer retained is still learned once as a skip. No external model calls.
        patch.setattr(sys.modules["runs"], "read_run", read)
        for number, first in enumerate(range(0, total, per_round)):
            reef.round.round = number
            clock = Mock(side_effect=[0] * (per_round + 1) + [2000])
            patch.setitem(sys.modules, "time", SimpleNamespace(monotonic=clock, time=lambda: 2000))
            if first + per_round < total:
                with pytest.raises(SystemExit) as stopped:
                    runpy.run_path(str(script))
                assert stopped.value.code == 0
                assert reef.resume_when.call_count == number + 1
                reef.resume_when.assert_called_with(at=2000)
                assert state["progress"]["job"]["round"] is None
            else:
                result = runpy.run_path(str(script))
                assert result["notes"]["runs"] == total
                assert state["progress"]["job"]["round"] == number
            assert [item.args[2] for item in read.call_args_list] == records[: first + per_round]
        assert reef.resume_when.call_count == (total - 1) // per_round + 1
        assert reef.resume_when.call_args.kwargs["new_records"] == total
        assert [row["record"] for row in result["notes"]["skipped"]] == records
