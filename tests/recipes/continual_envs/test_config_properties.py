"""Validate the round script before a generation service is constructed."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reef_client.recipe import Reef

from recipes.beta.continual_envs.recipe.src import pool, progress, service, sessions, task_files

SCRIPT = Path(pool.__file__).with_name("run.py")
pytestmark = pytest.mark.property


def start_round(config, finish):
    default = {
        "window_sessions": 1,
        "max_score": 0,
        "stage": "train",
        "job_tasks": 1,
        "pool_capacity": 2,
        "poll_seconds": 1,
        "source_tag": "n=v",
        "service_url": "https://service.test",
        "spec": "s",
        "generator": "g",
    }
    reef = SimpleNamespace(config={**default, **config}, round=SimpleNamespace(round=0), finish=finish)
    with pytest.MonkeyPatch.context() as patch:
        for module in (pool, progress, service, sessions, task_files):
            patch.setitem(sys.modules, module.__name__.rsplit(".", 1)[-1], module)
        patch.setattr(Reef, "from_env", lambda: reef)
        patch.setattr(service, "GenerationService", Mock(side_effect=AssertionError("unexpected generation")))
        runpy.run_path(str(SCRIPT))


# Fixes: febdc4a28
@settings(deadline=None)
@given(st.sets(st.sampled_from(("service_url", "spec", "generator")), min_size=1), st.sampled_from((None, "")))
def test_missing_configuration_finishes_the_run_with_all_missing_fields(missing, value):
    finish = Mock()
    with pytest.raises(SystemExit) as exited:
        start_round(dict.fromkeys(missing, value), finish)
    assert exited.value.code == 0
    finish.assert_called_once()
    reason = finish.call_args.args[0]
    expected = [name for name in ("service_url", "spec", "generator") if name in missing]
    assert reason.partition(":")[0] == "config needs " + ", ".join(expected)


# Fixes: 57ea11092
@settings(max_examples=18, deadline=None)
@given(st.from_regex(r"REEF_[A-Za-z0-9_]{1,20}", fullmatch=True))
def test_internal_variables_are_refused_before_contacting_the_service(variable):
    finish = Mock()
    with pytest.raises(SystemExit, match="never goes to the generation service") as exited:
        start_round({"token_env": variable}, finish)
    assert variable in str(exited.value)
    finish.assert_not_called()
