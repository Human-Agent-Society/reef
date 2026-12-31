"""Agreement between the two TTTD clients on running jobs and deadlines."""

import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from recipes.tttd.examples.guidance_ttt.harness import run_controller as guidance
from recipes.tttd.examples.tttd.harness import run_controller as tttd

pytestmark = pytest.mark.unit


# Fixes: 68f06432a
@given(st.integers(0, 100), st.lists(st.integers(1, 1000), unique=True, max_size=6))
def test_clients_follow_the_first_running_job_and_ignore_other_scenarios(finished, jobs):
    status = {
        "commit_number": finished * 3,
        "finished_jobs": finished,
        "training_jobs": [{"job_id": str(n)} for n in jobs],
    }
    payload = {"scenarios": {"other": {}, "target": status}}
    client = tttd.ReefTrainingStatusClient(
        "http://local", opener=lambda *args, **kwargs: BytesIO(json.dumps(payload).encode())
    )
    for result in (client.scenario_status("target"), guidance.TrainingPosition.from_status(status)):
        assert result.finished_jobs == finished
        assert result.running_job_id == (str(jobs[0]) if jobs else None)


# Fixes: 1aad06c75
@given(st.integers(1, 120), st.integers(1, 60))
def test_training_deadlines_remain_distinct_from_socket_timeouts(timeout, step):
    with pytest.MonkeyPatch.context() as patch:
        for module in (tttd, guidance):
            patch.setattr(module, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 0, timeout + 1])))
        state = SimpleNamespace(identity=SimpleNamespace(scenario="s"))
        controller = tttd.TTTDRunController(
            None, SimpleNamespace(scenario_status=lambda _: None), state, train_timeout_s=timeout, sleep=lambda _: None
        )
        with pytest.raises(tttd.TTTDTrainingTimeoutError, match=f"step {step} after {timeout}s") as training:
            controller._wait_for_current_step(step)
        with pytest.raises(
            guidance.GuidanceTrainingTimeoutError, match=f"rollout {step} did not complete after {timeout}s"
        ) as rollout:
            guidance.wait_for_training_step(
                status=lambda: None,
                commits=lambda _: [],
                after=guidance.TrainingPosition(0, 0, None, None),
                expected_rollout_id=step,
                timeout_s=timeout,
                poll_interval_s=0,
            )
        for exc in (training, rollout):
            assert not isinstance(exc.value, TimeoutError)
