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

pytestmark = pytest.mark.property


# Fixes: 68f06432a
@given(st.integers(0, 100), st.lists(st.integers(1, 1000), unique=True, max_size=6))
def test_clients_follow_the_first_running_job_and_ignore_other_scenarios(finished, jobs):
    status = {
        "commit_number": finished * 3,
        "finished_jobs": finished,
        "served_artifact_id": f"a{finished}" if finished else None,
        "training_jobs": [{"job_id": str(n)} for n in jobs],
    }
    payload = {"scenarios": {"other": {}, "target": status}}
    client = tttd.ReefTrainingStatusClient(
        "http://local", opener=lambda *args, **kwargs: BytesIO(json.dumps(payload).encode())
    )
    assert client.scenario_status("absent") is guidance.scenario_status(payload, "absent") is None
    selected = guidance.scenario_status(payload, "target")
    for result in (client.scenario_status("target"), guidance.TrainingPosition.from_status(selected)):
        assert result.served_artifact_id == status["served_artifact_id"]
        assert result.finished_jobs == finished
        assert result.running_job_id == (str(jobs[0]) if jobs else None)
    status["training_jobs"].append({"job_id": ""})
    with pytest.raises(RuntimeError):
        client.scenario_status("target")
    with pytest.raises(RuntimeError):
        guidance.TrainingPosition.from_status(status)


# Fixes: 1aad06c75
@given(st.integers(1, 120), st.integers(1, 60))
def test_training_deadlines_remain_distinct_from_socket_timeouts(timeout, step):
    with pytest.MonkeyPatch.context() as patch:
        for module in (tttd, guidance):
            patch.setattr(module, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 0, timeout / 2, timeout])))
        state = SimpleNamespace(identity=SimpleNamespace(scenario="s"))
        # One missing status and one pending job must both poll, then stop at the exact deadline.
        submitted = Mock(side_effect=[None, tttd.ScenarioTrainingStatus(0, "job", None, False)])
        pending = Mock(
            side_effect=[None, {"commit_number": 0, "finished_jobs": 0, "training_jobs": [{"job_id": "job"}]}]
        )
        controller = tttd.TTTDRunController(
            None, SimpleNamespace(scenario_status=submitted), state, train_timeout_s=timeout, sleep=lambda _: None
        )
        with pytest.raises(tttd.TTTDTrainingTimeoutError, match=f"step {step} after {timeout}s") as training:
            controller._wait_for_current_step(step)
        with pytest.raises(
            guidance.GuidanceTrainingTimeoutError, match=f"rollout {step} did not complete after {timeout}s"
        ) as rollout:
            guidance.wait_for_training_step(
                status=pending,
                commits=lambda _: [],
                after=guidance.TrainingPosition(0, 0, None, None),
                expected_rollout_id=step,
                timeout_s=timeout,
                poll_interval_s=0,
            )
        for exc in (training, rollout):
            assert not isinstance(exc.value, TimeoutError)
        assert submitted.call_count == pending.call_count == 2
