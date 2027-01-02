"""Reading the primary score and the verifier outcome from a Harbor trial."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.harness.harbor.capture_mode import NoModelCalls
from reef.harness.harbor.rollouts import RolloutRow, TaskRolloutRunner, missing_reward_error, rollout_reward

SCORES = st.floats(0, 1, allow_nan=False)


# Fixes: 2443bb90d, ee3efeb11
@pytest.mark.property
@settings(deadline=None)
@given(st.dictionaries(st.sampled_from(("reward", "speed", "quality", "cost")), SCORES), SCORES)
@example({}, 0.2)
@example({"reward": 0.1}, 0.7)
@example({"reward": 0.0, "quality": 0.8}, 0.1)
@example({"cost": 0.2, "speed": 0.4}, 0.7)
@example({"speed": 0.3}, 0.1)
def test_scoring_and_missing_reward_diagnostics_follow_the_recorded_trial_outcome(rewards, fallback):
    primary = rewards.get("reward") if len(rewards) != 1 else next(iter(rewards.values()))
    ambiguous = "reward" not in rewards and len(rewards) > 1
    assert rollout_reward(rewards) == primary
    assert bool(missing_reward_error(rewards)) == ambiguous
    with TemporaryDirectory() as directory:
        task = Path(directory) / "trial 1"
        task.mkdir()
        (task / "task.toml").touch()

        for exception in ("VerifierTimeoutError", "AgentTimeoutError", None):
            info = {"exception_type": exception} if exception else None
            (task / "result.json").write_text(json.dumps({"exception_info": info}))
            row = RolloutRow(rewards=rewards, trial_uri=task.as_uri())
            runner = SimpleNamespace(
                extra_instruction_paths=(),
                labels={},
                trial_environment=lambda _: {},
                application_overlay=None,
                policy_model=None,
                agent=None,
                lab=SimpleNamespace(run=AsyncMock(return_value=row)),
                is_reporting=False,
                capture_mode=NoModelCalls(),
                verifier_timeout_reward=fallback,
            )
            result = asyncio.run(TaskRolloutRunner.run_async(runner, task))

            expected = fallback if exception == "VerifierTimeoutError" and primary is None else primary
            assert result.reward == expected and result.rewards == rewards
            assert result.error == (
                f"the verifier wrote {', '.join(sorted(rewards))} and no reward entry" if ambiguous else ""
            )
            assert result.trial_uri == task.as_uri()
