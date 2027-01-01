"""Reading the primary score and the verifier outcome from a Harbor trial."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.harbor.rollouts import RolloutRow, TaskRolloutRunner, missing_reward_error, rollout_reward

pytestmark = pytest.mark.unit
SCORES = st.floats(0, 1, allow_nan=False)


# Fixes: 2443bb90d
@given(st.dictionaries(st.sampled_from(("reward", "speed", "quality", "cost")), SCORES))
def test_named_reward_wins_and_only_an_unambiguous_alternative_is_scored(rewards):
    if "reward" in rewards:
        assert rollout_reward(rewards) == rewards["reward"]
    elif len(rewards) == 1:
        assert rollout_reward(rewards) == next(iter(rewards.values()))
    else:
        assert rollout_reward(rewards) is None
    assert bool(missing_reward_error(rewards)) == ("reward" not in rewards and len(rewards) > 1)


# Fixes: ee3efeb11
@settings(max_examples=18, deadline=None)
@given(st.sampled_from(("VerifierTimeoutError", "AgentTimeoutError", None)), st.one_of(st.none(), SCORES), SCORES)
def test_only_a_verifier_timeout_without_a_score_uses_the_timeout_reward(exception, score, fallback):
    with TemporaryDirectory() as directory:
        task = Path(directory) / "trial 1"
        task.mkdir()
        (task / "task.toml").touch()
        info = {"exception_type": exception} if exception else None
        (task / "result.json").write_text(json.dumps({"exception_info": info}))
        rewards = {} if score is None else {"reward": score}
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
            is_unrecorded=False,
            verifier_timeout_reward=fallback,
        )
        result = asyncio.run(TaskRolloutRunner.run_async(runner, task))
        expected = fallback if exception == "VerifierTimeoutError" and score is None else score
        assert result.reward == expected
