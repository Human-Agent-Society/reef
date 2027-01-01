"""How a rollout ended (``RolloutOutcome``) and what Reef does with each failure cause (``CAUSE_ACTIONS``)."""

from __future__ import annotations

import pytest

from reef.core.evaluation.scores import CAUSE_ACTIONS, ROLLOUT_FAILURE_CAUSES, RolloutOutcome


@pytest.mark.property
@pytest.mark.parametrize("state", ["scored", "cancelled", "unscored", "running"])
def test_only_valid_state_and_cause_pairs_have_an_outcome(state):
    stop = {"provider_credit", "provider_access"}
    count = {"provider_throttled", "verifier_failed", "invalid_answer"}
    retry = {
        "provider_unavailable",
        "sandbox_capacity",
        "sandbox_start_failed",
        "sandbox_lost",
        "worker_lost",
        "storage_unavailable",
        "harness_error",
    }
    assert stop | count | retry == set(ROLLOUT_FAILURE_CAUSES) == set(CAUSE_ACTIONS)
    for cause in (None, "out_of_luck", *ROLLOUT_FAILURE_CAUSES):
        if state == "running":
            message = "scored, unscored or cancelled"
        elif state == "unscored" and cause not in ROLLOUT_FAILURE_CAUSES:
            message = "has a cause of ROLLOUT_FAILURE_CAUSES"
        elif state != "unscored" and cause is not None:
            message = f"a {state} rollout has no failure cause"
        else:
            outcome = RolloutOutcome(state, cause)
            expected = "stop_run" if cause in stop else "count" if cause in count else "retry" if cause else None
            assert (outcome.state, outcome.cause, outcome.action) == (state, cause, expected)
            continue
        with pytest.raises(ValueError, match=message):
            RolloutOutcome(state, cause)
