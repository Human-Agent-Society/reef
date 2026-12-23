"""How a rollout ended (``RolloutOutcome``) and what Reef does with each failure cause (``CAUSE_ACTIONS``)."""

from __future__ import annotations

import pytest

from reef.core.evaluation.scores import CAUSE_ACTIONS, ROLLOUT_FAILURE_CAUSES, RolloutOutcome


@pytest.mark.unit
def test_each_failure_cause_has_one_action():
    assert set(CAUSE_ACTIONS) == set(ROLLOUT_FAILURE_CAUSES)
    assert set(CAUSE_ACTIONS.values()) == {"retry", "count", "stop_run"}
    # A refused key or an empty balance stops; a verifier fails the same way again, so it counts with no retry.
    assert [CAUSE_ACTIONS[cause] for cause in ("provider_credit", "provider_access")] == ["stop_run"] * 2
    assert [CAUSE_ACTIONS[cause] for cause in ("verifier_failed", "invalid_answer")] == ["count"] * 2
    lost = ("provider_unavailable", "sandbox_lost", "worker_lost", "storage_unavailable")
    assert [CAUSE_ACTIONS[cause] for cause in lost] == ["retry"] * 4


@pytest.mark.unit
def test_an_outcome_has_a_cause_exactly_when_it_is_unscored():
    assert RolloutOutcome("scored").action is None
    assert RolloutOutcome("cancelled").cause is None
    assert RolloutOutcome("unscored", "worker_lost").action == "retry"
    assert RolloutOutcome("unscored", "provider_credit").action == "stop_run"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("state", "cause", "message"),
    [
        ("unscored", None, "has a cause of ROLLOUT_FAILURE_CAUSES"),
        ("unscored", "out_of_luck", "has a cause of ROLLOUT_FAILURE_CAUSES"),
        ("scored", "worker_lost", "a scored rollout has no failure cause"),
        ("cancelled", "worker_lost", "a cancelled rollout has no failure cause"),
        ("running", None, "scored, unscored or cancelled"),
    ],
)
def test_an_outcome_refuses_a_state_and_cause_that_do_not_agree(state, cause, message):
    with pytest.raises(ValueError, match=message):
        RolloutOutcome(state, cause)
