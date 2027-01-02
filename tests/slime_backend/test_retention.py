"""Decisions on measured checkpoint pairs, without touching the store or its save journal."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.train.slime_backend.reef_adapters.training_job.retention import (
    RetentionCandidate,
    RetentionSettings,
    retention_plan,
)


@pytest.mark.property
@given(
    policy=st.sampled_from(["latest", "best_reward"]),
    spare=st.integers(0, 17),
    committed=st.integers(0, 10),
)
def test_unprotected_pairs_keep_their_rank_and_skip_oversized_candidates(policy, spare, committed):
    # The pins use 30. With the next pair reserved, only the spare budget remains.
    pairs = {
        3: RetentionCandidate(5, 2, None),
        2: RetentionCandidate(4, 2, None),
        4: RetentionCandidate(8, None, None),
        1: RetentionCandidate(10, None, ("job", 3)),
        5: RetentionCandidate(10, None, None),
        0: RetentionCandidate(10, None, None),
    }
    protected = {0, 99}
    config = RetentionSettings(policy=policy, max_storage_bytes=40 + spare, min_free_space_bytes=10)
    plan = retention_plan(
        config,
        pairs,
        protected=protected,
        total_bytes=100,
        free_bytes=20 - committed,
        reservation=10,
        pending_committed_bytes=committed,
        unowned_deferred_bytes=0,
        errors=[],
        unknown=[],
    )
    order = [4, 3, 2] if policy == "latest" else [3, 2, 4]
    victims = []
    for rollout in order:
        if pairs[rollout].size > spare:
            victims.append(rollout)
        else:
            spare -= pairs[rollout].size
    assert not plan["blocked"]
    assert plan["delete"] == sorted(victims)
    assert protected == {0, 99}


def test_blocked_plan_keeps_pending_exports_and_reports_all_reasons_in_inventory_order():
    plan = retention_plan(
        RetentionSettings(max_storage_bytes=17, min_free_space_bytes=8),
        {
            1: RetentionCandidate(4, 0, ("first", 3)),
            0: RetentionCandidate(4, 0, ("second", 1)),
            2: RetentionCandidate(1, 5, None),
            3: RetentionCandidate(4, 0, None),
        },
        protected=set(),
        total_bytes=100,
        free_bytes=1,
        reservation=5,
        pending_committed_bytes=6,
        unowned_deferred_bytes=0,
        errors=["invalid record"],
        unknown=["orphan"],
    )
    assert plan["blocked"] and plan["delete"] == [2]
    assert plan["reasons"] == [
        "invalid record",
        "unowned checkpoint assets: orphan",
        "protected checkpoints plus reservation exceed the managed storage cap",
        "checkpoint reservation would violate the filesystem free-space floor",
        "pending checkpoint publication for job first step 3 (rollout 1)",
        "pending checkpoint publication for job second step 1 (rollout 0)",
    ]
