"""The lookup of an evaluation by its start ID agrees with the accepted starts after every history of operations."""

from __future__ import annotations

from contextlib import closing

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.storage.scenario.evaluations import (
    AcceptedStart,
    EvaluationStart,
    EvaluationStartConflictError,
    EvaluationStateConflictError,
)
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

REQUEST = ArtifactEvaluationRequest("r", "weights", harness={"name": "terminus-2"})
KEYS = ("a", "a/b", "A", " a", "a\n")


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(("start", "deliver", "cancel", "reopen")),
            st.sampled_from(("s", "other")),
            st.sampled_from(KEYS),
        ),
        max_size=12,
    )
)
@example([("start", "s", "a"), ("cancel", "s", "a"), ("start", "s", "a"), ("reopen", "s", "a"), ("deliver", "s", "a")])
def test_a_start_lookup_names_the_first_accepted_evaluation_and_changes_nothing(
    history: list[tuple[str, str, str]],
) -> None:
    accepted: dict[tuple[str, str], AcceptedStart] = {}
    with (
        closing(SQLiteScenarioStorage()) as storage,
        closing(storage.open("s")) as s,
        closing(storage.open("other")) as o,
    ):
        stores = {"s": s.evaluations, "other": o.evaluations}
        for step, (operation, scenario, key) in enumerate(history):
            store, known = stores[scenario], accepted.get((scenario, key))
            if operation == "start":
                start = EvaluationStart(key, "0" * 64, "{}")
                new = {"evaluation_id": f"e{step}", "owner": "w", "request": REQUEST, "created_at": float(step)}
                if known is None:
                    store.create(**new, start=start)
                    accepted[scenario, key] = AcceptedStart(key, f"e{step}", pending=True)
                else:
                    with pytest.raises(EvaluationStartConflictError):
                        store.create(**new, start=start)
            elif known is not None:
                if operation == "deliver":
                    store.complete_start(known.evaluation_id)
                    accepted[scenario, key] = AcceptedStart(key, known.evaluation_id, pending=False)
                else:
                    try:
                        if operation == "cancel":
                            store.fail(known.evaluation_id, error="cancelled", finished_at=float(step))
                        else:
                            store.reopen(known.evaluation_id)
                    except EvaluationStateConflictError:
                        pass
            for name, other in stores.items():
                before = (other.newest(), other.pending_starts())
                for candidate in KEYS:
                    assert other.find_start(candidate) == accepted.get((name, candidate))
                assert (other.newest(), other.pending_starts()) == before
