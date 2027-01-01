"""Validation of Tinker's optimizer steps. Shared scheduling behavior lives in tests/train/test_step_scheduling.py."""

import pytest

from reef.train.tinker_backend.schedule import StepRows


@pytest.mark.unit
@pytest.mark.parametrize(
    ("values", "message"),
    [
        (((), 0), "one or more optimizer steps"),
        ((((0,), ()), 0), "one or more optimizer steps"),
        ((((0, -1),), 0), "non-negative source rows"),
        ((((0,),), -1), "non-negative count of rollouts"),
    ],
)
def test_step_rows_refuse_values_outside_their_definition(values, message) -> None:
    with pytest.raises(ValueError, match=message):
        StepRows(*values)
