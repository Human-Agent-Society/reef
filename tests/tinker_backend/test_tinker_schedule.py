"""Validation of Tinker's optimizer steps. Shared scheduling behavior lives in tests/train/test_step_scheduling.py."""

from itertools import product

import pytest

from reef.train.tinker_backend.schedule import StepRows


@pytest.mark.property
def test_step_rows_require_nonempty_steps_nonnegative_indices_and_drop_count() -> None:
    rows = ((), (0,), (0, 1), (0, -1))
    for steps in ((), *product(rows, repeat=1), *product(rows, repeat=2)):
        for dropped in (-1, 0, 1):
            if not steps or () in steps or (0, -1) in steps:
                with pytest.raises(ValueError, match=r"one or more optimizer steps.*non-negative source rows"):
                    StepRows(steps, dropped)
            elif dropped < 0:
                with pytest.raises(ValueError, match="non-negative count of rollouts"):
                    StepRows(steps, dropped)
            else:
                result = StepRows(steps, dropped)
                assert (result.steps, result.dropped_rollouts) == (steps, dropped)
