"""The checks of a tokenized policy row give the same answers for plain values and for every other kind."""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction
from numbers import Real
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.train.slime_backend.policy_rows import build_policy_rollout_data
from reef.train.tinker_backend.objectives.base import TokenRow
from reef.train.types.rows import finite_floats, plain_ints, policy_row_violation

#: Values that JSON, a client or a test can put where a token, a mask value or a log probability belongs.
ODD_VALUES: tuple[Any, ...] = (
    True,
    False,
    -1,
    2,
    0.0,
    1.0,
    -0.5,
    math.nan,
    math.inf,
    "1",
    None,
    Fraction(1, 2),
    Decimal("0.5"),
)


def slow_mask_violation(mask: list[Any]) -> bool:
    return any(value not in (0, 1) or isinstance(value, bool) for value in mask)


def slow_log_prob_violation(values: list[Any]) -> bool:
    return any(not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) for value in values)


@pytest.mark.unit
def test_plain_values_pass_the_checks_without_a_look_at_each() -> None:
    assert plain_ints([0, 1, 1, 0], (0, 1)) and plain_ints([0, 7, 50256]) and plain_ints([])
    assert not plain_ints([0, 2], (0, 1)) and not plain_ints([0, -1])
    assert finite_floats([-0.1, 0.0, -12.5]) and finite_floats([])
    assert not finite_floats([-0.1, math.nan]) and not finite_floats([-0.1, math.inf])


@pytest.mark.unit
@pytest.mark.parametrize("odd", ODD_VALUES, ids=repr)
def test_a_value_that_is_not_plain_gets_the_answer_of_the_check_of_each_value(odd: Any) -> None:
    """The quick checks never accept such a value themselves, so the rule for each value decides as before: a float
    1.0 in a mask and an int among the log probabilities are valid, a bool is not."""
    assert not plain_ints([1, odd, 0], (0, 1))
    assert not finite_floats([-0.1, odd]) or (type(odd) is float and math.isfinite(odd))
    tokens = [5, 6, 7, 8]
    mask: list[Any] = [1, odd, 0]
    violation = policy_row_violation(tokens, mask, None)
    if slow_mask_violation(mask):
        assert violation == "loss_mask must contain only 0 or 1"
    else:
        assert violation is None
    log_probs: list[Any] = [-0.1, odd, -0.3]
    violation = policy_row_violation(tokens, [1, 1, 0], log_probs)
    if slow_log_prob_violation(log_probs):
        assert violation == "rollout_log_probs must contain finite numbers"
    else:
        assert violation is None


@pytest.mark.unit
@pytest.mark.parametrize("odd", ODD_VALUES, ids=repr)
def test_a_tinker_row_takes_only_tokens_that_are_non_negative_ints(odd: Any) -> None:
    valid = isinstance(odd, int) and not isinstance(odd, bool) and odd >= 0
    tokens: tuple[Any, ...] = (5, odd, 7, 8)
    if valid:
        assert TokenRow(tokens, (1, 1, 0), (-0.1, -0.2, -0.3), 1.0).tokens == tokens
    else:
        with pytest.raises((ValueError, TypeError)):
            TokenRow(tokens, (1, 1, 0), (-0.1, -0.2, -0.3), 1.0)


def slime_payload(rows: int) -> dict[str, Any]:
    return {"rollout_ids": list(range(rows)), "external_step_sizes": [rows], "advantages": [0.5] * rows}


@pytest.mark.unit
def test_the_slime_rows_of_plain_columns_are_the_rows_of_columns_that_need_a_cast() -> None:
    """A column of plain ints or floats is taken as it is. A column with a float in a mask, or an int among the log
    probabilities, is cast value by value, to the same data."""
    plain = [["a", [5, 6, 7, 8], [1, 1, 0], [-0.1, -0.2, -0.3], 1.0], ["b", [9, 8, 7], [0, 1], [-1.0, -2.0], 0.0]]
    cast = [["a", (5, 6, 7, 8), [1.0, 1, 0], [-0.1, -0.2, -0.3], 1], ["b", [9, 8, 7], [0, 1], [-1, -2.0], 0]]
    built = build_policy_rollout_data(slime_payload(2), plain, "policy_gradient")
    assert build_policy_rollout_data(slime_payload(2), cast, "policy_gradient") == built
    assert built["tokens"] == [[5, 6, 7, 8], [9, 8, 7]] and built["loss_masks"] == [[1, 1, 0], [0, 1]]
    assert built["rollout_log_probs"] == [[-0.1, -0.2, -0.3], [-1.0, -2.0]] and built["rewards"] == [1.0, 0.0]
    for column, kind in (("tokens", int), ("loss_masks", int), ("rollout_log_probs", float)):
        for rows in (built, build_policy_rollout_data(slime_payload(2), cast, "policy_gradient")):
            assert {type(value) for row in rows[column] for value in row} == {kind}, column
    # The data holds its own lists: a change of the caller's row afterwards does not reach it.
    plain[0][1].append(99)
    assert built["tokens"][0] == [5, 6, 7, 8]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (1, True, "tokens must contain integers"),
        (1, 1.0, "tokens must contain integers"),
        (1, "7", "tokens must contain integers"),
        (2, True, "loss_mask must contain only 0 or 1"),
        (2, 2, "loss_mask must contain only 0 or 1"),
        (3, True, "rollout_log_probs must contain finite numbers"),
        (3, math.nan, "rollout_log_probs must contain finite numbers"),
        (3, "x", "rollout_log_probs must contain finite numbers"),
    ],
)
def test_a_slime_row_with_a_value_of_another_kind_is_refused_as_before(column: int, value: Any, message: str) -> None:
    row: list[Any] = ["a", [5, 6, 7, 8], [1, 1, 0], [-0.1, -0.2, -0.3], 1.0]
    row[column] = [*row[column][:-1], value]
    with pytest.raises(ValueError, match=message):
        build_policy_rollout_data(slime_payload(1), [row], "policy_gradient")


@pytest.mark.unit
@given(st.lists(st.integers(0, 1), min_size=1), st.integers(-10, 0))
@example([1, 0], -2)
def test_bulk_row_normalization_preserves_values_and_wire_types(bits, logprob):
    mask = [1, *bits]
    tokens = list(range(len(mask) + 1))
    rows = []
    for cast in (int, float):
        samples = [["id", tokens, list(map(cast, mask)), [cast(logprob)] * len(mask), 1]]
        batch = build_policy_rollout_data(slime_payload(1), samples, "policy_gradient")
        assert set(map(type, batch["loss_masks"][0])) == {int}
        assert set(map(type, batch["rollout_log_probs"][0])) == {float}
        rows.append(batch)
    assert rows[0] == rows[1]


@pytest.mark.unit
@given(st.integers(2, 512), st.integers(1, 12))
def test_colliding_integer_values_are_invalid_in_a_binary_mask(size, stride):
    import sys

    mask = [1, *(k * stride * sys.hash_info.modulus for k in range(1, size))]
    assert not plain_ints(mask, (0, 1))
    assert policy_row_violation(range(size + 1), mask, None) == "loss_mask must contain only 0 or 1"
