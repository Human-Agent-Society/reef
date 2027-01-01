"""The checks of a tokenized policy row give the same answers for plain values and for every other kind."""

from __future__ import annotations

import math
import sys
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


@pytest.mark.property
@given(st.lists(st.one_of(st.integers(-5, 65536), st.floats(), st.booleans(), st.none()), max_size=32))
@example([])
@example([0, 1, 1, 0])
@example([0, 7, 50256])
@example([-0.1, 0.0, -12.5])
@example([-0.1, math.inf])
@example([-0.1, math.nan])
def test_fast_paths_match_scalar_checks_on_whole_columns(values):
    assert plain_ints(values) == all(type(v) is int and v >= 0 for v in values)
    assert plain_ints(values, (0, 1)) == all(type(v) is int and v in (0, 1) for v in values)
    assert finite_floats(values) == all(type(v) is float and math.isfinite(v) for v in values)


def slime_payload(groups: list[int]) -> dict[str, Any]:
    return {"rollout_ids": groups, "external_step_sizes": [len(set(groups))], "advantages": [0.5] * len(groups)}


@pytest.mark.property
@given(st.integers(2, 16), st.integers(0, 16))
@example(3, 1)
@example(3, 2)
@example(3, 3)
def test_each_backend_checks_values_at_every_column_boundary(size, offset):
    # Keep a second selected token so an invalid value cannot be hidden by an empty selection.
    for odd in (*ODD_VALUES, "7", "x", -math.inf):
        for column in (1, 2, 3):
            row: list[Any] = ["a", list(range(size + 1)), [1] * size, [-0.25] * size, 1]
            row[column][offset % len(row[column])] = odd
            _, tokens, mask, probs, reward = row
            assert plain_ints(mask, (0, 1)) == all(type(value) is int and value in (0, 1) for value in mask)
            assert finite_floats(probs) == all(type(value) is float and math.isfinite(value) for value in probs)
            error = None
            if column == 1 and (not isinstance(odd, int) or isinstance(odd, bool)):
                error = "tokens must contain integers"
            elif column == 2 and (odd not in (0, 1) or isinstance(odd, bool)):
                error = "loss_mask must contain only 0 or 1"
            elif column == 3 and (not isinstance(odd, Real) or isinstance(odd, bool) or not math.isfinite(odd)):
                error = "rollout_log_probs must contain finite numbers"
            assert policy_row_violation(tokens, mask, probs) == (None if column == 1 else error)
            if error:
                with pytest.raises(ValueError, match=error):
                    build_policy_rollout_data(slime_payload([0]), [row], "policy_gradient")
            else:
                batch = build_policy_rollout_data(slime_payload([0]), [row], "policy_gradient")
                assert (batch["tokens"], batch["loss_masks"], batch["rollout_log_probs"]) == (
                    [tokens],
                    [mask],
                    [probs],
                )
            # Tinker additionally rejects negative token IDs.
            if error or (column == 1 and odd < 0):
                with pytest.raises(ValueError, match="non-negative integers" if column == 1 else error):
                    TokenRow(tuple(tokens), tuple(mask), tuple(probs), reward)
            else:
                accepted = TokenRow(tuple(tokens), tuple(mask), tuple(probs), reward)
                assert (accepted.tokens, accepted.mask, accepted.logprobs) == (
                    tuple(tokens),
                    tuple(mask),
                    tuple(probs),
                )


@st.composite
def policy_rows(draw):
    mask = draw(st.lists(st.integers(0, 1), min_size=1, max_size=24))
    mask[draw(st.integers(0, len(mask) - 1))] = 1
    size = len(mask)
    tokens = draw(st.lists(st.integers(0, 65535), min_size=size + 1, max_size=size + 4))
    logprobs = draw(st.lists(st.integers(-100, 0), min_size=size, max_size=size))
    return tokens, mask, logprobs, draw(st.integers(-5, 5))


@pytest.mark.property
@given(st.lists(policy_rows(), min_size=1, max_size=6))
@example([([5, 6, 7, 8], [1, 1, 0], [-0.1, -0.2, -0.3], 1), ([9, 8, 7], [0, 1], [-1, -2], 0)])
@example([([0, 1, 2, 3], [1, 1, 0], [-2] * 3, 1)])
def test_normalization_owns_every_column_and_preserves_group_totals_across_wire_types(rows):
    groups = [i % 2 for i in range(len(rows))]
    payload = slime_payload(groups)
    plain = [
        [str(i), list(tokens), list(mask), list(map(float, probs)), float(reward)]
        for i, (tokens, mask, probs, reward) in enumerate(rows)
    ]
    cast = [
        [str(i), tuple(tokens), list(map(float, mask)), list(probs), reward]
        for i, (tokens, mask, probs, reward) in enumerate(rows)
    ]
    built = build_policy_rollout_data(payload, plain, "policy_gradient")
    converted = build_policy_rollout_data(payload, cast, "policy_gradient")
    for row in plain:
        for column in row[1:4]:
            column.clear()
    assert built == converted
    for data in (built, converted):
        for index, (name, kind) in enumerate((("tokens", int), ("loss_masks", int), ("rollout_log_probs", float))):
            assert data[name] == [row[index] for row in rows]
            assert all(type(value) is kind for values in data[name] for value in values)
        assert data["rewards"] == [row[3] for row in rows]
        assert data["response_lengths"] == [len(row[1]) for row in rows]
        assert data["rollout_mask_sums"] == [
            sum(sum(row[1]) for row, g in zip(rows, groups, strict=True) if g == group) for group in groups
        ]


@pytest.mark.property
@given(st.integers(2, 512), st.integers(1, 12), st.integers(0, 1))
def test_binary_mask_hash_collisions_are_rejected_by_both_training_backends(size, stride, bit):
    mask = [1, *(bit + k * stride * sys.hash_info.modulus for k in range(1, size))]
    tokens = tuple(range(size + 1))
    probs = (-0.5,) * size
    message = "loss_mask must contain only 0 or 1"
    assert not plain_ints(mask, (0, 1))
    assert policy_row_violation(tokens, mask, None) == message
    with pytest.raises(ValueError, match=message):
        TokenRow(tokens, tuple(mask), probs, 1)
    with pytest.raises(ValueError, match=message):
        build_policy_rollout_data(slime_payload([0]), [["a", tokens, mask, probs, 1]], "policy_gradient")
