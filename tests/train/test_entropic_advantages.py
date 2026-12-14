"""TTT-Discover's adaptive-entropic advantages (``reef.train.entropic_advantages``), which the built-in ``tttd``
algorithm of each backend computes."""

from __future__ import annotations

import math

import pytest

from reef.train.entropic_advantages import adaptive_entropic_advantages


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        (
            [1.0, 2.0, 3.0, 4.0],
            [-0.9696331024169922, -0.8666980266571045, -0.338700532913208, 8.865418434143066],
        ),
        (
            [0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0],
            [
                -0.8313751220703125,
                -0.7453605532646179,
                -0.8313751220703125,
                -0.7453605532646179,
                -0.6131024360656738,
                -0.4065307378768921,
                0.47480976581573486,
                8.595550537109375,
            ],
        ),
    ],
)
def test_adaptive_entropic_advantages_match_pinned_reference(rewards, expected) -> None:
    advantages, beta = adaptive_entropic_advantages(rewards)

    # Pinned from the original float32 torch implementation; the pure-math
    # port uses float64 so values match well within this tolerance.
    assert advantages == pytest.approx(expected, rel=1e-6, abs=1e-7)
    assert math.isfinite(beta)


@pytest.mark.unit
def test_adaptive_entropic_advantages_refuse_a_group_of_two() -> None:
    # The KL of two rollouts never reaches log(2), so the winner's advantage approaches 1 / epsilon = 1e12.
    with pytest.raises(ValueError, match="at least three"):
        adaptive_entropic_advantages([1.0, 0.0])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ([1.0, 0.0, 0.0], [16.257184585763422, -0.8904540844965134, -0.8904540844965134]),
        ([1.0, 1.0, 0.0, 0.0], [2.0, 2.0, -1.0, -1.0]),
        ([1.0, 1.0, 1.0, 0.0], [0.5, 0.5, 0.5, -1.0]),
    ],
)
def test_adaptive_entropic_advantages_are_bounded_for_three_rollouts_and_ties(rewards, expected) -> None:
    advantages, _ = adaptive_entropic_advantages(rewards)

    assert advantages == pytest.approx(expected, rel=1e-9, abs=1e-9)
