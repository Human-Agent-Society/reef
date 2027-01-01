"""Student persona preferences when shown work and presentation vary independently."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from recipes.openclawrl.examples.openclawrl.user_sim.personas import (
    STUDENT,
    student_style_violations,
    student_violations,
)

CLEAN_REPLY = """Sure, here is the working.

First we figure out how many apples are left after lunch, that's 15 minus 6
which gives 9. Then the 3 rotten ones go away too, leaving 9 minus 3 equals 6.
So the answer is 6 apples.
"""


@pytest.mark.property
@given(left=st.integers(1, 999), right=st.integers(1, 999))
def test_student_needs_two_steps_even_with_currency_units_or_inline_math(left, right) -> None:
    # Missing work and style are independent. A single calculation is still insufficient.
    for first in ("3 * 4", "$900 divided by 20", "150 meters times $194", "15 minus 6", f"{left} minus {right}"):
        assert student_violations(first) == ["no-shown-work"], first
        for second in ("12 + 5", "$45 plus $20", "170 times $65", "9 minus 3", f"{right} + {left}"):
            reply = f"First we do {first}. Then we do {second}."
            assert STUDENT.prefers(reply), reply
            assert student_violations(reply) == []


@pytest.mark.property
@pytest.mark.parametrize(
    "reply",
    [
        "42",
        "The answer is 42.",
        "Reading homework. Ready to help.",
        "Sure, give me a second and I will work through it.",
    ],
)
def test_student_flags_contentless_replies_as_no_shown_work(reply: str) -> None:
    # Style-clean but workless replies must not satisfy the criterion.
    assert student_style_violations(reply) == []
    assert student_violations(reply) == ["no-shown-work"]
    assert not STUDENT.prefers(reply)
    for complete in (f"{reply}\n{CLEAN_REPLY}", f"{CLEAN_REPLY}\n{reply}"):
        assert STUDENT.prefers(complete)


@pytest.mark.property
@pytest.mark.parametrize(
    "reply",
    [
        "The answer is **42** because of the following.",
        "# Solution\nwe add the numbers",
        "Steps:\n1. add\n2. subtract",
        "Here you go:\n- first item\n- second item",
        "So we get \\boxed{42}.",
        "Final answer: 42",
        "| a | b |\n|---|---|",
    ],
)
def test_student_rejects_style_markers_even_after_complete_work(reply: str) -> None:
    assert STUDENT.prefers(CLEAN_REPLY)
    assert student_style_violations(CLEAN_REPLY) == []
    for marked in (f"{CLEAN_REPLY}\n{reply}", f"{reply}\n{CLEAN_REPLY}"):
        assert student_style_violations(marked)
        assert "no-shown-work" not in student_violations(marked)
        assert not STUDENT.prefers(marked)
