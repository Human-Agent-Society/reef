"""Unit tests for the student persona preference checks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


@pytest.mark.unit
def test_student_accepts_plain_prose_with_steps() -> None:
    assert STUDENT.prefers(CLEAN_REPLY)
    assert student_style_violations(CLEAN_REPLY) == []
    assert student_violations(CLEAN_REPLY) == []


@pytest.mark.unit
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


@pytest.mark.unit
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
def test_student_flags_ai_style_markers(reply: str) -> None:
    assert not STUDENT.prefers(reply)
    assert student_style_violations(reply)


@pytest.mark.unit
def test_student_does_not_flag_inline_math_or_asterisk_multiplication() -> None:
    reply = "we do 3 * 4 which is 12, then 12 + 5 makes 17, so 17 is the answer"
    assert STUDENT.prefers(reply)


@pytest.mark.unit
def test_student_counts_money_and_unit_arithmetic_as_shown_work() -> None:
    """GSM8K work is full of $ and units; the shown-work rule must see through
    them (a money-laden solution once counted as no work at all, putting
    reward 1.0 out of reach for a whole class of tasks)."""
    reply = (
        "The original price per balloon is $900 divided by 20 which is $45. "
        "After the increase each one costs $45 plus $20, so $65. "
        "Filling 170 balloons means 170 times $65, and that comes to $11,050."
    )
    assert STUDENT.prefers(reply)
    assert student_violations(reply) == []
