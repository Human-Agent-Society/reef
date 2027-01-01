"""The OpenClaw-RL student and judge agree on numeric answer boundaries."""

import runpy
import sys
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

SOURCE = Path(__file__).resolve().parents[3] / "recipes/openclawrl/examples/openclawrl/user_sim"


@pytest.fixture(scope="module")
def judge():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(SOURCE))
        patch.delitem(sys.modules, "personas", raising=False)
        try:
            return runpy.run_path(str(SOURCE / "student_server.py"))
        finally:
            sys.modules.pop("personas", None)


# Fixes: dbfd97517
@pytest.mark.property
@given(value=st.integers(0, 10**9), places=st.integers(0, 8))
@example(value=42, places=2)
@example(value=9, places=0)
def test_numeric_answers_tolerate_zero_decimals_and_terminal_punctuation(judge, value, places):
    """A full stop is punctuation. A digit or nonzero decimal extension changes the number."""
    rendered = f"{value:,}"
    suffix = "." + "0" * places if places else ""
    for matches in (judge["answer_present"], judge["reply_dictates_solution"]):
        assert matches(f"It is {rendered}{suffix}.", str(value))
        assert not matches(f"It is {rendered}5.", str(value))
        assert not matches(f"It is {rendered}.01.", str(value))
        assert matches(f"It is {value}{suffix}.", rendered)
        assert not matches(f"It is 1{rendered}{suffix}.", str(value))
        assert not matches(f"It is 0.{value}5.", str(value))
