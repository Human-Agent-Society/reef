"""Cross-check the IMO harness and each independently shipped verifier."""

import runpy
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[3] / "recipes/sao/examples/imo_answerbench"
GRADERS = [ROOT / "harness/grader.py", *sorted(ROOT.glob("harbor/*/tests/grade.py"))]


CHECKS = {path: runpy.run_path(str(path))["answers_equal"] for path in GRADERS}


# Fixes: 6fe1d5800, c58d4a3d2
@pytest.mark.unit
@given(st.integers(2, 10), st.integers(-4, 5), st.integers(1, 20))
@example(2, 3, 1)
def test_imo_graders_agree_on_nested_latex_arithmetic(base, exponent, divisor):
    """A braced power in a fraction should grade like ordinary integer exponentiation and division."""
    predicted = rf"\frac{{{base}^{{{exponent}}}}}{{{divisor}}}"
    expected = base**exponent / divisor
    for grader, answers_equal in CHECKS.items():
        assert answers_equal(str(expected), predicted), grader
        assert not answers_equal(str(expected + 1), predicted), grader
