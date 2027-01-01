"""Cross-check the IMO harness and each independently shipped verifier."""

import runpy
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[3] / "recipes/sao/examples/imo_answerbench"
GRADERS = [ROOT / "harness/grader.py", *sorted(ROOT.glob("harbor/*/tests/grade.py"))]


LOADED = {path: runpy.run_path(str(path)) for path in GRADERS}
CHECKS = {path: namespace["answers_equal"] for path, namespace in LOADED.items()}
LATEX_TO_FLOAT = {path: namespace["_latex_to_float"] for path, namespace in LOADED.items()}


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


@pytest.mark.unit
@given(
    exponent=st.integers(309, 500),
    sign=st.sampled_from(["", "-"]),
    operation=st.sampled_from(["literal", "double", "cancel", "sqrt", "ratio"]),
)
@example(309, "", "literal")
@example(309, "-", "literal")
@example(309, "", "double")
@example(309, "", "cancel")
@example(309, "", "sqrt")
def test_imo_graders_reject_non_finite_float_expressions(exponent, sign, operation):
    """Overflowing arithmetic produces None rather than inf, -inf, or nan in every IMO grader copy."""
    term = f"{sign}1e{exponent}"
    if operation == "literal":
        expression = term
    elif operation == "double":
        expression = f"{sign}1e308*2"
    elif operation == "cancel":
        expression = f"{term}-({term})"
    elif operation == "sqrt":
        expression = rf"\sqrt{{1e{exponent}}}"
    else:
        expression = rf"\frac{{1e{exponent}}}{{1e{exponent}}}"
    for grader in GRADERS:
        assert LATEX_TO_FLOAT[grader](expression) is None, (grader, expression)
        assert not CHECKS[grader]("0", expression), (grader, expression)
