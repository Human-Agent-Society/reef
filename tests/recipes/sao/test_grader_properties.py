"""Cross-check the IMO harness and each independently shipped verifier."""

import runpy
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[3] / "recipes/sao/examples/imo_answerbench"
GRADERS = [ROOT / "harness/grader.py", *sorted(ROOT.glob("harbor/*/tests/grade.py"))]


LOADED = {path: runpy.run_path(str(path)) for path in GRADERS}
CHECKS = {path: namespace["answers_equal"] for path, namespace in LOADED.items()}
EXTRACTORS = {path: namespace["extract_answer"] for path, namespace in LOADED.items()}
LATEX_TO_FLOAT = {path: namespace["_latex_to_float"] for path, namespace in LOADED.items()}


# Fixes: 6fe1d5800, c58d4a3d2
@pytest.mark.property
@given(st.integers(2, 10), st.integers(-4, 5), st.integers(1, 20))
@example(2, 3, 1)
@example(2, -2, 1)
@example(3, 1, 4)
def test_imo_graders_agree_on_nested_latex_arithmetic(base, exponent, divisor):
    """A braced power in a fraction should grade like ordinary integer exponentiation and division."""
    predicted = rf"\frac{{{base}^{{{exponent}}}}}{{{divisor}}}"
    expected = base**exponent / divisor
    for grader, answers_equal in CHECKS.items():
        assert answers_equal(str(expected), predicted), grader
        assert not answers_equal(str(expected + 1), predicted), grader
        assert answers_equal(str(base**exponent), f"{base}^{exponent}"), grader
        assert answers_equal(str(base**exponent), f"{base}^{{{exponent}}}"), grader
        if exponent > 0:
            assert answers_equal(str(1 / base**exponent), rf"\frac{{1}}{{{base}^{exponent}}}"), grader
        assert not answers_equal(str(base**exponent + 1), f"{base}^{exponent}"), grader


@pytest.mark.property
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
@example(309, "", "ratio")
def test_imo_graders_reject_non_finite_float_expressions(exponent, sign, operation):
    """Overflowing arithmetic produces None rather than inf, -inf, or nan in every IMO grader copy."""
    term = f"{sign}1e{exponent}"
    if operation == "literal":
        expression = term
    elif operation == "double":
        expression = f"{sign}1e308*2"
    elif operation == "cancel":
        expression = f"{term}-{term}" if not sign else f"{term}-({term})"
    elif operation == "sqrt":
        expression = rf"\sqrt{{1e{exponent}}}"
    else:
        expression = rf"\frac{{1e{exponent}}}{{1e{exponent}}}"
    for grader in GRADERS:
        assert LATEX_TO_FLOAT[grader](expression) is None, (grader, expression)
        assert not CHECKS[grader]("0", expression), (grader, expression)
        assert not CHECKS[grader]("1e308", expression), (grader, expression)


@pytest.mark.property
@given(
    value=st.integers(-10_000_000, 10_000_000),
    written=st.sampled_from(["{}", "{:,}", "{}.25", "{:,}.5", "{}/7", "{:,}/1,000"]),
    minus=st.sampled_from(["-", "\N{MINUS SIGN}"]),
    before=st.sampled_from(
        [
            "",
            "Case 2 is empty. The answer is ",
            "In 2024 cases, x = ",
            "1. Take 3.\n2. So it is ",
            "(",
            r"Therefore $x\approx",
            r"$x\le",
        ]
    ),
    after=st.sampled_from(["", ".", ".\n", ". QED", ", as claimed", ")", "$.", "\n1. Case one.\n2. This ends case"]),
)
@example(7, "{}", "-", "Case 2 is empty. The answer is ", ".")
@example(-7, "{}", "-", "", "")
@example(1000, "{:,}", "-", "", "")
@example(7, "{}/7", "-", "", "")
@example(5, "{}", "-", "We have 3 cases. The total is\n", ". QED")
@example(500, "{:,}/1,000", "-", "It is ", ".")
@example(-7, "{}.25", "-", r"Therefore $x\approx", "$.")
@example(7, "{}", "-", "", "\n1. Case one.\n2. This ends case")
def test_imo_graders_read_the_whole_last_number_of_a_reply_without_a_box(
    value: int, written: str, minus: str, before: str, after: str
) -> None:
    number = written.format(value)
    reply = before + number.replace("-", minus) + after
    for grader, extract in EXTRACTORS.items():
        answer = extract(reply)
        assert answer is not None and Fraction(answer) == Fraction(number.replace(",", "")), (grader, reply)
        assert CHECKS[grader](number.replace(",", ""), answer), grader
        assert extract(rf"{reply} \boxed{{5}} or 6.") == "5", grader


@pytest.mark.property
@given(st.integers(0, 10_000), st.sampled_from([r"\pi", r"\alpha", "x", "3", r"\sqrt{2}", "(n+1)"]))
def test_imo_graders_read_a_subtracted_number_without_its_sign(value: int, left: str) -> None:
    for grader, extract in EXTRACTORS.items():
        assert extract(f"The bound is ${left}-{value}$.") == str(value), grader


@pytest.mark.property
@given(st.integers(-10_000, 10_000), st.integers(0, 420))
@example(-5, 392)
def test_imo_graders_never_read_a_part_of_a_number_far_from_the_end(value: int, padding: int) -> None:
    for grader, extract in EXTRACTORS.items():
        assert extract(rf"It is {value}.25 \le" + " " * padding) in {f"{value}.25", None}, grader
