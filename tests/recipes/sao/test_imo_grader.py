"""LaTeX powers must agree in the harness and each isolated verifier."""

import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3] / "recipes/sao/examples/imo_answerbench"
GRADERS = [ROOT / "harness/grader.py", *sorted(ROOT.glob("harbor/*/tests/grade.py"))]


def load_grader(path: Path):
    spec = importlib.util.spec_from_file_location("imo_grader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
def test_latex_powers_are_not_xor(path):
    module = load_grader(path)
    assert module.answers_equal("8", "2^3")
    assert module.answers_equal("8", "2^{3}")
    assert module.answers_equal("0.25", "2^{-2}")
    assert module.answers_equal("0.125", r"\frac{1}{2^3}")
    assert not module.answers_equal("1", "2^3")


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
def test_answer_arithmetic_is_evaluated(path):
    module = load_grader(path)
    assert module._latex_to_float(r"\frac{3}{4}") == pytest.approx(0.75)
    assert module._latex_to_float(r"\sqrt{16}") == pytest.approx(4.0)
    assert module._latex_to_float(r"2\pi") == pytest.approx(6.283185307179586)
    assert module._latex_to_float("-3") == pytest.approx(-3.0)
    assert module.answers_equal(r"$\frac{1}{2}$", r"\dfrac{2}{4}")
    assert not module.answers_equal(r"$\frac{1}{2}$", r"\frac{1}{0}")


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
@pytest.mark.parametrize(
    "answer",
    [
        # A wrong value that must not be turned into the gold one by running code.
        '__import__("os").getpid() and 1',
        "().__class__.__bases__[0].__subclasses__()",
        "open('/tmp/reef-3323-grader-pwned', 'w').write('x') or 1",
        "__builtins__",
        "s[-1]",
        "[1][0]",
        "1 if 1 else 2",
        "'1'",
        "1j",
        "1//1",
        "1%1",
        "1 << 3",
    ],
)
def test_code_in_an_answer_is_not_run(path, answer):
    module = load_grader(path)
    assert module._latex_to_float(answer) is None
    assert not module.answers_equal(r"$\frac{1}{2}$", answer)
    assert not Path("/tmp/reef-3323-grader-pwned").exists()


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
def test_a_large_exponent_with_a_small_value_is_evaluated(path):
    module = load_grader(path)
    assert module.answers_equal("1", "1^100001")
    assert module.answers_equal("-1", "(-1)^100001")
    assert module.answers_equal("1", "2^60000/2^60000")


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
def test_braced_tower_of_powers_gives_no_value(path):
    module = load_grader(path)
    assert module._latex_to_float(r"9^{9^{9}}") is None


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
def test_bare_tower_of_powers_gives_no_value_promptly(path):
    program = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('imo_grader', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(module._latex_to_float(sys.argv[2]))\n"
    )
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", program, str(path), "9^9^9"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "None"
    assert time.monotonic() - started < 10.0


@pytest.mark.parametrize(
    ("task", "answer", "wrong"),
    [
        ("imo-4", "2^{u-2}", "2^{u-1}"),
        ("imo-8", r"-\frac{2023}{2024^2}", r"-\frac{2022}{2023^2}"),
        ("imo-12", r"\frac{1}{2}", r"\frac{1}{3}"),
    ],
)
def test_harbor_verifiers_accept_their_own_gold_answer(tmp_path, task, answer, wrong):
    module = load_grader(ROOT / "harbor" / task / "tests" / "grade.py")
    assert module.answers_equal(module.GOLD_ANSWER, answer)
    assert module.answers_equal(f" {module.GOLD_ANSWER} ", answer)
    assert module.answers_equal(module.GOLD_ANSWER, f"{answer}.")
    assert not module.answers_equal(module.GOLD_ANSWER, wrong)

    answer_file = tmp_path / "answer.txt"
    reward_file = tmp_path / "reward.txt"
    paths = {"/workspace/answer.txt": answer_file, "/logs/verifier/reward.txt": reward_file}
    module.Path = paths.__getitem__

    answer_file.write_text(f"The answer is \\boxed{{{answer}}}.", encoding="utf-8")
    module.main()
    assert reward_file.read_text(encoding="utf-8") == "1.0\n"

    answer_file.write_text(f"The answer is \\boxed{{{wrong}}}.", encoding="utf-8")
    module.main()
    assert reward_file.read_text(encoding="utf-8") == "0.0\n"


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
def test_small_gold_uses_relative_tolerance(path):
    module = load_grader(path)
    gold = r"$-\frac{2023}{2024^2}$"
    gold_value = -2023 / (2024**2)
    for wrong in [r"-\frac{1}{2024}", r"-\frac{2022}{2023^2}", r"-\frac{2024}{2025^2}", r"-\frac{1}{2023}"]:
        assert not module.answers_equal(gold, wrong), wrong
    assert module.answers_equal(gold, repr(gold_value * (1 + 5e-7)))
    assert not module.answers_equal(gold, repr(gold_value * (1 + 2e-6)))
    assert module.answers_equal("0", "1e-7")
    assert not module.answers_equal("0", "2e-6")
    assert module.answers_equal("-0", "1e-7")
    assert not module.answers_equal("-0", "2e-6")


@pytest.mark.parametrize("path", GRADERS, ids=lambda path: str(path.relative_to(ROOT)))
@pytest.mark.parametrize(
    "expression",
    ["1e309", "-1e309", "1e308*2", "1e309-1e309", r"\sqrt{1e309}", r"\frac{1e309}{1e309}"],
)
def test_non_finite_expressions_give_no_value(path, expression):
    module = load_grader(path)
    assert module._latex_to_float(expression) is None
    assert not module.answers_equal("0", expression)
    assert not module.answers_equal("1e308", expression)
