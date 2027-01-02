"""Harbor verifier for IMO problem_idx 8 (gold: $-\\frac{2023}{2024^2}$).

Extracts \\boxed{} from /workspace/answer.txt and checks it against the gold
answer with the same strict equivalence checker the math-eval harness uses
(recipes/sao/examples/imo_answerbench/math_eval/eval.py). Binary reward: 1.0 correct, 0.0 wrong.
"""

import ast
import math
import re
from pathlib import Path

GOLD_ANSWER = r"$-\frac{2023}{2024^2}$"
MAX_POWER_BITS = 100_000
#: A number as a reply writes it: a sign, groups of thousands, decimals or a fraction. A full stop can end its sentence.
INTEGER = r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)"
NUMBER = re.compile(rf"(?<![\d.])(?:(?<![\w)}}\]])[-\u2212])?{INTEGER}(?:\.\d+|/{INTEGER})?(?!\d|\.\d)")
#: A number that starts a line as the number of a list item does.
LIST_MARKER = re.compile(r"^[ \t]*(\d{1,3})\.[ \t]+(?=\S)", re.MULTILINE)
#: A LaTeX relation or arrow: a minus sign after it starts a number, while one after a symbol such as \pi subtracts.
RELATION = re.compile(
    r"\\(?:approx|cong|equiv|geq?|geqslant|gets|iff|implies|leq?|leqslant|neq?|sim|simeq|to|[lL]eftarrow|[rR]ightarrow)(?![a-zA-Z])"
)


def without_list_numbers(text: str) -> str:
    """``text`` without the numbers of list items, which are no answers: an item has a neighbor in the list."""
    numbers = {int(marker[1]) for marker in LIST_MARKER.finditer(text)}
    return LIST_MARKER.sub(
        lambda marker: "" if numbers & {int(marker[1]) - 1, int(marker[1]) + 1} else marker.group(), text
    )


def arithmetic_value(node):
    """Value of numbers, + - * / **, P (pi) and s() (square root); ValueError for anything else."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id == "P":
        return 3.141592653589793
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = arithmetic_value(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    is_root = isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "s"
    if is_root and len(node.args) == 1 and not node.keywords:
        return arithmetic_value(node.args[0]) ** 0.5
    if isinstance(node, ast.BinOp):
        left, right = arithmetic_value(node.left), arithmetic_value(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            # A base of n bits gives at least (n - 1) * right bits, so 0, 1 and -1 have a value for every exponent.
            is_integer = isinstance(left, int) and isinstance(right, int)
            if is_integer and (left.bit_length() - 1) * abs(right) > MAX_POWER_BITS:
                raise ValueError("a power too large to compute")
            return left**right
    raise ValueError("not an arithmetic expression")


def _latex_to_float(expression):
    text = expression.strip().strip("$").replace(" ", "").replace("\\left", "").replace("\\right", "")
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("\\!", "").replace("\\,", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\pi", "P")
    text = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", text).replace("^", "**")
    for _ in range(20):
        new = re.sub(r"\\sqrt\{([^{}]*)\}", r"s(\1)", text)
        new = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", new)
        if new == text:
            break
        text = new
    if "\\" in text or "{" in text or "}" in text:
        return None
    for _ in range(4):
        text = re.sub(r"([\dP)])\s*([Ps(])", r"\1*\2", text)
    try:
        value = arithmetic_value(ast.parse(text, mode="eval").body)
        result = float(value)
        return result if math.isfinite(result) else None
    except Exception:
        return None


def answers_equal(gold, predicted):
    if predicted is None:
        return False
    gold_text = str(gold).strip().strip("$").rstrip(".").replace(" ", "")
    predicted_text = predicted.strip().strip("$").rstrip(".").replace(" ", "")
    if predicted_text == gold_text:
        return True
    gold_value = _latex_to_float(gold_text)
    predicted_value = _latex_to_float(predicted_text)
    if gold_value is None or predicted_value is None:
        return False
    if gold_value == 0:
        return abs(predicted_value) <= 1e-6
    return abs(predicted_value - gold_value) <= 1e-6 * abs(gold_value)


def extract_answer(text):
    starts = [m.end() for m in re.finditer(r"\\boxed\{", text)]
    for start in reversed(starts):
        depth, i = 1, start
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            candidate = text[start : i - 1].strip()
            if candidate:
                return candidate
    prose = RELATION.sub(r"\g<0> ", without_list_numbers(text))
    numbers = [found.group() for found in NUMBER.finditer(prose) if found.end() > len(prose) - 400]
    return numbers[-1].replace(",", "").replace("\u2212", "-") if numbers else None


def main():
    reward_path = Path("/logs/verifier/reward.txt")
    reward_path.parent.mkdir(parents=True, exist_ok=True)

    answer_file = Path("/workspace/answer.txt")
    if not answer_file.exists():
        reward_path.write_text("0.0\n")
        return

    text = answer_file.read_text(encoding="utf-8")
    predicted = extract_answer(text)
    if predicted is not None and answers_equal(GOLD_ANSWER, predicted):
        reward_path.write_text("1.0\n")
    else:
        reward_path.write_text("0.0\n")


if __name__ == "__main__":
    main()
