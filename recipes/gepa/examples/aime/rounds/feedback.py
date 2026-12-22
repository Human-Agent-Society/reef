"""The feedback of GEPA's AIME quickstart, from the files of the tasks that ``tasks.py`` writes.

Copy it over ``src/feedback.py`` in a copy of the recipe directory. The wording is that of upstream's
``ContainsAnswerEvaluator`` (GEPA 0.1.2, MIT license, copyright Lakshya A Agrawal and the GEPA contributors), as in
``harness/aime.py``.
"""

from example import Example


def feedback(example: Example) -> str:
    """Whether the reply holds the answer, the answer, and the solution when the reply does not hold it."""
    answer = (example.directory / "tests" / "answer.txt").read_text(encoding="utf-8")
    if example.score >= 1.0:
        return f"The generated response is correct. The response include the correct answer '{answer}'"
    text = (
        f"The generated response is incorrect. The correct answer is '{answer}'. "
        "Ensure that the correct answer is included in the response exactly as it is."
    )
    solution = example.directory / "solution" / "solution.md"
    if solution.is_file():
        text += (
            " Here is some additional context that might be helpful:\n"
            f"solution: {solution.read_text(encoding='utf-8')}"
        )
    return text
