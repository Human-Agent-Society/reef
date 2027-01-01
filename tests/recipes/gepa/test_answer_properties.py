"""GEPA model outputs and the AIME recipe's verifier."""

import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

pytestmark = pytest.mark.property
ROOT = Path(__file__).resolve().parents[3] / "recipes/gepa"
extract_new_text = runpy.run_path(str(ROOT / "recipe/src/reflection.py"))["extract_new_text"]
reward_of = runpy.run_path(str(ROOT / "examples/aime/task/tests/verify.py"))["reward_of"]


# Fixes: 0db9c83ab
@given(st.text(), st.text(alphabet="ABCdef456. \n", min_size=1))
def test_reflection_discards_fenced_drafts_before_the_last_thinking_tag(draft, final):
    """Only the final fenced answer is a candidate instruction."""
    reply = f"<think>\n```\n{draft}\n```\n</think>\n```md\n{final}\n```"
    assert extract_new_text(reply) == final.strip()
    assert extract_new_text(f"<think>{draft}</think>{reply}") == final.strip()
    assert extract_new_text(f"<think>{draft}</think>{final}") == final.strip()


# Fixes: 9f713dbcd, cfea7644e
@given(st.integers(0, 999), st.integers(0, 8), st.booleans(), st.one_of(st.just(0), st.none(), st.integers(-128, 127)))
@example(0, 0, True, 0)
@example(33, 2, False, 0)
@example(33, 1, True, 0)
@example(42, 0, True, None)
def test_aime_grades_the_last_integer_only_after_a_clean_exit(answer, padding, correct, exit_code):
    """Leading zeros and punctuation do not count. A later wrong answer overrides an earlier right one."""
    token = f"{'0' * padding}{answer if correct else 10 * answer + 5}"
    expected = f"### {answer:03}"
    with TemporaryDirectory() as directory:
        logs = Path(directory)

        def grade(reply):
            (logs / "trajectory.json").write_text(json.dumps({"steps": [{"source": "agent", "message": reply}]}))
            return reward_of(logs, expected)

        assert grade(expected) == 0  # no command result
        (logs / "command.json").write_text(json.dumps({"exit_code": exit_code}))
        assert grade(f"### {answer}\nRevising... ### {token}.") == int(correct and exit_code == 0)
        if exit_code == 0:
            # Empty markers are ignored, a non-integer after a marker supersedes a prior answer.
            assert grade(f"###\n**#### {token}**\n###") == int(correct)
            assert grade(f"### {answer}### {token} is the answer") == int(correct)
            assert grade(f"### {answer} ### done") == 0
            assert grade(f"The answer is {answer}") == 0
            for suffix in (".5", "/20"):
                assert grade(f"### {answer}{suffix}") == 0
