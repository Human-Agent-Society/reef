"""GEPA model outputs and the AIME recipe's verifier."""

import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3] / "recipes/gepa"
extract_new_text = runpy.run_path(str(ROOT / "recipe/src/reflection.py"))["extract_new_text"]
reward_of = runpy.run_path(str(ROOT / "examples/aime/task/tests/verify.py"))["reward_of"]


# Fixes: 0db9c83ab
@given(st.text(), st.text(alphabet="ABCdef456. \n", min_size=1))
def test_reflection_discards_fenced_drafts_before_the_last_thinking_tag(draft, final):
    """Only the final fenced answer is a candidate instruction."""
    reply = f"<think>\n```\n{draft}\n```\n</think>\n```md\n{final}\n```"
    assert extract_new_text(reply) == final.strip()


# Fixes: 9f713dbcd, cfea7644e
@given(st.integers(0, 999), st.integers(0, 8), st.booleans(), st.sampled_from([None, 0, 1, -9]))
@example(33, 2, False, 0)
@example(33, 1, True, 0)
@example(42, 0, True, None)
def test_aime_grades_the_last_integer_only_after_a_clean_exit(answer, padding, correct, exit_code):
    """Leading zeros and punctuation do not count. A later wrong answer overrides an earlier right one."""
    submitted = answer if correct else 10 * answer + 5
    reply = f"### {answer}\nRevising... ### {'0' * padding}{submitted}."
    with TemporaryDirectory() as directory:
        logs = Path(directory)
        (logs / "trajectory.json").write_text(json.dumps({"steps": [{"source": "agent", "message": reply}]}))
        (logs / "command.json").write_text(json.dumps({"exit_code": exit_code}))
        assert reward_of(logs, f"### {answer:03}") == int(correct and exit_code == 0)
