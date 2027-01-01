"""Parse only the final Meta-Harness proposal."""

import json
import runpy
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

SOURCE = Path(__file__).resolve().parents[3] / "recipes/meta_harness/recipe/src/proposal.py"
parse_proposal = runpy.run_path(str(SOURCE))["parse_proposal"]


# Fixes: 0db9c83ab
@pytest.mark.property
@given(st.text(), st.text(alphabet="abc\n{}[]", max_size=100))
def test_reasoning_may_contain_an_entire_earlier_proposal(draft, answer):
    """Braces inside a discarded draft must not become part of the final object."""
    old = json.dumps({"parent_id": "old", "files": {"text": draft}})
    final = {"parent_id": "new", "files": {"text": answer}, "hypothesis": "", "changes": ""}
    assert parse_proposal(f"<think>{old}</think>\n{json.dumps(final)}") == final
    with pytest.raises(ValueError, match="no JSON object"):
        parse_proposal(f"<think>{old}</think>no proposal")
    with pytest.raises(ValueError, match="unknown fields"):
        parse_proposal(f"<think>{old}</think>" + json.dumps({**final, "other": answer}))
