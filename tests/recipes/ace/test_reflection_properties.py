"""ACE should never select a draft answer from reasoning."""

import json
import runpy
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

SOURCE = Path(__file__).resolve().parents[3] / "recipes/ace/recipe/src"


@pytest.fixture(scope="module")
def json_object():
    siblings = ("models", "playbook", "runs")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(SOURCE))
        for name in siblings:
            patch.delitem(sys.modules, name, raising=False)
        try:
            return runpy.run_path(str(SOURCE / "algorithm.py"))["json_object"]
        finally:
            for name in siblings:
                sys.modules.pop(name, None)


# Fixes: 0db9c83ab
@pytest.mark.property
@given(key=st.sampled_from(["key_insight", "operations"]), draft=st.text(), final=st.integers())
def test_ace_discards_all_objects_before_the_last_thinking_tag(json_object, key, draft, final):
    """A draft with the requested key never wins over the actual answer."""
    old = json.dumps({key: draft})
    prefix = f"<think>{old}</think><think>{old}</think>"
    assert json_object(prefix, key) is None
    assert json_object(prefix + json.dumps({key: final}), key) == {key: final}
    unrelated = json.dumps({"other": final})
    assert json_object(prefix + unrelated, key) is None
    first = {key: [final, {"nested": str(final)}]}
    assert json_object(prefix + unrelated + json.dumps(first) + json.dumps({key: final}), key) == first
