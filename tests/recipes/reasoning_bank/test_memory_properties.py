"""A title prefix or lost non-ASCII word must not collapse two learned strategies into one."""

import runpy
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

BANK = runpy.run_path(str(Path(__file__).resolve().parents[3] / "recipes/reasoning_bank/recipe/src/bank.py"))


# Fixes: 93617f8f5
@pytest.mark.property
@given(st.text(alphabet="abX9", min_size=1, max_size=100), st.sampled_from([("猫", "鳥"), ("红", "蓝")]))
@example("x" * 70, ("one", "two"))
def test_item_words_survive_a_shared_shortened_ascii_prefix(prefix, endings):
    """Both items must survive rendering and reading back a bank of Agent Skills."""
    titles = [f"{prefix} {word}" for word in endings]
    items = [BANK["MemoryItem"](BANK["slug_of"](name), name, "strategy", "content", "success", 1) for name in titles]
    rendered = BANK["with_skills"]({}, items)
    assert len(rendered) == len(items)
    assert sorted(item.title for item in BANK["items_of_skills"](rendered)) == sorted(titles)
    restored = BANK["items_of_skills"](rendered)
    assert BANK["with_skills"](rendered, restored) == rendered
    retained = BANK["with_skills"](rendered, restored[:1])
    assert [item.title for item in BANK["items_of_skills"](retained)] == [restored[0].title]
