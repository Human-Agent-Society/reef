"""The PUCT archive keeps the ancestors of each state, also those that it no longer keeps."""

from __future__ import annotations

import json
from itertools import combinations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from recipes.tttd.examples.tttd.harness.search import PUCTArchive


@pytest.mark.property
@given(
    st.lists(
        st.tuples(st.integers(0, 30), st.lists(st.integers(1, 20), max_size=4), st.integers(0, 2)),
        min_size=1,
        max_size=12,
    ),
    st.sampled_from([4, 1000]),
)
@example([(0, [10, 9], 0), (1, [50], 0), (0, [20, 19], 0), (1, [51], 0)], 1000)
def test_each_rollout_visits_every_ancestor_and_no_two_selected_states_are_related(
    expansions: list[tuple[int, list[int], int]], max_size: int
) -> None:
    """A model keeps the whole tree. The archive drops states from it: all but the best two children of a parent, and
    the worst ones above its size."""
    archive = PUCTArchive(max_size=max_size)
    seeds = [archive.add_seed("", 0.0).candidate_id for _ in range(2)]
    ancestors: dict[str, set[str]] = {seed: set() for seed in seeds}
    visits = dict.fromkeys(seeds, 0)
    for number, (choice, values, failed) in enumerate(expansions):
        kept = archive.candidates
        # The highest state comes first after the two seeds, so a small number often continues a line.
        order = [*kept[:1], *sorted(kept[1:], key=lambda item: -item.value)]
        parent = order[choice % len(order)].candidate_id
        children = [(f"{number}-{at}", float(value), float(value)) for at, value in enumerate(values)]
        for child in archive.record_expansion(parent, children, failed_rollouts=failed):
            ancestors[child.candidate_id] = {parent, *ancestors[parent]}
            visits[child.candidate_id] = 0
        for visited in (parent, *ancestors[parent]):
            visits[visited] += len(values) + failed

        restored = PUCTArchive()
        restored.load_state_dict(json.loads(json.dumps(archive.state_dict())))
        assert restored.candidates == archive.candidates
        archive = restored
        for item in archive.candidates:
            assert item.visits == visits[item.candidate_id]
        selected = [item.candidate_id for item in archive.select(8)]
        for first, second in combinations(selected, 2):
            assert first not in ancestors[second] and second not in ancestors[first]


def test_a_snapshot_that_names_only_parents_restores_the_line_of_each_state():
    archive = PUCTArchive()
    seed = archive.add_seed("", 0.0)
    (child,) = archive.record_expansion(seed.candidate_id, [("child", 1.0, 1.0)])
    (grandchild,) = archive.record_expansion(child.candidate_id, [("grandchild", 2.0, 2.0)])
    older = archive.state_dict()
    for row in older["candidates"]:
        above = row.pop("ancestors")
        row["parent_id"] = above[0] if above else None
        row["children"] = []
    restored = PUCTArchive()
    restored.load_state_dict(older)
    assert restored.candidates == archive.candidates
    assert restored.candidates[-1].ancestors == (child.candidate_id, seed.candidate_id)
    older["candidates"][0]["parent_id"] = grandchild.candidate_id
    with pytest.raises(ValueError, match="invalid PUCT archive candidate snapshot"):
        PUCTArchive().load_state_dict(older)
