"""The marks of a request tell how many of its entries a parent already has."""

from __future__ import annotations

from itertools import product

import pytest

from reef.storage.sql.data.entry_marks import entry_marks, read_entry_marks, same_entries


@pytest.mark.parametrize("start", range(4))
def test_marks_give_the_longest_equal_start(start):
    """Exhaustive for requests of up to three entries of two values, from each place where a node can begin."""

    def marks(request: tuple[int, ...]) -> list[str]:
        return [f"{'-'.join(map(str, request[:end])):.<22}" for end in range(len(request) + 1)]

    requests = [request for length in range(4) for request in product((0, 1), repeat=length)]
    for request, above in product(requests, requests):
        if start > len(above):
            continue
        for limit in range(min(len(request), len(above)) + 1):
            equal = next(
                (end for end in range(limit, -1, -1) if request[:end] == above[:end]),
            )
            stored = read_entry_marks(entry_marks(marks(above), start))
            expected = equal if equal >= start else None
            assert same_entries(marks(request), stored, start, limit) == expected
