"""Reproduce the batched task lookup superseded by per-rollout resolution in 4ce043051."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions

REVISION = "46f5337241dddbda2e7445093adf775ad63e42cf"


# Fixes: 46f533724
@settings(max_examples=20, deadline=None)
@given(st.integers(2, 16), st.integers(1, 6), st.booleans())
@example(8, 3, True)
def test_different_task_directories_download_concurrently_in_item_order(count, batch_size, reverse):
    # The first two downloads can finish only if the executor admits both concurrently.
    gate = Barrier(2)
    requested = []

    def read_many(owner, names):
        assert owner == "o" and len(names) <= batch_size
        requested.extend(names)
        return [
            SimpleNamespace(
                sequence=i, scenarios=("other",) if i == 0 else ("s",), kind="trajectory" if i == 1 else "task"
            )
            for i in map(int, names)
        ]

    def path(item):
        if item.sequence in (2, 3):
            gate.wait(timeout=5)
        return Path(str(item.sequence))

    code = functions(
        REVISION,
        "reef/storage/samples.py",
        ("SampleStore",),
        dataclass=dataclass,
        ThreadPoolExecutor=ThreadPoolExecutor,
        batched=batched,
        MAX_QUERY_LIMIT=batch_size,
        TASK_PATH_READERS=8,
    )
    store = code.SampleStore(SimpleNamespace(task_path=path, read_many=read_many), "o", "s", None)
    ids = list(map(str, range(count + 2)))
    if reverse:
        ids.reverse()
    assert store.task_paths([*ids, *ids]) == tuple(Path(str(i)) for i in range(2, count + 2))
    assert requested == ids
