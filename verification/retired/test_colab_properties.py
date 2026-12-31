"""The original Colab example waited for every verdict even when a seed had already been published."""

from types import SimpleNamespace

from hypothesis import given
from hypothesis import strategies as st

from verification.retired.snapshot import functions


# Fixes: 1649ec3ad
@given(st.integers(0, 6), st.lists(st.booleans(), min_size=1, max_size=8), st.integers(1, 10))
def test_colab_reports_only_this_batch_and_waits_for_its_last_verdict(before, verdicts, limit):
    rows = [{"release_id": str(i), "metrics": {"published": won}} for i, won in enumerate([True] * before + verdicts)]
    tick = 0

    def sleep(_):
        nonlocal tick
        tick += 1

    tutorial = functions(
        "1649ec3ad5f36afde67da5e073b040e4e36b69e8",
        "tutorials/evolve-your-harness/run.py",
        ("_wait_for_steps",),
        time=SimpleNamespace(monotonic=lambda: tick, sleep=sleep),
        _training_rows=lambda client: rows[: before + tick + 1],
    )
    observed = tutorial._wait_for_steps(None, before, len(verdicts), limit)
    assert observed == rows[before : before + limit]
    assert tick == min(limit, len(verdicts) - 1)
