"""The errors of the steps that close a group of resources."""

from __future__ import annotations

import logging
from itertools import product

import pytest

from reef.core.closing import CloseErrors

pytestmark = pytest.mark.property


@pytest.mark.parametrize("raise_first", [True, False])
def test_combining_closers_preserves_attempt_order_and_every_failure(caplog, raise_first):
    resources = ("workers", "engine", "store", "queue")
    for failed in product((False, True), repeat=len(resources)):
        caplog.clear()
        closed, failures = [], []
        early, late = CloseErrors(), CloseErrors()

        def close(closed, name, *, error):
            closed.append(name)
            if error is not None:
                raise error

        for i, (name, fails) in enumerate(zip(resources, failed, strict=True)):
            group = early if i < 2 else late
            error = (SystemExit if i == 1 else OSError)(name) if fails else None
            if error is not None:
                failures.append(error)
            assert group.attempt(close, closed, name, error=error) is not fails
        early.extend(late)
        assert tuple(closed) == resources
        assert early.errors == failures
        with caplog.at_level(logging.ERROR, logger="reef.core.closing"):
            if raise_first and failures:
                with pytest.raises(type(failures[0])) as raised:
                    early.raise_first()
                assert raised.value is failures[0]
            elif raise_first:
                early.raise_first()
            else:
                early.log()
        expected = failures[1:] if raise_first else failures
        assert [record.exc_info[1] for record in caplog.records] == expected, failed
