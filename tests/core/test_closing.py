"""The errors of the steps that close a group of resources."""

from __future__ import annotations

import logging

import pytest

from reef.core.closing import CloseErrors

pytestmark = pytest.mark.unit


def test_every_step_runs_and_the_first_error_is_raised_with_the_others_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    closed: list[str] = []

    def close(name: str, *, error: BaseException | None = None) -> None:
        closed.append(name)
        if error is not None:
            raise error

    first, second = SystemExit("stopped"), OSError("the disk is gone")
    errors = CloseErrors()
    assert errors.attempt(close, "workers")
    assert not errors.attempt(close, "engine", error=first)
    later = CloseErrors()
    assert not later.attempt(close, "store", error=second)
    errors.extend(later)
    assert errors.attempt(close, "queue")
    assert closed == ["workers", "engine", "store", "queue"]
    with caplog.at_level(logging.ERROR, logger="reef.core.closing"), pytest.raises(SystemExit) as raised:
        errors.raise_first()
    assert raised.value is first
    [record] = caplog.records
    assert record.exc_info is not None and record.exc_info[1] is second


def test_without_an_error_nothing_is_raised_or_logged(caplog: pytest.LogCaptureFixture) -> None:
    errors = CloseErrors()
    errors.attempt(list)
    errors.raise_first()
    errors.log()
    assert not caplog.records


def test_log_reports_each_error_and_raises_none(caplog: pytest.LogCaptureFixture) -> None:
    errors = CloseErrors()
    failures = [RuntimeError("first"), RuntimeError("second")]
    for failure in failures:

        def fail(error: RuntimeError = failure) -> None:
            raise error

        errors.attempt(fail)
    errors.log()
    assert [record.exc_info[1] for record in caplog.records if record.exc_info] == failures
