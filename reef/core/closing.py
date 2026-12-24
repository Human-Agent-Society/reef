"""Closing several resources so that one failure neither skips the next close nor hides another failure."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import ParamSpec

logger = logging.getLogger(__name__)

P = ParamSpec("P")


class CloseErrors:
    """The errors of the steps that close a group of resources.

    Values: ``errors`` holds the exception of each step that failed, in the order of the steps. It is empty when no
    step failed.
    Purpose: an owner of several resources makes one for each close. It runs each step with ``attempt``, and then
    ends with ``raise_first``, or with ``log`` when it already raises another error.
    """

    def __init__(self) -> None:
        self.errors: list[BaseException] = []

    def attempt(self, step: Callable[P, object], *args: P.args, **kwargs: P.kwargs) -> bool:
        """Call ``step`` with the arguments and return whether it succeeded. Keep its exception, also a
        ``BaseException`` such as ``SystemExit``, so the caller goes on to the next step."""
        try:
            step(*args, **kwargs)
        except BaseException as exc:
            self.errors.append(exc)
            return False
        return True

    def extend(self, later: CloseErrors) -> None:
        """Add the errors of ``later``, whose steps ran after the ones of this object."""
        self.errors.extend(later.errors)

    def log(self) -> None:
        """Log each error with its traceback."""
        for error in self.errors:
            logger.error("could not close a resource: %s", type(error).__name__, exc_info=error)

    def raise_first(self) -> None:
        """Raise the first error, and log each later one with its traceback. Do nothing without an error."""
        if not self.errors:
            return
        first, *later = self.errors
        for error in later:
            logger.error("another resource did not close: %s", type(error).__name__, exc_info=error)
        raise first


def close_after_failure(close: Callable[[], object]) -> None:
    """Call ``close`` and log what it raises. A caller that already raises another error, such as a start that failed,
    uses it so that the failed close does not replace that error."""
    errors = CloseErrors()
    errors.attempt(close)
    errors.log()


__all__ = ["CloseErrors", "close_after_failure"]
