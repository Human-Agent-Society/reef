"""Checks of the root snapshot that a training backend starts a scenario from."""

from __future__ import annotations

from collections.abc import Callable

from reef.train.component import ScenarioRoot


def refusal(check: Callable[[ScenarioRoot], object], root: ScenarioRoot) -> str | None:
    """The message with which ``check`` refuses ``root``, or None when it accepts it."""
    try:
        check(root)
    except ValueError as exc:
        return str(exc)
    return None
