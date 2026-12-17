"""Serializable harness inputs for an evaluation rollout.

Timeout and token settings are validated before a worker opens any files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

from reef.core.work.harness import token_limits
from reef.protocol.base import JsonValue, require_text
from reef.protocol.message import MessageError, read_text, read_text_map

#: The variable of a tree harness's ``env`` that caps the agent's wall-clock time, in seconds.
AGENT_TIMEOUT_ENV = "REEF_AGENT_TIMEOUT_SECONDS"
#: The variable of a tree harness's ``env`` that scales the ``[agent].timeout_sec`` of each task's ``task.toml``.
AGENT_TIMEOUT_MULTIPLIER_ENV = "REEF_AGENT_TIMEOUT_MULTIPLIER"


def agent_timeout_seconds(env: Mapping[str, str]) -> float | None:
    """Return the positive finite wall-clock timeout in seconds from ``AGENT_TIMEOUT_ENV`` in ``env``, or None when
    unset. Raise ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_ENV)
    if raw is None:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_ENV} must be a positive number of seconds, not {raw!r}")
    return seconds


def agent_timeout_multiplier(env: Mapping[str, str]) -> float | None:
    """Return the positive finite factor from ``AGENT_TIMEOUT_MULTIPLIER_ENV`` in ``env``, or None when unset. Raise
    ``ValueError`` for any other value."""
    raw = env.get(AGENT_TIMEOUT_MULTIPLIER_ENV)
    if raw is None:
        return None
    try:
        factor = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}") from exc
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError(f"{AGENT_TIMEOUT_MULTIPLIER_ENV} must be a positive number, not {raw!r}")
    return factor


@dataclass(frozen=True)
class TreeHarnessSpec:
    """A harness tree that a rollout runs, read from an artifact item.

    Values: ``adapter`` is the name of an adapter, ``api`` the API dialect of the model calls, and ``files`` maps
    each path of the tree to its text. ``env`` maps the name of each variable that the agent's commands get to its
    value; its token limits, when it sets them, are positive integers (``token_limits``), and
    ``REEF_AGENT_TIMEOUT_SECONDS``, when set, is a positive finite number of seconds (``agent_timeout_seconds``), and
    ``REEF_AGENT_TIMEOUT_MULTIPLIER``, when set, a positive finite factor (``agent_timeout_multiplier``).
    Purpose: control reads it once when it accepts an evaluation, so that each rollout runs the same tree; a worker
    runs it.
    """

    adapter: str
    api: str
    files: Mapping[str, str]
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_text(self.adapter, "adapter")
        require_text(self.api, "api")
        if not isinstance(self.files, Mapping) or not all(
            isinstance(path, str) and isinstance(text, str) for path, text in self.files.items()
        ):
            raise TypeError("files is a mapping of paths to text")
        if not isinstance(self.env, Mapping) or not all(
            isinstance(name, str) and name and isinstance(value, str) for name, value in self.env.items()
        ):
            raise TypeError("env maps non-empty variable names to text")
        token_limits(self.env)
        agent_timeout_seconds(self.env)
        agent_timeout_multiplier(self.env)

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {"adapter": self.adapter, "api": self.api, "files": dict(self.files)}
        if self.env:
            value["env"] = dict(self.env)
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        """The tree harness of the JSON object that ``to_json`` gave. Raise ``MessageError`` for another value."""
        try:
            # A rollout stored before a tree harness had an env has none.
            env = read_text_map(value, "env") if "env" in value else {}
            return cls(read_text(value, "adapter"), read_text(value, "api"), read_text_map(value, "files"), env)
        except (TypeError, ValueError) as error:
            raise MessageError(f"tree: {error}") from error
