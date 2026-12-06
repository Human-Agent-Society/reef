"""Samples: which turn a main turn follows, when its messages do not say so.

Reef links each call to the call that its messages continue, or that the client names in ``x-reef-parent``
(``reef.core.trajectory.index``). A harness that rewrites its transcript, such as a Hermes one-shot turn, gives neither;
it can stamp ``x-reef-tag-session``, one value for each conversation, and :class:`SessionTags` follows its turns in
arrival order.

:class:`Stats` is how correlation reports on itself. Correlation fails silently by construction (a turn that never
gets its next state is simply never judged), so the counters are the only way the outside can tell "no turn ever
bound" from "nothing has arrived yet".
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.trajectory.rendering import flatten_content

logger = logging.getLogger(__name__)

#: Ceiling on live tagged sessions, so a client whose tags are not stable cannot grow the table with the request
#: rate for a whole TTL.
DEFAULT_MAX_SESSIONS = 4096


def message_key(message: Mapping[str, Any]) -> tuple[Any, ...]:
    """One message's matching identity: role, text, (name, arguments) calls.

    Deliberately ignores tool-call ids and content formatting a client may
    rewrite between turns; non-text content parts are invisible (matching is
    text-only).
    """
    calls = tuple(
        (
            str((call.get("function") or {}).get("name", "")),
            str((call.get("function") or {}).get("arguments", "")),
        )
        for call in message.get("tool_calls") or []
        if isinstance(call, Mapping)
    )
    return (str(message.get("role", "")), flatten_content(message.get("content")), calls)


def request_key(messages: Sequence[Any]) -> tuple[tuple[Any, ...], ...]:
    return tuple(message_key(message) for message in messages if isinstance(message, Mapping))


@dataclass(frozen=True)
class Stats:
    """Cumulative correlation counters, for diagnosing a run from outside.

    ``tagged`` and ``untagged`` count the main turns with and without an ``x-reef-tag-session`` tag. ``bound`` counts
    the turns that got their next state, and so went to the judge. ``dropped_unbound`` counts the turns that ended
    without one: a few are normal (a conversation's last turn), many against few ``bound`` means correlation is not
    working. ``evicted`` counts the sessions that the tag table dropped at its ceiling.
    """

    tagged: int = 0
    untagged: int = 0
    bound: int = 0
    dropped_unbound: int = 0
    evicted: int = 0


@dataclass
class TaggedTurn:
    """The newest main turn of one tagged session: its receipt, its request's matching key, and when it arrived."""

    receipt: str
    request_key: tuple[tuple[Any, ...], ...]
    arrived: float


class SessionTags:
    """The newest main turn of each conversation that an ``x-reef-tag-session`` tag names, so the next turn of the
    conversation finds the turn it follows, also when its messages do not continue it.

    A harness that keeps its history locally or runs each turn as a fresh process (a Hermes one-shot turn starts from
    ``[system, user]``) cannot be linked by its messages; the tag names its conversation outright, and turns follow
    each other in arrival order. A turn whose request equals the newest turn's request is a client retry: the first
    turn keeps the slot (``follow`` returns it as a duplicate). A session idle past ``ttl_s`` is dropped, and above
    ``max_sessions`` the least recently active sessions are evicted.

    Values: ``ttl_s`` and ``max_sessions`` are positive. ``sessions`` maps each live tag to its ``TaggedTurn``, least
    recently active first.
    Purpose: ``OpenClawRLSamples.follows`` asks it for each tagged main turn.
    """

    def __init__(self, ttl_s: float, *, max_sessions: int = DEFAULT_MAX_SESSIONS) -> None:
        if ttl_s <= 0:
            raise ValueError("session_ttl_s must be positive")
        if max_sessions <= 0:
            raise ValueError("max_sessions must be positive")
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self.sessions: dict[str, TaggedTurn] = {}
        self.evicted = 0

    def follow(self, tag: str, receipt: str, messages: Sequence[Any], now: float) -> tuple[str | None, bool]:
        """Make the turn ``receipt`` the newest of the session ``tag``. Return the receipt of the turn that it
        follows, or None for the session's first turn, and whether it is a retry of that turn: then the session keeps
        its newest turn, and the retry follows nothing."""
        self.expire(now)
        key = request_key(messages)
        previous = self.sessions.pop(tag, None)
        if previous is not None and previous.request_key == key:
            self.sessions[tag] = previous
            return previous.receipt, True
        self.sessions[tag] = TaggedTurn(receipt, key, now)
        if len(self.sessions) > self.max_sessions:
            self.sessions.pop(next(iter(self.sessions)))
            self.evicted += 1
        return (None if previous is None else previous.receipt), False

    def expire(self, now: float) -> None:
        """Drop the sessions idle past the TTL; they are least recently active first."""
        while self.sessions:
            tag, turn = next(iter(self.sessions.items()))
            if now - turn.arrived <= self.ttl_s:
                return
            self.sessions.pop(tag)


# How often a run may repeat the "nothing is binding" warning, and how many
# dead-on-arrival sessions it takes to raise it at all. A conversation whose
# last turn never got a next state is ordinary; a run where those outnumber
# the turns that did bind is a correlation failure.
UNBOUND_WARN_INTERVAL_S = 300.0
UNBOUND_WARN_FLOOR = 8


class CorrelationWarnings:
    """The warnings of a run whose correlation produces nothing, each at most as often as it is useful.

    Values: ``warned_untagged`` and ``warned_evicted`` are whether the two one-time warnings were logged.
    ``last_unbound_warning`` is the monotonic time of the last warning that nothing binds.
    Purpose: ``OpenClawRLSamples`` calls ``warn`` with its ``Stats`` as turns arrive and end.
    """

    def __init__(self) -> None:
        self.warned_untagged = False
        self.warned_evicted = False
        self.last_unbound_warning = -UNBOUND_WARN_INTERVAL_S

    def warn(self, stats: Stats, now: float) -> None:
        """Say out loud when correlation is producing nothing.

        A turn that never binds is never judged and never trains, and it does
        so without an error: the only symptom is a training set that stays
        empty, which is invisible without reading this file. WARNING because
        reef configures no logging and anything below it is discarded; rate
        limited because this is reached once per record.
        """
        if stats.untagged and not self.warned_untagged:
            self.warned_untagged = True
            logger.warning(
                "openclawrl: correlating by message content: this traffic carries no "
                "x-reef-parent header and no x-reef-tag-session tag. Content links only agents that resend their "
                "whole transcript on every request; an agent that keeps or rewrites its "
                "history locally yields no trainable turns. Send x-reef-parent (the receipt of the turn before), "
                "or stamp x-reef-tag-session, stable and unique per conversation, to correlate reliably."
            )
        if stats.evicted and not self.warned_evicted:
            self.warned_evicted = True
            logger.warning(
                "openclawrl: the session tag table hit max_open_sessions and is evicting the least "
                "recently active sessions (%d so far); their next turns follow nothing by tag. "
                "This usually means the tags are not stable for a conversation.",
                stats.evicted,
            )
        if (
            stats.dropped_unbound >= UNBOUND_WARN_FLOOR
            and stats.dropped_unbound > stats.bound
            and now - self.last_unbound_warning >= UNBOUND_WARN_INTERVAL_S
        ):
            self.last_unbound_warning = now
            logger.warning(
                "openclawrl: %d turn(s) ended without a next state, against %d bound "
                "turn(s). Unbound turns are never judged and never train: check that every "
                "inference in a conversation carries x-reef-parent or the same x-reef-tag-session value.",
                stats.dropped_unbound,
                stats.bound,
            )
