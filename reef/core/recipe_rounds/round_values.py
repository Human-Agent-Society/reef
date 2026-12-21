"""The values of a round of a recipe that cross the round queue (RFC #2370), with the standard library alone.

- ``RoundCheckResult``: what the tests of one round decided, which
  ``reef.core.recipe_rounds.round_result.read_round_check`` reads from the round's Harbor trial.
- ``RoundSummary``: what happened in one decided round, which later rounds read.

The work queue's messages carry them, and the registry of the queues imports no third-party package.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Self, get_args

from reef.protocol.base import JsonValue, ReefError, object_copy

#: What a decided round led to: a candidate served, none did, or the round failed.
RoundOutcome = Literal["served", "kept", "failed"]


class RoundValueError(ReefError, ValueError):
    """A round check result or a round summary that breaks a rule of its type."""


@dataclass(frozen=True)
class RoundCheckResult:
    """What the tests of one round decided.

    Values: ``activate`` is the non-empty ID of the candidate that serves, or None. ``error`` is the trial's error
    as ``Type: message``, or None; with an error, ``activate`` is None. ``reward`` is the check's primary reward, a
    finite number, or None. ``metrics`` maps each reward name, the primary one included, to a finite number.
    ``reason`` is a non-empty explanation for a person. ``feedback`` is the JSON object that later rounds of ``src``
    see. Purpose: ``read_round_check`` makes it; control serves ``activate`` after it checks that ``src`` proposed it,
    and keeps the rest in the round's record. ``document`` and ``from_document`` are inverse on these values.
    """

    activate: str | None
    reason: str
    error: str | None = None
    reward: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    feedback: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.activate is not None and not (isinstance(self.activate, str) and self.activate.strip()):
            raise RoundValueError("activate is a non-empty artifact ID or None")
        if self.error is not None and self.activate is not None:
            raise RoundValueError("a round whose trial failed serves no candidate")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise RoundValueError("a round check result has a reason")
        if self.error is not None and not isinstance(self.error, str):
            raise RoundValueError("a round check's error is a string or None")
        if self.reward is not None and not finite_number(self.reward):
            raise RoundValueError("the reward of a round check is a finite number or None")
        if not isinstance(self.metrics, dict) or not all(
            isinstance(name, str) and finite_number(value) for name, value in self.metrics.items()
        ):
            raise RoundValueError("the metrics of a round check are finite numbers by name")
        if not isinstance(self.feedback, dict):
            raise RoundValueError("the feedback of a round check is a JSON object")

    def document(self) -> dict[str, JsonValue]:
        """The result as a JSON object: each field under its name."""
        return {
            "activate": self.activate,
            "reason": self.reason,
            "error": self.error,
            "reward": self.reward,
            "metrics": dict(sorted(self.metrics.items())),
            "feedback": object_copy(self.feedback),
        }

    @classmethod
    def from_document(cls, value: Mapping[str, JsonValue]) -> Self:
        """The result of ``value``, an object that ``document`` made; ``RoundValueError`` for any other value."""
        if set(value) != {"activate", "reason", "error", "reward", "metrics", "feedback"}:
            raise RoundValueError("a round check is an object with activate, reason, error, reward, metrics, feedback")
        activate, reason, error, reward = value["activate"], value["reason"], value["error"], value["reward"]
        metrics, feedback = value["metrics"], value["feedback"]
        if activate is not None and not isinstance(activate, str):
            raise RoundValueError("activate is a non-empty artifact ID or None")
        if not isinstance(reason, str) or (error is not None and not isinstance(error, str)):
            raise RoundValueError("a round check's reason and error are strings")
        if reward is not None and not (isinstance(reward, int | float) and finite_number(reward)):
            raise RoundValueError("the reward of a round check is a finite number or None")
        if not isinstance(metrics, dict) or not isinstance(feedback, dict):
            raise RoundValueError("the metrics and the feedback of a round check are JSON objects")
        numbers = {
            str(name): float(item)
            for name, item in metrics.items()
            if isinstance(item, int | float) and finite_number(item)
        }
        if len(numbers) != len(metrics):
            raise RoundValueError("the metrics of a round check are finite numbers by name")
        return cls(activate, reason, error, None if reward is None else float(reward), numbers, object_copy(feedback))


@dataclass(frozen=True)
class RoundSummary:
    """What happened in one earlier round, for the context of a later round.

    Values: ``round`` is an integer from 0. ``outcome`` is ``served`` (a candidate went live), ``kept`` (none did)
    or ``failed`` (the round ended with an error). ``candidates`` holds the distinct non-empty IDs of the artifacts
    that ``src`` proposed. ``served_artifact`` is one of them when the outcome is ``served``, and None otherwise.
    ``feedback`` is the JSON object that the tests gave to later rounds, ``metrics`` maps names to finite numbers,
    and ``reason`` is the tests' explanation; the last two are empty when the round had no tests.
    Purpose: control makes one for each decided round; ``RoundContext`` holds them.
    """

    round: int
    outcome: RoundOutcome
    candidates: tuple[str, ...] = ()
    served_artifact: str | None = None
    feedback: dict[str, JsonValue] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.round, bool) or not isinstance(self.round, int) or self.round < 0:
            raise RoundValueError("a round summary's round is an integer from 0")
        if self.outcome not in get_args(RoundOutcome):
            raise RoundValueError(f"a round summary's outcome is one of {list(get_args(RoundOutcome))}")
        if len(set(self.candidates)) != len(self.candidates) or not all(self.candidates):
            raise RoundValueError("a round summary's candidates are distinct artifact IDs")
        if (self.outcome == "served") != (self.served_artifact is not None):
            raise RoundValueError("a round summary names a served artifact exactly when its outcome is served")
        if self.served_artifact is not None and self.served_artifact not in self.candidates:
            raise RoundValueError("the served artifact of a round is one of its candidates")
        if not all(isinstance(value, float | int) and math.isfinite(value) for value in self.metrics.values()):
            raise RoundValueError("a round summary's metrics are finite numbers")

    def document(self, *, for_tests: bool) -> dict[str, JsonValue]:
        """The summary as JSON. Without ``for_tests``, ``metrics`` and ``reason`` are left out: ``src`` sees only
        the outcome, the candidates and the feedback."""
        summary: dict[str, JsonValue] = {
            "round": self.round,
            "outcome": self.outcome,
            "candidates": list(self.candidates),
            "served_artifact": self.served_artifact,
            "feedback": object_copy(self.feedback),
        }
        if for_tests:
            summary["metrics"] = dict(sorted(self.metrics.items()))
            summary["reason"] = self.reason
        return summary

    @classmethod
    def from_document(cls, value: Mapping[str, JsonValue]) -> RoundSummary:
        """The summary of ``value``, an object that ``document(for_tests=True)`` made; ``RoundValueError`` for any
        other value."""
        keys = {"round", "outcome", "candidates", "served_artifact", "feedback", "metrics", "reason"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise RoundValueError(f"a round summary is an object with {', '.join(sorted(keys))}")
        round_number, outcome, candidates = value["round"], value["outcome"], value["candidates"]
        served, feedback, metrics, reason = (
            value["served_artifact"],
            value["feedback"],
            value["metrics"],
            value["reason"],
        )
        if isinstance(round_number, bool) or not isinstance(round_number, int):
            raise RoundValueError("a round summary's round is an integer from 0")
        outcome_value = next((name for name in get_args(RoundOutcome) if name == outcome), None)
        if outcome_value is None:
            raise RoundValueError(f"a round summary's outcome is one of {list(get_args(RoundOutcome))}")
        if not isinstance(candidates, list) or not all(isinstance(item, str) for item in candidates):
            raise RoundValueError("a round summary's candidates are a list of artifact IDs")
        if served is not None and not isinstance(served, str):
            raise RoundValueError("a round summary's served artifact is an artifact ID or null")
        if not isinstance(feedback, dict) or not isinstance(metrics, dict) or not isinstance(reason, str):
            raise RoundValueError("a round summary's feedback and metrics are objects and its reason a string")
        numbers = {
            str(name): float(item)
            for name, item in metrics.items()
            if isinstance(item, int | float) and not isinstance(item, bool)
        }
        if len(numbers) != len(metrics):
            raise RoundValueError("a round summary's metrics are finite numbers")
        names = tuple(item for item in candidates if isinstance(item, str))
        return cls(round_number, outcome_value, names, served, object_copy(feedback), numbers, reason)


def finite_number(value: object) -> bool:
    """Whether ``value`` is an int or a float, not a bool, and finite."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
