"""The result of a round's tests, read from the Harbor trial of the round (RFC #2370).

The ``tests`` script ends a round with two files in Harbor's ``/logs/verifier``: ``reward.json``, the numbers of
the check, and ``decision.json``, which candidate serves and why. ``read_round_check`` reads both from the trial
directory. It fails closed: a trial error, a missing or invalid ``decision.json`` gives a result that serves
nothing, with the cause in ``reason``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from harbor.models.trial.result import TrialResult
from pydantic import ValidationError

from reef.core.errors import ReefError
from reef.core.tasks.harbor import primary_reward
from reef.protocol.base import JsonValue, object_copy

DECISION_FILE = "decision.json"
DECISION_KEYS = frozenset(("activate", "reason", "feedback"))


class RoundResultError(ReefError, ValueError):
    """A trial directory without a readable ``result.json``: Harbor did not finish writing the trial."""


@dataclass(frozen=True)
class RoundCheckResult:
    """What the tests of one round decided.

    Values: ``activate`` is the non-empty ID of the candidate that serves, or None. ``error`` is the trial's error
    as ``Type: message``, or None; with an error, ``activate`` is None. ``reward`` is the check's primary reward
    (``primary_reward``), or None. ``metrics`` maps each reward name, the primary one included, to a finite number.
    ``reason`` is a non-empty explanation for a person. ``feedback`` is the JSON object that later rounds of
    ``src`` see. Purpose: ``read_round_check`` makes it; control serves ``activate`` after it checks that ``src``
    proposed it, and keeps the rest in the round's record.
    """

    activate: str | None
    reason: str
    error: str | None = None
    reward: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    feedback: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.activate is not None and not (isinstance(self.activate, str) and self.activate.strip()):
            raise RoundResultError("activate is a non-empty artifact ID or None")
        if self.error is not None and self.activate is not None:
            raise RoundResultError("a round whose trial failed serves no candidate")
        if not self.reason.strip():
            raise RoundResultError("a round check result has a reason")
        if not all(math.isfinite(value) for value in self.metrics.values()):
            raise RoundResultError("the metrics of a round check are finite numbers")


def read_round_check(trial_directory: Path) -> RoundCheckResult:
    """Read the result of the tests from ``trial_directory``, the directory of one Harbor trial of a round.

    ``result.json`` gives the trial's error and the rewards that Harbor read from ``reward.json``.
    ``verifier/decision.json`` holds ``activate`` (an artifact ID or null), ``reason`` (a non-empty string) and
    optionally ``feedback`` (a JSON object). A trial with an error, no rewards or no valid decision serves nothing.
    ``RoundResultError`` when ``result.json`` is missing or is not a Harbor trial result.
    """
    try:
        trial = TrialResult.model_validate_json((trial_directory / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise RoundResultError(f"{trial_directory} has no Harbor trial result: {exc}") from exc
    rewards = {} if trial.verifier_result is None else dict(trial.verifier_result.rewards or {})
    metrics = {name: float(value) for name, value in rewards.items() if math.isfinite(value)}
    primary = primary_reward(rewards)
    reward = float(primary) if isinstance(primary, float | int) and math.isfinite(primary) else None
    if trial.exception_info is not None:
        error = f"{trial.exception_info.exception_type}: {trial.exception_info.exception_message}"
        return RoundCheckResult(None, f"the round's trial failed: {error}", error, reward, metrics)
    if trial.verifier_result is None:
        return RoundCheckResult(None, "the tests wrote no reward.json", None, reward, metrics)

    decision_path = trial_directory / "verifier" / DECISION_FILE
    if not decision_path.is_file():
        return RoundCheckResult(None, f"the tests wrote no {DECISION_FILE}", None, reward, metrics)
    try:
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return RoundCheckResult(None, f"{DECISION_FILE} is not JSON", None, reward, metrics)
    if not isinstance(decision, dict) or set(decision) - DECISION_KEYS or not {"activate", "reason"} <= set(decision):
        return RoundCheckResult(
            None, f"{DECISION_FILE} is an object with activate, reason and optionally feedback", None, reward, metrics
        )
    activate, reason, feedback = decision["activate"], decision["reason"], decision.get("feedback", {})
    if activate is not None and not (isinstance(activate, str) and activate.strip()):
        return RoundCheckResult(None, f"activate of {DECISION_FILE} is an artifact ID or null", None, reward, metrics)
    if not isinstance(reason, str) or not reason.strip():
        return RoundCheckResult(None, f"reason of {DECISION_FILE} is a non-empty string", None, reward, metrics)
    try:
        feedback = object_copy(feedback)
    except ValueError:
        return RoundCheckResult(None, f"feedback of {DECISION_FILE} is a JSON object", None, reward, metrics)
    return RoundCheckResult(activate, reason, None, reward, metrics, feedback)
