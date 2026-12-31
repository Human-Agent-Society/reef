"""The result of a round's tests, read from the Harbor trial of the round (RFC #2370).

The ``tests`` script ends a round with two files in Harbor's ``/logs/verifier``: ``reward.json``, the numbers of
the check, and ``decision.json``, which candidate serves and why. ``read_round_check`` reads both from the trial
directory. It fails closed: a trial error, a missing or invalid ``decision.json`` gives a result that serves
nothing, with the cause in ``reason``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from harbor.models.trial.result import TrialResult
from pydantic import ValidationError

from reef.core.plain_files import read_plain_text
from reef.core.recipe_rounds.round_values import RoundCheckResult
from reef.core.tasks.harbor import primary_reward
from reef.protocol.base import ReefError, object_copy

DECISION_FILE = "decision.json"
DECISION_KEYS = frozenset(("activate", "reason", "feedback"))


class RoundResultError(ReefError, ValueError):
    """A trial directory without a readable ``result.json``: Harbor did not finish writing the trial."""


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

    try:
        text = read_plain_text(trial_directory / "verifier" / DECISION_FILE)
        if text is None:
            return RoundCheckResult(None, f"the tests wrote no {DECISION_FILE}", None, reward, metrics)
        decision = json.loads(text)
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
