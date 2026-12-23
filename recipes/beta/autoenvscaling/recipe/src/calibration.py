"""The calibration of a variant: the policy that serves runs it a few times before it trains, and the variant is kept
only when the mean reward is in the pass-rate band and the rewards vary."""

import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pool import Band

#: The fewest rewards that measure a variant: one reward has no spread.
LEAST_REWARDS = 2
#: The most rollouts of a calibration, which bound the slot in the state.
MOST_ROLLOUTS = 64
#: The decimals to which two numbers are compared, so that a float error does not move one past a bound that it equals.
DECIMALS = 9
ERROR_CHARACTERS = 200
#: The seconds after which a calibration ends without a result: the artifact of a job waits for it.
CALIBRATION_SECONDS = 21_600
#: The options of terminus-2 in evaluate.
OPTIONS = frozenset(
    {"max_turns", "temperature", "enable_summarize", "enable_thinking", "max_reply_tokens", "score_full_context"}
)


@dataclass(frozen=True)
class CalibrationRule:
    """How many rollouts measure a variant, and when it is kept.

    Values: ``rollouts`` is 2 to ``most_rollouts``, and that at most ``MOST_ROLLOUTS``. ``margin`` is a number in [0, 1],
    and ``min_reward_std`` one in [0, 0.5]. ``band`` is the band of the parents. ``is_refusing`` is false for a
    calibration that only prints what it found. ``agent`` holds the options of ``terminus-2`` in ``evaluate``.
    ``SystemExit`` for other values. Purpose: ``of`` makes it from the config, and ``Variants`` calibrates by it.
    """

    rollouts: int
    most_rollouts: int
    margin: float
    min_reward_std: float
    band: Band
    is_refusing: bool
    agent: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not LEAST_REWARDS <= self.rollouts <= self.most_rollouts <= MOST_ROLLOUTS:
            raise SystemExit(
                f"calibration_rollouts and calibration_max_rollouts are {LEAST_REWARDS} to {MOST_ROLLOUTS}"
            )
        if not 0 <= self.margin <= 1 or not 0 <= self.min_reward_std <= 0.5:
            raise SystemExit("calibration_margin is 0 to 1, and calibration_min_reward_std 0 to 0.5")
        if not isinstance(self.agent, Mapping) or set(self.agent) - OPTIONS:
            # Reef would refuse each variant for it, after an agent wrote the variant.
            raise SystemExit(f"calibration_agent is an object of {', '.join(sorted(OPTIONS))} alone")

    @classmethod
    def of(cls, config: Mapping[str, Any], band: Band) -> "CalibrationRule | None":
        """The rule of the recipe's ``config``, whose values are checked also when it is off: None then."""
        # A bare off in YAML is false.
        mode = str(config["calibration"] or "off")
        if mode not in ("off", "measure", "refuse"):
            raise SystemExit("calibration is off, measure or refuse")
        rule = cls(
            int(config["calibration_rollouts"]),
            int(config["calibration_max_rollouts"]),
            float(config["calibration_margin"]),
            float(config["calibration_min_reward_std"]),
            band,
            mode == "refuse",
            config["calibration_agent"],
        )
        return None if mode == "off" else rule

    def new(self, artifact: str | None) -> dict[str, Any]:
        """A calibration with ``artifact``, the version that serves, as the state keeps it.

        ``count`` is the rollouts to run next. ``is_extra`` says that they are those near an edge of the band, and
        ``is_retry`` that they run again those without a score. ``number`` counts the evaluations, and ``waits`` the
        looks at a model that did not serve yet. ``until`` is the time at which it ends without a result, which stays
        when it starts again. ``error`` is the first error of a rollout."""
        return {
            "artifact": artifact,
            "rewards": [],
            "asked": 0,
            "count": self.rollouts,
            "is_extra": False,
            "is_retry": False,
            "number": 0,
            "waits": 0,
            "until": time.time() + CALIBRATION_SECONDS,
            "error": "",
        }

    def take(self, calibration: dict[str, Any], rollouts: Sequence[Mapping[str, Any]]) -> bool:
        """Take the ``rollouts`` that ran last, and set the next ones. Return False when no more are needed.

        Those without a score run once more. When the mean is near an edge of the band, more run, up to
        ``most_rollouts`` with a score, with one more run of those without."""
        rewards = [rollout["score"] for rollout in rollouts if rollout["score"] is not None]
        errors = [str(rollout["error"]) for rollout in rollouts if rollout["score"] is None and rollout["error"]]
        calibration["rewards"] += rewards
        calibration["error"] = calibration["error"] or "".join(errors[:1])[-ERROR_CHARACTERS:]
        calibration["asked"] += calibration["count"]
        calibration["number"] += 1
        unscored = calibration["count"] - len(rewards)
        if unscored and not calibration["is_retry"]:
            calibration.update(count=unscored, is_retry=True)
            return True
        missing = self.most_rollouts - len(calibration["rewards"])
        if calibration["is_extra"] or missing <= 0 or not self.is_near_an_edge(calibration["rewards"]):
            return False
        calibration.update(count=missing, is_extra=True, is_retry=False)
        return True

    def is_near_an_edge(self, rewards: Sequence[float]) -> bool:
        """Whether the mean of ``rewards`` is within ``margin`` of an edge of the band, on either side of it."""
        edges = [edge for edge in (self.band.low, self.band.high) if edge is not None]
        return bool(rewards) and any(
            round(abs(statistics.fmean(rewards) - edge), DECIMALS) <= self.margin for edge in edges
        )

    def defect(self, calibration: Mapping[str, Any]) -> str | None:
        """Why the variant is not kept, or None when it is. Too few rewards say nothing about the variant, so they are
        no pass rate."""
        rewards = calibration["rewards"]
        if len(rewards) < LEAST_REWARDS:
            reason = (
                f"{len(rewards)} of {calibration['asked']} calibration rollouts gave a score, too few to measure it"
            )
            return f"{reason}: {calibration['error']}"
        mean, spread = statistics.fmean(rewards), statistics.pstdev(rewards)
        place = self.band.place(mean)
        if place != "inside":
            return (
                f"the policy's mean reward over {len(rewards)} calibration rollouts, {mean:.2f}, is {place} the band"
            )
        if round(spread, DECIMALS) < self.min_reward_std:
            return f"the policy's rewards over {len(rewards)} calibration rollouts do not vary: {spread:.3f}"
        return None
