"""The training pool: the accepted tasks train again until a review retires them."""

import math
import statistics
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReviewRule:
    """The rule of the pool reviews.

    Values: ``interval`` is the number of jobs between two reviews, 0 for no review. ``window`` is at least 2, the most
    recent rewards of a task that a review reads. ``band_low`` and ``band_high`` are the inclusive bounds, in [0, 1],
    of the mean reward that keeps a task, and ``min_reward_std`` the least standard deviation. ``SystemExit`` for other
    values. Purpose: ``run`` makes it from the config, and ``Pool.review`` reads it.
    """

    interval: int
    window: int
    band_low: float
    band_high: float
    min_reward_std: float

    def __post_init__(self) -> None:
        if self.interval < 0 or self.window < 2 or self.min_reward_std < 0:
            raise SystemExit(
                "review_interval and review_min_reward_std are at least 0, and review_window is at least 2"
            )
        if not 0 <= self.band_low <= self.band_high <= 1:
            raise SystemExit("review_band_low and review_band_high are in order between 0 and 1")

    def retirement_reason(self, rewards: Sequence[float]) -> str | None:
        """Why a review retires a task with the last ``rewards``, or None when it keeps the task. A task with fewer
        than ``window`` rewards stays."""
        if len(rewards) < self.window:
            return None
        mean = statistics.fmean(rewards)
        if mean < self.band_low:
            return "below_band"
        if mean > self.band_high:
            return "above_band"
        return "no_reward_spread" if statistics.pstdev(rewards) < self.min_reward_std else None


class Pool:
    """The tasks that train, in ``value``, the part of the script's state that keeps them.

    ``value`` holds ``tasks``, which maps the item ID of each active task to its last rewards, oldest first; ``queue``,
    the IDs of the tasks that wait for a job, in the order in which jobs take them; ``benchmarks``, the benchmark name
    under which each active task was registered when known; ``jobs``, the number of jobs that ended; and ``reviews``,
    the number of reviews. An active task waits in ``queue`` or trains in the running job.
    """

    def __init__(self, value: dict[str, Any], rule: ReviewRule) -> None:
        self.value = value
        self.rule = rule

    @staticmethod
    def empty() -> dict[str, Any]:
        return {"tasks": {}, "queue": [], "jobs": 0, "reviews": 0, "benchmarks": {}}

    @property
    def active_count(self) -> int:
        return len(self.value["tasks"])

    def add(self, task: str, benchmark: str | None = None) -> None:
        self.value["tasks"][task] = []
        self.value["queue"].append(task)
        if benchmark is not None:
            self.value.setdefault("benchmarks", {})[task] = benchmark

    def take(self, count: int) -> list[str]:
        """The next ``count`` tasks, taken out of the queue; none while fewer wait."""
        queue = self.value["queue"]
        if len(queue) < count:
            return []
        self.value["queue"] = queue[count:]
        return queue[:count]

    def give_back(self, tasks: Sequence[str], lost: Collection[str]) -> None:
        """Put the ``tasks`` of a job that did not start back at the front of the queue, without the ``lost`` ones, which
        leave the pool."""
        self.value["queue"] = [task for task in [*tasks, *self.value["queue"]] if task not in lost]
        self.value["tasks"] = {task: kept for task, kept in self.value["tasks"].items() if task not in lost}
        if "benchmarks" in self.value:
            self.value["benchmarks"] = {
                task: benchmark for task, benchmark in self.value["benchmarks"].items() if task not in lost
            }

    def job_ended(self, tasks: Sequence[str], rewards: Mapping[str, Any]) -> dict[str, str]:
        """Take the end of a job of ``tasks`` with the ``rewards`` of its rollouts by task: keep the rewards, run the
        review that is due, and let the tasks that it kept wait again, after those that wait already. Return why each
        task that the review retired left the pool."""
        for task in tasks:
            found = rewards.get(task) or []
            numbers = [float(reward) for reward in found if is_number(reward)]
            self.value["tasks"][task] = [*self.value["tasks"][task], *numbers][-self.rule.window :]
        self.value["jobs"] += 1
        retired = {}
        if self.rule.interval and self.value["jobs"] >= (self.value["reviews"] + 1) * self.rule.interval:
            self.value["reviews"] += 1
            reasons = {task: self.rule.retirement_reason(kept) for task, kept in self.value["tasks"].items()}
            retired = {task: reason for task, reason in reasons.items() if reason is not None}
        for task in retired:
            del self.value["tasks"][task]
            if "benchmarks" in self.value:
                self.value["benchmarks"].pop(task, None)
        self.value["queue"] = [task for task in [*self.value["queue"], *tasks] if task not in retired]
        return retired


def is_number(value: object) -> bool:
    """Whether ``value`` is a finite number and no bool."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
