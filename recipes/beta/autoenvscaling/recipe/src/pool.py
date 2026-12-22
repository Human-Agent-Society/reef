"""The accepted tasks: each trains once, or again until a review retires it."""

import math
import statistics
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Band:
    """The pass rates of the tasks that the policy can reach: ``low`` to ``high``, both inside.

    Values: ``low`` and ``high`` are numbers in [0, 1] in order, or None for no bound. ``SystemExit`` for other values.
    Purpose: ``run`` makes it from the config. ``place`` classifies a seed after its first job, and a review reads it.
    """

    low: float | None
    high: float | None

    def __post_init__(self) -> None:
        bounds = [bound for bound in (self.low, self.high) if bound is not None]
        if not all(0 <= bound <= 1 for bound in bounds) or bounds != sorted(bounds):
            raise SystemExit("band_low and band_high are in order between 0 and 1, or null")

    def place(self, pass_rate: float) -> str:
        """``below``, ``inside`` or ``above``: where ``pass_rate`` falls."""
        if self.low is not None and pass_rate < self.low:
            return "below"
        if self.high is not None and pass_rate > self.high:
            return "above"
        return "inside"


@dataclass(frozen=True)
class ReviewRule:
    """The rule of the pool reviews.

    Values: ``interval`` is the number of jobs between two reviews, 0 for no review. ``window`` is at least 2, the most
    recent rewards of a task that a review reads. ``band`` keeps a task by the mean of these rewards, and
    ``min_reward_std``, at least 0, by their standard deviation. ``SystemExit`` for other values. Purpose: ``run`` makes
    it from the config, and ``Pool.job_ended`` reads it.
    """

    interval: int
    window: int
    band: Band
    min_reward_std: float

    def __post_init__(self) -> None:
        if self.interval < 0 or self.window < 2 or self.min_reward_std < 0:
            raise SystemExit("review_interval and review_min_reward_std are at least 0, and review_window at least 2")

    def retirement_reason(self, rewards: Sequence[float]) -> str | None:
        """Why a review retires a task with the last ``rewards``, or None when it keeps the task. A task with fewer
        than ``window`` rewards stays."""
        if len(rewards) < self.window:
            return None
        place = self.band.place(statistics.fmean(rewards))
        if place != "inside":
            return f"{place} the band"
        return "no reward spread" if statistics.pstdev(rewards) < self.min_reward_std else None


class Pool:
    """The accepted tasks that train, in ``value``, the part of the script's state that keeps them.

    ``value`` holds ``tasks``, which maps the item ID of each active task to ``{"jobs": <its jobs that ended>,
    "rewards": [<its last rewards, oldest first>], "benchmark": <the one of a variant, or None for a seed>}``;
    ``queue``, the IDs of the tasks that wait for a job, in the order in which jobs take them; ``jobs``, the number of
    jobs that ended; and ``reviews``, the number of reviews. An active task waits in ``queue`` or trains in the running
    job. ``capacity`` is 0 when each task trains once, and else the number of active tasks at which the pool is full.
    """

    def __init__(self, value: dict[str, Any], capacity: int, rule: ReviewRule) -> None:
        self.value = value
        self.capacity = capacity
        self.rule = rule

    @staticmethod
    def empty() -> dict[str, Any]:
        return {"tasks": {}, "queue": [], "jobs": 0, "reviews": 0}

    @property
    def waiting_count(self) -> int:
        return len(self.value["queue"])

    @property
    def active_count(self) -> int:
        return len(self.value["tasks"])

    def add(self, task: str, benchmark: str | None = None) -> None:
        self.value["tasks"][task] = {"jobs": 0, "rewards": [], "benchmark": benchmark}
        self.value["queue"].append(task)

    def take(self, least: int, most: int) -> list[str]:
        """The next tasks, at most ``most``, taken out of the queue; none while fewer than ``least`` wait."""
        queue = self.value["queue"]
        if len(queue) < least:
            return []
        self.value["queue"] = queue[most:]
        return queue[:most]

    def give_back(self, tasks: Sequence[str], lost: Collection[str]) -> None:
        """Put the ``tasks`` of a job that did not start back at the front of the queue, without the ``lost`` ones, which
        leave the pool."""
        self.value["queue"] = [task for task in [*tasks, *self.value["queue"]] if task not in lost]
        self.value["tasks"] = {task: kept for task, kept in self.value["tasks"].items() if task not in lost}

    def job_ended(self, tasks: Sequence[str], rewards: Mapping[str, Sequence[float]]) -> dict[str, str]:
        """Take the end of a job of ``tasks`` with the ``rewards`` of its rollouts by task.

        Without a capacity, the tasks leave the pool. Else the pool keeps the rewards and runs the review that is due,
        and the tasks that it kept wait again, after those that wait already. Return why each task that the review
        retired left the pool.
        """
        self.value["jobs"] += 1
        if not self.capacity:
            for task in tasks:
                self.value["tasks"].pop(task)
            return {}
        for task in tasks:
            kept = self.value["tasks"][task]
            kept["jobs"] += 1
            kept["rewards"] = [*kept["rewards"], *rewards.get(task, ())][-self.rule.window :]
        retired = {}
        if self.rule.interval and self.value["jobs"] >= (self.value["reviews"] + 1) * self.rule.interval:
            self.value["reviews"] += 1
            reasons = {
                task: self.rule.retirement_reason(kept["rewards"]) for task, kept in self.value["tasks"].items()
            }
            retired = {task: reason for task, reason in reasons.items() if reason is not None}
        for task in retired:
            self.value["tasks"].pop(task)
        self.value["queue"] = [task for task in [*self.value["queue"], *tasks] if task not in retired]
        return retired


def finite_rewards(found: object) -> list[float]:
    """The finite numbers of ``found``, the rewards of a task in a job's metrics, in order."""
    if not isinstance(found, list):
        return []
    numbers = [value for value in found if isinstance(value, int | float) and not isinstance(value, bool)]
    return [float(value) for value in numbers if math.isfinite(value)]
