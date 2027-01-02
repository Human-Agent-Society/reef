"""Track the committed generation boundary of a task job across driver restarts."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean
from typing import Any

from reef.storage.durable_files import read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.slime_backend.jobs import ROLLOUT_FILE
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import (
    TaskJobSource,
    TaskRolloutResult,
    check_rollout_can_train,
    check_rollout_failure_rate,
    read_task_rollout_results_since,
    remove_unfinished_rollout_row,
    task_job_metrics,
    untrained_rollout_metrics,
)
from reef.train.slime_backend.rollouts import has_group_baseline


class GeneratedResults:
    """One task driver reads only appended rows and counts each unscored trial once.

    The failure limit covers all drivers. Only this driver's newly generated rows
    determine whether this batch can train and what reward its checkpoint records.
    """

    def __init__(self, directory: Path, source: TaskJobSource) -> None:
        self.directory = directory
        self.source = source
        self.task_names = [name for name, _ in source.tasks]
        self.results: list[TaskRolloutResult] = []
        self.failed = 0
        self.offset = 0
        remove_unfinished_rollout_row(directory)
        self.read_appended()
        started = read_json(directory / ROLLOUT_FILE)
        # A stopped generation may have written only its failures. It cannot decide
        # the job until a complete generation has recorded its result count.
        if started is not None and len(self.results) >= started.get("result_count", math.inf):
            self.check_limit()

    def read_appended(self) -> tuple[TaskRolloutResult, ...]:
        rows, self.offset = read_task_rollout_results_since(self.directory, self.offset)
        self.results.extend(rows)
        if self.source.harbor.max_failed_fraction is not None:
            self.failed += sum(row.reward is None for row in rows)
        return rows

    def final_metrics(self) -> dict[str, Any]:
        """Include late completions without re-reading the finished part of the results file."""
        self.read_appended()
        return task_job_metrics(self.task_names, self.results)

    def check_limit(self) -> None:
        check_rollout_failure_rate(
            self.results,
            max_failed_fraction=self.source.harbor.max_failed_fraction,
            task_names=self.task_names,
            failed=self.failed,
        )

    def record(self, rollout_id: int, step: int, args: SlimeArguments) -> float:
        """Persist the result count before any decision that a restarted driver must replay."""
        rows = self.read_appended()
        write_json(
            self.directory / ROLLOUT_FILE,
            {"rollout_id": rollout_id, "step": step, "result_count": len(self.results)},
        )
        self.check_limit()
        current = [row for row in rows if row.token == self.source.token]
        try:
            check_rollout_can_train(current, group_size=2 if has_group_baseline(args) else 1)
        except RuntimeError as exc:
            raise JobFailedWithMetricsError(
                str(exc), untrained_rollout_metrics(self.task_names, self.results)
            ) from exc
        # Two finite scores can overflow a float sum even when their mean fits.
        return mean(result.reward for result in current if result.reward is not None)
