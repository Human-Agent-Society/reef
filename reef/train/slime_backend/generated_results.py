"""Track the committed generation boundary of a task job across driver restarts."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from statistics import mean
from typing import Any

from reef.storage.durable_files import append_line, read_json, write_json, write_text
from reef.train.component import JobFailedWithMetricsError
from reef.train.slime_backend.jobs import ROLLOUT_FILE
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import (
    TRAINED_GROUPS_FILE,
    TaskBatch,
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

logger = logging.getLogger(__name__)

#: A job whose engines computed a larger share of the agents' repeated prompts again logs a warning. On a GPU test, a
#: share of 2 to 13% cost no throughput, and one of 66% a third of it.
RECOMPUTED_SHARE_WARNING = 0.15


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
        metrics = task_job_metrics(self.task_names, self.results)
        share = metrics["recomputed_prompt_share"]
        if share is not None and share > RECOMPUTED_SHARE_WARNING:
            logger.warning(
                "The engines computed %.0f%% of %d repeated prompt tokens again. Mostly their KV cache is too small for "
                "the conversations of agents that wait for a tool. Then give them more of the host's memory with "
                "sglang-enable-hierarchical-cache and sglang-hicache-size in the component's options.",
                100 * share,
                metrics["reusable_prompt_tokens"],
            )
        return metrics

    def check_limit(self) -> None:
        check_rollout_failure_rate(
            self.results,
            max_failed_fraction=self.source.harbor.max_failed_fraction,
            task_names=self.task_names,
            failed=self.failed,
        )

    def record(self, rollout_id: int, step: int, args: SlimeArguments, batch: TaskBatch | None = None) -> float:
        """Persist the result count before any decision that a restarted driver must replay.

        ``batch`` names the groups of this rollout when rollouts overlap training: their rows can be older than the
        last rollout, and the rows since then can belong to later groups. Without it, the appended rows are the
        rollout's.
        """
        rows = self.read_appended()
        write_json(
            self.directory / ROLLOUT_FILE,
            {
                "rollout_id": rollout_id,
                "step": step,
                "result_count": len(self.results),
                **({} if batch is None else {"rollout_cursor": batch.cursor}),
            },
        )
        self.check_limit()
        if batch is not None:
            groups = {group.group_index for group in batch.groups}
            rows = tuple(row for row in self.results if row.group_index in groups)
        current = [row for row in rows if row.token == self.source.token]
        try:
            check_rollout_can_train(current, group_size=2 if has_group_baseline(args) else 1)
        except RuntimeError as exc:
            raise JobFailedWithMetricsError(
                str(exc), untrained_rollout_metrics(self.task_names, self.results)
            ) from exc
        # Two finite scores can overflow a float sum even when their mean fits.
        return mean(result.reward for result in current if result.reward is not None)

    def record_groups(self, batch: TaskBatch, step: int, weight_version: int | None) -> dict[str, float]:
        """Append the weights of each group of ``batch`` to ``TRAINED_GROUPS_FILE`` and return their age.

        The engines held ``weight_version`` when the batch was complete: the weights after ``step - 1`` steps of the
        job. Each update adds one to the version, so an older version names the weights of an earlier step. The age
        of a group is the number of steps trained since its oldest weights.
        """
        trained = step - 1
        ages = []
        with (self.directory / TRAINED_GROUPS_FILE).open("ab", buffering=0) as rows:
            for group in batch.groups:
                steps = [] if weight_version is None else [trained - weight_version + v for v in group.weight_versions]
                if steps:
                    ages.append(trained - steps[0])
                row = {
                    "step": step,
                    "rollout_id": batch.rollout_id,
                    "prompt_id": group.prompt_id,
                    "task": group.task,
                    "group_index": group.group_index,
                    "weights_steps": steps,
                }
                append_line(rows.fileno(), json.dumps(row), sync=False)
        return {"rollout/weights_age_mean": mean(ages), "rollout/weights_age_max": max(ages)} if ages else {}


def drop_untrained_groups(directory: Path, done: int) -> None:
    """Remove from ``TRAINED_GROUPS_FILE`` the groups of the steps after ``done``, which a restarted job trains anew.

    Another driver can finish the groups in another order, so the old rows of a step are not those of its new batch.
    A torn last row belongs to such a step.
    """
    path = directory / TRAINED_GROUPS_FILE
    if not path.exists():
        return
    rows = path.read_bytes().decode(errors="replace").split("\n")[:-1]
    write_text(path, "".join(f"{row}\n" for row in rows if json.loads(row)["step"] <= done))
