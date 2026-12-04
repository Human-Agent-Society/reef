"""``reef.recipe.generated_tasks.results`` moved to ``reef.samples.generated_tasks.results``. This module keeps the old path importable."""

from reef.samples.generated_tasks.results import (
    DELIVERED_KEY_PREFIX,
    ROLLOUT_KEY_PREFIX,
    TaskRolloutResult,
    delivered_generations,
    mark_delivered,
    rollout_results,
    save_rollout_result,
)

__all__ = [
    "DELIVERED_KEY_PREFIX",
    "ROLLOUT_KEY_PREFIX",
    "TaskRolloutResult",
    "delivered_generations",
    "mark_delivered",
    "rollout_results",
    "save_rollout_result",
]
