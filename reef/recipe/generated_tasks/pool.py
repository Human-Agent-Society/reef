"""``reef.recipe.generated_tasks.pool`` moved to ``reef.samples.generated_tasks.pool``. This module keeps the old path importable."""

from reef.samples.generated_tasks.pool import (
    RETIRED_KEY_PREFIX,
    RETIREMENT_REASONS,
    REVIEW_KEY_PREFIX,
    PoolReview,
    PoolReviewRule,
    RetiredTask,
    RetirementReason,
    TrainingPool,
    last_ended_use_index,
    logger,
    pool_reviews,
    retired_tasks,
    task_uses,
)

__all__ = [
    "RETIRED_KEY_PREFIX",
    "RETIREMENT_REASONS",
    "REVIEW_KEY_PREFIX",
    "PoolReview",
    "PoolReviewRule",
    "RetiredTask",
    "RetirementReason",
    "TrainingPool",
    "last_ended_use_index",
    "logger",
    "pool_reviews",
    "retired_tasks",
    "task_uses",
]
