"""``reef.recipe.generated_tasks.training`` moved to ``reef.samples.generated_tasks.training``. This module keeps the old path importable."""

from reef.samples.generated_tasks.training import (
    TASK_STORE_NAME,
    USE_KEY_PREFIX,
    NextSamples,
    SingleUseTraining,
    TaskItems,
    TaskTraining,
    TaskUse,
    published_train_tasks,
    sample_name,
    sample_use_index,
    task_item,
    task_items,
    train_task_names,
)

__all__ = [
    "TASK_STORE_NAME",
    "USE_KEY_PREFIX",
    "NextSamples",
    "SingleUseTraining",
    "TaskItems",
    "TaskTraining",
    "TaskUse",
    "published_train_tasks",
    "sample_name",
    "sample_use_index",
    "task_item",
    "task_items",
    "train_task_names",
]
