"""Compatibility imports for the definitions in reef.protocol.evaluation.queues."""

from reef.protocol.evaluation.queues import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    PREPARATION_PREFIX,
    PREPARED_DIGEST_RESULT,
    PREPARED_IMAGES_RESULT,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    RolloutResult,
    TaskTemplateResult,
    candidate_item_id,
    candidate_rollout,
    candidate_work,
    item_position,
    preparation_id,
    rollout_item_id,
    template_item_id,
)

__all__ = [
    "EVALUATIONS_QUEUE",
    "EVALUATION_ROLLOUT_KIND",
    "PREPARATION_PREFIX",
    "PREPARED_DIGEST_RESULT",
    "PREPARED_IMAGES_RESULT",
    "TASK_TEMPLATE_KIND",
    "EvaluationRollout",
    "RolloutResult",
    "TaskTemplateResult",
    "candidate_item_id",
    "candidate_rollout",
    "candidate_work",
    "item_position",
    "preparation_id",
    "rollout_item_id",
    "template_item_id",
]
