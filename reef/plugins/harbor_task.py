"""A Harbor task: its directory, and the lab and the agent of its rollouts.

``write_harbor_task`` writes a task (``HarborTask``) as the directory that Harbor loads, ``read_harbor_task`` reads such
a directory back and checks its digest, and ``task_instruction`` reads the instruction of any task directory. A
``TaskLab`` runs the rollouts of a task. ``VerifiedTerminus2`` is an agent for them: Terminus 2 whose run ends for the
verifier, instead of failing, when its context is full or its terminal is lost. A training job names it in the
``import_path`` of its agent.

The base classes of this kind: ``TaskLab``.
"""

from reef.core.tasks.harbor import (
    HarborTask,
    HarborTaskConflictError,
    HarborTaskError,
    read_harbor_task,
    task_instruction,
    write_harbor_task,
)
from reef.harness.harbor.rollouts import RolloutRow, TaskLab, TaskRolloutError
from reef.harness.harbor.terminus import VerifiedTerminus2

__all__ = [
    "HarborTask",
    "HarborTaskConflictError",
    "HarborTaskError",
    "RolloutRow",
    "TaskLab",
    "TaskRolloutError",
    "VerifiedTerminus2",
    "read_harbor_task",
    "task_instruction",
    "write_harbor_task",
]
