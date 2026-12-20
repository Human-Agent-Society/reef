"""The values of a training job that the trainer, the backends and the scenario committer share.

``commits`` holds the trainer state of a commit (``PreparedCommit``), ``results`` what a commit publishes
(``TrainingCommit`` and its artifact publication), and ``rows`` the check of a tokenized policy row. The package also
gives the job data values of ``reef.protocol.training.job_data``.
"""

from reef.protocol.training.job_data import (
    JobData,
    Sample,
    TaskSample,
    TrajectorySample,
    trajectories,
    trajectory_groups,
)
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import NoArtifactPublication, SavedArtifactPublication, TrainingCommit
from reef.train.types.rows import policy_row_violation

__all__ = [
    "JobData",
    "NoArtifactPublication",
    "PreparedCommit",
    "Sample",
    "SavedArtifactPublication",
    "TaskSample",
    "TrainingCommit",
    "TrajectorySample",
    "policy_row_violation",
    "trajectories",
    "trajectory_groups",
]
