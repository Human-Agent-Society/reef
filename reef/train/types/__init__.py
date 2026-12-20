"""The values of a training job that the trainer, the backends and the scenario committer share.

``commits`` holds the trainer state of a commit (``PreparedCommit``), ``results`` what a commit publishes
(``TrainingCommit`` and its artifact publication), and ``rows`` the check of a tokenized policy row. The job data
values (``JobData`` and the samples) are in ``reef.protocol.training.job_data``.
"""

from reef.train.types.commits import PreparedCommit
from reef.train.types.results import NoArtifactPublication, SavedArtifactPublication, TrainingCommit
from reef.train.types.rows import policy_row_violation

__all__ = [
    "NoArtifactPublication",
    "PreparedCommit",
    "SavedArtifactPublication",
    "TrainingCommit",
    "policy_row_violation",
]
