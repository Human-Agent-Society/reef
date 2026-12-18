"""The names of ``reef.train.slime_backend`` for code outside Reef that runs a Slime training job in a container of its own.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.startup import job_runtime_env
from reef.train.slime_backend.single_job import (
    SaveRoot,
    objective_family,
    saved_rollout_id,
    single_job_arguments,
    start_single_job,
)

__all__ = [
    "SaveRoot",
    "SlimeJobParameters",
    "job_runtime_env",
    "objective_family",
    "saved_rollout_id",
    "single_job_arguments",
    "start_single_job",
]
