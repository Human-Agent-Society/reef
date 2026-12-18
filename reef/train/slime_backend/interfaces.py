"""The names of ``reef.train.slime_backend`` for code outside Reef that runs a Slime training job in a container of its own.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.component import NO_ROLLOUT_ENGINES, SlimeSettings, start_slime_runner
from reef.train.slime_backend.dataset import save_root
from reef.train.slime_backend.launch import slime_arguments
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.training_job.storage import (
    MEGATRON_TRACKER,
    checkpoint_record_path,
    megatron_iteration_path,
)

__all__ = [
    "MEGATRON_TRACKER",
    "NO_ROLLOUT_ENGINES",
    "SlimeJobParameters",
    "SlimeSettings",
    "SlimeStart",
    "checkpoint_record_path",
    "megatron_iteration_path",
    "resolve_objective",
    "save_root",
    "slime_arguments",
    "start_slime_runner",
]
