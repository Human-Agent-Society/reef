"""Training, once for each job: what an SDFT job trains.

The training service calls ``SdftObjective.prepare`` with the data of one job, before the job goes to the GPU
workers. SDFT trains every job. The signal of a sample is its teacher's distribution, which the workers compute
(``worker.py``), so the objective gives no advantages. ``loss_family`` names the algorithm of each optimizer step
(``algorithm.py``). This module imports no torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.train.slime_backend.objectives import SlimeObjective
from reef.train.slime_backend.schedule import next_steps
from reef.train.slime_backend.signals import TrainingSignal
from reef.train.types import JobData, trajectories


class SdftObjective(SlimeObjective):
    """The ``sdft`` objective on Slime: every job trains, with the ``sdft`` algorithm.

    Values: the attributes of ``SlimeObjective``; ``name`` and ``loss_family`` are ``sdft``, and a job trains its
    data once.
    Purpose: ``SDFTRecipe.objective`` names it, and a job's ``objective`` parameter ``sdft`` selects it.
    ``prepare`` returns the signal ``train`` without advantages. The state that it proposes counts the jobs
    (``steps``).
    """

    name = "sdft"
    loss_family = "sdft"
    # The teacher is the policy at the start of the step; a second pass over
    # the data would distil a teacher the first pass already moved away from.
    supports_multiple_epochs = False

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        samples = trajectories(data)
        steps = next_steps(state)
        return TrainingSignal("train", {"steps": steps}, {"steps": steps, "samples": len(samples)})


__all__ = ["SdftObjective"]
