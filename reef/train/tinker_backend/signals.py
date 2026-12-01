"""What a Tinker algorithm computes from one job's data: ``TrainingSignal``, the type that every backend shares.

How the component cuts the job data into optimizer steps is no part of it: the
component reads that from its job parameters
(``reef.train.tinker_backend.schedule.StepScheduling``).
"""

from __future__ import annotations

from reef.train.objectives import TrainingSignal

__all__ = ["TrainingSignal"]
