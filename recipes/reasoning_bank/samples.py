"""Samples: what the recorded traffic becomes in ReasoningBank, one unscored trace sample for each finished run.

ReasoningBank learns without ground truth, so the samples service reads the model calls and no report. An agent
sends one model call for each turn of a run, and each call holds the transcript before it. The call that ends
with a final reply thus holds the whole run, and a call that ends with a tool call is the middle of a run.
``RunSamples`` makes one sample of each call that ends a run, and none of the other calls. A job of
``job_samples`` samples is then a job of that many runs.

The stage does not label a run. It has no model for the judge, so ``ReasoningBank.label`` (``algorithm``) labels
each run in the job.
"""

from __future__ import annotations

from reef.core.job_data import TrajectorySample
from reef.core.trajectory.atif import make_trajectory
from reef.evaluation.harness.tasks import prompt_of
from reef.samples.traces import InferenceSamples
from reef.samples.trajectories import TrajectorySet
from reef.train.harness_backend.workspace import reply_of


class RunSamples(InferenceSamples):
    """ReasoningBank's samples stage: one recorded model call that ends a run becomes one unscored trace sample.

    Values: as ``InferenceSamples``: no config, and each call is its own run.
    Purpose: ``ReasoningBankRecipe.samples`` names it. ``trajectory_sample`` returns the call's trace sample when the
    call has a user prompt (``prompt_of``) and ends with a final reply (``reply_of``): the trace of that sample has
    a task and a reply, which ``ReasoningBank.runs_of`` reads as a run. Every other call ends without a sample.
    """

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        sample = make_trajectory(record_set.calls[-1:])
        if prompt_of(sample) is None or not reply_of(sample):
            return None
        return sample


__all__ = ["RunSamples"]
