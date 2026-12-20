"""Trace samples for harness evolution without reports: each recorded request, as served, as one unscored trace.

A harness proposer reads traces, not training rows: each sample is the trajectory of the requests a session sent,
exactly as Reef served them. With reports, a harness recipe uses ``ReportSamples``, whose sample is the reported run
with its score. ``InferenceSamples`` makes one sample per inference record and lets a deployment without reports
evolve on recorded traffic alone. ``FinishedRunSamples`` makes one sample of each recorded call that ends a run with
a final reply, and none of a call in the middle of a run: a job of ``job_samples`` samples is then a job of that many
finished runs.

A trace never goes stale: a recipe that trains no weights judges no sample stale (``Recipe.max_artifact_lag``).
``TraceSamples`` is the older name of ``ReportSamples`` that recipe files can still name.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.core.plugins import NoSettings
from reef.core.trajectory.atif import make_trajectory, prompt_of, reply_of
from reef.protocol.records import AgentRecord
from reef.protocol.training.job_data import TrajectorySample
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.samples.trajectories import TrajectorySamples, TrajectorySet


class InferenceSamples(TrajectorySamples):
    """Each recorded inference by itself as one unscored trace sample: every call ends its own run at once.

    The proposer contract requires handling unscored samples. It takes no config.
    """

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        NoSettings.parse(config, plugin_class=cls)
        return cls(context)

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float:
        return 0.0

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        # A run is one call; the request of the call holds the turns before it.
        return make_trajectory(record_set.calls[-1:])


class FinishedRunSamples(InferenceSamples):
    """One recorded model call that ends a run becomes one unscored trace sample; a call in the middle of a run
    becomes none.

    An agent sends one model call for each turn of a run, and each call holds the transcript before it. The call
    that ends with a final reply thus holds the whole run, and a call that ends with a tool call is the middle of a
    run. The stage reads no report and gives the run no label.

    Values: as ``InferenceSamples``: no config, and each call is its own run.
    Purpose: a harness recipe file names it in ``pipeline.samples`` for a method that learns from finished runs
    without reports, such as the built-in ``reasoning_bank``. ``trajectory_sample`` returns the call's trace sample
    when the call has a user prompt (``prompt_of``) and ends with a final reply (``reply_of``): the trace of that
    sample has a task and a reply, which the method reads as a run. Every other call ends without a sample.
    """

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        sample = make_trajectory(record_set.calls[-1:])
        if prompt_of(sample) is None or not reply_of(sample):
            return None
        return sample


#: The older name of ``ReportSamples``: a recipe file that names ``reef.samples.traces:TraceSamples`` gets it.
TraceSamples = ReportSamples

__all__ = ["FinishedRunSamples", "InferenceSamples", "TraceSamples"]
