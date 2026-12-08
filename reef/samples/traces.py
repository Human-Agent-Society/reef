"""Trace samples for harness evolution without reports: each recorded request, as served, as one unscored trace.

A harness proposer reads traces, not training rows: each sample is the trajectory of the requests a session sent,
exactly as Reef served them. With reports, a harness recipe uses ``ReportSamples``, whose sample is the reported run
with its score. ``InferenceSamples`` makes one sample per inference record and lets a deployment without reports
evolve on recorded traffic alone.

A trace never goes stale: a recipe that trains no weights judges no sample stale (``Recipe.max_artifact_lag``).
``TraceSamples`` is the older name of ``ReportSamples`` that recipe files can still name.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.core.job_data import TrajectorySample
from reef.core.plugins import NoSettings
from reef.core.records_types import AgentRecord
from reef.core.trajectory.atif import make_trajectory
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


#: The older name of ``ReportSamples``: a recipe file that names ``reef.samples.traces:TraceSamples`` gets it.
TraceSamples = ReportSamples

__all__ = ["InferenceSamples", "TraceSamples"]
