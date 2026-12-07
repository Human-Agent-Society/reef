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

from reef.core.plugins import NoSettings
from reef.core.trajectory.atif import make_trajectory
from reef.samples.base import InferenceRecordSamples, SampleResult
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.samples.sets import RecordSet, SingleRecordSet


class InferenceSamples(InferenceRecordSamples):
    """One recorded inference as one unscored trace sample.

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
        return cls()

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        if not isinstance(record_set, SingleRecordSet):
            raise TypeError(
                f"{type(self).__name__} makes tasks from single-record sets, not {type(record_set).__name__}"
            )
        return SampleResult.ready((make_trajectory((record_set.record,)),))


#: The older name of ``ReportSamples``: a recipe file that names ``reef.samples.traces:TraceSamples`` gets it.
TraceSamples = ReportSamples

__all__ = ["InferenceSamples", "TraceSamples"]
