"""Samples: what a report becomes in the minimal recipe.

The samples service calls ``make_sample`` once for each stored report, with the report and the model calls of its
runs. It returns the training sample of the report, or ``SkippedReport`` for a report that trains nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.protocol.samples import Sample
from reef.samples import ReportContext, ReportSamples, SkippedReport


@dataclass(frozen=True)
class PassedRunsSettings(PluginSettings):
    """The settings of ``PassedRuns``, which a deployment sets under ``recipe.samples``."""

    min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")


class PassedRuns(ReportSamples):
    """Each run whose score is at least ``min_score`` becomes one trajectory sample: every reply of the served model
    in the run. A run with a lower score trains nothing."""

    settings_type = PassedRunsSettings
    settings: PassedRunsSettings

    def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
        if context.score is None or context.score < self.settings.min_score:
            return SkippedReport(f"the score {context.score} is below min_score {self.settings.min_score}")
        # The default sample: the run's calls as one trajectory, in which each reply of the model is a trained step.
        return super().make_sample(context)
