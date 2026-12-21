"""A report class and a samples class of a recipe class: the runs that pass a check train.

The tests of the samples service use them as the classes of a recipe that a deployment names, and the page "Write a
recipe" (``docs/developer-guide/write-a-recipe.rst``) shows them as the example of a report class and a samples class.
A sample worker imports them by their reference, so they live in a module of their own.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.protocol.reports import Report
from reef.protocol.samples import Sample
from reef.samples.reports import ReportContext, ReportSamples, SkippedReport


@dataclass(frozen=True)
class ScoreReport(Report):
    """The report of one agent run.

    Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
    Purpose: control parses each report with it and refuses a report without a score; ``PassingRuns`` reads it.
    """

    score: float


@dataclass(frozen=True)
class PassingRunsSettings(PluginSettings):
    """The settings of ``PassingRuns``, which a recipe file sets under ``recipe.samples``."""

    min_score: float = config_option(1.0, help="The lowest report score whose run trains; a lower one trains nothing.")


class PassingRuns(ReportSamples):
    """Each run whose score is at least ``min_score`` becomes one trajectory sample: every reply of the served model
    in the run. A run with a lower score trains nothing."""

    settings_type = PassingRunsSettings
    settings: PassingRunsSettings

    def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
        if context.score is None or context.score < self.settings.min_score:
            return SkippedReport(f"the score {context.score} is below min_score {self.settings.min_score}")
        # The default sample: the run's calls as one trajectory, in which each reply of the model is a trained step.
        return super().make_sample(context)
