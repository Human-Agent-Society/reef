"""Control: what a client reports to the minimal recipe.

Control parses each ``POST /reef/report`` body with this type before it stores the report.
A body that does not parse gets 400, and the message names the field.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.core.reports import ReportBase


@dataclass(frozen=True)
class RunReport(ReportBase):
    """The report of one agent run.

    Values: ``score`` is the report's top-level ``score``, a finite number that the client's check gave the run.
    Purpose: control parses each report with it and refuses a report without a score; ``PassedRuns`` reads it.
    """

    score: float
