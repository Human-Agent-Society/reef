"""A samples class that only a sample worker imports, in the tests of ``reef.control.recipe.host.HostedSampleWorkers``:
the test process never imports this module."""

from __future__ import annotations

from reef.samples.reports import ReportSamples


class WorkerOnlySamples(ReportSamples):
    """``ReportSamples`` in a module of its own."""
