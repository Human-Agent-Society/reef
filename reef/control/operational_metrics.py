"""The operational metrics of the loaded scenarios, sampled at a fixed interval while the dispatcher runs."""

from __future__ import annotations

import logging
from threading import Event

from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.training_errors import TrainingErrors

logger = logging.getLogger(__name__)


class OperationalMetrics:
    """Log each loaded scenario's operational metrics to its experiment logger, in the ``operations`` namespace.

    Values: ``registry`` holds the loaded scenarios. ``errors`` counts the training failures of each scenario.
    ``closed`` is set when the dispatcher closes; ``run`` returns then. ``interval_seconds`` is the time between two
    samples, a positive number.

    Purpose: the dispatcher makes one when its experiment tracker logs operational metrics. It runs ``run`` on its
    own thread and calls ``record`` once more when it closes. The metrics come from the training state, so they show
    an idle, blocked or failing trainer without a status read.
    """

    interval_seconds: float = 10.0

    def __init__(self, registry: ScenarioRegistry, errors: TrainingErrors, closed: Event) -> None:
        self.registry = registry
        self.errors = errors
        self.closed = closed

    def run(self) -> None:
        """Record the metrics every ``interval_seconds`` until ``closed`` is set."""
        while not self.closed.wait(self.interval_seconds):
            self.record()

    def record(self) -> None:
        """Log the metrics of each loaded scenario. A scenario whose metrics fail logs a warning and hides no other
        scenario's metrics."""
        for current in self.registry.loaded_scenarios():
            self.record_scenario(current)

    def record_scenario(self, current: Scenario) -> None:
        """Log the trainer's operational metrics of ``current``, its operation counts and its training failures. A
        failure of the recipe, the storage or the logger logs a warning and raises nothing."""
        try:
            metrics = current.trainer.operational_metrics()
            metrics.update(current.operations.snapshot())
            metrics["training/failed_attempts_total"] = self.errors.failure_count(current.name)
            metrics["training/error"] = int(self.errors.has_error(current.name))
            current.trainer.pipeline.context.experiment_logger.log(metrics, namespace="operations")
        except Exception as exc:
            logger.warning("operational metrics unavailable for scenario %r (%s)", current.name, type(exc).__name__)


__all__ = ["OperationalMetrics"]
