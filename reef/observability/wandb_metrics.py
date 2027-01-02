"""Prepare W&B metric rows and account for each run's axes independently of the SDK."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from numbers import Real
from typing import Any

from reef.observability.base import TrainingExperimentContext, TrainingExperimentEvent

#: ``event.metrics`` key carrying a training job's per-optimizer-step metric
#: dicts (the Slime backend fills it; see ``worker_hooks.WORKER_STEP_METRICS_KEY``).
OPTIMIZER_STEPS_KEY = "train_steps"
#: Run-summary key of the run-wide optimizer-step counter behind ``step/*`` (``step/step``).
OPTIMIZER_STEP_COUNTER = "reef/optimizer_steps"

METRIC_NAMESPACE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


def namespace_metrics(namespace: str, metrics: Mapping[str, Any]) -> dict[str, int | float]:
    """Validate and filter before the tracker opens a run for this namespace."""
    if not isinstance(namespace, str) or METRIC_NAMESPACE_RE.fullmatch(namespace) is None:
        raise ValueError("experiment metric namespace must start with a letter and contain only letters, numbers, ._-")
    return numeric_metrics(metrics, namespace)


def numeric_metrics(value: Mapping[str, Any], prefix: str | None = None) -> dict[str, int | float]:
    metrics: dict[str, int | float] = {}
    collect_numeric(metrics, value, "" if prefix is None else f"{prefix}/")
    return metrics


def collect_numeric(metrics: dict[str, int | float], items: Mapping[str, Any], prefix: str, path: str = "") -> None:
    """Keep the output prefix separate so empty parents at the root still flatten to an empty path."""
    for raw_key, item in items.items():
        key = f"{path}/{raw_key}" if path else str(raw_key)
        if isinstance(item, Mapping):
            collect_numeric(metrics, item, prefix, key)
        elif isinstance(item, Real) and not isinstance(item, bool):
            number = float(item)
            if math.isfinite(number):
                metrics[prefix + key] = int(item) if isinstance(item, int) else number


def training_summary(event: TrainingExperimentEvent, run_id: str) -> dict[str, Any]:
    context = event.context
    metadata = {
        "commit_number": context.commit_number,
        "run_segment": context.run_segment,
        "run_step": context.run_step,
        "run_id": run_id,
        "scenario": context.scenario,
        "recipe": context.recipe,
        "backend": context.backend,
        "component": context.component,
        "training_job_id": event.training_job_id,
        "outcome": event.outcome,
        "source_artifact_ids": context.source_artifacts.artifact_ids,
        "produced_artifact_ids": event.produced_artifacts.artifact_ids,
    }
    return {f"reef/{key}": value for key, value in metadata.items() if value is not None}


class RunMetrics:
    """Counters, component configuration and metric definitions live for exactly one open run."""

    def __init__(self, run_id: str, model: str | None, context: TrainingExperimentContext) -> None:
        self.run_id = run_id
        self.model = model
        self.components: dict[str, str | None] = {}
        self.step_keys: set[str] = set()
        self.event_counts: dict[str, int] = {}
        self.defined_namespaces: set[str] = set()
        self.config = self.config_values(context)

    def register_component(self, context: TrainingExperimentContext) -> bool:
        """Remember each trainer's latest backend. Only its first row needs new axes."""
        component = context.component
        if component is None:
            return False
        first = component not in self.components
        self.components[component] = context.backend
        return first

    def config_values(self, context: TrainingExperimentContext) -> dict[str, Any]:
        """Describe a flat scenario or each component of a shared run."""
        reef: dict[str, Any] = {
            "scenario": context.scenario,
            "recipe": context.recipe,
            "backend": context.backend,
            "model": self.model,
            "run_segment": context.run_segment,
            "source_artifact_ids": context.source_artifacts.artifact_ids,
        }
        if context.component is not None:
            # Before the first row is written the run opens with just the initial component.
            components = self.components or {context.component: context.backend}
            reef["backend"] = None
            reef["components"] = {name: {"backend": backend} for name, backend in components.items()}
        return {"reef": reef}

    def namespace_row(
        self, namespace: str, numeric: Mapping[str, int | float], recovered: object
    ) -> tuple[str, dict[str, int | float]]:
        current = self.event_counts.get(namespace)
        if current is None:
            current = recovered if isinstance(recovered, int) and recovered >= 0 else 0
        self.event_counts[namespace] = current + 1
        axis = f"{namespace}/event"
        values = {axis: current, **numeric}
        if namespace == "operations":
            axis = "operations/time_seconds"
            values[axis] = time.time()
        return axis, values

    def training_row(self, event: TrainingExperimentEvent) -> tuple[dict[str, Any], dict[str, Any]]:
        summary = training_summary(event, self.run_id)
        # Context counters take precedence over backend steps that reset between jobs.
        values: dict[str, Any] = numeric_metrics(event.metrics, event.context.component)
        values.update(summary)
        values["train/step"] = event.context.run_step
        return values, summary

    def optimizer_rows(
        self, event: TrainingExperimentEvent, steps: Sequence[object], start: int
    ) -> Iterator[tuple[list[str], dict[str, int | float]]]:
        """Each optimizer row advances the restored counter. Bind new component keys to its exact axis once."""
        component = event.context.component
        prefix = "step" if component is None else f"{component}/step"
        index = start
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            values = {f"{prefix}/{key.removeprefix('train/')}": value for key, value in numeric_metrics(step).items()}
            new_keys: list[str] = []
            if component is not None:
                new_keys = [key for key in values if key not in self.step_keys]
                self.step_keys.update(new_keys)
            values[f"{prefix}/step"] = index
            values["reef/commit_number"] = event.context.commit_number
            yield new_keys, values
            index += 1
