"""Run a named weight recipe as one explicit job on the mounted trainer.

The named recipe selects the objective and job parameters for the installed backend. The trainer still
owns sample validation, job assembly, defaults and admission. A child cannot replace those stages or
install a backend. Only the trainer and the selection of sets can establish the sample kind.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.control.recipe.context import Invocation
from reef.core.training_request import TrainingRequest
from reef.core.values import JsonValue, require_text
from reef.protocol.base import object_copy
from reef.protocol.recipe import call
from reef.protocol.training import request_sets
from reef.protocol.training.job_data import SampleKind


def training_parameters(by_kind: Mapping[SampleKind, Mapping[str, Any]], kind: SampleKind) -> dict[str, JsonValue]:
    """Resolve the parameters for the selected collection kind."""
    if kind not in by_kind:
        raise ValueError(f"the recipe has no training parameters for {kind} samples")
    parameters = object_copy(by_kind[kind])
    require_text(parameters.get("objective"), "the recipe's training objective")
    return parameters


async def run_training(
    ctx: Invocation, parameters_by_kind: Mapping[SampleKind, Mapping[str, Any]], *, task_jobs_only: bool
) -> JsonValue:
    """Train on trajectory sets or benchmarks with the named recipe's backend parameters."""
    inputs = ctx.inputs
    if "request" in inputs:
        raw = inputs["request"]
        if set(inputs) != {"request"} or not isinstance(raw, dict):
            raise ValueError("a training recipe takes a request object or start and sets")
        if set(raw) - {"train_from", "sets", "text", "session", "artifact_id"}:
            raise ValueError("the recipe sets training parameters and objective; unsupported training request fields")
        fields = raw
    else:
        if set(inputs) - {"start", "sets", "evaluation"}:
            raise ValueError("a training recipe takes start, sets and optional evaluation")
        fields = {"train_from": inputs.get("start"), "sets": inputs.get("sets")}

    require_text(fields.get("train_from"), "train_from")
    sets = request_sets(fields.get("sets"))
    if not sets:
        raise ValueError("a training recipe requires trajectory sets or benchmarks")
    kind: SampleKind = "trajectory" if sets[0].kind == "set" else "task"
    if ctx.sample_kind is not None and ctx.sample_kind != kind:
        raise ValueError(f"a {ctx.sample_kind} trainer cannot train {kind} data")
    if task_jobs_only and ctx.sample_kind != "task":
        raise ValueError("a task-only recipe requires a trainer that guarantees task samples")
    parameters = training_parameters(parameters_by_kind, kind)
    body: dict[str, JsonValue] = {
        "text": "Train the named weight recipe",
        "session": "",
        "artifact_id": "",
        **fields,
        "parameters": parameters,
    }
    TrainingRequest.from_command(body)
    result = await call("train", **body)
    return {
        "job_id": require_text(result.get("job_id"), "training job_id"),
        "artifact_id": require_text(result.get("artifact_id"), "training artifact_id"),
    }


__all__ = ["run_training"]
