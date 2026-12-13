"""Run a named weight recipe as one explicit job on the mounted trainer.

The named recipe selects the objective and job parameters for the installed backend. The trainer still
owns sample validation, job assembly, defaults and admission. A child cannot replace those stages or
install a backend. Only the trainer and the selection of trajectory sets can establish the sample kind.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.control.recipe.context import RunContext, object_copy
from reef.core.job_data import SAMPLE_KINDS, SampleKind
from reef.core.training_request import TrainingRequest, request_sets
from reef.core.values import JsonValue, canonical_json, require_text


def training_parameters(
    by_kind: Mapping[SampleKind, Mapping[str, Any]], kind: SampleKind | None, *, task_jobs_only: bool
) -> dict[str, JsonValue]:
    """Resolve the recipe's parameters without guessing which kind of samples an ID selects."""
    if task_jobs_only and kind != "task":
        raise ValueError("a task-only recipe requires a trainer that guarantees task samples")
    if kind is None:
        encoded = {canonical_json(object_copy(parameters)) for parameters in by_kind.values()}
        if set(by_kind) != set(SAMPLE_KINDS) or len(encoded) != 1:
            raise ValueError("an unknown sample kind requires the same recipe parameters for trajectory and task")
        kind = "trajectory"
    if kind not in by_kind:
        raise ValueError(f"the recipe has no training parameters for {kind} samples")
    parameters = object_copy(by_kind[kind])
    require_text(parameters.get("objective"), "the recipe's training objective")
    return parameters


async def run_training(
    ctx: RunContext, parameters_by_kind: Mapping[SampleKind, Mapping[str, Any]], *, task_jobs_only: bool
) -> JsonValue:
    """Train from a pinned start on explicit samples or trajectory sets and return the job and artifact IDs.

    Accept ``{start, samples, evaluation?}`` (a trigger supplies ``sample_ids`` for ``samples``) or
    ``{request: {train_from, samples?, sets?, text?, session?, artifact_id?}}``. The parent owns evaluation.
    Only the configured recipe supplies parameters, including algorithm options.
    """
    inputs = ctx.inputs
    if "request" in inputs:
        raw = inputs["request"]
        if set(inputs) != {"request"} or not isinstance(raw, dict):
            raise ValueError("a training recipe takes a request object or start and samples")
        if set(raw) - {"train_from", "samples", "sets", "text", "session", "artifact_id"}:
            raise ValueError("the recipe sets training parameters and objective; unsupported training request fields")
        fields = raw
    else:
        sample_keys = inputs.keys() & {"samples", "sample_ids"}
        if set(inputs) - {"start", "samples", "sample_ids", "evaluation"} or len(sample_keys) != 1:
            raise ValueError("a training recipe takes start, samples and optional evaluation")
        fields = {"train_from": inputs.get("start"), "samples": inputs.get("samples", inputs.get("sample_ids"))}

    require_text(fields.get("train_from"), "train_from")
    sets = request_sets(fields.get("sets"))
    kind = ctx.sample_kind
    if sets:
        if kind == "task":
            raise ValueError("a task trainer cannot train trajectory sets")
        kind = "trajectory"
    elif "samples" not in fields:
        raise ValueError("a training recipe requires samples or trajectory sets")
    parameters = training_parameters(parameters_by_kind, kind, task_jobs_only=task_jobs_only)
    body: dict[str, JsonValue] = {
        "text": "Train the named weight recipe",
        "session": "",
        "artifact_id": "",
        **fields,
        "parameters": parameters,
    }
    TrainingRequest.from_json(body)
    result = await ctx.train(body)
    return {
        "job_id": require_text(result.get("job_id"), "training job_id"),
        "artifact_id": require_text(result.get("artifact_id"), "training artifact_id"),
    }


__all__ = ["run_training"]
