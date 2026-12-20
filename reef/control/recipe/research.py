"""Compare named training recipes against a fixed starting artifact on the same evaluation tasks.

These recipes request real work on the mounted weight trainer. Use ``isolated_training: true`` and allow
``evaluate`` and ``train`` in the run settings to compare candidates without automatic activation.
With ``live_training: true`` the trainer's normal activation policy can serve candidates before the study ends.
Every job uses training capacity and the mounted trainer's stages. The parent only reports a winner.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Invocation
from reef.core.evaluation import ArtifactEvaluationSettings
from reef.core.plugins import PluginConfigError
from reef.protocol.base import JsonValue, object_copy, require_text
from reef.protocol.evaluation.scores import RolloutScores, mean_score
from reef.protocol.recipe import call
from reef.protocol.training import TrainingSource, request_sets


def distinct_names(value: object, field: str) -> tuple[str, ...]:
    """Check and copy the ordered list of candidate names."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    names = tuple(require_text(name, field) for name in value)
    if len(set(names)) != len(names):
        raise ValueError(f"{field} must be distinct")
    return names


def score_value(value: object, field: str) -> float:
    """Accept any finite numeric score, including zero and negative scores."""
    if isinstance(value, int | float) and not isinstance(value, bool) and -math.inf < value < math.inf:
        try:
            return float(value)
        except OverflowError as exc:
            raise ValueError(f"{field} exceeds the range of a score") from exc
    raise ValueError(f"{field} must be a finite number")


def evaluation_request(value: object) -> dict[str, JsonValue]:
    """Validate a fixed harness and task list before starting any training or evaluation."""
    keys = {"task_names", "harness", "rollouts_per_task", "max_concurrent_rollouts"}
    if not isinstance(value, Mapping) or set(value) - keys:
        raise ValueError("evaluation takes task_names, harness, rollouts_per_task and max_concurrent_rollouts")
    settings = ArtifactEvaluationSettings.from_json(value)
    if not settings.task_names:
        raise ValueError("evaluation requires a non-empty task_names list")
    return object_copy(value)


async def evaluate_artifact(artifact_id: str, evaluation: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Score an artifact only when every requested rollout has a result and the reported mean agrees."""
    result = await call("evaluate", **evaluation, artifact_id=artifact_id)
    policy = result.get("evaluation")
    scores = RolloutScores.from_json(policy.get("scores") if isinstance(policy, dict) else None)
    tasks = [task for task, _ in scores.tasks]
    expected = evaluation["task_names"]
    if (
        not isinstance(expected, list)
        or len(tasks) != len(expected)
        or set(tasks) != set(expected)
        or scores.count != evaluation.get("rollouts_per_task", 1)
        or scores.failed_count()
    ):
        raise ValueError("the evaluation must score every requested task and rollout")
    score = score_value(result.get("mean_score"), "mean_score")
    if mean_score(scores.rollouts()) != score:
        raise ValueError("mean_score differs from the evaluation's rollout scores")
    return {
        "artifact_id": artifact_id,
        "evaluation_id": require_text(result.get("evaluation_id"), "evaluation_id"),
        "mean_score": score,
    }


def training_sets(value: object) -> tuple[TrainingSource, ...]:
    sets = request_sets(value)
    if not sets:
        raise ValueError("supply trajectory sets or benchmarks")
    return sets


@dataclass(frozen=True, kw_only=True)
class TrainAndScore(Recipe):
    """Train once on the configured sets with optional backend parameters, then score the new artifact.

    A parent supplies ``start`` and ``evaluation``. The child returns artifact_id, evaluation_id and mean_score.
    """

    sets: tuple[TrainingSource, ...]
    parameters: dict[str, JsonValue]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        try:
            if set(config) - {"sets", "parameters"}:
                raise ValueError("TrainAndScore takes sets and optional parameters")
            return cls(
                sets=training_sets(config.get("sets")),
                parameters=object_copy(config.get("parameters", {})),
            )
        except ValueError as exc:
            raise PluginConfigError(f"invalid TrainAndScore config: {exc}") from exc

    async def run(self, ctx: Invocation) -> JsonValue:
        start = require_text(ctx.inputs.get("start"), "start")
        evaluation = evaluation_request(ctx.inputs.get("evaluation"))
        if ctx.inputs.keys() & {"sample_ids", "samples"}:
            raise ValueError("select training data with sets")
        if "sets" in ctx.inputs and training_sets(ctx.inputs["sets"]) != self.sets:
            raise ValueError("the requested sets differ from the configured sets")
        job = await call(
            "train",
            text="Train one research candidate",
            session="",
            artifact_id="",
            train_from=start,
            sets=[source.selector() for source in self.sets],
            parameters=self.parameters,
        )
        artifact = require_text(job.get("artifact_id"), "training artifact_id")
        return await evaluate_artifact(artifact, evaluation)


@dataclass(frozen=True, kw_only=True)
class AutoResearcher(Recipe):
    """Score the input artifact ``start``, then call the named candidates in order with the same start and evaluation.

    Config holds a nonempty list of distinct child names, one evaluation request without an artifact and an
    optional finite target_score. For a plain weight recipe, supply sets in the config or the run inputs.
    The parent scores each trained artifact unless the child already scored it, as TrainAndScore does.
    At the target or the end of the list, return the highest scoring entry and all the results in order.
    Ties keep the earlier entry. A null recipe names the baseline.
    """

    candidates: tuple[str, ...]
    evaluation: dict[str, JsonValue]
    target_score: float | None = None
    sets: tuple[TrainingSource, ...] | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        try:
            if set(config) - {"candidates", "evaluation", "target_score", "sets"}:
                raise ValueError("AutoResearcher takes candidates, evaluation and optional target_score and sets")
            return cls(
                candidates=distinct_names(config.get("candidates"), "candidates"),
                evaluation=evaluation_request(config.get("evaluation")),
                target_score=score_value(config["target_score"], "target_score") if "target_score" in config else None,
                sets=training_sets(config["sets"]) if "sets" in config else None,
            )
        except ValueError as exc:
            raise PluginConfigError(f"invalid AutoResearcher config: {exc}") from exc

    async def run(self, ctx: Invocation) -> JsonValue:
        start = require_text(ctx.inputs.get("start"), "start")
        inputs: dict[str, JsonValue] = {"start": start, "evaluation": self.evaluation}
        if ctx.inputs.keys() & {"samples", "sample_ids"}:
            raise ValueError("select training data with sets")
        sets = self.sets
        if "sets" in ctx.inputs:
            if sets is not None:
                raise ValueError("supply sets once, in the recipe or the run inputs")
            sets = training_sets(ctx.inputs["sets"])
        if sets is not None:
            inputs["sets"] = [source.selector() for source in sets]
        best = await evaluate_artifact(start, self.evaluation)
        best["recipe"] = None
        best_score = score_value(best["mean_score"], "mean_score")
        results: list[JsonValue] = [best]
        for name in self.candidates:
            if self.target_score is not None and best_score >= self.target_score:
                break
            candidate = await call("recipe.run", name=name, inputs=inputs)
            if not isinstance(candidate, dict):
                raise ValueError(f"candidate {name!r} must return a trained or scored artifact")
            artifact = require_text(candidate.get("artifact_id"), "artifact_id")
            if "mean_score" not in candidate and "evaluation_id" not in candidate:
                require_text(candidate.get("job_id"), "job_id")
                candidate = await evaluate_artifact(artifact, self.evaluation)
            score = score_value(candidate.get("mean_score"), "mean_score")
            entry: dict[str, JsonValue] = {
                "recipe": name,
                "artifact_id": artifact,
                "evaluation_id": require_text(candidate.get("evaluation_id"), "evaluation_id"),
                "mean_score": score,
            }
            results.append(entry)
            if score > best_score:
                best, best_score = entry, score
        return {**best, "results": results}


__all__ = ["AutoResearcher", "TrainAndScore"]
