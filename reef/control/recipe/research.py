"""Compare named training programs against a fixed starting artifact on the same evaluation tasks.

These programs request live work on the mounted weight trainer. Use ``live_training: true`` and allow
``evaluate`` and ``train`` in RecipeRuns. Set ``activation: {module: never}`` on the mounted recipe if the
comparison must leave serving unchanged. The programs only report a winner. The trainer still commits
checkpoints, counts samples as trained and applies its activation rule to training and evaluation results.
Explicit ``train_from`` keeps the default training start in place. Use a separate scenario for isolated trials.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Self

from reef.control.recipe.program import RecipeProgram, RunContext, object_copy
from reef.core.evaluation import ArtifactEvaluationSettings, RolloutScores, mean_score
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue, require_text


def distinct_names(value: object, field: str) -> tuple[str, ...]:
    """Check and copy the ordered list of candidate names or sample IDs."""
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


async def evaluate_artifact(
    ctx: RunContext, artifact_id: str, evaluation: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Score an artifact only when every requested rollout has a result and the reported mean agrees."""
    result = await ctx.evaluate({**evaluation, "artifact_id": artifact_id})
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


class TrainAndScore(RecipeProgram):
    """Train once on the configured sample IDs with optional backend parameters, then score the new artifact.

    A parent supplies ``start`` and ``evaluation``. The child returns artifact_id, evaluation_id and mean_score.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        if set(config) - {"samples", "parameters"}:
            raise ValueError("TrainAndScore takes samples and optional parameters")
        self.samples = distinct_names(config.get("samples"), "samples")
        self.parameters = object_copy(config.get("parameters", {}))

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        try:
            return cls(object_copy(config))
        except ValueError as exc:
            raise PluginConfigError(f"invalid TrainAndScore config: {exc}") from exc

    async def run(self, ctx: RunContext) -> JsonValue:
        start = require_text(ctx.inputs.get("start"), "start")
        evaluation = evaluation_request(ctx.inputs.get("evaluation"))
        job = await ctx.train(
            {
                "text": "Train one research candidate",
                "session": "",
                "artifact_id": "",
                "train_from": start,
                "samples": list(self.samples),
                "parameters": self.parameters,
            }
        )
        artifact = require_text(job.get("artifact_id"), "training artifact_id")
        return await evaluate_artifact(ctx, artifact, evaluation)


class AutoResearcher(RecipeProgram):
    """Score the input artifact ``start``, then call the named candidates in order with the same start and evaluation.

    Config holds a nonempty list of distinct child names, one evaluation request without an artifact and an
    optional finite target_score. Each child must return a scored artifact as TrainAndScore does. At the target
    or the end of the list, return the highest scoring entry and all the results in order. Ties keep the earlier
    entry. A null recipe names the baseline.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        if set(config) - {"candidates", "evaluation", "target_score"}:
            raise ValueError("AutoResearcher takes candidates, evaluation and optional target_score")
        self.candidates = distinct_names(config.get("candidates"), "candidates")
        self.evaluation = evaluation_request(config.get("evaluation"))
        self.target_score = score_value(config["target_score"], "target_score") if "target_score" in config else None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        try:
            return cls(object_copy(config))
        except ValueError as exc:
            raise PluginConfigError(f"invalid AutoResearcher config: {exc}") from exc

    async def run(self, ctx: RunContext) -> JsonValue:
        start = require_text(ctx.inputs.get("start"), "start")
        best = await evaluate_artifact(ctx, start, self.evaluation)
        best["recipe"] = None
        best_score = score_value(best["mean_score"], "mean_score")
        results: list[JsonValue] = [best]
        for name in self.candidates:
            if self.target_score is not None and best_score >= self.target_score:
                break
            candidate = await ctx.run_recipe(name, {"start": start, "evaluation": self.evaluation})
            if not isinstance(candidate, dict):
                raise ValueError(f"candidate {name!r} must return a scored artifact")
            score = score_value(candidate.get("mean_score"), "mean_score")
            entry: dict[str, JsonValue] = {
                "recipe": name,
                "artifact_id": require_text(candidate.get("artifact_id"), "artifact_id"),
                "evaluation_id": require_text(candidate.get("evaluation_id"), "evaluation_id"),
                "mean_score": score,
            }
            results.append(entry)
            if score > best_score:
                best, best_score = entry, score
        return {**best, "results": results}


__all__ = ["AutoResearcher", "TrainAndScore"]
