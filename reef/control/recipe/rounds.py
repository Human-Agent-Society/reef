"""``Rounds``: a recipe that improves one artifact in rounds of rollouts, processing, training and scoring.

Round 0 scores the start artifact. Each later round takes five steps:

1. **rollouts**: an evaluation of the round's artifact on the rollout tasks. Its rollouts are the round's data.
2. **process**: the deployment's trajectory processor turns the rollouts into a trajectory set.
3. **train**: a training request trains the set, or the sets of every round, into a new artifact.
4. **score**: an evaluation of the new artifact on the scoring tasks.
5. **decide**: the round improved when its score is more than ``min_improvement`` above the best score before it.
   The procedure then takes the next round, or finishes.

Without the config ``score``, the rounds score on the rollout tasks themselves: the rollouts of a round also score
the artifact that made them, so a round has one evaluation. Round 1 makes its rollouts with the start artifact, which
gives the score of round 0, and each later round makes them with the artifact of the round before. Use it to raise
the score on one fixed set of tasks; the score then says nothing of other tasks.

The procedure activates no artifact: a person serves the best one. Its state holds every round and the number of
the best one, so a client reads the history in the recipe's status.

The procedure asks the trajectory processor for a set and reads its counts:

- The request is the config ``process`` with two more keys: ``evaluation_id``, the evaluation whose rollouts the run
  reads, and ``name``, a name for the trajectory set that the run writes, ``<set_prefix> round <number>``.
- The result holds ``set``, the name by which a training request names the set, and ``kept``, the number of
  rollouts kept. ``min_samples`` uses ``trajectory_count``, the number of trajectories in the set. A processor that
  omits ``trajectory_count`` gives the trajectory count in ``kept``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, Self, get_args

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Checkpoint, Finish, Invocation, StepRejectedError
from reef.core.plugins import PluginConfigError
from reef.protocol.base import JsonValue
from reef.protocol.recipe import Step, call

DataPolicy = Literal["all_rounds", "this_round"]
RolloutArtifact = Literal["best", "newest"]

#: The most rounds that a config can ask for.
MAX_ROUNDS = 20


@dataclass(frozen=True)
class EvaluatedTasks:
    """The tasks of one kind of evaluation of the rounds: the rollouts, or the scoring.

    Values: ``task_names`` is a non-empty tuple of distinct non-empty task names of the scenario's evaluation tasks.
    ``rollouts_per_task`` is a positive int. Purpose: ``RoundsSettings`` holds one for each kind.
    """

    task_names: tuple[str, ...]
    rollouts_per_task: int = 1

    @classmethod
    def from_config(cls, value: object, key: str) -> EvaluatedTasks:
        if not isinstance(value, Mapping) or not set(value) <= {"task_names", "rollouts_per_task"}:
            raise PluginConfigError(f"{key} is {{task_names, rollouts_per_task?}}")
        names, rollouts = value.get("task_names"), value.get("rollouts_per_task", 1)
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)
        ):
            raise PluginConfigError(f"{key}.task_names is a non-empty list of distinct task names")
        if type(rollouts) is not int or rollouts < 1:
            raise PluginConfigError(f"{key}.rollouts_per_task is a positive integer")
        return cls(tuple(names), rollouts)


@dataclass(frozen=True)
class RoundsSettings:
    """The config of ``Rounds``.

    Values:

    - ``start_artifact_id``: the non-empty ID of the artifact that round 0 scores and round 1 starts from.
    - ``rollout`` and ``score``: the ``EvaluatedTasks`` of the rollouts and of the scoring. They share no task name:
      a round scores on tasks that it makes no rollouts on. ``score`` is None for rounds that score an artifact
      with the rollouts that it makes (the module docstring): ``rollout_with`` is then ``newest``.
    - ``harness``: the ``harness`` of each evaluation request, a JSON object.
    - ``process``: the keys of each request to the trajectory processor, beside ``evaluation_id`` and ``name``.
    - ``set_prefix``: the non-empty prefix of the name of each round's set, ``<set_prefix> round <number>``.
    - ``data_policy``: ``all_rounds`` trains each round from the start artifact on the sets of every round;
      ``this_round`` trains from the round's artifact on the round's set.
    - ``rollout_with``: the artifact of a round's rollouts: the ``best`` one so far, or the ``newest``.
    - ``parameters``: the ``parameters`` of each training request, a JSON object.
    - ``training_recipe``: a named recipe that trains the round's sets. It supplies its own parameters.
    - ``max_concurrent_rollouts``: the limit of each evaluation, a positive int, or None for the deployment's.
    - ``max_rounds``: the rounds after round 0, from 1 to ``MAX_ROUNDS``.
    - ``patience``: the procedure finishes after this many rounds in a row that did not improve; None never does.
    - ``min_improvement``: a round improved when its score is more than this above the best score before it; from
      0 to 1.
    - ``min_samples``: the procedure finishes when a round keeps fewer trajectories; a positive int.
    - ``min_scored_fraction``: an evaluation scores an artifact only when at least this fraction of its scheduled
      rollouts has a score; above 0, at most 1. The rollouts without a score are failures of the infrastructure.

    Purpose: ``Rounds.from_config`` parses the recipe config into it.
    """

    start_artifact_id: str
    rollout: EvaluatedTasks
    score: EvaluatedTasks | None
    harness: Mapping[str, Any]
    process: Mapping[str, Any]
    set_prefix: str = "rounds"
    data_policy: DataPolicy = "all_rounds"
    rollout_with: RolloutArtifact = "best"
    parameters: Mapping[str, Any] | None = None
    max_concurrent_rollouts: int | None = None
    max_rounds: int = 3
    patience: int | None = None
    min_improvement: float = 0.0
    min_samples: int = 1
    min_scored_fraction: float = 1.0
    training_recipe: str | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> RoundsSettings:
        """Parse ``config``. Raise ``PluginConfigError`` for an unknown key, a missing ``start_artifact_id``,
        ``rollout``, ``score`` or ``harness``, a value outside its definition, or task lists that share a name."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(config) - known)
        if unknown:
            raise PluginConfigError(
                f"Rounds has unknown key(s) {', '.join(unknown)}; expected {', '.join(sorted(known))}"
            )
        start = config.get("start_artifact_id")
        if not isinstance(start, str) or not start:
            raise PluginConfigError("start_artifact_id is the non-empty ID of the artifact that the rounds start from")
        rollout = EvaluatedTasks.from_config(config.get("rollout"), "rollout")
        score = None if config.get("score") is None else EvaluatedTasks.from_config(config["score"], "score")
        shared = [] if score is None else sorted(set(rollout.task_names) & set(score.task_names))
        if shared:
            raise PluginConfigError(
                f"rollout and score share the tasks {', '.join(shared)}: a round scores on tasks that it makes no "
                "rollouts on"
            )
        harness, process, parameters = config.get("harness"), config.get("process", {}), config.get("parameters")
        if not isinstance(harness, Mapping) or not harness:
            raise PluginConfigError("harness is the harness of each evaluation request, a non-empty object")
        if not isinstance(process, Mapping) or {"evaluation_id", "name"} & set(process):
            raise PluginConfigError("process is an object without evaluation_id and name, which each round sets")
        if parameters is not None and not isinstance(parameters, Mapping):
            raise PluginConfigError("parameters is the parameters of each training request, an object")
        training_recipe = config.get("training_recipe")
        if training_recipe is not None:
            if (
                not isinstance(training_recipe, str)
                or not training_recipe.strip()
                or training_recipe.strip() != training_recipe
            ):
                raise PluginConfigError("training_recipe must name a recipe")
            if parameters is not None:
                raise PluginConfigError("training_recipe supplies its own parameters")
        prefix = config.get("set_prefix", "rounds")
        if not isinstance(prefix, str) or not prefix:
            raise PluginConfigError("set_prefix is a non-empty string")
        policy, rollout_with = config.get("data_policy", "all_rounds"), config.get("rollout_with", "best")
        if policy not in get_args(DataPolicy):
            raise PluginConfigError(f"data_policy is one of {', '.join(get_args(DataPolicy))}")
        if rollout_with not in get_args(RolloutArtifact):
            raise PluginConfigError(f"rollout_with is one of {', '.join(get_args(RolloutArtifact))}")
        if score is None and rollout_with != "newest":
            raise PluginConfigError(
                "without score, the rollouts of a round score its artifact, so rollout_with is newest"
            )
        fraction = config.get("min_scored_fraction", 1.0)
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
            raise PluginConfigError("min_scored_fraction is a number above 0 and at most 1")
        concurrent, max_rounds = config.get("max_concurrent_rollouts"), config.get("max_rounds", 3)
        patience, samples = config.get("patience"), config.get("min_samples", 1)
        improvement = config.get("min_improvement", 0.0)
        if concurrent is not None and (type(concurrent) is not int or concurrent < 1):
            raise PluginConfigError("max_concurrent_rollouts is a positive integer")
        if type(max_rounds) is not int or not 1 <= max_rounds <= MAX_ROUNDS:
            raise PluginConfigError(f"max_rounds is an integer from 1 to {MAX_ROUNDS}")
        if patience is not None and (type(patience) is not int or not 1 <= patience <= MAX_ROUNDS):
            raise PluginConfigError(f"patience is an integer from 1 to {MAX_ROUNDS}")
        if isinstance(improvement, bool) or not isinstance(improvement, (int, float)) or not 0 <= improvement <= 1:
            raise PluginConfigError("min_improvement is a number from 0 to 1")
        if type(samples) is not int or samples < 1:
            raise PluginConfigError("min_samples is a positive integer")
        return cls(
            start_artifact_id=start,
            rollout=rollout,
            score=score,
            harness=dict(harness),
            process=dict(process),
            training_recipe=training_recipe,
            set_prefix=prefix,
            data_policy=policy,
            rollout_with=rollout_with,
            parameters=None if parameters is None else dict(parameters),
            max_concurrent_rollouts=concurrent,
            max_rounds=max_rounds,
            patience=patience,
            min_improvement=float(improvement),
            min_samples=samples,
            min_scored_fraction=float(fraction),
        )


def scored_mean(result: Mapping[str, JsonValue], tasks: EvaluatedTasks, min_scored_fraction: float | None) -> float:
    """The mean score of the evaluation ``result`` of ``tasks``. Raise ``StepRejectedError`` when no rollout has a
    score, and, with ``min_scored_fraction``, when fewer than that fraction of the scheduled rollouts of ``tasks``
    has one: such an evaluation does not score an artifact."""
    mean = result.get("mean_score")
    if isinstance(mean, bool) or not isinstance(mean, (int, float)):
        raise StepRejectedError("no rollout of the evaluation has a score")
    if min_scored_fraction is not None:
        evaluation = result.get("evaluation")
        scores = evaluation.get("scores") if isinstance(evaluation, Mapping) else None
        scored = 0
        for row in scores if isinstance(scores, list) else []:
            values = row.get("scores") if isinstance(row, Mapping) else None
            for value in values if isinstance(values, list) else []:
                scored += not isinstance(value, bool) and isinstance(value, (int, float))
        scheduled = len(tasks.task_names) * tasks.rollouts_per_task
        if scored < min_scored_fraction * scheduled:
            raise StepRejectedError(f"only {scored} of {scheduled} scheduled rollouts have scores")
    return float(mean)


def stored_rounds(state: Mapping[str, JsonValue]) -> tuple[list[dict[str, Any]], str, int]:
    """The rounds of the procedure's state ``state``, each as a copy, its phase, and the number of its best round,
    which is 0 while round 0 has no score. Raise ``ValueError`` for a state that ``Rounds`` did not write."""
    rounds, phase, best = state.get("rounds"), state.get("phase"), state.get("best")
    if not isinstance(rounds, list) or not rounds or not all(isinstance(item, Mapping) for item in rounds):
        raise ValueError("the state of Rounds holds its rounds")
    if not isinstance(phase, str) or (best is not None and type(best) is not int):
        raise ValueError("the state of Rounds holds its phase and its best round")
    return [dict(item) for item in rounds if isinstance(item, Mapping)], phase, 0 if best is None else best


def stored(rounds: list[dict[str, Any]], phase: str, best: int) -> dict[str, Any]:
    """The state of ``Rounds`` with ``rounds``, in the step ``phase``, with the best round ``best``."""
    return {"phase": phase, "rounds": rounds, "best": best}


@dataclass(frozen=True)
class Rounds(Recipe):
    """Improves an artifact in rounds (the module docstring gives the steps).

    Values: ``settings`` is the procedure's ``RoundsSettings``.

    State: ``{"phase", "rounds", "best"}``. ``phase`` names the step that runs: ``base`` (the scoring of round 0),
    ``rollout``, ``process``, ``train`` or ``score``. ``rounds`` holds one object for each round, in order, with what
    the round made so far: ``number``, ``artifact_id`` (the artifact of its rollouts), ``rollout``
    (``evaluation_id``, ``mean_score``), ``set``, ``kept`` and any ``trajectory_count``, ``training`` (``request_id``,
    ``job_id``), ``new_artifact_id``, ``score`` (``evaluation_id``, ``mean_score``) and ``improved``. Round 0 has only
    ``number``, ``new_artifact_id`` (the start artifact) and ``score``. ``best`` is the number of the first round
    to reach the highest score, or None before round 0 has its score.

    Purpose: a runtime can call this recipe.
    """

    settings: RoundsSettings

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(RoundsSettings.from_config(config))

    async def run(self, ctx: Invocation) -> Checkpoint:
        """Train each round locally or call a named recipe with this round's sets and pinned start."""
        if "start" in ctx.inputs and ctx.inputs["start"] != self.settings.start_artifact_id:
            raise ValueError("the requested start differs from the configured start_artifact_id")
        result = ctx.result
        if self.settings.training_recipe and isinstance(ctx.state, dict) and ctx.state.get("phase") == "train":
            if not isinstance(ctx.child_result, dict) or not ctx.child_result.get("artifact_id"):
                raise ValueError("the round's training recipe must return an artifact_id")
            result = ctx.child_result
        following, state = self.next_step(ctx.state, ctx.completed, result)
        if isinstance(following, Step):
            if following.kind == "train" and self.settings.training_recipe:
                return Checkpoint(
                    call(
                        "recipe.run", name=self.settings.training_recipe, inputs={"request": dict(following.request)}
                    ),
                    state,
                )
            if following.kind == "process" and ctx.run_id is not None:
                # A restart reuses this name. A sibling round cannot overwrite the same set.
                name = f"{following.request['name']} {ctx.run_id}"
                following = call("process", **{**following.request, "name": name})
        return Checkpoint(following, state)

    def evaluation(self, artifact_id: str, tasks: EvaluatedTasks) -> Step:
        request: dict[str, Any] = {
            "artifact_id": artifact_id,
            "harness": dict(self.settings.harness),
            "task_names": list(tasks.task_names),
            "rollouts_per_task": tasks.rollouts_per_task,
        }
        if self.settings.max_concurrent_rollouts is not None:
            request["max_concurrent_rollouts"] = self.settings.max_concurrent_rollouts
        return call("evaluate", **request)

    def decide(
        self, rounds: list[dict[str, Any]], scored: dict[str, Any], evaluation_id: JsonValue, mean: float, best: int
    ) -> tuple[Finish | None, int]:
        """Give the round ``scored`` of ``rounds`` its score ``mean`` of the evaluation ``evaluation_id``, and say
        whether it improved on the best round ``best``. Return the end of the procedure, or None to go on, and the
        best round now."""
        settings = self.settings
        scored["score"] = {"evaluation_id": evaluation_id, "mean_score": mean}
        number: int = scored["number"]
        if number == 0:
            best = 0
        else:
            before = Fraction(str(rounds[best]["score"]["mean_score"]))
            # Decimal values, so that binary rounding does not turn two equal scores into an improvement.
            scored["improved"] = Fraction(str(mean)) - before > Fraction(str(settings.min_improvement))
            if Fraction(str(mean)) > before:
                best = number
        if number >= settings.max_rounds:
            return Finish(f"the procedure ran its {settings.max_rounds} rounds"), best
        flat = 0
        for item in reversed(rounds[1 : number + 1]):
            if item.get("improved") is not False:
                break
            flat += 1
        if settings.patience is not None and flat >= settings.patience:
            return Finish(f"the score did not improve in the last {flat} rounds"), best
        return None, best

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish, JsonValue]:
        settings = self.settings
        start = settings.start_artifact_id
        if not isinstance(state, Mapping) or result is None:
            base: dict[str, Any] = {"number": 0, "new_artifact_id": start}
            if settings.score is None:
                # The rollouts of round 1 score the start artifact.
                opened: dict[str, Any] = {
                    "phase": "rollout",
                    "rounds": [base, {"number": 1, "artifact_id": start}],
                    "best": None,
                }
                return self.evaluation(start, settings.rollout), opened
            first: dict[str, Any] = {"phase": "base", "rounds": [base], "best": None}
            return self.evaluation(start, settings.score), first
        rounds, phase, best = stored_rounds(state)
        current = rounds[-1]

        if phase == "rollout":
            if settings.score is None:
                mean = scored_mean(result, settings.rollout, settings.min_scored_fraction)
                finish, best = self.decide(rounds, rounds[-2], result["evaluation_id"], mean, best)
                if finish is not None:
                    # The rollouts scored the last artifact: no round trains them.
                    return finish, stored(rounds[:-1], "rollout", best)
            else:
                mean = scored_mean(result, settings.rollout, None)
            current["rollout"] = {"evaluation_id": result["evaluation_id"], "mean_score": mean}
            name = f"{settings.set_prefix} round {current['number']}"
            request = {**settings.process, "evaluation_id": result["evaluation_id"], "name": name}
            return call("process", **request), stored(rounds, "process", best)

        if phase == "process":
            kept, written = result.get("kept"), result.get("set")
            if type(kept) is not int or kept < 0 or not isinstance(written, str) or not written:
                raise StepRejectedError("the trajectory processor's result names no set and no kept count")
            trajectory_count = result.get("trajectory_count", kept)
            if type(trajectory_count) is not int or trajectory_count < 0:
                raise StepRejectedError("the trajectory processor's trajectory_count must be a non-negative integer")
            current["set"], current["kept"] = written, kept
            if "trajectory_count" in result:
                current["trajectory_count"] = trajectory_count
            if trajectory_count < settings.min_samples:
                reason = (
                    f"round {current['number']} kept {trajectory_count} trajectories, "
                    f"fewer than {settings.min_samples}"
                )
                return Finish(reason), stored(rounds, "process", best)
            every = settings.data_policy == "all_rounds"
            sets = [item["set"] for item in rounds if "set" in item] if every else [current["set"]]
            training: dict[str, Any] = {
                "text": f"{settings.set_prefix} round {current['number']}",
                "session": "",
                "artifact_id": "",
                "sets": [{"name": name} for name in sets],
                "train_from": start if every else current["artifact_id"],
            }
            if settings.parameters:
                training["parameters"] = dict(settings.parameters)
            return call("train", **training), stored(rounds, "train", best)

        if phase == "train":
            new_artifact_id = result.get("artifact_id")
            if not isinstance(new_artifact_id, str) or not new_artifact_id:
                raise StepRejectedError("the training step's result names no artifact")
            current["training"] = {"request_id": result.get("request_id"), "job_id": result.get("job_id")}
            current["new_artifact_id"] = new_artifact_id
            if settings.score is None:
                rounds.append({"number": current["number"] + 1, "artifact_id": new_artifact_id})
                return self.evaluation(new_artifact_id, settings.rollout), stored(rounds, "rollout", best)
            return self.evaluation(new_artifact_id, settings.score), stored(rounds, "score", best)

        # A scoring on the scoring tasks ended: of round 0 (``base``) or of a later round (``score``).
        if settings.score is None:
            raise ValueError(f"the state of Rounds without score has no phase {phase!r}")
        mean = scored_mean(result, settings.score, settings.min_scored_fraction)
        finish, best = self.decide(rounds, current, result["evaluation_id"], mean, best)
        if finish is not None:
            return finish, stored(rounds, phase, best)
        newest = settings.rollout_with == "newest"
        artifact_id = current["new_artifact_id"] if newest else rounds[best]["new_artifact_id"]
        rounds.append({"number": current["number"] + 1, "artifact_id": artifact_id})
        return self.evaluation(artifact_id, settings.rollout), stored(rounds, "rollout", best)


__all__ = ["EvaluatedTasks", "Rounds", "RoundsSettings"]
