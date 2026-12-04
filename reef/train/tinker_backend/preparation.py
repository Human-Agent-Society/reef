"""Turn one job's data into its Tinker optimizer steps: the algorithm's signal as rows, cut by the job's scheduling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.job_data import JobData, trajectories
from reef.train.objectives import RecipeObjectives
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.objectives import resolve_objective
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm, TokenRow
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss, ScoreCenteredLoss
from reef.train.tinker_backend.schedule import schedule_job_data
from reef.train.tinker_backend.settings import ScoreCentering


@dataclass(frozen=True)
class TinkerSteps:
    """The optimizer steps of one Tinker job.

    Values: either the algorithm trains the job's data, so ``loss`` is its Tinker loss and ``steps`` holds one
    or more non-empty tuples of rows, one per optimizer step in order; or it skipped the data, so ``loss`` is
    None and ``steps`` is empty. ``next_algorithm_state`` is the algorithm's state after the whole job data,
    and ``metrics`` its telemetry, with ``optimizer_steps`` (the number of steps) and ``dropped_rollouts``
    when it trains.
    Purpose: ``prepare_tinker_job`` makes it; the Tinker component trains it.
    """

    loss: TinkerAlgorithm | None
    steps: tuple[tuple[TokenRow, ...], ...]
    next_algorithm_state: Mapping[str, Any]
    metrics: Mapping[str, Any]

    def __post_init__(self) -> None:
        if (self.loss is None) != (not self.steps):
            raise ValueError("Tinker steps hold a loss exactly when they hold one or more optimizer steps")
        if any(not step for step in self.steps):
            raise ValueError("every Tinker optimizer step trains one or more rows")


def prepare_tinker_job(
    data: JobData,
    objective_reference: str,
    state: Mapping[str, Any],
    scheduling: StepScheduling,
    *,
    batch_size: int,
    kl_coef: float,
    score_centering: ScoreCentering | None,
    objectives: RecipeObjectives,
) -> TinkerSteps:
    """The optimizer steps of ``data`` under ``scheduling``, at most ``batch_size`` rollouts each.

    The job trains the algorithm that ``objective_reference`` names, which resolves through ``objectives``, the
    recipe's declaration, first; the algorithm is its Tinker loss, which must accept ``kl_coef``. With
    ``score_centering``, a policy loss trains as ``ScoreCenteredLoss``, which only an ``ImportanceSamplingLoss``
    may; a loss without advantages, such as ``sft``, trains as it is. The samples class already dropped stale
    samples. ``ValueError``: the loss refuses ``kl_coef``, score centering meets another policy loss, the algorithm
    gives no advantage for each trajectory of a policy loss, or a row is not trainable.
    """
    algorithm = resolve_objective(objective_reference, objectives)
    signal = algorithm.prepare_job(data, state)
    if signal.action == "skip":
        return TinkerSteps(None, (), signal.next_algorithm_state, signal.metrics)
    loss: TinkerAlgorithm = algorithm
    if score_centering is not None and loss.uses_advantages:
        if not isinstance(algorithm, ImportanceSamplingLoss):
            raise ValueError(
                f"score centering trains the importance_sampling family only, not {algorithm.loss_family!r}: it "
                "must match the policy gradient it corrects"
            )
        loss = ScoreCenteredLoss(score_centering)
    loss.check_kl_coef(kl_coef)
    items = trajectories(data)
    if not loss.uses_advantages:
        advantages: tuple[float, ...] = (0.0,) * len(items)
    elif signal.advantages is None or len(signal.advantages) != len(items):
        raise ValueError("Tinker policy training requires one advantage per trajectory")
    else:
        advantages = signal.advantages
    rows = [
        TokenRow.from_item(
            item, advantage, rollout_log_probs=loss.uses_rollout_log_probs, sampler_topk=loss.sampler_topk
        )
        for item, advantage in zip(items, advantages, strict=True)
    ]
    schedule = schedule_job_data(data, algorithm.rollout_unit, scheduling, step_size=batch_size)
    steps = tuple(tuple(rows[index] for index in step) for step in schedule.steps)
    return TinkerSteps(
        loss,
        steps,
        signal.next_algorithm_state,
        {**signal.metrics, "optimizer_steps": len(steps), "dropped_rollouts": schedule.dropped_rollouts},
    )
