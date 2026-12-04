"""Slime's job preparation: run the job's algorithm on its data and build Slime's training payload.

This module turns the algorithm's signal (loss family, advantages, next state)
and the job's step schedule into Slime's own wire rows (``build_slime_payload``), and cuts the payload
into the steps that one Slime rollout trains (``slime_payload_steps``).
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping
from typing import Any

from reef.train.objectives import RecipeObjectives
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.score_centering import sampler_topk_columns
from reef.train.slime_backend.schedule import MaterializedSchedule, schedule_job_data
from reef.train.slime_backend.signals import PreparedJob
from reef.train.step_scheduling import StepScheduling
from reef.train.types import JobData, trajectories


def prepare_slime_job(
    data: JobData,
    objective_reference: str,
    algorithm_state: Mapping[str, Any],
    scheduling: StepScheduling,
    *,
    step_size: int,
    objectives: RecipeObjectives,
    sampler_topk: bool = False,
) -> PreparedJob:
    """Resolve the job's algorithm and produce its complete Slime training payload.

    ``objective_reference`` is the job's ``objective`` parameter. ``scheduling`` is the job's step schedule, which
    ``SlimeJobParameters`` already checked against the algorithm. ``step_size`` is Slime's
    ``--global-batch-size``, the rollouts in one optimizer step. The algorithm and its loss family resolve through
    ``objectives``, the recipe's declaration, first. ``sampler_topk`` adds each row's recorded sampler top-K, which score
    centering reads.
    """
    algorithm = resolve_objective(objective_reference, objectives)
    signal = algorithm.prepare_job(data, algorithm_state)
    if signal.action == "skip":
        return PreparedJob(
            action="skip",
            next_algorithm_state=signal.next_algorithm_state,
            metrics=signal.metrics,
        )
    schedule = schedule_job_data(data, algorithm.rollout_unit, scheduling, step_size=step_size)
    payload = build_slime_payload(
        data,
        algorithm.loss_family,
        signal.advantages,
        schedule,
        objectives=objectives,
        sampler_topk=sampler_topk,
    )
    metrics = dict(signal.metrics)
    if schedule.epochs > 1:
        metrics.setdefault("epochs", schedule.epochs)
    metrics.setdefault("optimizer_steps", schedule.optimizer_steps)
    if schedule.dropped_rollouts:
        metrics.setdefault("dropped_rollouts", schedule.dropped_rollouts)
    if schedule.tail_rollouts:
        metrics.setdefault("partial_step_rollouts", schedule.tail_rollouts)
    return PreparedJob(
        action="train",
        payload=payload,
        next_algorithm_state=signal.next_algorithm_state,
        metrics=metrics,
    )


def build_slime_payload(
    data: JobData,
    loss_family: str,
    advantages: tuple[float, ...] | None,
    schedule: MaterializedSchedule,
    *,
    objectives: RecipeObjectives,
    sampler_topk: bool = False,
) -> dict[str, Any]:
    """Slime's wire rows of ``data`` in the order ``schedule`` trains them, with its step layout.

    Rollout ids group the rows one optimizer step must keep together; the
    schedule may repeat rows (epochs), reorder rollouts (shuffle), and fixes
    the step layout (``external_step_sizes``). ``advantages`` has one value
    per trajectory, or is ``None``; raise ``ValueError`` for another length. ``loss_family`` resolves through
    ``objectives`` first.
    Every list-valued field except ``external_step_sizes`` holds one entry per
    wire row, and the rows carry the schedule's rollout ids in emission order.
    """
    samples = trajectories(data)
    shape_row = resolve_loss_family(loss_family, objectives).shape_sample_row
    if advantages is not None and len(advantages) != len(samples):
        raise ValueError(f"advantages length {len(advantages)} does not match sample count {len(samples)}")
    payload: dict[str, Any] = {
        "samples": [shape_row(samples[row]) for row in schedule.row_indices],
        "rollout_ids": list(schedule.rollout_ids),
        "loss": loss_family,
        # Each wire row's producing artifact, in the schedule's row order: a schedule may repeat (epochs) and
        # reorder (shuffle) rows. It is training metadata, not a check; the samples class dropped stale
        # samples before the data formed.
        "producing_artifact_ids": [samples[row].artifact_id for row in schedule.row_indices],
    }
    if advantages is not None:
        payload["advantages"] = [advantages[row] for row in schedule.row_indices]
    if sampler_topk:
        payload.update(sampler_topk_columns(samples, schedule.row_indices))
    payload["external_step_sizes"] = list(schedule.step_sizes)
    return payload


def slime_payload_steps(payload: Mapping[str, Any], first: int, last: int) -> dict[str, Any]:
    """The payload of optimizer steps ``first`` up to ``last`` (exclusive) of ``payload``, as one rollout trains it.

    ``payload`` is a payload that ``build_slime_payload`` made. The result
    holds the rows of those steps in order, with rollout ids that start at 0,
    the sizes of those steps, and every field that is not per row. Raise
    ``ValueError`` unless ``0 <= first < last`` and ``last`` is at most the
    payload's step count.
    """
    step_sizes = payload["external_step_sizes"]
    if isinstance(first, bool) or isinstance(last, bool) or not 0 <= first < last <= len(step_sizes):
        raise ValueError(f"steps {first} to {last} are not a range of the payload's {len(step_sizes)} steps")
    # Step k holds the rollouts numbered from sum(step_sizes[:k]), and the rows carry the ids in order.
    lowest, highest = sum(step_sizes[:first]), sum(step_sizes[:last])
    rollout_ids = payload["rollout_ids"]
    begin, end = bisect.bisect_left(rollout_ids, lowest), bisect.bisect_left(rollout_ids, highest)
    steps = {
        key: value[begin:end] if isinstance(value, list) and key != "external_step_sizes" else value
        for key, value in payload.items()
    }
    steps["rollout_ids"] = [rollout_id - lowest for rollout_id in rollout_ids[begin:end]]
    steps["external_step_sizes"] = list(step_sizes[first:last])
    return steps
