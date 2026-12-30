"""Slime's job preparation: run the job's algorithm on its data, build Slime's training payload, and read it back.

``prepare_slime_job`` runs the job's algorithm (``TrainingSignal``, the type that every backend shares, in
``reef.train.objectives``) and turns its signal (loss family, advantages, next state) and the job's step schedule
into Slime's own wire rows (``build_slime_payload``). ``PreparedJob`` is that result. ``slime_payload_steps`` cuts
the payload into the steps that one Slime rollout trains, and ``to_slime_rollout_data`` converts it into Slime's
external rollout data. The policy row that most loss families build is ``reef.train.slime_backend.policy_rows``.
How the component cuts the job data into optimizer steps comes from its job parameters
(``reef.train.step_scheduling.StepScheduling``).
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from reef.protocol.training.job_data import JobData, trajectories
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.score_centering import sampler_topk_columns
from reef.train.slime_backend.schedule import MaterializedSchedule, schedule_job_data
from reef.train.step_scheduling import StepScheduling


@dataclass(frozen=True, slots=True)
class PreparedJob:
    """What the Slime component prepared from one job's data: the objective's signal as Slime's payload.

    ``action`` is ``train`` exactly when ``payload`` is given. A ``skip`` step
    (the objective skipped the job data) trains nothing. ``next_algorithm_state``
    is the objective's state after the job data, which the component keeps with
    the checkpoint it saves; ``metrics`` is the objective's telemetry.
    """

    action: Literal["train", "skip"]
    next_algorithm_state: Mapping[str, Any]
    metrics: Mapping[str, Any]
    payload: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.action not in ("train", "skip"):
            raise ValueError(f"a prepared job's action must be 'train' or 'skip', got {self.action!r}")
        if (self.action == "train") != (self.payload is not None):
            raise ValueError("a train job, and only a train job, carries a backend payload")
        if not isinstance(self.next_algorithm_state, Mapping) or not isinstance(self.metrics, Mapping):
            raise TypeError("a prepared job's next_algorithm_state and metrics must be mappings")


def prepare_slime_job(
    data: JobData,
    objective_reference: str,
    algorithm_state: Mapping[str, Any],
    scheduling: StepScheduling,
    *,
    step_size: int,
    sampler_topk: bool = False,
) -> PreparedJob:
    """Resolve the job's algorithm and produce its complete Slime training payload.

    ``objective_reference`` is the job's ``objective`` parameter. ``scheduling`` is the job's step schedule, which
    ``SlimeJobParameters`` already checked against the algorithm. ``step_size`` is Slime's
    ``--global-batch-size``, the rollouts in one optimizer step. ``sampler_topk`` adds each row's recorded sampler
    top-K, which score centering reads.
    """
    algorithm = resolve_objective(objective_reference)
    signal = algorithm.prepare_job(data, algorithm_state)
    if signal.action == "skip":
        return PreparedJob(
            action="skip",
            next_algorithm_state=signal.next_algorithm_state,
            metrics=signal.metrics,
        )
    schedule = schedule_job_data(data, algorithm.rollout_unit, scheduling, step_size=step_size)
    payload = build_slime_payload(data, algorithm, signal.advantages, schedule, sampler_topk=sampler_topk)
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
    family: SlimeAlgorithm,
    advantages: tuple[float, ...] | None,
    schedule: MaterializedSchedule,
    *,
    sampler_topk: bool = False,
) -> dict[str, Any]:
    """Slime's wire rows of ``data`` in the order ``schedule`` trains them, with its step layout.

    Rollout ids group the rows one optimizer step must keep together; the
    schedule may repeat rows (epochs), reorder rollouts (shuffle), and fixes
    the step layout (``external_step_sizes``). ``advantages`` has one value
    per trajectory, or is ``None``; raise ``ValueError`` for another length. ``family`` is the job's algorithm: it
    shapes each row, and its ``loss_family`` is the payload's ``loss``.
    Every list-valued field except ``external_step_sizes`` holds one entry per
    wire row, and the rows carry the schedule's rollout ids in emission order.
    """
    samples = trajectories(data)
    shape_row = family.shape_sample_row
    if advantages is not None and len(advantages) != len(samples):
        raise ValueError(f"advantages length {len(advantages)} does not match sample count {len(samples)}")
    payload: dict[str, Any] = {
        "samples": [shape_row(samples[row]) for row in schedule.row_indices],
        "rollout_ids": list(schedule.rollout_ids),
        "loss": family.loss_family,
        # Each wire row's producing artifact, in the schedule's row order: a schedule may repeat (epochs) and
        # reorder (shuffle) rows. It is training metadata, not a check.
        "producing_artifact_ids": [samples[row].artifact_id for row in schedule.row_indices],
    }
    if advantages is not None:
        payload["advantages"] = [advantages[row] for row in schedule.row_indices]
    if sampler_topk:
        payload.update(sampler_topk_columns(samples, schedule.row_indices))
    payload["external_step_sizes"] = list(schedule.step_sizes)
    return payload


def slime_payload_steps(
    payload: Mapping[str, Any], first: int, last: int, *, rollout_offsets: Sequence[int] | None = None
) -> dict[str, Any]:
    """The payload of optimizer steps ``first`` up to ``last`` (exclusive) of ``payload``, as one rollout trains it.

    ``payload`` is a payload that ``build_slime_payload`` made. The result
    holds the rows of those steps in order, with rollout ids that start at 0,
    the sizes of those steps, and every field that is not per row. Raise
    ``ValueError`` unless ``0 <= first < last`` and ``last`` is at most the
    payload's step count. When slicing a job repeatedly, pass the cumulative
    step sizes (starting at zero) as ``rollout_offsets`` to avoid scanning all
    preceding steps for every checkpoint.
    """
    step_sizes = payload["external_step_sizes"]
    if isinstance(first, bool) or isinstance(last, bool) or not 0 <= first < last <= len(step_sizes):
        raise ValueError(f"steps {first} to {last} are not a range of the payload's {len(step_sizes)} steps")
    # Step k holds the rollouts numbered from sum(step_sizes[:k]), and the rows carry the ids in order.
    if rollout_offsets is None:
        lowest, highest = sum(step_sizes[:first]), sum(step_sizes[:last])
    else:
        lowest, highest = rollout_offsets[first], rollout_offsets[last]
    rollout_ids = payload["rollout_ids"]
    begin, end = bisect.bisect_left(rollout_ids, lowest), bisect.bisect_left(rollout_ids, highest)
    steps = {
        key: value[begin:end] if isinstance(value, list) and key != "external_step_sizes" else value
        for key, value in payload.items()
    }
    steps["rollout_ids"] = [rollout_id - lowest for rollout_id in rollout_ids[begin:end]]
    steps["external_step_sizes"] = list(step_sizes[first:last])
    return steps


def to_slime_rollout_data(payload: Mapping[str, Any], family: SlimeAlgorithm) -> dict:
    """Validate and convert Reef rows into Slime's external rollout payload, for the loss family ``family`` that
    trains it. The payload's ``loss`` must be the family's ``loss_family``."""
    if not isinstance(payload, Mapping):
        raise ValueError("Reef training payload must be an object")

    samples = payload.get("samples")
    if not isinstance(samples, Sequence) or isinstance(samples, str | bytes) or not samples:
        raise ValueError(
            "Reef training payload contains no samples; inference responses must include non-empty training tensors"
        )

    loss = payload.get("loss")
    if loss != family.loss_family:
        raise ValueError(f"unsupported Reef training loss: {loss!r}; the loss family {family.loss_family!r} trains it")

    data = family.build_rollout_data(payload, samples)
    attach_producing_artifact_ids(data, payload, samples)
    enforce_spec_advantages(family, payload)
    return data


def attach_producing_artifact_ids(data: dict, payload: Mapping[str, Any], samples: Sequence) -> None:
    """Keep each sample's producing artifact beside Slime's policy rows, as training metadata."""
    artifact_ids = payload.get("producing_artifact_ids")
    if artifact_ids is None:
        return
    if (
        not isinstance(artifact_ids, Sequence)
        or isinstance(artifact_ids, str | bytes)
        or len(artifact_ids) != len(samples)
    ):
        raise ValueError("producing_artifact_ids must contain one value per sample")
    recorded = data.get("producing_artifact_ids")
    if recorded is not None and list(recorded) != list(artifact_ids):
        raise ValueError("loss-family row artifact IDs do not match the shared training payload")
    data["producing_artifact_ids"] = list(artifact_ids)


def enforce_spec_advantages(spec: SlimeAlgorithm, payload: Mapping[str, Any]) -> None:
    """Enforce the spec's advantage-presence contract on the wire payload."""
    advantages = payload.get("advantages")
    if spec.advantages == "required" and advantages is None:
        raise ValueError(f"{spec.loss_family} requires one Reef advantage per sample")
    if spec.advantages == "forbidden" and advantages is not None:
        raise ValueError(
            spec.forbidden_advantages_message
            or f"{spec.loss_family} advantages are computed by the training backend; the Reef payload must omit them"
        )
