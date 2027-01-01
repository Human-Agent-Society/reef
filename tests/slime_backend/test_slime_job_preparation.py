"""Slime job preparation: one job's data and objective into Slime's training payload rows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import rendered_job_data
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData, trajectories
from reef.train.objectives import TrainingSignal
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.sft import SftAlgorithm
from reef.train.slime_backend.preparation import prepare_slime_job, to_slime_rollout_data
from reef.train.step_scheduling import StepScheduling
from tests.support.chat_templates import CharTemplate
from tests.support.conversations import conversation
from tests.support.grouped_pg import GROUPED_PG_OBJECTIVE, PgAlgorithm
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.trajectories import policy_trajectory

SFT_OBJECTIVE = "tests.slime_backend.test_slime_job_preparation:SampleSftObjective"
TWO_EPOCH_OBJECTIVE = "tests.slime_backend.test_slime_job_preparation:TwoEpochObjective"


class SampleSftObjective(SftAlgorithm):
    name = "test-SampleSftObjective"

    def prepare_job(self, batch, state) -> TrainingSignal:
        """Package-test custom algorithm on the ``sft`` family; cookbook examples are not in the wheel."""
        trajectories(batch)
        return TrainingSignal(action="train", next_algorithm_state={"steps": int(state.get("steps", 0)) + 1})


class TwoEpochObjective(PgAlgorithm):
    name = "test-TwoEpochObjective"
    supports_multiple_epochs = True

    def prepare_job(self, batch, state):
        """A cookbook-shaped algorithm on the ``pg`` family that accepts a job of two passes over the batch."""
        del state
        return TrainingSignal(action="train", next_algorithm_state={}, advantages=(-1.0, 1.0))


def policy_batch() -> JobData:
    return JobData(
        "batch-1",
        (
            policy_trajectory(
                "i1",
                (1, 2),
                (0, 1),
                (-0.2, -0.15),
                1.0,
                "v0",
                topk_indices=((1, 2), (3, 4)),
                topk_log_probs=((-0.2, -0.9), (-0.15, -0.8)),
            ),
            policy_trajectory(
                "i2",
                (3, 4),
                (1, 1),
                (-0.1, -0.05),
                0.5,
                "v0",
                topk_indices=((5, 6), (7, 8)),
                topk_log_probs=((-0.1, -0.7), (-0.05, -0.6)),
            ),
        ),
    )


def grouped_policy_batch() -> JobData:
    return JobData(
        "batch-2",
        tuple(
            replace(sample, group_id=str(index))
            for index, group in enumerate(
                (
                    (
                        policy_trajectory("g1", (1, 2), (1,), (-0.1,), 0.2, artifact_id="v0"),
                        policy_trajectory("g2", (3, 4), (1,), (-0.2,), 0.8, artifact_id="v0"),
                    ),
                )
            )
            for sample in group
        ),
    )


def test_preparation_emits_framework_agnostic_sft_rows() -> None:
    for objective in ("sft", SFT_OBJECTIVE):
        prepared = prepare_slime_job(policy_batch(), objective, {}, StepScheduling(), step_size=1)
        assert prepared.payload is not None
        payload = prepared.payload
        assert payload["loss"] == "sft"
        assert "advantages" not in payload
        assert payload["samples"] == [
            ["i1", [1, 2], [0, 1], [-0.2, -0.15], 1.0],
            ["i2", [3, 4], [1, 1], [-0.1, -0.05], 0.5],
        ]


@pytest.mark.parametrize(
    ("batch", "objective", "advantages", "loss"),
    [
        (policy_batch(), "openclawrl", (1.0, 0.5), "openclawrl"),
        (grouped_policy_batch(), GROUPED_PG_OBJECTIVE, (-1.0, 1.0), "pg"),
    ],
)
def test_preparation_keeps_the_objectives_policy_signals(batch, objective, advantages, loss) -> None:
    prepared = prepare_slime_job(batch, objective, {}, StepScheduling(), step_size=1)
    assert prepared.payload is not None
    assert prepared.payload["loss"] == loss
    assert prepared.payload["advantages"] == pytest.approx(advantages)
    # The loss needs the sampler's log-probabilities of each row, in the job's order.
    assert [row[3] for row in prepared.payload["samples"]] == [
        list(sample.training["rollout_log_probs"]) for sample in batch.samples
    ]


@pytest.mark.parametrize(
    ("batch", "objective", "error", "message"),
    [
        (JobData("task", (TaskSample(Path("tasks/example")),)), "sft", TypeError, "unsupported sample"),
        (JobData("task", (TaskSample(Path("tasks/example")),)), SFT_OBJECTIVE, TypeError, "unsupported sample"),
        (policy_batch(), "unknown", ValueError, "unknown Slime objective"),
    ],
)
def test_preparation_rejects_unsupported_objective_batch_pairs(batch, objective, error, message) -> None:
    with pytest.raises(error, match=message):
        prepare_slime_job(batch, objective, {}, StepScheduling(), step_size=1)


def test_preparation_keeps_sao_samples_separate_and_ships_their_action_mask_and_source_fields() -> None:
    # SAO ships an 8-element row: the action mask (for skip-observation GAE) and the rollout's source fields (the
    # artifact that produced it, its creation time) have no slot in the policy 5-tuple. A sample without recorded
    # source fields still ships, with None. Each sample is its own rollout, also in a group, and the payload has no
    # advantages: the critic computes them in the backend.
    samples = (
        policy_trajectory(
            source_agent_record_id="i1",
            tokens=(5, 1, 2, 3),
            loss_mask=(1, 0, 1),
            action_mask=(1, 0, 1),
            rollout_log_probs=(-0.1, -0.2, -0.3),
            reward=0.9,
            artifact_id="artifact-3",
            rollout_created_at=1234.5,
        ),
        policy_trajectory("i2", (5, 1), (1,), (-0.1,), 0.5, action_mask=(1,)),
    )
    batch = JobData("math:sao:1", tuple(replace(sample, group_id="shared") for sample in samples))

    prepared = prepare_slime_job(batch, SLIME_ALGORITHMS["sao"], {}, StepScheduling(), step_size=1)
    assert prepared.payload is not None
    payload = prepared.payload

    assert payload["loss"] == "sao"
    assert "advantages" not in payload
    assert payload["rollout_ids"] == [0, 1]
    assert payload["samples"] == [
        ["i1", [5, 1, 2, 3], [1, 0, 1], [-0.1, -0.2, -0.3], 0.9, [1, 0, 1], "artifact-3", 1234.5],
        ["i2", [5, 1], [1], [-0.1], 0.5, [1], None, None],
    ]


def test_preparation_repeats_every_row_for_each_scheduled_epoch() -> None:
    samples = (
        policy_trajectory("g1", (1, 2), (1,), (-0.1,), 0.2, artifact_id="v0"),
        policy_trajectory("g2", (3, 4), (1,), (-0.2,), 0.8, artifact_id="v1"),
    )
    batch = JobData("batch-epochs", tuple(replace(sample, group_id="shared") for sample in samples))
    prepared = prepare_slime_job(batch, TWO_EPOCH_OBJECTIVE, {}, StepScheduling(epochs=2), step_size=1)
    assert prepared.payload is not None
    assert [row[0] for row in prepared.payload["samples"]] == ["g1", "g2", "g1", "g2"]
    # An algorithm that names no rollout unit trains each sample as its own rollout, also in a group.
    assert prepared.payload["rollout_ids"] == [0, 1, 2, 3]
    # Each wire row carries the producing artifact of the batch sample it repeats.
    assert prepared.payload["producing_artifact_ids"] == ["v0", "v1", "v0", "v1"]
    assert prepared.metrics["epochs"] == 2


@pytest.mark.integration
def test_a_recorded_rollout_trains_once_it_is_rendered_and_its_action_mask_is_its_loss_mask() -> None:
    """A trajectory of recorded calls carries no tensors and no action mask. The training component renders it; every
    trained token of the ``sao`` row is then an action."""
    batch = JobData("d", (make_trajectory((conversation("c1", 3),), 1.0),))
    (sample,) = trajectories(batch)
    assert not {"tokens", "action_mask"} & set(sample.training)
    objective = SLIME_ALGORITHMS["sao"]
    unrendered = prepare_slime_job(batch, objective, {}, StepScheduling(), step_size=1)
    assert unrendered.payload is not None
    with pytest.raises(ValueError):
        to_slime_rollout_data(unrendered.payload, resolve_loss_family(objective))

    rendered, left_out = rendered_job_data(batch, CharTemplate())
    prepared = prepare_slime_job(rendered, objective, {}, StepScheduling(), step_size=1)
    assert left_out == () and prepared.payload is not None
    (row,) = prepared.payload["samples"]
    loss_mask, action_mask = row[2], row[5]
    assert action_mask == loss_mask and any(action_mask)
    data = to_slime_rollout_data(prepared.payload, resolve_loss_family(objective))
    assert data["action_masks"] == data["loss_masks"] == [loss_mask]
    assert data["response_lengths"] == [len(loss_mask)] and data["tokens"] == [row[1]]


@pytest.mark.property
@given(st.integers(0, 100), st.lists(st.integers(1, 6), min_size=1, max_size=5))
@example(0, [1, 1])
@example(3, [4, 1, 6])
def test_sao_job_count_advances_once_per_batch_independently_of_optimizer_steps(initial, widths):
    state = {"steps": initial} if initial else {}
    for count, width in enumerate(widths, initial + 1):
        batch = JobData(
            f"math:data:{count}",
            tuple(policy_trajectory(f"i{i}", (5, 1), (1,), (-0.1,), 0.5, action_mask=(1,)) for i in range(width)),
        )
        before = dict(state)
        job = prepare_slime_job(batch, "sao", state, StepScheduling(), step_size=1)
        assert state == before
        assert job.metrics == {"steps": count, "rollouts": width, "optimizer_steps": width}
        assert job.next_algorithm_state == {"steps": count}
        state = job.next_algorithm_state
