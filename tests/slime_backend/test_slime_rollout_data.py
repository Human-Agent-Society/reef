"""Slime's wire data: the payload a job's batch becomes, and the rollout data the workers receive.

These are deterministic Python operations: the step schedule, rollout IDs,
advantages and log-prob shapes, without workers or Ray.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations, product

import pytest

from reef.protocol.training.job_data import JobData
from reef.train.slime_backend import preparation
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.preparation import build_slime_payload, to_slime_rollout_data
from reef.train.slime_backend.schedule import schedule_job_data
from reef.train.step_scheduling import StepScheduling
from tests.support.grouped_pg import GROUPED_PG_OBJECTIVE
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.trajectories import policy_trajectory


def wire_row(
    source_id: str,
    *,
    tokens: tuple[int, ...] = (10, 11, 12),
    loss_mask: tuple[int, ...] = (1, 1),
    log_probs: tuple[float, ...] = (-0.1, -0.2),
    reward: float = 0.5,
) -> list[object]:
    """Build one framework-agnostic row emitted by Reef's remote handle."""

    return [source_id, list(tokens), list(loss_mask), list(log_probs), reward]


def wire_payload(
    *,
    log_probs: object = "default",
    advantages: object = "default",
    loss: str = "pg",
) -> dict:
    if log_probs == "default":
        rows = [wire_row("a"), wire_row("b", reward=1.0), wire_row("c", reward=-1.0)]
    else:
        rows = [
            wire_row("a", log_probs=tuple(log_probs[0])),
            wire_row("b", log_probs=tuple(log_probs[1]), reward=1.0),
            wire_row("c", log_probs=tuple(log_probs[2]), reward=-1.0),
        ]
    data: dict[str, object] = {
        "samples": rows,
        # Two samples from one comparison set and one from another.  IDs are
        # deliberately explicit: the bridge must not derive them from a hash
        # or from the order in which a dict happens to be traversed.
        "rollout_ids": [0, 0, 1],
        "loss": loss,
        "external_step_sizes": [2],
    }
    if advantages != "default":
        data["advantages"] = advantages
    return data


def family(loss: str) -> SlimeAlgorithm:
    """The loss family that a payload's ``loss`` names: a built-in family, or one of ``SLIME_ALGORITHMS``."""
    return resolve_loss_family(SLIME_ALGORITHMS.get(loss, loss))


def rollout_data(payload: dict) -> dict:
    """``to_slime_rollout_data`` of ``payload`` for the loss family that its ``loss`` names."""
    return to_slime_rollout_data(payload, family(payload["loss"]))


@pytest.mark.property
def test_rollout_groups_count_only_trained_tokens_but_expand_advantages_over_each_response() -> None:
    # Try every grouping of three rows, including non-adjacent matches and sparse rollout IDs.
    rows = [
        wire_row("a", loss_mask=(1, 0)),
        wire_row("b", tokens=(20, 21), loss_mask=(1,), log_probs=(-0.1,), reward=1.0),
        wire_row(
            "c", tokens=(30, 31, 32, 33, 34), loss_mask=(1, 0, 1, 1), log_probs=(-0.1, 0.0, -0.3, -0.4), reward=-1.0
        ),
    ]
    advantages = (0.25, -0.25, 0.5)
    for ids in product((0, 1, 7), repeat=3):
        # Group totals follow identities even when equal IDs are separated by another row.
        totals = {i: sum(count for group, count in zip(ids, (1, 1, 3), strict=True) if group == i) for i in set(ids)}
        for order in permutations(range(3)):
            ordered = [rows[i] for i in order]
            converted = rollout_data(
                {
                    "samples": ordered,
                    "rollout_ids": [ids[i] for i in order],
                    "loss": "pg",
                    "advantages": [advantages[i] for i in order],
                    "external_step_sizes": [len(totals)],
                }
            )
            assert converted["tokens"] == [row[1] for row in ordered]
            assert converted["loss_masks"] == [row[2] for row in ordered]
            assert converted["response_lengths"] == [(2, 1, 4)[i] for i in order]
            assert converted["rewards"] == [row[4] for row in ordered]
            assert converted["rollout_ids"] == [ids[i] for i in order]
            assert converted["sample_indices"] == [0, 1, 2]
            assert converted["loss"] == "pg"
            assert converted["advantages"] == [[advantages[i]] * (2, 1, 4)[i] for i in order]
            assert converted["rollout_mask_sums"] == [totals[ids[i]] for i in order]


@pytest.mark.property
def test_rollout_log_probs_are_all_or_nothing_and_each_nonempty_row_must_align():
    for lengths in product(range(4), repeat=3):
        probabilities = [[-0.1 * (i + 1)] * length for i, length in enumerate(lengths)]
        data = wire_payload(log_probs=probabilities, loss="sft")
        if any(n not in (0, 2) for n in lengths):
            with pytest.raises(ValueError, match="log_prob"):
                rollout_data(data)
        else:
            result = rollout_data(data)
            if all(lengths):
                assert result["rollout_log_probs"] == probabilities
            else:
                assert "rollout_log_probs" not in result


@pytest.mark.property
def test_parallel_columns_and_wire_rows_must_cover_the_entire_batch() -> None:
    for count in range(5):
        rows = [wire_row(str(i)) for i in range(count)]
        payload = {
            "samples": rows,
            "rollout_ids": list(range(count)),
            "loss": "pg",
            "external_step_sizes": [count],
            "advantages": list(range(count)),
        }
        if not count:
            with pytest.raises(ValueError, match="non-empty"):
                rollout_data(payload)
            continue
        for length in range(6):
            for field in ("rollout_ids", "advantages"):
                candidate = {**payload, field: list(range(length))}
                if length != count:
                    with pytest.raises(ValueError, match=field):
                        rollout_data(candidate)
                else:
                    result = rollout_data(candidate)
                    assert result["rollout_ids"] == list(range(count))
                    if field == "advantages":
                        assert result["advantages"] == [[i, i] for i in range(count)]
        for i in range(count):
            damaged = [*rows]
            damaged[i] = damaged[i][:3]
            with pytest.raises(ValueError, match="sample"):
                rollout_data({**payload, "samples": damaged})


def slime_payload(
    batch: JobData,
    loss_family: str,
    advantages: tuple[float, ...] | None,
    scheduling: StepScheduling,
    *,
    step_size: int,
) -> dict[str, object]:
    """Slime's payload of ``batch`` for an objective whose ``rollout_unit`` is ``comparison_set``."""
    return build_slime_payload(
        batch,
        family(loss_family),
        advantages,
        schedule_job_data(batch, "comparison_set", scheduling, step_size=step_size),
    )


@pytest.mark.integration
def test_assembled_multi_turn_sample_uses_existing_slime_payload_path() -> None:
    for turns, epochs in product(range(2, 7), (1, 3)):
        tokens = tuple(token for i in range(turns) for token in (10 + i, 20 + i))
        mask = (1, 0) * (turns - 1) + (1,)
        scores = tuple(-(i // 2 + 1) / 10 if trained else 0.0 for i, trained in enumerate(mask))
        sample = policy_trajectory("harbor-report", tokens, mask, scores, 0.75, artifact_id="wv-1", turn_count=turns)
        payload = slime_payload(JobData("batch", (sample,)), "sft", None, StepScheduling(epochs=epochs), step_size=1)
        assert payload["samples"] == [["harbor-report", list(tokens), list(mask), list(scores), 0.75]] * epochs
        converted = rollout_data(payload)
        assert converted["tokens"] == [list(tokens)] * epochs
        assert converted["loss_masks"] == [list(mask)] * epochs
        assert converted["rollout_log_probs"] == [list(scores)] * epochs
        assert converted["rewards"] == [0.75] * epochs
        assert converted["producing_artifact_ids"] == ["wv-1"] * epochs
        assert converted["rollout_ids"] == list(range(epochs))
        assert converted["rollout_mask_sums"] == [turns] * epochs


def grouped_batch(groups: int, size: int, data_id: str = "batch") -> JobData:
    return JobData(
        data_id,
        tuple(
            replace(
                policy_trajectory(f"g{group}-s{row}", (group, row), (1,), (-0.1,), float(row)), group_id=str(group)
            )
            for group in range(groups)
            for row in range(size)
        ),
    )


@pytest.mark.property
@pytest.mark.parametrize("shuffle", [False, True])
def test_epoch_schedule_preserves_source_groups_and_advantages_through_conversion(shuffle):
    for groups, size, epochs, step_size in ((2, 2, 3, 1), (8, 2, 2, 2), (5, 3, 2, 3), (1, 4, 1, 4)):
        scheduling = StepScheduling(epochs=epochs, shuffle=shuffle)

        def prepare(batch_id, groups=groups, size=size, scheduling=scheduling, step_size=step_size):
            return slime_payload(
                grouped_batch(groups, size, batch_id),
                "pg",
                tuple(range(groups * size)),
                scheduling,
                step_size=step_size,
            )

        payload = prepare("first")
        assert payload == prepare("first")
        assert payload["samples"] == prepare("restarted")["samples"]
        names = [row[0] for row in payload["samples"]]
        expected = [f"g{g}-s{s}" for g in range(groups) for s in range(size)]
        if not shuffle:
            assert names == expected * epochs
        elif groups == 8:
            assert names != expected * epochs
        for start in range(0, len(names), len(expected)):
            epoch = names[start : start + len(expected)]
            assert sorted(epoch) == sorted(expected)
            for i in range(0, len(epoch), size):
                assert epoch[i : i + size] == [f"{epoch[i].split('-')[0]}-s{j}" for j in range(size)]
        assert payload["rollout_ids"] == [i // size for i in range(groups * size * epochs)]
        assert (
            payload["external_step_sizes"]
            == [min(step_size, groups - i) for i in range(0, groups, step_size)] * epochs
        )
        data = rollout_data(payload)
        assert data["advantages"] == [
            [expected.index(name)] * length for name, length in zip(names, data["response_lengths"], strict=True)
        ]


@pytest.mark.property
def test_step_sizes_partition_distinct_rollouts_independently_of_group_size() -> None:
    for groups, copies in product(range(1, 5), (1, 2)):
        ids = [7 * group for group in range(groups) for _ in range(copies)]
        payload = {"samples": [wire_row(str(i)) for i in range(len(ids))], "rollout_ids": ids, "loss": "sft"}
        with pytest.raises(ValueError, match="positive integers"):
            rollout_data(payload)
        for width in (1, 2, 3):
            for step_lengths in product(range(5), repeat=width):
                steps = list(step_lengths)
                candidate = {**payload, "external_step_sizes": steps}
                if 0 in steps:
                    with pytest.raises(ValueError, match="positive integers"):
                        rollout_data(candidate)
                elif sum(steps) != groups:
                    with pytest.raises(
                        ValueError, match=f"sum {sum(steps)} must equal the {groups} distinct rollout_ids"
                    ):
                        rollout_data(candidate)
                else:
                    assert rollout_data(candidate)["external_step_sizes"] == steps


@pytest.mark.integration
def test_a_dropped_tail_changes_the_schedule_but_not_the_original_job_counts() -> None:
    result = preparation.prepare_slime_job(
        grouped_batch(4, 2), "sft", {}, StepScheduling(epochs=2, remainder="drop"), step_size=3
    )
    assert result.metrics == {"steps": 1, "samples": 8, "epochs": 2, "optimizer_steps": 4, "dropped_rollouts": 2}
    converted = rollout_data(result.payload)
    assert converted["external_step_sizes"] == [3] * 4
    assert converted["tokens"] == [[group, row] for group in range(3) for row in range(2)] * 2


@pytest.mark.integration
@pytest.mark.parametrize(("objective", "ids"), [("sft", [0, 1, 2, 3]), (GROUPED_PG_OBJECTIVE, [0, 0, 1, 1])])
def test_the_objective_selects_whether_a_step_trains_a_sample_or_a_comparison_set(objective, ids) -> None:
    result = preparation.prepare_slime_job(grouped_batch(2, 2), objective, {}, StepScheduling(), step_size=1)
    converted = rollout_data(result.payload)
    assert converted["rollout_ids"] == ids
    assert converted["external_step_sizes"] == [1] * len(set(ids))
    assert converted["rollout_mask_sums"] == [ids.count(group) for group in ids]
