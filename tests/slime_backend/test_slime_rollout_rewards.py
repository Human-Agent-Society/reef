"""Rewards and rows of rollouts, as Slime's own normalization and ``BatchBuilder`` count them."""

from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Mapping
from contextlib import closing
from itertools import pairwise, product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.harness.harbor.rollouts import RolloutRow
from reef.train.slime_backend.rollout_state import (
    RolloutFields,
    SampleFields,
    TaskRolloutResult,
    apply_fields,
    apply_rollout,
    removed_fields,
    task_job_metrics,
)
from reef.train.slime_backend.rollouts import (
    HarborRolloutSession,
    action_discount,
)
from tests.support.slime_rollout_sessions import (
    GENERATED,
    LIMITED,
    AgentLab,
    Args,
    Chat,
    FakeSample,
    ForkChat,
    assembled,
    post,
    run_one,
    run_rows,
    source_of,
)
from tests.support.slime_rollouts import read_task_rollout_results


class ForkLab(AgentLab):
    """The second call's prompt rewrites the first prompt, so the calls train as two rows."""

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        post(agent, [{"role": "user", "content": "first"}])
        post(agent, [{"role": "system", "content": "s"}, {"role": "user", "content": "other"}])
        return RolloutRow(rewards={"reward": 1.0})


def slime_builder() -> Any:
    """Slime's real ``BatchBuilder``, or a skip where the Slime runtime is missing."""
    batch_builder = pytest.importorskip("slime.data.batch_builder", reason="requires the Slime runtime")
    args = SimpleNamespace(
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
        advantage_estimator="grpo",
        rewards_normalization=True,
        grpo_std_normalization=True,
        reward_key=None,
        n_samples_per_prompt=3,
        rollout_batch_size=1,
        use_dynamic_batch_size=True,
        balance_by_flops=False,
        balance_data=False,
    )
    return batch_builder.BatchBuilder(args)


def slime_samples(fields: list[SampleFields]) -> list[Any]:
    types = pytest.importorskip("slime.utils.types", reason="requires the Slime runtime")
    samples = []
    for index, value in enumerate(fields):
        sample = types.Sample(group_index=0, index=index, metadata={"task": "add"})
        apply_fields(sample, value)
        samples.append(sample)
    return samples


@pytest.mark.integration
def test_slime_group_normalization_ignores_removed_rows_at_every_position():
    builder = slime_builder()
    for active in product((False, True), repeat=3):
        if not any(active):
            continue
        fields = [assembled(float(i)) if keep else removed_fields("failed", 0) for i, keep in enumerate(active)]
        data = builder.convert(slime_samples(fields))
        rewards = data["rewards"]
        assert sum(rewards) == pytest.approx(0.0, abs=1e-6)
        selected = [value for value, keep in zip(rewards, active, strict=True) if keep]
        assert all(x < y for x, y in pairwise(selected))
        for index, keep in enumerate(active):
            if not keep or len(selected) == 1:
                assert rewards[index] == 0.0
            assert data["loss_masks"][index] == ([1, 0, 1] if keep else [0])
            assert data["rollout_mask_sums"][index] == (2 if keep else 0)
            assert data["response_lengths"][index] == (3 if keep else 1)
            if keep:
                assert data["rollout_log_probs"][index] == [-0.1, 0.0, -0.2]


@pytest.mark.parametrize(
    ("statuses", "expected_rewards"),
    [
        ((200, 200), [0.0]),
        ((200, 401), []),
        ((200, 402, 200), []),
        ((200, 403), []),
        ((403, 200), [0.0]),
        ((200, 429), []),
        ((429, 200), [0.0]),
        ((200, 503), []),
        ((503, 200), [0.0]),
    ],
)
def test_training_rewards_exclude_provider_refusals_and_terminal_service_failures(
    tmp_path: Path, statuses: tuple[int, ...], expected_rewards: list[float]
) -> None:
    class RetryingLab(AgentLab):
        """Attempt each call even after an HTTP error and return a verifier score of zero."""

        async def run(self, task_path: Path, agent, *, key: str, tags, overrides) -> RolloutRow:
            messages = [{"role": "user", "content": "first"}]
            for status in statuses:
                try:
                    answer = post(agent, messages)
                except urllib.error.HTTPError as exc:
                    assert exc.code == status
                else:
                    messages.extend([answer["choices"][0]["message"], {"role": "user", "content": "next"}])
            return RolloutRow(rewards={"reward": 0.0})

    class RetryingChat(Chat):
        """Return each configured HTTP status in call order."""

        def generate(self, body: Mapping[str, object], *, routing_key: str | None = None):
            reply = super().generate(body, routing_key=routing_key)
            status = statuses[len(self.bodies) - 1]
            return reply if status == 200 else (status, "unavailable")

    source = source_of(tmp_path)
    chat = RetryingChat((200, GENERATED))
    session = HarborRolloutSession(source, chat=chat, model="m", top_k=0, lab=RetryingLab())
    try:
        fields = run_one(session, source)
    finally:
        session.close()
    (result,) = read_task_rollout_results(Path(source.job_directory))
    assert fields.remove_sample == (not expected_rewards)
    assert task_job_metrics([result.task], [result])["rollout_rewards"][result.task] == expected_rewards


@pytest.mark.integration
def test_a_rewritten_history_keeps_every_call_as_rows_of_one_rollout(tmp_path) -> None:
    source = source_of(tmp_path, scaffold_tolerance=0)
    chat = ForkChat((200, LIMITED))
    with closing(HarborRolloutSession(source, chat=chat, model="/models/m", top_k=0, lab=ForkLab())) as session:
        fields = run_rows(session, source, 2)
    (result,) = read_task_rollout_results(tmp_path / "job")
    assert result == TaskRolloutResult("token", "add", 2, 1.0, True, "", rows=2)
    assert not fields.is_removed
    sample = FakeSample(metadata={"task": "add"})
    samples = apply_rollout(sample, fields)
    assert samples[0] is sample and samples[1].metadata is not sample.metadata
    assert [row.tokens for row in samples] == [[1, 2, 3, 7, 8], [40, 41, 42, 7, 8]]
    for row in samples:
        assert (row.rollout_id, row.index, row.group_index, row.reward) == (5, 5, 2, 1.0)
        assert (row.loss_mask, row.rollout_log_probs) == ([1, 1], [-0.1, -0.2])
        assert (row.weight_versions, row.status) == (["3"], FakeSample.Status.TRUNCATED)


def test_the_rows_of_one_rollout_share_a_reward_and_none_is_removed() -> None:
    for rows, message in (
        ((), "at least one sample"),
        ((assembled(1.0), assembled(0.5)), "share its reward"),
        ((assembled(0.0), removed_fields("failed", 0)), "a removed rollout has one row"),
    ):
        with pytest.raises(ValueError, match=message):
            RolloutFields(rows)


@pytest.mark.property
def test_only_slimes_own_reinforce_plus_plus_returns_discount_the_reward() -> None:
    for estimator, path in product(
        ("grpo", "reinforce_plus_plus", "reinforce_plus_plus_baseline"), (None, "my.returns")
    ):
        args = Args(advantage_estimator=estimator, custom_advantage_function_path=path, gamma=0.5)
        assert action_discount(args) == (0.5 if (estimator, path) == ("reinforce_plus_plus", None) else 1.0)


@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.tuples(st.integers(0, 4), st.integers(0, 3)), min_size=2, max_size=6), st.integers(1, 2))
@example([(1, 1), (3, 0)], 2)
@example([(0, 0), (2, 1), (1, 3)], 2)
def test_slime_counts_a_rollout_once_and_keeps_its_rows_in_one_step(rollouts, ranks) -> None:
    """Each rollout has a number of rows, 0 for a removed one, and a reward. Slime's own code flattens the group,
    computes the advantages and the loss denominators, and schedules the data-parallel ranks."""
    data_utils = pytest.importorskip("slime.observability.rollout_data_utils", reason="requires the Slime runtime")
    from slime.utils.dp_schedule import build_dp_schedule

    types = pytest.importorskip("slime.utils.types", reason="requires the Slime runtime")
    builder = slime_builder()
    group = [
        apply_rollout(
            types.Sample(group_index=0, index=index, metadata={"task": "add"}),
            RolloutFields((assembled(float(reward)),) * rows) if rows else RolloutFields.removed("failed", 0),
        )
        for index, (rows, reward) in enumerate(rollouts)
    ]
    # RolloutManager._get_rollout_data: it flattens by the shape of the first element at each level.
    data: list[Any] = [group]
    data_utils.validate_rollout_id_annotated(data)
    while data and isinstance(data[0], list):
        data = [item for items in data for item in items]
    converted = builder.convert(data)

    owners = [index for index, (rows, _) in enumerate(rollouts) for _ in range(max(rows, 1))]
    assert converted["rollout_ids"] == owners
    assert converted["rollout_mask_sums"] == [2 * rollouts[owner][0] for owner in owners]
    # The advantages equal those of a group whose rollouts have one row each.
    single = builder.convert(
        slime_samples([assembled(float(reward)) if rows else removed_fields("failed", 0) for rows, reward in rollouts])
    )
    assert converted["rewards"] == [single["rewards"][owner] for owner in owners]

    step_size = 2
    builder.args.max_tokens_per_gpu = 10
    layout = {"dp_size": ranks, "cp_size": 1, "vpp_size": 1, "microbatch_group_size_per_vp_stage": 1}
    partitions, micro_batches, counts, _ = build_dp_schedule(
        builder.args,
        layout,
        [len(tokens) for tokens in converted["tokens"]],
        global_batch_size=step_size,
        rollout_indices=owners,
    )
    steps: dict[int, set[int]] = {}
    for partition, batches in zip(partitions, micro_batches, strict=True):
        cursor = 0
        for step, count in enumerate(counts):
            for batch in batches[cursor : cursor + count]:
                for row in batch:
                    steps.setdefault(owners[partition[row]], set()).add(step)
            cursor += count
    kept = len(rollouts) // step_size * step_size
    assert steps == {owner: {owner // step_size} for owner in range(kept)}
    assert sorted(row for partition in partitions for row in partition) == [
        row for row, owner in enumerate(owners) if owner < kept
    ]
