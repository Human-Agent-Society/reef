"""Slime tensorization and batch partitioning inside the Slime training component."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

import ray

from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments

#: The learning-rate schedule state that the actor workers switch to before a
#: job; every rank receives it whole.
WORKER_SWITCH_KEY = "reef_worker_switch"

_PER_SAMPLE_KEYS = (
    "tokens",
    "multimodal_train_inputs",
    "response_lengths",
    "rewards",
    "truncated",
    "loss_masks",
    "round_number",
    "sample_indices",
    "rollout_ids",
    "rollout_mask_sums",
    "rollout_log_probs",
    "advantages",
    "returns",
    "rollout_top_p_token_ids",
    "rollout_top_p_token_offsets",
    "rollout_routed_experts",
    "source_names",
    "prompt",
    "teacher_log_probs",
)


def tensorize_external_fields(data: dict[str, Any], extra_dtypes: Mapping[str, str] | None = None) -> None:
    """Tensorize Reef payload fields absent from the runtime's rollout map.

    ``extra_dtypes`` carries the loss family's declared tensor keys
    (``args.reef_rollout_tensor_dtypes``) by dtype name. Ragged fields (e.g.
    variable-length candidate token lists) stay undeclared and ride as plain
    lists.
    """
    import torch

    from reef.train.slime_backend.reef_adapters.worker_hooks import resolve_tensor_dtype

    dtypes = {"advantages": torch.float32, "returns": torch.float32}
    for key, name in (extra_dtypes or {}).items():
        dtypes[key] = resolve_tensor_dtype(name)
    for key, dtype in dtypes.items():
        if key in data:
            data[key] = [torch.as_tensor(value, dtype=dtype).detach().cpu().contiguous() for value in data[key]]


def rank_step_counts(
    loss_token_counts: Sequence[int], micro_batch_indices: Sequence[Sequence[int]], num_microbatches: Sequence[int]
) -> list[int]:
    """One data-parallel rank's counts of each optimizer step of a rollout, three per step.

    ``loss_token_counts`` holds the tokens with loss of each sample of the rank's partition.
    ``micro_batch_indices`` are the rank's micro-batches in step order, as indices into the partition, and step
    ``s`` has ``num_microbatches[s]`` of them. For each step, the result holds the rank's samples, its samples
    without a token with loss, and its tokens with loss. The sum over the ranks gives the step's counts.
    """
    counts: list[int] = []
    micro_batches = iter(micro_batch_indices)
    for micro_batch_count in num_microbatches:
        samples = [index for _ in range(micro_batch_count) for index in next(micro_batches)]
        tokens = [loss_token_counts[index] for index in samples]
        counts += [len(samples), tokens.count(0), sum(tokens)]
    return counts


def rank_reward_rows(data: Mapping[str, Any], tokens: Sequence[int]) -> list[int]:
    """The contributions of this rank by original sample position, for the step counts' sum across ranks.

    Each triple holds the number of uses, the number with loss, and the rollout ID. Slime sends
    the whole raw reward vector to each rank, and partitions IDs and masks in the rank's local order.
    A sample a custom plan leaves out contributes nothing.
    """
    rows = [0] * (3 * len(data["raw_reward"]))
    for batch in data["micro_batch_indices"]:
        for local in batch:
            position = 3 * data["partition"][local]
            rows[position] += 1
            rows[position + 1] += int(tokens[local] > 0)
            rows[position + 2] += data["rollout_ids"][local]
    return rows


def trained_reward_metrics(rows: Sequence[int], rewards: Sequence[float], planned: int) -> dict[str, float]:
    """Score each planned rollout with at least one token with loss once, even when its segments span ranks."""
    outcomes: dict[int, float] = {}
    seen = 0
    for index, reward in enumerate(rewards):
        uses, active, rollout = rows[3 * index : 3 * index + 3]
        if not uses:
            continue
        if uses != 1:
            raise RuntimeError(f"Slime planned sample {index} more than once")
        seen += 1
        if not active:
            continue
        value = float(reward)
        if not math.isfinite(value) or outcomes.setdefault(rollout, value) != value:
            raise RuntimeError(f"Slime rollout {rollout} requires a consistent finite reward")
    if seen != planned or not outcomes:
        raise RuntimeError(f"Slime scored {seen} planned samples, expected {planned} with at least one active rollout")
    return {"rollout/trained_reward": mean(outcomes.values()), "rollout/trained_rollouts": len(outcomes)}


def check_step_counts(step_counts: Sequence[int], global_batch_sizes: Sequence[int]) -> None:
    """Raise ``RuntimeError`` when a step of Slime's plan of a rollout trains no token.

    ``step_counts`` is the sum of ``rank_step_counts`` over the data-parallel ranks, and ``global_batch_sizes``
    holds the rollouts of each step. A removed sample has no token with loss: Slime zeroes its loss mask. The
    message names the Slime settings that remove samples, select them or mask their tokens.
    """
    steps = [step_counts[index : index + 3] for index in range(0, len(step_counts), 3)]
    for step, ((samples, without_loss, tokens), rollouts) in enumerate(zip(steps, global_batch_sizes, strict=True)):
        if tokens == 0:
            raise RuntimeError(
                f"optimizer step {step} of the rollout trains nothing: it has {rollouts} rollouts and "
                f"{samples} samples, {without_loss} of them removed or fully masked, and 0 tokens with loss. "
                "Check the settings that remove, select or mask samples: --rollout-sample-filter-path (the "
                "samples that it removes), --dynamic-sampling-filter-path (the groups that it keeps, from batches "
                "of --over-sampling-batch-size prompts), --rollout-max-response-len (responses with no generated "
                "token), and --mask-offpolicy-in-partial-rollout (tokens generated before a partial rollout resumed)"
            )


class TrainingBatchProcessor:
    """Split one rollout's training data across the data-parallel ranks, tensorize it and put it in Ray's store.

    ``args`` are the arguments the workers started with, from which the
    processor reads Slime's batch options. ``train_parallel_config`` is the workers'
    parallel layout. Its dp_size, cp_size and vpp_size are positive integers.
    Omitted cp_size and vpp_size each mean 1. If vpp_size exceeds 1, the layout must give a positive
    microbatch_group_size_per_vp_stage. ``rollout_data_keys``
    are the per-sample keys beyond Slime's own that a rank's data carries, and
    ``tensor_dtypes`` maps a key to the dtype name it is tensorized as. Both
    come from ``args``. The training
    component makes one processor and calls ``prepare_external_train_data``
    for each rollout.
    """

    def __init__(self, args: SlimeArguments, train_parallel_config: Mapping[str, Any]) -> None:
        dp_size = train_parallel_config.get("dp_size")
        if isinstance(dp_size, bool) or not isinstance(dp_size, int) or dp_size < 1:
            raise ValueError(f"the training parallel layout needs a positive dp_size, got {dp_size!r}")
        cp_size = train_parallel_config.get("cp_size", 1)
        if type(cp_size) is not int or cp_size < 1:
            raise ValueError("The training parallel layout needs a positive cp_size.")
        vpp_size = train_parallel_config.get("vpp_size", 1)
        if type(vpp_size) is not int or vpp_size < 1:
            raise ValueError("The training parallel layout needs a positive vpp_size.")
        if vpp_size > 1:
            group_size = train_parallel_config.get("microbatch_group_size_per_vp_stage")
            if type(group_size) is not int or group_size < 1:
                raise ValueError("Virtual pipeline parallelism needs a positive microbatch_group_size_per_vp_stage.")
        else:
            group_size = 1
        self.args = args
        self.train_parallel_config = {
            **train_parallel_config,
            "cp_size": cp_size,
            "vpp_size": vpp_size,
            "microbatch_group_size_per_vp_stage": group_size,
        }
        self.rollout_data_keys: tuple[str, ...] = tuple(args.custom_rollout_data_keys or ())
        self.tensor_dtypes: dict[str, str] = dict(args.reef_rollout_tensor_dtypes or {})

    def check_external_steps(self, data: Mapping[str, Any], first_step: int, *, step_offset: int = 0) -> None:
        """Refuse unstarted steps whose rows cannot form the workers' aligned microbatches.

        Data holds one rollout ID per training row. Dynamic batching also needs each row's tokens.
        First step is the index of the first unstarted step in data. Step offset is the index of data's first step
        in the job.
        """
        layout = self.train_parallel_config
        dp_size = layout["dp_size"]
        microbatch_group = layout["microbatch_group_size_per_vp_stage"] if layout["vpp_size"] > 1 else 1
        alignment = dp_size * microbatch_group
        dynamic = self.args.use_dynamic_batch_size
        minimum_rows = alignment if dynamic else (alignment - 1) * self.args.micro_batch_size + 1

        rollout_ids = data["rollout_ids"]
        rows_by_rollout: dict[int, list[int]] = {}
        for index, rollout_id in enumerate(rollout_ids):
            rows_by_rollout.setdefault(rollout_id, []).append(index)
        rollout_rows = list(rows_by_rollout.values())
        cursor = 0
        for step, size in enumerate(data["external_step_sizes"]):
            end = cursor + size
            step_rows = rollout_rows[cursor:end]
            cursor = end
            if step < first_step:
                continue
            row_count = sum(map(len, step_rows))
            step_number = step_offset + step + 1
            if row_count < minimum_rows:
                raise ValueError(
                    f"Slime optimizer step {step_number} has {row_count} rows. "
                    f"The worker layout with {dp_size} data-parallel ranks needs at least {minimum_rows} rows per step. "
                    "Change the batch size, remainder policy, or data-parallel size."
                )
            if not dynamic:
                micro_batch_size = self.args.micro_batch_size
                microbatches = (row_count + micro_batch_size - 1) // micro_batch_size
                if microbatches % alignment:
                    raise ValueError(
                        f"Slime optimizer step {step_number} has {row_count} rows in {microbatches} microbatches. "
                        f"The worker layout needs a multiple of {alignment} microbatches."
                    )
            elif row_count % alignment:
                # The packer may need more bins than there are rows when it rounds up to the alignment.
                from slime.utils.dp_schedule import build_dp_schedule

                indices = sorted(index for rows in step_rows for index in rows)
                try:
                    build_dp_schedule(
                        self.args,
                        layout,
                        [len(data["tokens"][index]) for index in indices],
                        global_batch_size=size,
                        rollout_indices=[rollout_ids[index] for index in indices],
                    )
                except AssertionError as error:
                    raise ValueError(f"Slime optimizer step {step_number} has {row_count} rows: {error}") from error

    def prepare_external_train_data(self, data):
        return self._split_train_data_by_dp(dict(data))

    def _split_train_data_by_dp(self, data):
        from slime.observability.rollout_data_utils import tensorize_rollout_data_for_training
        from slime.utils.misc import Box

        dp_size = self.train_parallel_config["dp_size"]
        total_lengths = [len(tokens) for tokens in data["tokens"]]
        data["total_lengths"] = total_lengths
        # Rollouts per optimizer step, in order; to_slime_rollout_data checked that they cover the rollouts.
        step_sizes = data.pop("external_step_sizes")
        partitions, micro_batch_indices, num_microbatches, global_batch_sizes = self._schedule_steps(data, step_sizes)

        references = []
        for rank in range(dp_size):
            partition = partitions[rank]
            rollout_data: dict[str, Any] = {"partition": partition}
            per_sample_keys = (*_PER_SAMPLE_KEYS, *self.rollout_data_keys)
            for key in dict.fromkeys(per_sample_keys):
                if key in data:
                    rollout_data[key] = [data[key][index] for index in partition]
            for key in ("raw_reward", "total_lengths", WORKER_SWITCH_KEY):
                if key in data:
                    rollout_data[key] = data[key]
            rollout_data.update(
                global_batch_sizes=global_batch_sizes,
                num_microbatches=num_microbatches,
                micro_batch_indices=micro_batch_indices[rank],
            )
            tensorize_rollout_data_for_training(rollout_data)
            tensorize_external_fields(rollout_data, self.tensor_dtypes)
            transport = self.args.rollout_data_transport
            if transport == "nixl":
                references.append(Box(ray.put(rollout_data, _tensor_transport="nixl")))
            elif transport == "object-store":
                references.append(Box(ray.put(rollout_data)))
            else:
                raise ValueError(f"unsupported rollout data transport: {transport!r}")
        return references

    def _schedule_steps(self, data, step_sizes: list[int]):
        """Run Slime's DP/micro-batch packer one step at a time and splice the results.

        ``build_dp_schedule`` packs every step independently and only knows a
        constant step size, so a schedule with a smaller final step is built
        by scheduling each step on its own rollouts. Sample indices are
        global into ``data``; micro-batch indices are local into each rank's
        partition, so they shift by the partition's length so far.
        """
        from slime.utils.dp_schedule import build_dp_schedule

        dp_size = self.train_parallel_config["dp_size"]
        rollout_ids = data["rollout_ids"]
        total_lengths = data["total_lengths"]
        rollout_order = list(dict.fromkeys(rollout_ids))
        step_of: dict[int, int] = {}
        cursor = 0
        for step, size in enumerate(step_sizes):
            step_of.update(dict.fromkeys(rollout_order[cursor : cursor + size], step))
            cursor += size
        indices_by_step: list[list[int]] = [[] for _ in step_sizes]
        for index, rollout in enumerate(rollout_ids):
            indices_by_step[step_of[rollout]].append(index)
        partitions: list[list[int]] = [[] for _ in range(dp_size)]
        micro_batch_indices: list[list[list[int]]] = [[] for _ in range(dp_size)]
        num_microbatches: list[int] = []
        global_batch_sizes: list[int] = []
        for size, sample_indices in zip(step_sizes, indices_by_step, strict=True):
            step_partitions, step_micro_batches, step_num_microbatches, step_batch_sizes = build_dp_schedule(
                self.args,
                self.train_parallel_config,
                [total_lengths[index] for index in sample_indices],
                global_batch_size=size,
                rollout_indices=[rollout_ids[index] for index in sample_indices],
            )
            for rank in range(dp_size):
                offset = len(partitions[rank])
                partitions[rank].extend(sample_indices[local] for local in step_partitions[rank])
                micro_batch_indices[rank].extend(
                    [offset + local for local in micro_batch] for micro_batch in step_micro_batches[rank]
                )
            num_microbatches.extend(step_num_microbatches)
            global_batch_sizes.extend(step_batch_sizes)
        return partitions, micro_batch_indices, num_microbatches, global_batch_sizes
