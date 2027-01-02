"""Select only response-predicting hidden rows before the Megatron LM head.

Slime calls Megatron's ``GPTModel`` with ``labels=None`` on the packed prompt and response, so the output layer
projects every prompt token into ``[1, T, V]`` fp32 logits and allocates matching fp32 gradients before the loss
slices out the response rows. This adapter intercepts ``output_layer.forward`` on actor models and projects only
the rows that predict response tokens:

- Context parallel size 1: for each sample, its last prompt token and response tokens (``R + 1`` rows), rewriting
  ``batch["total_lengths"]`` to ``R + 1`` and ``batch["unconcat_tokens"]`` to the matching trailing slice so every
  loss and ``forward_only`` callback runs unchanged.
- Zigzag context parallel size > 1 (``allgather_cp`` off): for each sample, only the local response-predicting
  rows from its two zigzag halves (or one dummy row when a rank owns only prompt tokens), keeping
  ``batch["total_lengths"]`` intact for reductions and passing the compact row counts to Slime's loss helpers
  through ``ACTIVE_COMPACT_CP``.

During training with standard SFT and policy losses, zero-mask targets can be dropped as well.
The packed transformer input is unchanged. Only the head and loss see a shorter sequence.

It disables itself for MTP, all-gather context parallelism, deferred embedding weight gradients, combined 1F1B
schedule plans, critic value heads, Transformer Engine LM head classes, and sequence-parallel heads that skip
input-gradient reduction.
"""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import torch

#: Micro-batch key holding per-sample ``(half0_rows, half1_rows)`` counts for compact zigzag CP logits.
COMPACT_CP_KEY = "reef_compact_cp_counts"

#: Per-call marker placed on wrapped callables so hook installation is idempotent.
MARKER_ATTR = "reef_response_only_logits"

#: Compact zigzag CP row counts active for the current loss or ``forward_only`` callback invocation.
ACTIVE_COMPACT_CP: ContextVar[tuple[tuple[int, int], ...] | None] = ContextVar(
    "reef_active_compact_cp",
    default=None,
)


def set_member(target: object, name: str, value: object) -> None:
    """Assign ``name`` on a Slime or Megatron object without relying on static stub attributes."""
    setattr(target, name, value)


def required_callable(target: object, name: str) -> Callable[..., object]:
    """Return callable attribute ``name`` from ``target`` or raise ``AttributeError``."""
    member = getattr(target, name, None)
    if not callable(member):
        raise AttributeError(f"{type(target).__name__} is missing callable attribute {name!r}")
    return member


def unwrap_megatron_model(model: object) -> object:
    """Strip wrapper modules such as Megatron ``DDP`` and ``Float16Module`` via ``.module``."""
    current = model
    while True:
        inner = getattr(current, "module", None)
        if inner is None:
            return current
        current = inner


def model_head_owner(chunk: object) -> object:
    """Return the module owning ``output_layer`` (``language_model`` on VLM wrappers, else the unwrapped chunk)."""
    inner = unwrap_megatron_model(chunk)
    language_model = getattr(inner, "language_model", None)
    return language_model if language_model is not None else inner


def response_only_logits_disabled_reason(args: object, *, head_owner: object = None) -> str | None:
    """Return why response-only logits must stay disabled for ``args`` / ``head_owner``, or ``None`` if enabled."""
    if bool(getattr(args, "enable_mtp_training", False)) or bool(getattr(args, "mtp_num_layers", None)):
        return "mtp"
    if bool(getattr(args, "allgather_cp", False)):
        return "allgather_cp"
    if bool(getattr(args, "defer_embedding_wgrad_compute", False)):
        return "defer_embedding_wgrad_compute"
    if bool(getattr(args, "overlap_moe_expert_parallel_comm", False)):
        return "combined_1f1b"

    if head_owner is None:
        return None
    config = getattr(head_owner, "config", None)
    if bool(getattr(config, "mtp_num_layers", None)) or bool(getattr(head_owner, "mtp_process", False)):
        return "mtp"
    if bool(getattr(config, "defer_embedding_wgrad_compute", False)):
        return "defer_embedding_wgrad_compute"
    if bool(getattr(config, "overlap_moe_expert_parallel_comm", False)):
        return "combined_1f1b"

    output_layer = getattr(head_owner, "output_layer", None)
    if output_layer is None:
        return "missing_output_layer"
    layer_class_name = type(output_layer).__name__
    if layer_class_name == "LinearForLastLayer":
        return "value_head"
    if layer_class_name.startswith("TE"):
        return "te_head"
    if bool(getattr(output_layer, "sequence_parallel", False)) and (
        bool(getattr(output_layer, "explicit_expert_comm", False))
        or bool(getattr(output_layer, "disable_grad_reduce", False))
    ):
        return "sequence_parallel_no_grad_reduce"
    return None


@dataclass
class ResponseLogitState:
    """Process-local handoff between ``get_batch``, wrapped ``output_layer.forward``, and ``forward_only`` callbacks."""

    wrapped_head_ids: set[int] = field(default_factory=set)
    pending: tuple[torch.Tensor, tuple[tuple[int, int], ...] | None] | None = None
    forward_only_depth: int = 0
    forward_only_compact_queue: deque[tuple[tuple[int, int], ...] | None] = field(default_factory=deque)

    def has_wrapped_head(self, model: object) -> bool:
        """Return whether any chunk in ``model`` has an installed response-only ``output_layer`` wrapper."""
        if not self.wrapped_head_ids or not isinstance(model, (list, tuple)):
            return False
        for chunk in model:
            output_layer = getattr(model_head_owner(chunk), "output_layer", None)
            if output_layer is not None and id(output_layer) in self.wrapped_head_ids:
                return True
        return False

    def consume_pending(self) -> torch.Tensor | None:
        """Pop the pending row indices and record compact CP counts for an active ``forward_only`` pass."""
        item = self.pending
        self.pending = None
        if item is None:
            if self.forward_only_depth > 0:
                self.forward_only_compact_queue.append(None)
            return None
        rows, compact_counts = item
        if self.forward_only_depth > 0:
            self.forward_only_compact_queue.append(compact_counts)
        return rows


STATE = ResponseLogitState()


@contextmanager
def use_compact_cp(compact_counts: tuple[tuple[int, int], ...]) -> Iterator[None]:
    """Activate compact zigzag CP row counts for Slime loss helpers inside the block."""
    token = ACTIVE_COMPACT_CP.set(compact_counts)
    try:
        yield
    finally:
        ACTIVE_COMPACT_CP.reset(token)


def select_response_rows_cp1(
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
    unconcat_tokens: Sequence[torch.Tensor],
    packed_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[int], list[torch.Tensor]] | None:
    """Build selected row indices and shortened metadata for ``context_parallel_size == 1``.

    Returns ``(row_indices, new_total_lengths, new_unconcat_tokens)`` keeping each sample's last prompt token and
    all response tokens (``R + 1`` rows), or ``None`` when the batch cannot be compacted safely or drops no rows.
    """
    if not total_lengths or not (len(total_lengths) == len(response_lengths) == len(unconcat_tokens)):
        return None
    segments: list[torch.Tensor] = []
    new_total_lengths: list[int] = []
    new_unconcat_tokens: list[torch.Tensor] = []
    offset = 0
    for tokens, raw_total, raw_response in zip(unconcat_tokens, total_lengths, response_lengths, strict=True):
        total_length = int(raw_total)
        response_length = int(raw_response)
        if response_length < 0 or total_length <= response_length or tokens.size(0) < total_length:
            return None
        rel_start = total_length - response_length - 1
        segments.append(torch.arange(offset + rel_start, offset + total_length, dtype=torch.long, device=device))
        new_total_lengths.append(response_length + 1)
        new_unconcat_tokens.append(tokens[rel_start:total_length])
        offset += total_length
    if offset > packed_length:
        return None
    row_indices = torch.cat(segments, dim=0)
    if row_indices.numel() >= packed_length:
        return None
    return row_indices, new_total_lengths, new_unconcat_tokens


def select_response_rows_zigzag_cp(
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
    unconcat_tokens: Sequence[torch.Tensor],
    packed_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[tuple[int, int], ...]] | None:
    """Build selected local row indices and per-sample ``(half0, half1)`` counts for zigzag CP.

    When a rank owns zero response-predicting rows across the micro-batch, selects row ``0`` so the output layer
    never runs an empty matrix multiply; Slime's loss helpers slice empty tensors from that dummy row while keeping
    the zero gradient attached.
    """
    from slime.backends.megatron_utils.cp_utils import get_logits_and_tokens_offset_with_cp

    if not total_lengths or not (len(total_lengths) == len(response_lengths) == len(unconcat_tokens)):
        return None
    segments: list[torch.Tensor] = []
    counts: list[tuple[int, int]] = []
    base = 0
    for tokens, raw_total, raw_response in zip(unconcat_tokens, total_lengths, response_lengths, strict=True):
        total_length = int(raw_total)
        response_length = int(raw_response)
        if response_length < 0 or total_length <= response_length or tokens.size(0) < total_length:
            return None
        chunk_size, chunks_offset, logits_offset, _ = get_logits_and_tokens_offset_with_cp(
            total_length, response_length
        )
        half_counts: list[int] = []
        for half, ((chunk_start, _), (start, stop)) in enumerate(zip(chunks_offset, logits_offset, strict=True)):
            length = stop - start
            half_counts.append(length)
            if length > 0:
                local_start = base + half * chunk_size + start - chunk_start
                segments.append(torch.arange(local_start, local_start + length, dtype=torch.long, device=device))
        counts.append((half_counts[0], half_counts[1]))
        base += 2 * chunk_size
    if base > packed_length:
        return None
    row_indices = torch.cat(segments, dim=0) if segments else torch.zeros(1, dtype=torch.long, device=device)
    if row_indices.numel() >= packed_length:
        return None
    return row_indices, tuple(counts)


# The per-token columns of the pinned Slime train_one_step. Each entry is already sliced to this CP rank.
RESPONSE_COLUMNS = (
    "advantages",
    "returns",
    "values",
    "log_probs",
    "ref_log_probs",
    "rollout_log_probs",
    "teacher_log_probs",
    "opd_reverse_kl",
)


def trained_rows_enabled(args: object, batch: Mapping[str, object], keys: Sequence[str]) -> bool:
    """Only Slime's training losses that weight every per-token term and metric by its mask.

    The forward-only pass never requests rollout_mask_sums. It needs every response row for later steps.
    OPSM counts even masked rows. Unknown losses, reducers, debug snapshots and top-p replay need the
    original positions, as do callbacks that process additional per-token columns.
    """
    return (
        "rollout_mask_sums" in keys
        and not STATE.forward_only_depth
        and getattr(args, "loss_type", None) in ("policy_loss", "sft_loss")
        and not any(
            getattr(args, name, None)
            for name in (
                "use_opsm",
                "save_debug_train_data",
                "custom_tis_function_path",
                "custom_pg_loss_reducer_function_path",
                "custom_pg_loss_function_path",
                "skip_response_tokens",
                "use_score_centering",
                "score_centering",
                "reef_external_batch_keys",
            )
        )
        and batch.get("rollout_top_p_token_ids") is None
        and batch.get("rollout_top_p_token_offsets") is None
    )


def trained_positions(mask: torch.Tensor, prompt: int, cp_size: int) -> tuple[int, torch.Tensor]:
    """Return a shortened prompt length and the response positions kept for the loss.

    Each predictor at position i targets token i+1. A zigzag rank owns two equal chunks of predictors.
    Remove the same number of unused rows from every chunk, preserving both the ownership of each
    target and the final row of the sequence. Uneven masks can therefore leave some zero-weight rows.
    """
    active = mask != 0
    if cp_size == 1:
        return 1, active
    chunks = 2 * cp_size
    total = prompt + mask.numel()
    width = (total + chunks - 1) // chunks
    # Include the unused prompt, exclude the final row and padding. Dropping d rows per chunk makes
    # ceil((total - chunks*d) / chunks) = width - d, including when total needed padding.
    unused = torch.nn.functional.pad(~active, (prompt - 1, 1 + chunks * width - total))
    unused[: prompt - 1] = True
    by_chunk = unused.view(chunks, width)
    drop = by_chunk.sum(dim=1).min()
    removed = (by_chunk & (by_chunk.cumsum(dim=1) <= drop)).flatten()
    return prompt - int(removed[: prompt - 1].sum()), ~removed[prompt - 1 : total - 1]


def select_trained_rows(
    batch: dict[str, Any], packed_length: int, device: torch.device, cp_size: int
) -> tuple[torch.Tensor, tuple[tuple[int, int], ...] | None] | None:
    """Build a loss-only view, leaving packed tokens and attention metadata untouched.

    Targets and their predicting hidden rows must use the same indices. Mask sums are invariant under
    deletion of zeros, so Slime's original per-rollout denominators are still correct. Fall back to the
    ordinary response view if a column has a different layout or no masked target can be omitted.
    """
    masks = batch.get("loss_masks")
    lengths, responses, tokens = batch["total_lengths"], batch["response_lengths"], batch["unconcat_tokens"]
    if not masks or not (len(masks) == len(lengths) == len(responses) == len(tokens)):
        return None
    if torch.cat(masks).all():
        return None
    columns: dict[str, list[torch.Tensor]] = {key: [] for key in RESPONSE_COLUMNS if batch.get(key)}
    new_masks: list[torch.Tensor] = []
    new_tokens: list[torch.Tensor] = []
    rows: list[torch.Tensor] = []
    counts: list[tuple[int, int]] = []
    base = 0
    for index, (mask, total, response, sequence) in enumerate(zip(masks, lengths, responses, tokens, strict=True)):
        prompt = total - response
        if prompt < 1 or sequence.size(0) < total or mask.shape != (response,):
            return None
        new_prompt, keep = trained_positions(mask, prompt, cp_size)
        targets = keep.nonzero().flatten()
        new_masks.append(mask.index_select(0, targets))
        new_tokens.append(
            torch.cat(
                (
                    sequence[prompt - new_prompt : prompt],
                    sequence[prompt:total].index_select(0, targets.to(sequence.device)),
                )
            )
        )
        if cp_size == 1:
            rows.extend((base + prompt - 1 + targets, targets.new_tensor([base + total - 1])))
            local, local_length = targets, response
            base += total
        else:
            from slime.backends.megatron_utils.cp_utils import get_logits_and_tokens_offset_with_cp

            width, chunks, _, offsets = get_logits_and_tokens_offset_with_cp(total, response)
            local_length = 0
            pieces: list[torch.Tensor] = []
            for half, ((begin, _), (start, end)) in enumerate(zip(chunks, offsets, strict=True)):
                positions = keep[start - prompt : end - prompt].nonzero().flatten()
                pieces.append(positions + local_length)
                local_length += end - start
                rows.append(positions + base + half * width + start - begin - 1)
            counts.append((pieces[0].numel(), pieces[1].numel()))
            local = torch.cat(pieces)
            base += 2 * width
        for name, values in columns.items():
            if len(batch[name]) != len(masks):
                return None
            column = batch[name][index]
            if not isinstance(column, torch.Tensor) or column.dim() == 0 or column.size(0) != local_length:
                return None
            values.append(column.index_select(0, local.to(column.device)))
    new_responses = [mask.numel() for mask in new_masks]
    if base > packed_length or new_responses == list(responses):
        return None
    selected = torch.cat(rows).to(device=device)
    if selected.numel() == 0:
        selected = torch.zeros(1, dtype=torch.long, device=device)
    batch.update(
        columns,
        loss_masks=new_masks,
        unconcat_tokens=new_tokens,
        response_lengths=new_responses,
        total_lengths=[seq.numel() for seq in new_tokens],
    )
    return selected, tuple(counts) if counts else None


def install_response_only_logits(model: object, args: object) -> int:
    """Wrap ``output_layer.forward`` on eligible actor model chunks and return how many heads were wrapped."""
    if not isinstance(model, (list, tuple)):
        return 0
    wrapped = 0
    for chunk in model:
        head_owner = model_head_owner(chunk)
        if response_only_logits_disabled_reason(args, head_owner=head_owner) is not None:
            continue
        output_layer = getattr(head_owner, "output_layer", None)
        if output_layer is None:
            continue
        current_forward = getattr(output_layer, "forward", None)
        if not callable(current_forward):
            continue
        if getattr(current_forward, MARKER_ATTR, False):
            STATE.wrapped_head_ids.add(id(output_layer))
            wrapped += 1
            continue

        def forward(
            input_: torch.Tensor,
            *call_args: object,
            original_forward: Callable[..., object] = current_forward,
            layer: object = output_layer,
            **call_kwargs: object,
        ) -> object:
            rows = STATE.consume_pending()
            if rows is None or input_.dim() != 3 or input_.size(1) != 1:
                return original_forward(input_, *call_args, **call_kwargs)
            rows = rows.to(device=input_.device, dtype=torch.long)
            if bool(getattr(layer, "sequence_parallel", False)):
                from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

                # ColumnParallelLinear reduces grad_input itself when sequence_parallel is disabled
                # (via allreduce_dgrad or copy_to_tensor_model_parallel_region), so the gather backward
                # must split without summing again.
                gathered = gather_from_sequence_parallel_region(input_, tensor_parallel_output_grad=False)
                selected = gathered.index_select(0, rows)
                set_member(layer, "sequence_parallel", False)
                try:
                    return original_forward(selected, *call_args, **call_kwargs)
                finally:
                    set_member(layer, "sequence_parallel", True)
            selected = input_.index_select(0, rows)
            return original_forward(selected, *call_args, **call_kwargs)

        set_member(forward, MARKER_ATTR, True)
        set_member(output_layer, "forward", forward)
        STATE.wrapped_head_ids.add(id(output_layer))
        wrapped += 1
    return wrapped


def install_get_batch_hook(model: object, args: object) -> None:
    """Wrap ``model.get_batch`` so each micro-batch records its selected rows before the forward pass."""
    current_get_batch = getattr(model, "get_batch", None)
    if not callable(current_get_batch) or getattr(current_get_batch, MARKER_ATTR, False):
        return

    def get_batch(data_iterator: object, keys: Sequence[str], *call_args: object, **call_kwargs: object) -> object:
        batch = current_get_batch(data_iterator, keys, *call_args, **call_kwargs)
        STATE.pending = None
        if not STATE.wrapped_head_ids or not isinstance(batch, dict):
            return batch
        if response_only_logits_disabled_reason(args) is not None:
            return batch
        tokens = batch.get("tokens")
        total_lengths = batch.get("total_lengths")
        response_lengths = batch.get("response_lengths")
        unconcat_tokens = batch.get("unconcat_tokens")
        if (
            not isinstance(tokens, torch.Tensor)
            or tokens.dim() != 2
            or tokens.size(0) != 1
            or total_lengths is None
            or response_lengths is None
            or unconcat_tokens is None
        ):
            return batch
        from megatron.core import mpu

        cp_size = mpu.get_context_parallel_world_size()
        if trained_rows_enabled(args, batch, keys):
            trained = select_trained_rows(batch, tokens.size(1), tokens.device, cp_size)
            if trained is not None:
                STATE.pending = trained
                if trained[1] is not None:
                    batch[COMPACT_CP_KEY] = trained[1]
                return batch
        if cp_size == 1:
            selection = select_response_rows_cp1(
                total_lengths, response_lengths, unconcat_tokens, tokens.size(1), tokens.device
            )
            if selection is not None:
                rows, new_total_lengths, new_unconcat_tokens = selection
                STATE.pending = (rows, None)
                batch["total_lengths"] = new_total_lengths
                batch["unconcat_tokens"] = new_unconcat_tokens
        else:
            cp_selection = select_response_rows_zigzag_cp(
                total_lengths, response_lengths, unconcat_tokens, tokens.size(1), tokens.device
            )
            if cp_selection is not None:
                rows, compact_counts = cp_selection
                STATE.pending = (rows, compact_counts)
                batch[COMPACT_CP_KEY] = compact_counts
        return batch

    set_member(get_batch, MARKER_ATTR, True)
    set_member(model, "get_batch", get_batch)


def install_forward_only_hook(module: object) -> None:
    """Wrap ``module.forward_only`` so compact zigzag CP row counts reach the post-forward callback."""
    current_forward_only = getattr(module, "forward_only", None)
    if not callable(current_forward_only) or getattr(current_forward_only, MARKER_ATTR, False):
        return

    def forward_only(
        f: Callable[..., object],
        call_args: object,
        model: Sequence[object],
        data_iterator: Sequence[object],
        num_microbatches: Sequence[int],
        *extra_args: object,
        **extra_kwargs: object,
    ) -> object:
        from megatron.core import mpu

        if (
            not STATE.has_wrapped_head(model)
            or response_only_logits_disabled_reason(call_args) is not None
            or mpu.get_context_parallel_world_size() <= 1
        ):
            return current_forward_only(
                f, call_args, model, data_iterator, num_microbatches, *extra_args, **extra_kwargs
            )

        def callback(logits: torch.Tensor, **callback_kwargs: object) -> object:
            compact_counts = STATE.forward_only_compact_queue.popleft() if STATE.forward_only_compact_queue else None
            if compact_counts is None:
                return f(logits, **callback_kwargs)
            with use_compact_cp(compact_counts):
                return f(logits, **callback_kwargs)

        STATE.forward_only_depth += 1
        try:
            return current_forward_only(
                callback, call_args, model, data_iterator, num_microbatches, *extra_args, **extra_kwargs
            )
        finally:
            STATE.forward_only_depth -= 1
            if STATE.forward_only_depth == 0:
                STATE.forward_only_compact_queue.clear()

    set_member(forward_only, MARKER_ATTR, True)
    set_member(module, "forward_only", forward_only)


def wrap_loss_function(loss: object, model: object) -> None:
    """Read the loss of a batch with compact counts under those counts."""
    current_loss_function = getattr(loss, "loss_function", None)
    if callable(current_loss_function) and not getattr(current_loss_function, MARKER_ATTR, False):

        def loss_function(
            loss_args: object,
            batch: object,
            num_microbatches: int,
            step_global_batch_size: int,
            logits: torch.Tensor,
        ) -> object:
            compact_counts = batch.get(COMPACT_CP_KEY) if isinstance(batch, Mapping) else None
            if compact_counts is None:
                return current_loss_function(loss_args, batch, num_microbatches, step_global_batch_size, logits)
            with use_compact_cp(compact_counts):
                return current_loss_function(loss_args, batch, num_microbatches, step_global_batch_size, logits)

        set_member(loss_function, MARKER_ATTR, True)
        set_member(loss, "loss_function", loss_function)
        set_member(model, "loss_function", loss_function)


def wrap_checkpoint(loss: object) -> None:
    """Recompute a checkpointed loss under the compact counts of its batch."""
    current_checkpoint = getattr(loss, "checkpoint", None)
    if callable(current_checkpoint) and not getattr(current_checkpoint, MARKER_ATTR, False):

        def checkpoint(func: Callable[..., object], *cp_args: object, **cp_kwargs: object) -> object:
            compact_counts = (
                cp_args[1].get(COMPACT_CP_KEY) if len(cp_args) >= 2 and isinstance(cp_args[1], Mapping) else None
            )
            if compact_counts is None:
                return current_checkpoint(func, *cp_args, **cp_kwargs)

            def run_with_compact_cp(*inner_args: object, **inner_kwargs: object) -> object:
                with use_compact_cp(compact_counts):
                    return func(*inner_args, **inner_kwargs)

            return current_checkpoint(run_with_compact_cp, *cp_args, **cp_kwargs)

        set_member(checkpoint, MARKER_ATTR, True)
        set_member(loss, "checkpoint", checkpoint)


def wrap_get_responses(loss: object) -> None:
    """Split compact logits by their counts instead of their position."""
    current_get_responses = getattr(loss, "get_responses", None)
    if callable(current_get_responses) and not getattr(current_get_responses, MARKER_ATTR, False):

        def get_responses(
            logits: torch.Tensor,
            *,
            args: object,
            unconcat_tokens: list[torch.Tensor],
            total_lengths: list[int],
            response_lengths: list[int],
            apply_temperature: bool = True,
        ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
            compact_counts = ACTIVE_COMPACT_CP.get()
            if compact_counts is None:
                wrapped_result = current_get_responses(
                    logits,
                    args=args,
                    unconcat_tokens=unconcat_tokens,
                    total_lengths=total_lengths,
                    response_lengths=response_lengths,
                    apply_temperature=apply_temperature,
                )
                if isinstance(wrapped_result, Iterator):
                    yield from wrapped_result
                return
            if logits.dtype != torch.float32 or logits.dim() != 3 or logits.size(0) != 1:
                raise ValueError(f"expected float32 [1, T, V] logits, got {logits.dtype} {tuple(logits.shape)}")
            if not (len(compact_counts) == len(unconcat_tokens) == len(total_lengths) == len(response_lengths)):
                raise ValueError("compact CP counts do not match the micro-batch sample count")
            logits_2d = logits.squeeze(0)
            temperature = float(getattr(args, "rollout_temperature", 1.0))
            if apply_temperature and temperature != 1.0:
                logits_2d = logits_2d.div(temperature)
            sizes = [half0 + half1 for half0, half1 in compact_counts]
            total_kept = sum(sizes)
            chunks = logits_2d.split(sizes, dim=0) if total_kept > 0 else ()
            offset_fn = required_callable(loss, "get_logits_and_tokens_offset_with_cp")
            for index, (tokens, total_length, response_length) in enumerate(
                zip(unconcat_tokens, total_lengths, response_lengths, strict=True)
            ):
                offsets = offset_fn(total_length, response_length)
                if not isinstance(offsets, tuple) or len(offsets) != 4:
                    raise ValueError("get_logits_and_tokens_offset_with_cp returned an unexpected layout")
                tokens_offset = offsets[3]
                logits_chunk = chunks[index] if (total_kept > 0 and sizes[index] > 0) else logits_2d[:0]
                tokens_chunk = torch.cat([tokens[start:stop] for start, stop in tokens_offset])
                if logits_chunk.size(0) != tokens_chunk.size(0):
                    raise ValueError(f"compact CP response mismatch: {logits_chunk.size(0)} vs {tokens_chunk.size(0)}")
                yield logits_chunk, tokens_chunk

        set_member(get_responses, MARKER_ATTR, True)
        set_member(loss, "get_responses", get_responses)


def wrap_build_shifted_tokens(loss: object) -> None:
    """Keep only the response tokens that compact logits predict."""
    current_build_shifted = getattr(loss, "_build_shifted_tokens", None)
    if callable(current_build_shifted) and not getattr(current_build_shifted, MARKER_ATTR, False):

        def build_shifted_tokens(
            seq_len: int,
            device: torch.device,
            unconcat_tokens: list[torch.Tensor],
            total_lengths: list[int],
            response_lengths: list[int],
            allgather_cp: bool,
        ) -> object:
            if ACTIVE_COMPACT_CP.get() is None:
                return current_build_shifted(
                    seq_len, device, unconcat_tokens, total_lengths, response_lengths, allgather_cp
                )
            offset_fn = required_callable(loss, "get_logits_and_tokens_offset_with_cp")
            chunks: list[torch.Tensor] = []
            for tokens, total_length, response_length in zip(
                unconcat_tokens, total_lengths, response_lengths, strict=True
            ):
                offsets = offset_fn(total_length, response_length)
                if not isinstance(offsets, tuple) or len(offsets) != 4:
                    raise ValueError("get_logits_and_tokens_offset_with_cp returned an unexpected layout")
                tokens_offset = offsets[3]
                for start, stop in tokens_offset:
                    if stop > start:
                        chunks.append(tokens[start:stop])
            if not chunks:
                return torch.zeros(seq_len, dtype=torch.long, device=device)
            return torch.cat(chunks).to(device=device, dtype=torch.long)

        set_member(build_shifted_tokens, MARKER_ATTR, True)
        set_member(loss, "_build_shifted_tokens", build_shifted_tokens)


def wrap_build_topp_keep_mask(loss: object) -> None:
    """Fill the top-p rows in the order of compact logits."""
    current_build_topp = getattr(loss, "_build_topp_keep_mask", None)
    if callable(current_build_topp) and not getattr(current_build_topp, MARKER_ATTR, False):

        def build_topp_keep_mask(
            seq_len: int,
            vocab_local: int,
            device: torch.device,
            top_p_token_ids: list[object],
            top_p_token_offsets: list[object],
            total_lengths: list[int],
            response_lengths: list[int],
            allgather_cp: bool,
        ) -> object:
            if ACTIVE_COMPACT_CP.get() is None:
                return current_build_topp(
                    seq_len,
                    vocab_local,
                    device,
                    top_p_token_ids,
                    top_p_token_offsets,
                    total_lengths,
                    response_lengths,
                    allgather_cp,
                )
            keep = torch.ones((seq_len, vocab_local), dtype=torch.bool, device=device)
            mpu_obj = getattr(loss, "mpu", None)
            if mpu_obj is None:
                raise AttributeError("loss module is missing mpu")
            raw_tp_rank = required_callable(mpu_obj, "get_tensor_model_parallel_rank")()
            if not isinstance(raw_tp_rank, int):
                raise TypeError("get_tensor_model_parallel_rank() must return an int")
            vocab_start = raw_tp_rank * vocab_local
            vocab_end = vocab_start + vocab_local
            tensor_ref_type = getattr(loss, "TensorRef", None)
            offsets_list: list[list[int]] = []
            for value in top_p_token_offsets:
                if isinstance(tensor_ref_type, type) and isinstance(value, tensor_ref_type):
                    loaded = required_callable(value, "load")()
                    if not isinstance(loaded, torch.Tensor):
                        raise TypeError("TensorRef.load() must return a torch.Tensor")
                    offsets_list.append(loaded.tolist())
                elif isinstance(value, torch.Tensor):
                    offsets_list.append(value.tolist())
                elif isinstance(value, Iterable):
                    offsets_list.append([int(item) for item in value])
                else:
                    raise TypeError(f"unsupported top-p offsets value: {type(value).__name__}")
            offset_fn = required_callable(loss, "get_logits_and_tokens_offset_with_cp")
            fill_fn = required_callable(loss, "_fill_topp_mask_rows")
            cursor = 0
            for ids, offsets, total_length, response_length in zip(
                top_p_token_ids, offsets_list, total_lengths, response_lengths, strict=True
            ):
                prompt_length = total_length - response_length
                cp_offsets = offset_fn(total_length, response_length)
                if not isinstance(cp_offsets, tuple) or len(cp_offsets) != 4:
                    raise ValueError("get_logits_and_tokens_offset_with_cp returned an unexpected layout")
                logits_offset = cp_offsets[2]
                tokens_offset = cp_offsets[3]
                for half in (0, 1):
                    length = logits_offset[half][1] - logits_offset[half][0]
                    if length > 0:
                        response_start = tokens_offset[half][0] - prompt_length
                        fill_fn(keep, ids, offsets, response_start, cursor, length, vocab_start, vocab_end)
                        cursor += length
            return keep

        set_member(build_topp_keep_mask, MARKER_ATTR, True)
        set_member(loss, "_build_topp_keep_mask", build_topp_keep_mask)


def wrap_extract_per_sample(loss: object) -> None:
    """Split compact log probabilities and entropies by their counts."""
    current_extract = getattr(loss, "_extract_per_sample", None)
    if callable(current_extract) and not getattr(current_extract, MARKER_ATTR, False):

        def extract_per_sample(
            log_prob_full: torch.Tensor,
            entropy_full: torch.Tensor | None,
            total_lengths: list[int],
            response_lengths: list[int],
            allgather_cp: bool,
        ) -> object:
            compact_counts = ACTIVE_COMPACT_CP.get()
            if compact_counts is None:
                return current_extract(log_prob_full, entropy_full, total_lengths, response_lengths, allgather_cp)
            log_probs_list: list[torch.Tensor] = []
            entropy_list: list[torch.Tensor | None] = []
            cursor = 0
            for half0, half1 in compact_counts:
                length = half0 + half1
                if length == 0:
                    log_probs_list.append(log_prob_full[:0])
                    if entropy_full is not None:
                        entropy_list.append(entropy_full[:0])
                else:
                    log_probs_list.append(log_prob_full[cursor : cursor + length])
                    if entropy_full is not None:
                        entropy_list.append(entropy_full[cursor : cursor + length])
                cursor += length
            return log_probs_list, entropy_list

        set_member(extract_per_sample, MARKER_ATTR, True)
        set_member(loss, "_extract_per_sample", extract_per_sample)


def install_compact_cp_loss_hooks(loss: object, model: object) -> None:
    """Wrap Slime's loss helpers so compact zigzag CP logits work with ``recompute_loss_function`` too."""
    wrap_loss_function(loss, model)
    wrap_checkpoint(loss)
    wrap_get_responses(loss)
    wrap_build_shifted_tokens(loss)
    wrap_build_topp_keep_mask(loss)
    wrap_extract_per_sample(loss)


def install_response_only_logits_hooks(args: object) -> None:
    """Install Slime module wrappers required for response-only logits on Megatron workers."""
    from slime.backends.megatron_utils import loss, model

    install_get_batch_hook(model, args)
    install_forward_only_hook(model)
    actor_module = sys.modules.get("slime.backends.megatron_utils.actor")
    if actor_module is not None:
        install_forward_only_hook(actor_module)
    install_compact_cp_loss_hooks(loss, model)


__all__ = [
    "ACTIVE_COMPACT_CP",
    "COMPACT_CP_KEY",
    "MARKER_ATTR",
    "STATE",
    "ResponseLogitState",
    "install_compact_cp_loss_hooks",
    "install_forward_only_hook",
    "install_get_batch_hook",
    "install_response_only_logits",
    "install_response_only_logits_hooks",
    "model_head_owner",
    "response_only_logits_disabled_reason",
    "select_response_rows_cp1",
    "select_response_rows_zigzag_cp",
    "unwrap_megatron_model",
    "use_compact_cp",
]
