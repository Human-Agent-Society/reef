"""Persist Megatron Bridge LoRA weights as a loadable PEFT adapter."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from reef.artifact.peft import ADAPTER_CONFIG, ADAPTER_METADATA, adapter_metadata_text, file_sha256
from reef.train.slime_backend.reef_adapters.megatron.hf_export import MegatronToHfWeightIterator
from reef.train.slime_backend.reef_adapters.megatron.lora import build_sglang_lora_config, is_lora_weight_name
from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
    HF_COMPLETE_MARKER,
    hf_export_marker_payload,
)

ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
#: Files that change when the tokenizer or chat template changes. They belong
#: to the base checkpoint; the adapter records their checksums so that swapping
#: the base later is visible instead of silent.
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja")


def export_lora_adapter_tensors(
    weight_iterator: MegatronToHfWeightIterator, actor_weights: Mapping[str, torch.Tensor]
) -> list[tuple[str, torch.Tensor]]:
    """Return this rank's LoRA adapter tensors of ``actor_weights`` as Hugging Face names and tensors.

    ``actor_weights`` is Slime's backup of the actor's weights, and
    ``weight_iterator`` converts them through Megatron Bridge. Every Megatron
    rank calls this function, because a tensor-parallel export can run
    collectives. ``save_lora_adapter_to_path`` checks the result.
    """
    return [
        (name, _cpu_tensor(tensor))
        for chunk in weight_iterator.get_hf_weight_chunks(actor_weights, weight_type="lora")
        for name, tensor in chunk
    ]


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Return the SHA-256 hex digest of a contiguous CPU tensor's raw bytes, supporting all dtypes."""
    raw = tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def tensor_digests(tensors: Sequence[tuple[str, torch.Tensor]]) -> list[tuple[str, tuple[int, ...], str, str]]:
    """Return ``(peft_name, shape, dtype_str, sha256)`` descriptors for replica-rank consistency checks."""
    return [
        (_peft_adapter_name(name), tuple(tensor.shape), str(tensor.dtype), tensor_sha256(tensor))
        for name, tensor in tensors
    ]


def is_canonical_lora_sender() -> bool:
    """Return True for the canonical rank per pipeline stage (DP=0, TP=0, CP=0), or when MPU is unavailable."""
    try:
        from megatron.core import mpu

        return (
            mpu.get_data_parallel_rank() == 0
            and mpu.get_tensor_model_parallel_rank() == 0
            and mpu.get_context_parallel_rank() == 0
        )
    except (ImportError, AssertionError, RuntimeError):
        return True


def merge_adapter_payloads(per_rank_payloads: Sequence[tuple[str, Any] | None]) -> dict[str, torch.Tensor]:
    """Merge canonical tensor exports and validate every replica rank's SHA-256 tensor digests."""
    merged: dict[str, torch.Tensor] = {}
    replica_digests: list[list[tuple[str, tuple[int, ...], str, str]]] = []
    for payload in per_rank_payloads:
        if payload is None:
            continue
        kind, entries = payload
        if kind == "tensors":
            for name, tensor in entries:
                peft_name = _peft_adapter_name(name)
                existing = merged.get(peft_name)
                if existing is None:
                    merged[peft_name] = tensor
                elif (
                    existing.shape != tensor.shape
                    or existing.dtype != tensor.dtype
                    or not torch.equal(existing, tensor)
                ):
                    raise ValueError(f"Megatron ranks exported conflicting LoRA tensor {peft_name!r}")
        elif kind == "digests":
            replica_digests.append(entries)
        else:
            raise ValueError(f"unknown LoRA gather payload kind: {kind!r}")
    if not merged:
        raise ValueError("Megatron Bridge exported zero LoRA tensors")
    digest_cache: dict[str, tuple[tuple[int, ...], str, str]] = {}
    for entries in replica_digests:
        for peft_name, shape, dtype_str, digest in entries:
            tensor = merged.get(peft_name)
            if tensor is None:
                raise ValueError(f"Megatron ranks exported missing canonical LoRA tensor {peft_name!r}")
            expected = digest_cache.get(peft_name)
            if expected is None:
                expected = (tuple(tensor.shape), str(tensor.dtype), tensor_sha256(tensor))
                digest_cache[peft_name] = expected
            if expected != (shape, dtype_str, digest):
                raise ValueError(f"Megatron ranks exported conflicting LoRA tensor {peft_name!r}")
    return merged


def save_lora_adapter_to_path(
    args: Any,
    output_dir: str | Path,
    adapter_tensors,
    *,
    rollout_id: int,
) -> None:
    """Gather a replicated/sharded Bridge export and write one PEFT adapter.

    Bridge conversion runs on every Megatron rank because tensor-parallel
    exports may contain collectives. On distributed runs, only canonical ranks
    (DP=0, TP=0, CP=0) send full tensors while replica ranks send SHA-256
    digests that rank 0 verifies against the merged export.

    The directory is a Hugging Face PEFT adapter plus Reef's training
    metadata, so it loads with plain ``transformers`` + ``peft`` and still
    records the Slime rollout ID of the training step that wrote it.
    """

    local_tensors: list[tuple[str, torch.Tensor]] = [(name, _cpu_tensor(tensor)) for name, tensor in adapter_tensors]
    _validate_adapter_tensors(local_tensors)

    group = None
    rank = 0
    gathered: list[tuple[str, Any] | None] | None = [("tensors", local_tensors)]
    if dist.is_available() and dist.is_initialized():
        from slime.utils.distributed_utils import get_gloo_group

        group = get_gloo_group()
        rank = dist.get_rank(group)
        if is_canonical_lora_sender():
            local_payload: tuple[str, Any] = ("tensors", local_tensors)
        else:
            local_payload = ("digests", tensor_digests(local_tensors))
        gathered = [None] * dist.get_world_size(group) if rank == 0 else None
        dist.gather_object(local_payload, gathered, dst=0, group=group)

    error = None
    if rank == 0:
        try:
            if gathered is None:
                raise RuntimeError("root rank did not allocate a LoRA tensor gather buffer")
            merged = merge_adapter_payloads(gathered)
            _write_adapter_checkpoint(
                args,
                Path(output_dir),
                merged,
                rollout_id=rollout_id,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    if group is not None:
        payload = [error]
        dist.broadcast_object_list(payload, src=0, group=group)
        error = payload[0]
    if error is not None:
        raise RuntimeError(f"failed to save LoRA adapter checkpoint: {error}")


def _peft_adapter_name(name: str) -> str:
    if name.startswith("base_model."):
        return name
    return f"base_model.model.{name}"


def _write_adapter_checkpoint(
    args: Any,
    path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    rollout_id: int,
) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    peft_config = build_sglang_lora_config(args)
    base_model = str(args.hf_checkpoint)
    config = {**peft_config, "base_model_name_or_path": base_model, "inference_mode": True}
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.mkdir()
    try:
        config_path = temporary / ADAPTER_CONFIG
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        weights_path = temporary / ADAPTER_WEIGHTS_FILE
        save_file(dict(sorted(tensors.items())), weights_path, metadata={"format": "pt"})
        # The checksums cover the two PEFT files, so write the metadata last
        # and it never has to hash itself.
        metadata_path = temporary / ADAPTER_METADATA
        metadata = adapter_metadata_text(
            base_model=base_model,
            tokenizer=_tokenizer_identity(base_model),
            peft=peft_config,
            # Use the tensors on disk because the training dtype can differ.
            dtype=_tensor_dtype(tensors),
            rollout_id=rollout_id,
            files={ADAPTER_CONFIG: file_sha256(config_path), ADAPTER_WEIGHTS_FILE: file_sha256(weights_path)},
        )
        metadata_path.write_text(metadata, encoding="utf-8")
        marker_path = temporary / HF_COMPLETE_MARKER
        marker_path.write_text(
            json.dumps(
                hf_export_marker_payload(path, rollout_id),
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        for checkpoint_file in (config_path, weights_path, metadata_path, marker_path):
            descriptor = os.open(checkpoint_file, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        _fsync_directory(temporary)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _tensor_dtype(tensors: dict[str, torch.Tensor]) -> str | None:
    """The dtype every adapter tensor shares, or ``None`` when they differ.

    A mixed export is not rejected: the tensors are written and a loader can
    read them. It just must not be recorded as one dtype, which would be wrong.
    """
    dtypes = {tensor.dtype for tensor in tensors.values()}
    if len(dtypes) != 1:
        return None
    return str(dtypes.pop()).removeprefix("torch.")


def _tokenizer_identity(base_model: str) -> dict[str, str]:
    """Checksum the tokenizer and chat-template files the base checkpoint has.

    These are recorded, not enforced. The adapter cannot know which base a
    later deployment will pair it with, only which one it was trained against.
    """
    root = Path(base_model)
    identity: dict[str, str] = {}
    if not root.is_dir():
        return identity
    for name in TOKENIZER_FILES:
        candidate = root / name
        if candidate.is_file():
            identity[name] = file_sha256(candidate)
    return identity


def _validate_adapter_tensors(tensors) -> None:
    if not tensors:
        raise ValueError("Megatron Bridge exported zero LoRA tensors")
    unexpected = [name for name, _ in tensors if not is_lora_weight_name(name)]
    if unexpected:
        raise ValueError(f"LoRA checkpoint contains frozen/base tensors: {unexpected[:8]}")


def _cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    value = tensor.detach()
    if not value.is_contiguous():
        value = value.contiguous()
    return value.cpu()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "export_lora_adapter_tensors",
    "is_canonical_lora_sender",
    "merge_adapter_payloads",
    "save_lora_adapter_to_path",
    "tensor_digests",
    "tensor_sha256",
]
