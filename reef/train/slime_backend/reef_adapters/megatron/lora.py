"""Megatron Bridge LoRA integration shared by model setup and smoke metrics."""

from __future__ import annotations

import logging
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from reef.train.slime_backend.facts import DEFAULT_MEGATRON_TARGETS, hf_lora_target_modules

logger = logging.getLogger(__name__)


def validate_megatron_lora_args(args: Namespace) -> None:
    """Normalize and validate Slime's optional Megatron LoRA configuration."""

    rank = args.megatron_lora_rank
    if rank < 0:
        raise ValueError("--megatron-lora-rank must be non-negative")
    if not 0 <= args.megatron_lora_dropout < 1:
        raise ValueError("--megatron-lora-dropout must be in [0, 1)")

    if rank == 0:
        if args.megatron_lora_alpha is not None:
            raise ValueError("--megatron-lora-alpha requires a positive --megatron-lora-rank")
        if args.megatron_lora_target_modules is not None:
            raise ValueError("--megatron-lora-target-modules requires a positive --megatron-lora-rank")
        return

    if args.megatron_to_hf_mode != "bridge":
        raise ValueError("--megatron-lora-rank requires --megatron-to-hf-mode=bridge")
    if args.megatron_lora_alpha is None:
        args.megatron_lora_alpha = rank
    elif args.megatron_lora_alpha <= 0:
        raise ValueError("--megatron-lora-alpha must be positive")
    if args.only_train_params_name_list or args.freeze_params_name_list:
        raise ValueError(
            "Megatron Bridge LoRA owns actor parameter freezing; do not combine it with "
            "--only-train-params-name-list or --freeze-params-name-list"
        )


def megatron_lora_enabled(args: Namespace) -> bool:
    """Return whether the Reef/Slime Megatron actor uses LoRA."""

    return int(getattr(args, "megatron_lora_rank", 0) or 0) > 0


def megatron_lora_target_modules(args: Namespace) -> list[str]:
    """Return the effective Megatron target list used by Bridge LoRA."""

    configured = getattr(args, "megatron_lora_target_modules", None)
    return list(configured) if configured is not None else list(DEFAULT_MEGATRON_TARGETS)


def sglang_lora_target_modules(args: Namespace) -> list[str]:
    """Convert Megatron Bridge target names to SGLang/HF leaf names."""

    return hf_lora_target_modules(megatron_lora_target_modules(args))


def build_sglang_lora_config(args: Namespace) -> dict[str, Any]:
    """Build the PEFT ``adapter_config.json`` values of the actor's LoRA adapter."""

    return {
        "peft_type": "LORA",
        "r": int(args.megatron_lora_rank),
        "lora_alpha": int(args.megatron_lora_alpha),
        "target_modules": sglang_lora_target_modules(args),
        "lora_dropout": float(args.megatron_lora_dropout),
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }


def is_lora_weight_name(name: str) -> bool:
    """Return whether an exported HF tensor belongs to the LoRA adapter."""

    return ".lora_A." in name or ".lora_B." in name


def is_megatron_lora_parameter(name: str) -> bool:
    """Return whether a Megatron Bridge parameter belongs to the adapter."""

    return name.startswith("adapter.") or ".adapter." in name


@torch.no_grad()
def zero_megatron_lora_adapters(model: Sequence[torch.nn.Module]) -> int:
    """Reset adapter tensors so a reference snapshot represents the frozen base."""

    zeroed = 0
    for model_chunk in model:
        for name, parameter in model_chunk.named_parameters():
            if is_megatron_lora_parameter(name):
                parameter.zero_()
                zeroed += 1
    if zeroed == 0:
        raise RuntimeError("Megatron LoRA is enabled but the model has no adapter parameters to reset")
    return zeroed


def move_backup_to_cuda(weight: Any) -> Any:
    """Move a backup weight to CUDA asynchronously when it is a pinned tensor."""
    if isinstance(weight, torch.Tensor):
        return weight.cuda(non_blocking=weight.is_pinned())
    return weight.cuda()


class BackupAdapterTasks:
    """Lazy view of Bridge adapter merge tasks backed by the resident CPU actor snapshot.

    Values: ``tasks`` is a sequence of Bridge adapter merge tasks with ``linear_in_task`` and ``linear_out_task``;
    ``backup_weights`` maps ``vp_stages.{stage}.{param_name}`` keys to backup tensors.
    Purpose: ``replace_adapter_task_weights_from_backup`` returns it so only the task currently being materialized
    copies its backup weights to CUDA.
    """

    def __init__(self, tasks: Sequence[Any], backup_weights: Mapping[str, Any]) -> None:
        self.tasks = tasks
        self.backup_weights = backup_weights

    def __len__(self) -> int:
        return len(self.tasks)

    def replace_task(self, task: Any) -> Any:
        if task.param_weight is None:
            return task
        key = f"vp_stages.{task.vp_stage}.{task.param_name}"
        if key not in self.backup_weights:
            raise KeyError(f"LoRA adapter weight {key!r} is missing from the actor backup")
        return replace(task, param_weight=move_backup_to_cuda(self.backup_weights[key]))

    def convert(self, adapter_task: Any) -> Any:
        return replace(
            adapter_task,
            linear_in_task=self.replace_task(adapter_task.linear_in_task),
            linear_out_task=self.replace_task(adapter_task.linear_out_task),
        )

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self.convert(task) for task in self.tasks[index]]
        return self.convert(self.tasks[index])

    def __iter__(self) -> Iterator[Any]:
        for adapter_task in self.tasks:
            yield self.convert(adapter_task)


def replace_adapter_task_weights_from_backup(adapter_tasks, backup_weights):
    """Point Bridge adapter merge tasks lazily at Slime's resident CPU actor snapshot.

    A colocated actor is physically paused by ``torch_memory_saver`` while
    SGLang owns the GPU.  Slime already makes base-weight conversion tasks use
    the pinned CPU actor snapshot, but Bridge constructs LoRA adapter tasks
    internally.  Leaving those tasks attached to the paused model allocation
    causes an illegal CUDA access during the merged HF export.
    """
    return BackupAdapterTasks(adapter_tasks, backup_weights)


def apply_megatron_lora(
    model: torch.nn.Module,
    args: Namespace,
    *,
    lora_cls: type | None = None,
) -> torch.nn.Module:
    """Apply Bridge LoRA and fail closed if any base parameter remains trainable."""

    rank = int(getattr(args, "megatron_lora_rank", 0) or 0)
    if rank == 0:
        return model

    if lora_cls is None:
        from megatron.bridge.peft.lora import LoRA

        lora_cls = LoRA

    lora_kwargs: dict[str, Any] = {
        "dim": rank,
        "alpha": int(args.megatron_lora_alpha),
        "dropout": float(args.megatron_lora_dropout),
    }
    target_modules = getattr(args, "megatron_lora_target_modules", None)
    if target_modules is not None:
        lora_kwargs["target_modules"] = list(target_modules)

    model = lora_cls(**lora_kwargs)(model, training=True)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("Megatron Bridge LoRA produced no trainable parameters")
    unexpected = [name for name, _ in trainable if not is_megatron_lora_parameter(name)]
    if unexpected:
        raise RuntimeError(f"Megatron Bridge LoRA left non-adapter parameters trainable: {unexpected[:8]}")

    logger.info(
        "Enabled Megatron Bridge LoRA rank=%d alpha=%d on %d tensors (%d parameters)",
        rank,
        int(args.megatron_lora_alpha),
        len(trainable),
        sum(parameter.numel() for _, parameter in trainable),
    )
    return model


@torch.no_grad()
def collect_lora_train_metrics(model: Sequence[torch.nn.Module]) -> dict[str, float]:
    """Summarize adapter-only trainability and the post-step LoRA-B update with one host sync per device."""

    adapter_parameters = 0
    base_trainable_parameters = 0
    device_totals: dict[torch.device, list[torch.Tensor]] = {}
    for model_chunk in model:
        for name, parameter in model_chunk.named_parameters():
            is_adapter = is_megatron_lora_parameter(name)
            if parameter.requires_grad:
                if is_adapter:
                    adapter_parameters += parameter.numel()
                else:
                    base_trainable_parameters += parameter.numel()
            if is_adapter and ".linear_out." in name:
                detached = parameter.detach()
                dev = detached.device
                nonzero = torch.count_nonzero(detached)
                l1 = detached.abs().sum(dtype=torch.float32)
                if dev not in device_totals:
                    device_totals[dev] = [nonzero, l1]
                else:
                    device_totals[dev][0] = device_totals[dev][0] + nonzero
                    device_totals[dev][1] = device_totals[dev][1] + l1

    lora_b_nonzero = 0.0
    lora_b_l1 = 0.0
    for nonzero, l1 in device_totals.values():
        pair = torch.stack([nonzero.to(torch.float64), l1.to(torch.float64)]).tolist()
        lora_b_nonzero += pair[0]
        lora_b_l1 += pair[1]

    return {
        "train/lora_trainable_parameters": float(adapter_parameters),
        "train/lora_base_trainable_parameters": float(base_trainable_parameters),
        "train/lora_b_nonzero": lora_b_nonzero,
        "train/lora_b_l1": lora_b_l1,
    }
