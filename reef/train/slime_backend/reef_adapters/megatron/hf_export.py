"""Export Megatron training weights as Hugging Face tensors."""

from __future__ import annotations

import dataclasses
from argparse import Namespace
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager

import torch

from reef.train.slime_backend.reef_adapters.megatron.lora import (
    is_lora_weight_name,
    move_backup_to_cuda,
    replace_adapter_task_weights_from_backup,
)


def patch_megatron_expert_cache_to_cpu() -> None:
    """Keep GPT-OSS expert merge caches off GPU during HF conversion."""
    try:
        from megatron.bridge.models.gpt_oss.gpt_oss_bridge import GPTOSSBridge
    except ImportError:
        return
    if getattr(GPTOSSBridge, "_reef_cpu_cache", False):
        return

    original = GPTOSSBridge.maybe_modify_converted_hf_weight

    def merge_with_cpu_cache(self, task, converted_weights):
        result = original(self, task, {name: value.cpu() for name, value in converted_weights.items()})
        return {name: value.cuda() for name, value in result.items()} if result else result

    GPTOSSBridge.maybe_modify_converted_hf_weight = merge_with_cpu_cache
    GPTOSSBridge._reef_cpu_cache = True


def patch_hf_config(config):
    configs = []
    seen = set()

    def add(candidate):
        if candidate is not None and id(candidate) not in seen:
            seen.add(id(candidate))
            configs.append(candidate)

    add(config)
    add(getattr(config, "config", None))
    for candidate in configs:
        add(getattr(candidate, "text_config", None))
    for candidate in configs:
        rope = getattr(candidate, "rope_parameters", None) or getattr(candidate, "rope_scaling", None)
        if isinstance(rope, dict) and "rope_theta" in rope and not hasattr(candidate, "rope_theta"):
            candidate.rope_theta = rope["rope_theta"]
    return config


@contextmanager
def _patched_megatron_model(model):
    try:
        from megatron.core.utils import unwrap_model
    except ImportError:
        from megatron.core.pipeline_parallel.utils import unwrap_model

    unwrapped = unwrap_model(model)[0]
    config = unwrapped.config
    added = not hasattr(config, "share_embeddings_and_output_weights")
    if added:
        config.share_embeddings_and_output_weights = unwrapped.share_embeddings_and_output_weights
    try:
        yield
    finally:
        if added:
            delattr(config, "share_embeddings_and_output_weights")


class MegatronToHfWeightIterator:
    """Convert a rank's Megatron weights to Hugging Face tensors through Megatron Bridge, in size-bounded chunks."""

    def __init__(self, args, model, model_name, quantization_config, **_kwargs):
        from megatron.bridge import AutoBridge

        from reef.train.slime_backend.reef_adapters.megatron.bridges.qwen3_5 import register_slime_qwen35_bridge

        # Bridge dispatches on the HF architecture; Reef's bridges for the
        # layouts slime builds must be registered before that resolution.
        register_slime_qwen35_bridge()
        self.args = args
        self.model = model
        self.quantization_config = quantization_config
        self._bridge = AutoBridge.from_hf_pretrained(args.hf_checkpoint, trust_remote_code=True)
        patch_hf_config(getattr(self._bridge, "hf_pretrained", None))
        patch_megatron_expert_cache_to_cpu()
        self._rekey_table: tuple[tuple[str, str], ...] | None = None
        self._megatron_names: _MegatronNameResolver | None = None

    def get_hf_weight_chunks(
        self,
        megatron_local_weights,
        progress_desc="Update weights",
        param_info_buckets=None,
        *,
        weight_type="base",
    ):
        if param_info_buckets is not None:
            raise ValueError("the HF export iterator owns its conversion plan; param_info_buckets is raw-mode only")
        if weight_type not in {"base", "lora"}:
            raise ValueError(f"unsupported Megatron-to-HF weight type: {weight_type!r}")

        from slime.backends.megatron_utils.megatron_to_hf.processors import quantize_params
        from slime.backends.megatron_utils.megatron_to_hf.processors.padding_remover import remove_padding
        from slime.backends.megatron_utils.misc_utils import strip_param_name_prefix

        renamed = {strip_param_name_prefix(name): value for name, value in megatron_local_weights.items()}
        # Slime >= f655e13d hands over a globally-named backup; Bridge tasks
        # look weights up by local vp_stages names. Build the table once and reuse it.
        if self._rekey_table is None:
            self._rekey_table = build_backup_rekey_table(self.args, self.model)
        renamed = rekey_backup_to_vp_stages(self.args, self.model, renamed, rekey_table=self._rekey_table)
        with _patched_megatron_model(self.model):
            # AutoBridge makes a new model bridge at each access, so one object holds the override and exports.
            model_bridge = self._bridge._model_bridge
            original_materialize = model_bridge.materialize_adapter_weights

            def materialize_from_backup(tasks):
                return original_materialize(replace_adapter_task_weights_from_backup(tasks, renamed))

            model_bridge.materialize_adapter_weights = materialize_from_backup
            try:
                if weight_type == "lora":
                    named_weights = model_bridge.stream_adapter_weights_megatron_to_hf(
                        self.model, cpu=False, show_progress=False
                    )
                else:
                    tasks = BackupConversionTasks(self._bridge.get_conversion_tasks(self.model), renamed)
                    named_weights = self._bridge.export_hf_weights(
                        self.model,
                        cpu=False,
                        conversion_tasks=tasks,
                        merge_adapter_weights=False,
                    )

                if self._megatron_names is None:
                    self._megatron_names = _MegatronNameResolver(model_bridge.mapping_registry())
                megatron_names = self._megatron_names

                def converted():
                    for named_weight in named_weights:
                        # Bridge yields (hf_name, weight); slime's earlier Bridge fork
                        # appended the Megatron parameter name, which slime's
                        # post-processing (vocab-padding removal, quantization) keys on.
                        hf_name, weight = named_weight[0], named_weight[1]
                        megatron_name = named_weight[2] if len(named_weight) > 2 else megatron_names.resolve(hf_name)
                        hf_name = hf_name.replace(".base_layer.", ".")
                        if is_lora_weight_name(hf_name) != (weight_type == "lora"):
                            continue
                        value = remove_padding(megatron_name, weight, self.args.vocab_size)
                        if weight_type == "lora":
                            yield hf_name, value
                        else:
                            yield from quantize_params(
                                args=self.args,
                                megatron_name=megatron_name,
                                converted_named_params=[(hf_name, value)],
                                quantization_config=self.quantization_config,
                            )

                yield from chunks_by_bytes(converted(), self.args.update_weight_buffer_size)
            finally:
                delattr(model_bridge, "materialize_adapter_weights")


def chunks_by_bytes(
    named_weights: Iterable[tuple[str, torch.Tensor]], chunk_bytes: int
) -> Iterator[list[tuple[str, torch.Tensor]]]:
    """``named_weights`` in order, in lists of under ``chunk_bytes`` bytes each, or of one larger weight."""
    chunk: list[tuple[str, torch.Tensor]] = []
    size = 0
    for named_weight in named_weights:
        weight_bytes = named_weight[1].nbytes
        if chunk and size + weight_bytes >= chunk_bytes:
            yield chunk
            chunk, size = [], 0
        chunk.append(named_weight)
        size += weight_bytes
    if chunk:
        yield chunk


class _MegatronNameResolver:
    """Recover the Megatron parameter name behind an exported HF tensor name.

    Adapter tensors resolve through their base projection (``...q_proj.lora_A``
    -> ``...q_proj``); a tied ``lm_head`` resolves to ``output_layer.weight`` so
    slime strips its vocab padding. Names the registry does not know fall back
    to the HF name itself, which slime's post-processing leaves untouched.
    """

    def __init__(self, mapping_registry):
        self._registry = mapping_registry
        self._cache: dict[str, str] = {}

    def resolve(self, hf_name: str) -> str:
        if hf_name in self._cache:
            return self._cache[hf_name]
        base_name = hf_name.replace(".base_layer.", ".")
        for lora_suffix in (".lora_A.weight", ".lora_B.weight"):
            if base_name.endswith(lora_suffix):
                base_name = base_name[: -len(lora_suffix)] + ".weight"
                break
        megatron_name = hf_name
        try:
            mapping = self._registry.hf_to_megatron_lookup(base_name)
        except Exception:  # a lookup failure only costs the name, not the export
            mapping = None
        if mapping is not None and isinstance(getattr(mapping, "megatron_param", None), str):
            megatron_name = mapping.megatron_param
        self._cache[hf_name] = megatron_name
        return megatron_name


def build_backup_rekey_table(args: Namespace, model: Sequence[torch.nn.Module]) -> tuple[tuple[str, str], ...]:
    """Validate local and Slime global weight enumerations and return ``(backup_name, local_name)`` pairs."""
    from slime.backends.megatron_utils.misc_utils import strip_param_name_prefix
    from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers

    local_weights: list[tuple[str, torch.Tensor]] = []
    for vp_stage, model_chunk in enumerate(model):
        chunk_weights: list[tuple[str, torch.Tensor]] = list(model_chunk.named_parameters())
        chunk_weights += [(name, buffer) for name, buffer in model_chunk.named_buffers() if "expert_bias" in name]
        local_weights += [
            (f"vp_stages.{vp_stage}.{strip_param_name_prefix(name)}", tensor) for name, tensor in chunk_weights
        ]
    global_weights = list(named_params_and_buffers(args, model))
    if len(local_weights) != len(global_weights):
        raise RuntimeError(
            f"the model chunks hold {len(local_weights)} parameters and expert_bias buffers, "
            f"but Slime's global enumeration names {len(global_weights)} weights"
        )
    table: list[tuple[str, str]] = []
    for (local_name, local_tensor), (global_name, global_tensor) in zip(local_weights, global_weights, strict=True):
        # Object identity, not tensor equality: no tensor data is read.
        if local_tensor is not global_tensor:
            raise RuntimeError(
                f"local weight {local_name!r} and Slime's global weight {global_name!r} are different tensors; "
                "the two enumerations no longer walk the model in the same order"
            )
        table.append((strip_param_name_prefix(global_name), local_name))
    return tuple(table)


def rekey_backup_to_vp_stages(
    args: Namespace,
    model: Sequence[torch.nn.Module],
    backup_weights: Mapping[str, torch.Tensor],
    *,
    rekey_table: Sequence[tuple[str, str]] | None = None,
) -> dict[str, torch.Tensor]:
    """Re-key Slime's actor backup from global names to Bridge's ``vp_stages.{stage}.{local_name}`` names.

    Slime names each backup tensor by its place in the whole model: its
    ``named_params_and_buffers(args, model)`` adds each chunk's layer and expert
    offsets. Bridge conversion tasks name a weight by its place in its model
    chunk. Both enumerations walk the same tensors in the same order: for each
    chunk, every ``named_parameters()`` entry, then only the ``named_buffers()``
    entries whose name contains ``expert_bias``. So the n-th local name and the
    n-th global name belong to one tensor; each pair is checked to hold the same
    tensor object before it is used. Pass ``rekey_table`` from
    :func:`build_backup_rekey_table` to skip repeating the model walk.

    Returns a new dict. For each pair whose global name, without ``module.``
    prefixes, is in ``backup_weights``, the local name maps to that backup
    tensor, not to the live model tensor. A weight whose global name is missing
    from the backup is skipped; the lookup that needs it reports it. Entries of
    ``backup_weights`` already named ``vp_stages.`` are added last and win.
    ``backup_weights`` is not changed.

    Raises:
        RuntimeError: The two enumerations differ in length, or a pair holds two
            different tensors.
    """
    table = build_backup_rekey_table(args, model) if rekey_table is None else rekey_table
    rekeyed: dict[str, torch.Tensor] = {}
    for backup_name, local_name in table:
        if backup_name in backup_weights:
            rekeyed[local_name] = backup_weights[backup_name]
    # Anything already in vp_stages form (an older slime, or a test fixture)
    # wins over the translation, and non-parameter entries pass through.
    rekeyed.update({key: value for key, value in backup_weights.items() if key.startswith("vp_stages.")})
    return rekeyed


class BackupConversionTasks:
    """Lazy view of Bridge base conversion tasks backed by the resident CPU actor snapshot.

    Values: ``tasks`` is a sequence of Bridge conversion tasks (each ``None`` or holding ``vp_stage``,
    ``param_name``, and ``param_weight``); ``backup_weights`` maps ``vp_stages.{stage}.{param_name}`` keys to
    backup tensors.
    Purpose: ``MegatronToHfWeightIterator.get_hf_weight_chunks`` passes it to ``export_hf_weights`` so backup
    weights move to CUDA lazily via ``move_backup_to_cuda``.
    """

    def __init__(self, tasks, backup_weights) -> None:
        self.tasks = tasks
        self.backup_weights = backup_weights

    def __len__(self) -> int:
        return len(self.tasks)

    def convert(self, task):
        if task is None or task.param_weight is None:
            return task
        key = f"vp_stages.{task.vp_stage}.{task.param_name}"
        if key not in self.backup_weights:
            raise KeyError(f"HF export weight {key!r} is missing from the actor backup")
        return dataclasses.replace(task, param_weight=move_backup_to_cuda(self.backup_weights[key]))

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            return [self.convert(task) for task in self.tasks[index]]
        return self.convert(self.tasks[index])

    def __iter__(self):
        for task in self.tasks:
            yield self.convert(task)


__all__ = ["MegatronToHfWeightIterator", "patch_hf_config", "patch_megatron_expert_cache_to_cpu"]
