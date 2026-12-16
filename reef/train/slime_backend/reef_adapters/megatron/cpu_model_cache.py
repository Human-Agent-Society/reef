"""Serve Slime's Hugging Face to Megatron load of the base model from the CPU model cache.

``install_cpu_model_cache`` wraps Slime's ``load_model_hf_weights``. For a load of the model that ``--hf-checkpoint``
names, the wrapper (``load_base_weights``):

1. lets the normal loader read the same files from a full copy cached by SGLang or vLLM;
2. else copies this rank's tensors in place from a rank shard of the same key, with a new Slime ``TensorBackuper``
   whose copies are views of the shard file, and runs no loader;
3. else runs the normal loader, then backs the tensors that it wrote up into a new rank shard
   (``reef.artifact.cpu_model_cache``).

A rank shard holds only the base tensors that the load writes: Slime's ``named_params_and_buffers``, after Reef's LoRA
filter. The actor's own ``TensorBackuper``, its optimizer state and its adapters never enter one. A critic, a router's
expert bias and a scalar output head, which the loader treats specially, are not cached (``scan_tensors``). A job
with a custom Megatron init hook does not use the cache at all: the hook runs before Reef wraps the loader, so its
loader can write other weights. After any cache failure, the normal loader writes every tensor again. It runs at most
once per load, and its exceptions pass through.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import mmap
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

import torch

from reef.artifact.cpu_model_cache import (
    BYPASS_ERRORS,
    CpuModelCacheBypassError,
    RankShard,
    cpu_cached_model_shard,
    cpu_cached_model_weights,
    log_bypass,
    log_outcome,
    read_shard_source,
    staged_cpu_model_shard,
)
from reef.train.slime_backend.reef_adapters.megatron.lora import is_megatron_lora_parameter

BACKEND = "slime"
#: The tag of a shard's copies in its own ``TensorBackuper``.
SHARD_TAG = "reef_base_shard"
#: The failures of a restore or a backup after which the normal loader writes every tensor; Slime's ``TensorBackuper``
#: asserts, and torch raises ``RuntimeError``.
SHARD_ERRORS = (*BYPASS_ERRORS, RuntimeError, AssertionError)
#: The attributes of a tensor that Slime's tensor-parallel sharding reads; the key holds each one that a tensor has.
PARTITION_ATTRIBUTES = (
    "tensor_model_parallel",
    "parallel_mode",
    "partition_dim",
    "partition_stride",
    "partition_sections",
)
#: Marks an attribute that a tensor does not have, which differs from one that is None.
MISSING = object()


@dataclass(frozen=True)
class TensorSlot:
    """One tensor's place in a shard file.

    Values: ``name`` is the tensor's name in Slime's ``named_params_and_buffers``; ``dtype`` and ``shape`` are the
    tensor's; its bytes are the ``size_bytes`` bytes from ``offset``, a multiple of the element size of ``dtype``, so
    that the bytes view as ``dtype``.
    Purpose: ``scan_tensors`` makes it; ``view`` gives the tensor's view of a shard file.
    """

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset: int

    @property
    def size_bytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    def view(self, data: torch.Tensor) -> torch.Tensor:
        """The tensor's view of ``data``, the ``torch.uint8`` tensor of a whole shard file."""
        return data[self.offset : self.offset + self.size_bytes].view(self.dtype).view(self.shape)


@dataclass(frozen=True)
class ShardPlan:
    """The base tensors of one rank's load, and their places in its shard file.

    Values: ``slots`` is non-empty, in Slime's order, with distinct names, in increasing order of offset, and without
    overlap; each offset is a multiple of its slot's element size. ``layout`` is the JSON object that names the
    conversion and the slots (``RankShard.layout``). Construction checks the slots and raises ``ValueError``.
    Purpose: ``plan_shard`` makes it before a load; ``restored`` and ``backup_shard`` map the slots onto a file.
    """

    slots: tuple[TensorSlot, ...]
    layout: dict[str, object]

    def __post_init__(self) -> None:
        end = 0
        for slot in self.slots:
            if slot.offset < end or slot.offset % slot.dtype.itemsize:
                raise ValueError("shard slots must be aligned, in order and apart")
            end = slot.offset + slot.size_bytes
        if not self.slots or len({slot.name for slot in self.slots}) != len(self.slots):
            raise ValueError("a shard holds at least one tensor, each name once")

    @property
    def size_bytes(self) -> int:
        """The length of the shard file, at least 1 byte."""
        last = self.slots[-1]
        return max(1, last.offset + last.size_bytes)


def partition_value(name: str, value: object) -> object:
    """The JSON value of the partition attribute ``name`` of a tensor: ``tensor_model_parallel`` is a bool,
    ``parallel_mode`` a string or None, ``partition_dim`` and ``partition_stride`` ints, and ``partition_sections``
    None or ints, in order, as a list. Raise ``CpuModelCacheBypassError`` for another value, which the key could not
    describe exactly."""
    if name == "tensor_model_parallel" and isinstance(value, bool):
        return value
    if name == "parallel_mode" and (value is None or isinstance(value, str)):
        return value
    if name in ("partition_dim", "partition_stride") and type(value) is int:
        return value
    if name == "partition_sections" and value is None:
        return None
    if name == "partition_sections" and isinstance(value, (tuple, list)) and all(type(size) is int for size in value):
        return list(value)
    raise CpuModelCacheBypassError(f"a tensor's {name} is not a value that the cache can describe")


def partition_attributes(tensor: torch.Tensor) -> dict[str, object]:
    """The attributes of ``tensor`` that Slime's ``shard_mcore_tensor`` reads to cut a Hugging Face tensor for this
    rank (``PARTITION_ATTRIBUTES``), by name, as JSON values (``partition_value``). A missing attribute is left out.
    Other state on the tensor, such as Megatron's gradient flags, does not change the conversion and is not read."""
    attributes: dict[str, object] = {}
    for name in PARTITION_ATTRIBUTES:
        # Megatron sets these attributes only on the tensors that it partitions.
        value = getattr(tensor, name, MISSING)
        if value is not MISSING:
            attributes[name] = partition_value(name, value)
    return attributes


def scan_tensors(args: Any, model: Any) -> tuple[tuple[TensorSlot, ...], list[list[object]]]:
    """The slots of the base tensors that Slime's loader writes into ``model``, in its order, and their descriptions
    for the shard's key: name, type, shape, offset and partition attributes.

    Slime's ``named_params_and_buffers`` is looked up now, so that Reef's LoRA filter, which replaces it during a load,
    applies. Raise ``CpuModelCacheBypassError`` for a tensor that a restore could not reproduce: an adapter, a name
    twice, a router's expert bias, which the loader casts to FP32, a critic's value head, which the loader skips or
    makes up, and a tensor that is not dense.
    """
    from slime.backends.megatron_utils.update_weight import common

    slots: list[TensorSlot] = []
    descriptions: list[list[object]] = []
    names: set[str] = set()
    offset = 0
    for name, tensor in common.named_params_and_buffers(args, model):
        if name in names or is_megatron_lora_parameter(name):
            raise CpuModelCacheBypassError("the load writes an adapter or a tensor name twice")
        if name.endswith((".router.expert_bias", "output_layer.bias")) or (
            name.endswith("output_layer.weight") and tensor.dim() > 0 and tensor.shape[0] == 1
        ):
            raise CpuModelCacheBypassError("Slime's loader changes or skips a tensor of this model while it loads")
        if tensor.layout != torch.strided or tensor.is_meta or tensor.is_quantized:
            raise CpuModelCacheBypassError("the load writes a tensor that is not dense")
        names.add(name)
        # Start each tensor at the next multiple of its element size, with no padding after it.
        offset += -offset % tensor.dtype.itemsize
        slot = TensorSlot(name, tensor.dtype, tuple(tensor.shape), offset)
        slots.append(slot)
        descriptions.append([name, str(tensor.dtype), list(tensor.shape), offset, partition_attributes(tensor)])
        offset += slot.size_bytes
    if not slots:
        raise CpuModelCacheBypassError("the load writes no tensor")
    return tuple(slots), descriptions


def loader_identity(get_hf_tensor: Any) -> dict[str, str]:
    """The code of the conversion: a digest of the Python sources of Slime's ``megatron_utils`` package, which holds
    the loader, its sharding and the tensor names; the name of ``get_hf_tensor``; and the torch version."""
    package_file = importlib.import_module("slime.backends.megatron_utils").__file__
    if package_file is None:
        raise CpuModelCacheBypassError("Slime's megatron_utils package has no source files")
    package = Path(package_file).parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    # Slime passes a module function; another callable is named by its type.
    function = getattr(get_hf_tensor, "__qualname__", type(get_hf_tensor).__qualname__)
    return {
        "slime_megatron_utils_sha256": digest.hexdigest(),
        "get_hf_tensor": f"{getattr(get_hf_tensor, '__module__', None)}.{function}",
        "torch": str(torch.__version__),
    }


def parallel_layout() -> dict[str, object]:
    """This rank's model-parallel ranks and sizes, which select its part of each tensor; data-parallel replicas
    share a shard."""
    from megatron.core import parallel_state

    return {
        "tensor": [
            parallel_state.get_tensor_model_parallel_rank(),
            parallel_state.get_tensor_model_parallel_world_size(),
        ],
        "pipeline": [
            parallel_state.get_pipeline_model_parallel_rank(),
            parallel_state.get_pipeline_model_parallel_world_size(),
        ],
        "virtual_pipeline": parallel_state.get_virtual_pipeline_model_parallel_world_size(),
        "expert": [
            parallel_state.get_expert_model_parallel_rank(),
            parallel_state.get_expert_model_parallel_world_size(),
        ],
        "expert_tensor": [
            parallel_state.get_expert_tensor_parallel_rank(),
            parallel_state.get_expert_tensor_parallel_world_size(),
        ],
    }


def plan_shard(args: Any, model: Any, get_hf_tensor: Any) -> ShardPlan:
    """The shard plan of this rank's load of the base model into ``model``: the slots and the key's layout.

    Raise ``CpuModelCacheBypassError`` for a critic, whose value head has no Hugging Face tensor, and for a model that
    ``scan_tensors`` refuses.
    """
    if args.loss_type == "value_loss":
        raise CpuModelCacheBypassError("a critic's value head is not in the Hugging Face checkpoint")
    slots, descriptions = scan_tensors(args, model)
    layout: dict[str, object] = {
        "loader": loader_identity(get_hf_tensor),
        "megatron_to_hf_mode": args.megatron_to_hf_mode,
        # Megatron sets it with its tokenizer; the shapes of the vocabulary tensors include the padding as well.
        "padded_vocab_size": getattr(args, "padded_vocab_size", None),
        "parallel": parallel_layout(),
        "tensors": descriptions,
    }
    return ShardPlan(slots, layout)


def shard_backuper(plan: ShardPlan, mapping: mmap.mmap, args: Any, model: Any) -> tuple[Any, dict[str, torch.Tensor]]:
    """A new Slime ``TensorBackuper`` of the base tensors of ``model`` whose ``SHARD_TAG`` copies are the plan's views
    of ``mapping``, and those views. It shares nothing with the actor's own backuper."""
    from slime.backends.megatron_utils.update_weight import common
    from slime.utils.tensor_backper import TensorBackuper

    data = torch.frombuffer(mapping, dtype=torch.uint8)
    views = {slot.name: slot.view(data) for slot in plan.slots}
    backuper = TensorBackuper(source_getter=lambda: common.named_params_and_buffers(args, model))
    backuper.get(SHARD_TAG).update(views)
    return backuper, views


def backup_shard(plan: ShardPlan, mapping: mmap.mmap, args: Any, model: Any) -> None:
    """Copy the base tensors of ``model`` into the shard in ``mapping`` (``TensorBackuper.backup``).

    Raise ``CpuModelCacheBypassError`` when the load changed a tensor's type or shape, or when the backuper stored a
    copy anywhere but in its view of the shard. The views end with this call, so the caller can unmap ``mapping``.
    """
    if scan_tensors(args, model)[0] != plan.slots:
        raise CpuModelCacheBypassError("the load changed a tensor's type or shape")
    backuper, views = shard_backuper(plan, mapping, args, model)
    pointers = {name: view.data_ptr() for name, view in views.items()}
    backuper.backup(SHARD_TAG)
    copies = backuper.get(SHARD_TAG)
    if copies.keys() != views.keys() or any(
        copies[name] is not view or view.data_ptr() != pointers[name] for name, view in views.items()
    ):
        raise CpuModelCacheBypassError("Slime's TensorBackuper stored a copy outside the shard")


def restored(plan: ShardPlan, mapping: mmap.mmap, args: Any, model: Any) -> bool:
    """Whether ``TensorBackuper.restore`` copied the shard in ``mapping`` into every base tensor of ``model``, in
    place. After a failure, which can leave some tensors restored, the caller's normal load writes them all. The views
    of ``mapping`` end with this call, so the caller can unmap it."""
    try:
        backuper, _ = shard_backuper(plan, mapping, args, model)
        backuper.restore(SHARD_TAG)
    except SHARD_ERRORS as error:
        log_bypass(BACKEND, error)
        return False
    return True


def publish_shard(shard: RankShard, plan: ShardPlan, args: Any, model: Any) -> None:
    """Back the tensors that a normal load wrote up into a new rank shard of ``shard``'s key. A failure leaves the
    cache without it and the model unchanged."""
    try:
        with staged_cpu_model_shard(shard, backend=BACKEND) as mapping:
            if mapping is not None:
                backup_shard(plan, mapping, args, model)
    except SHARD_ERRORS as error:
        log_bypass(BACKEND, error)


def load_base_weights(load: Any, args: Any, model: Any, path: str | Path, config: Any, get_hf_tensor: Any) -> Any:
    """Load the base model in ``path`` into ``model`` from the cache when it can (module docstring), else with
    ``load``, Slime's loader, which runs at most once and whose exceptions pass through."""
    # Reef's own initializer names a user's hook here; the hook can wrap the loader before the cache does.
    if args.reef_chained_megatron_init_path:
        log_bypass(BACKEND, CpuModelCacheBypassError("a custom Megatron init hook can change the loader"))
        return load(args, model, path, config, get_hf_tensor)
    source = Path(path)
    with cpu_cached_model_weights(source, backend=BACKEND, fill=False) as weights:
        if weights != source:
            return load(args, model, weights, config, get_hf_tensor)
    try:
        # An ineligible source fails here, before the plan scans the tensors and hashes Slime's code.
        shard_source = read_shard_source(source)
        plan = plan_shard(args, model, get_hf_tensor)
        shard = RankShard(shard_source, plan.layout, plan.size_bytes)
    except BYPASS_ERRORS as error:
        log_bypass(BACKEND, error)
        return load(args, model, path, config, get_hf_tensor)
    started = time.monotonic()
    with cpu_cached_model_shard(shard, backend=BACKEND) as mapping:
        if mapping is not None and restored(plan, mapping, args, model):
            log_outcome(BACKEND, "shard hit", shard.size_bytes, started)
            return None
    result = load(args, model, path, config, get_hf_tensor)
    publish_shard(shard, plan, args, model)
    return result


def install_cpu_model_cache() -> None:
    """Wrap Slime's ``load_model_hf_weights`` with ``load_base_weights`` for the model of ``--hf-checkpoint``; a
    wrapper that holds this wrapper is not wrapped again."""
    from slime.backends.megatron_utils import hf_to_megatron

    current = hf_to_megatron.load_model_hf_weights
    if "_reef_cpu_model_cache" in vars(current):
        return

    @wraps(current)
    def load_model_hf_weights(args: Any, model: Any, path: str | Path, config: Any, get_hf_tensor: Any) -> Any:
        # Other loads, such as a teacher's, read their own files.
        if not args.hf_checkpoint or Path(path) != Path(args.hf_checkpoint):
            return current(args, model, path, config, get_hf_tensor)
        return load_base_weights(current, args, model, path, config, get_hf_tensor)

    vars(load_model_hf_weights)["_reef_cpu_model_cache"] = True
    hf_to_megatron.load_model_hf_weights = load_model_hf_weights
