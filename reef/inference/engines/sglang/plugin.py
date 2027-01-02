"""Scheduler extensions loaded through SGLang's native plugin hook."""

from __future__ import annotations

import ctypes
import logging
import math
import mmap
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

from reef.execution.executor.placement import OPTIONAL_HOST_CACHE_ENV
from reef.inference.types import RuntimeLoadId

REEF_SGLANG_PLUGIN_ENV = "SGLANG_REEF_PLUGIN"

# Linux 5.14. SGLang uses it by its number too, because Python's ``mmap`` does not name it.
MADV_POPULATE_WRITE = 23
# What one thread fills at a time. On a GPU host 8 threads filled 16 GiB in 1.3 s, 16 threads in 2, and SGLang in 6.4.
POPULATE_BYTES = 256 * 2**20
POPULATE_THREADS = 8
# Over how many GPUs a model is split where each process still reads whole checkpoint files. Loads of Qwen3-8B with
# SGLang's reader and with Reef's: 5.1 and 1.1 s on one GPU, 3.6 and 2.0 s on two, 1.9 s with both on four, 1.2 and
# 3.3 s on eight.
WHOLE_READ_GPUS = 2


logger = logging.getLogger(__name__)


def session_is_open(updater: object) -> bool:
    """Whether ``updater`` has an open weight-update session.

    SGLang keeps the session in ``_session`` from 0.5.21. ``_weight_update_in_progress`` is the flag of an earlier
    form of the protocol.
    """
    return getattr(updater, "_session", None) is not None or bool(
        getattr(updater, "_weight_update_in_progress", False)
    )


def _open_plugin_weight_update_session(updater: Any) -> None:
    """Open one plugin-owned weight-update session if none is open on ``updater``, whose scheduler is paused."""
    begin = getattr(updater, "begin_weight_update", None)
    end = getattr(updater, "end_weight_update", None)
    if begin is None or end is None or session_is_open(updater):
        return
    from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput

    # A refused begin opens nothing. A mark for it would later end a session that the caller opens.
    if getattr(begin(BeginWeightUpdateReqInput()), "success", True):
        updater.scheduler._reef_weight_update_session_open = True


def _close_plugin_weight_update_session(updater: Any) -> None:
    """Close a plugin-owned weight-update session on ``updater``, if this plugin opened one."""
    scheduler = getattr(updater, "scheduler", None)
    if scheduler is None or not getattr(scheduler, "_reef_weight_update_session_open", False):
        return
    end = getattr(updater, "end_weight_update", None)
    scheduler._reef_weight_update_session_open = False
    if end is not None:
        from sglang.srt.managers.io_struct import EndWeightUpdateReqInput

        end(EndWeightUpdateReqInput())


@contextmanager
def _weight_update_session(updater: Any) -> Iterator[None]:
    """Hold SGLang's weight-update session open around one weight mutation.

    SGLang's RL weight path became two-phase in sglang ``6f950d95``
    (2026-07-13, before the revision this image pins):
    ``update_weights_from_distributed`` and ``update_weights_from_tensor``
    now need a session that ``begin_weight_update`` opens — restoring
    in-place-packed weights to a loadable state — and ``end_weight_update``
    finalizes (quantization finalize, plus ``post_load_weights`` when the load
    bypassed it). Slime still issues the single-call form, so without this the
    first weight sync of any training deployment fails.

    Both ends barrier across the TP group, so every scheduler process must
    reach the same decision. They do: each rank receives the same update
    request, and a session is opened only when none is open. A caller that
    opens its own session keeps it, and closes it itself. While generation is
    paused, the plugin keeps one session open across all buckets until
    ``continue_generation`` or ``release_memory_occupation``.

    The plugin keeps what it knows on the scheduler (``updater.scheduler``):
    SGLang's weight updater is a dataclass with slots, which takes no
    attribute that it does not declare. An updater without a scheduler gets
    one session for each mutation.
    """
    begin = getattr(updater, "begin_weight_update", None)
    end = getattr(updater, "end_weight_update", None)
    # An SGLang without the two-phase protocol.
    if begin is None or end is None:
        yield
        return
    # ``pause_generation`` gives the scheduler its pause mode, and ``continue_generation`` takes it away.
    if getattr(getattr(updater, "scheduler", None), "_reef_pause_mode", None) is not None:
        _open_plugin_weight_update_session(updater)
        try:
            yield
        except BaseException:
            _close_plugin_weight_update_session(updater)
            raise
        return
    # A session that someone else owns.
    if session_is_open(updater):
        yield
        return
    from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput, EndWeightUpdateReqInput

    begin(BeginWeightUpdateReqInput())
    try:
        yield
    finally:
        end(EndWeightUpdateReqInput())


def install_runtime_load_id_updates() -> None:
    """Check the runtime load ID of every weight update that a scheduler receives.

    A successful update must carry a non-empty runtime load ID when it carries
    one. A delayed delta is rejected before it can overwrite a recovered full load.

    The same hooks open SGLang's weight-update session, because they are
    already the one place every distributed and tensor update passes through;
    see :func:`_weight_update_session`.

    The hooks are ``AROUND`` hooks of SGLang's ``HookRegistry``: each gets the method that it replaces as its first
    argument. ``load_plugins`` of SGLang applies them after it ran this plugin. An SGLang without one of the three
    update methods gets none of the hooks: this function raises ``AttributeError``, which ``load_plugins`` logs.
    """
    from sglang.srt.managers.io_struct import UpdateWeightFromDiskReqOutput
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.runtime_context import get_serving

    def commit_version(recv_req: Any, result: Any) -> Any:
        # Weight-update requests use SGLang's field name "weight_version" for
        # what Reef calls the runtime-load-ID. SGLang's updater records it on
        # the scheduler after a successful load; Reef refuses an empty one.
        version = getattr(recv_req, "weight_version", None)
        if getattr(result, "success", False) and version is not None and (not isinstance(version, str) or not version):
            result.success = False
            result.message = "weight_version must be a non-empty string"
        return result

    def update_weights_from_disk(original: Callable[..., object], self: Any, recv_req: Any):
        if getattr(recv_req, "load_format", None) == "delta" and getattr(recv_req, "weight_version", None) is not None:
            try:
                incoming = RuntimeLoadId.parse(recv_req.weight_version)
                current = RuntimeLoadId.parse(get_serving().weight_version)
            except (TypeError, ValueError):
                return UpdateWeightFromDiskReqOutput(
                    success=False,
                    message="delta updates require canonical current and incoming runtime load IDs",
                    num_paused_requests=0,
                )
            if incoming.incarnation != current.incarnation or incoming.sequence < current.sequence:
                return UpdateWeightFromDiskReqOutput(
                    success=False,
                    message=f"refusing stale delta runtime load ID {incoming}; current serving version is {current}",
                    num_paused_requests=0,
                )
        return commit_version(recv_req, original(self, recv_req))

    def update_weights_in_a_session(original: Callable[..., object], self: Any, recv_req: Any):
        with _weight_update_session(self):
            return commit_version(recv_req, original(self, recv_req))

    def release_memory_occupation(original: Callable[..., object], self: Any, recv_req: Any):
        _close_plugin_weight_update_session(self)
        return original(self, recv_req)

    hooks = {
        "update_weights_from_disk": update_weights_from_disk,
        "update_weights_from_distributed": update_weights_in_a_session,
        "update_weights_from_tensor": update_weights_in_a_session,
    }
    methods = dir(SchedulerWeightUpdaterManager)
    # SGLang applies each hook alone, and its releases before required hooks only log one that it cannot apply.
    # These hooks work together, so an SGLang without one of the methods gets none of them: this function raises,
    # as the assignments did.
    missing = sorted(hooks.keys() - set(methods))
    if missing:
        raise AttributeError(f"SchedulerWeightUpdaterManager of this SGLang has no {', '.join(missing)}")
    # An SGLang without this method keeps no memory occupation to release.
    if "release_memory_occupation" in methods:
        hooks["release_memory_occupation"] = release_memory_occupation
    updater = "sglang.srt.managers.scheduler_components.weight_updater.SchedulerWeightUpdaterManager"
    for name, hook in hooks.items():
        HookRegistry.register(f"{updater}.{name}", hook, HookType.AROUND)


def install_colocated_retract_offload() -> None:
    """Allow paused requests to survive SGLang's colocated memory offload.

    SGLang's ``retract`` pause releases every running request's KV allocation
    and moves its CPU-side request state into ``waiting_queue``.  Its generic
    memory-saver guard nevertheless defines *fully idle* as an empty waiting
    queue, which prevents ``release_memory_occupation`` and the cache flush
    used by weight updates from consuming that already-released state.

    Reef closes admission before this pause, so no new durable request can
    bind the old head. While the engine is paused, waiting requests and requests
    awaiting grammar compilation are CPU-resident work without GPU KV. Grammar
    polling stops during a pause, so requiring that queue to drain would prevent
    every subsequent flush. Preserve both queues while checking all outstanding
    GPU work with SGLang's original predicate. Its grammar-cache reset clears
    compiled cache entries, not queued requests or their compilation futures.
    On resume, those requests continue through normal grammar polling and prefill.

    The hooks are ``AROUND`` hooks of SGLang's ``HookRegistry``, as in ``install_runtime_load_id_updates``.
    """
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def pause_generation_with_mode(original: Callable[..., object], self: Any, recv_req: Any):
        result = original(self, recv_req)
        self._reef_pause_mode = getattr(recv_req, "mode", None)
        return result

    def continue_generation_with_mode(original: Callable[..., object], self: Any, recv_req: Any):
        weight_updater = getattr(self, "weight_updater", None)
        try:
            if weight_updater is not None:
                _close_plugin_weight_update_session(weight_updater)
            return original(self, recv_req)
        finally:
            self._reef_pause_mode = None

    def is_offload_idle_with_suspended_requests(
        original: Callable[..., bool], self: Any, for_health_check: bool = False, ignore_waiting: bool = False
    ) -> bool:
        if for_health_check or getattr(self, "_reef_pause_mode", None) != "retract":
            return original(self, for_health_check=for_health_check, ignore_waiting=ignore_waiting)
        # Scheduler control messages run serially on this process. Temporarily
        # hide the CPU-only grammar queue and use the pinned SGLang API to
        # ignore waiting requests. All GPU idle checks remain active.
        grammar_queue = self.grammar_manager.grammar_queue
        self.grammar_manager.grammar_queue = []
        try:
            return original(self, for_health_check=False, ignore_waiting=True)
        finally:
            self.grammar_manager.grammar_queue = grammar_queue

    hooks = {
        "pause_generation": pause_generation_with_mode,
        "continue_generation": continue_generation_with_mode,
        "is_fully_idle": is_offload_idle_with_suspended_requests,
    }
    # All of them or none, as in ``install_runtime_load_id_updates``: a pause without its resume keeps the mode.
    missing = sorted(hooks.keys() - set(dir(Scheduler)))
    if missing:
        raise AttributeError(f"Scheduler of this SGLang has no {', '.join(missing)}")
    for name, hook in hooks.items():
        HookRegistry.register(f"sglang.srt.managers.scheduler.Scheduler.{name}", hook, HookType.AROUND)


def ranks_agree(succeeded: bool) -> bool:
    """Whether ``succeeded`` is true on every rank of this engine. Each rank calls it at the same point."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    if not torch.distributed.is_initialized():
        return succeeded
    # The type and the operation of the collective in which SGLang's ranks agree on the size of the cache.
    value = torch.tensor([float(succeeded)], dtype=torch.float64)
    group = get_parallel().world_group.cpu_group
    torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(value.item())


def install_optional_host_cache() -> None:
    """Start an engine without the KV cache in host memory when it cannot build one that only Reef asked for.

    SGLang stops the engine, after it loaded the weights, when the host has too little free memory, when it cannot size
    the cache for the model, or when CUDA cannot pin the memory. With this hook the ranks agree whether all of them
    built the cache. If not, each one frees its part and builds the prefix cache in GPU memory only, as without
    ``enable_hierarchical_cache``.
    """
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.mem_cache.kv_cache_builder import KVCacheBuildResult, build_kv_cache
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.runtime_context import get_context

    # A scheduler reads the option before it calls the builder, which does not get the scheduler.
    schedulers: list[Scheduler] = []

    def init_model_worker(original: Callable[..., object], self: Scheduler, *args: object, **kwargs: object) -> object:
        schedulers[:] = [self]
        return original(self, *args, **kwargs)

    def build(
        original: Callable[..., KVCacheBuildResult],
        *,
        enable_hierarchical_cache: bool,
        tp_worker: BaseTpWorker,
        **kwargs: object,
    ) -> KVCacheBuildResult:
        if not enable_hierarchical_cache:
            return original(enable_hierarchical_cache=False, tp_worker=tp_worker, **kwargs)
        built = None
        try:
            built = original(enable_hierarchical_cache=True, tp_worker=tp_worker, **kwargs)
        # SGLang 0.5.21 raises TypeError when CUDA cannot pin the memory: it passes an int to ``cudaGetErrorString``.
        except (ValueError, RuntimeError, OSError, MemoryError, AssertionError, TypeError) as refusal:
            logger.warning("This engine keeps its KV cache in GPU memory only: %s", refusal)
        # A model with sliding-window attention only gets a prefix cache that never uses host memory.
        every_rank_built = ranks_agree(built is not None and built.tree_cache.cache_controller is not None)
        if built is not None and every_rank_built:
            return built
        if built is not None and built.tree_cache.cache_controller is not None:
            built.tree_cache.release_host_resources()
        tp_worker.register_hicache_layer_transfer_counter(None)
        tp_worker.get_memory_pool()[1].get_kvcache().register_layer_transfer_counter(None)
        get_context().override("reef.host_cache", enable_hierarchical_cache=False)
        for scheduler in schedulers:
            scheduler.enable_hierarchical_cache = scheduler.enable_decode_hicache = False
        return original(enable_hierarchical_cache=False, tp_worker=tp_worker, **kwargs)

    worker = f"{Scheduler.__module__}.{Scheduler.__qualname__}.init_model_worker"
    HookRegistry.register(worker, init_model_worker, HookType.AROUND)
    HookRegistry.register(f"{build_kv_cache.__module__}.build_kv_cache", build, HookType.AROUND)


def populated_memory(size: int) -> mmap.mmap:
    """Anonymous memory of ``size`` bytes that has all its pages, for a device to pin.

    Threads fill it. The mapping is private, which fills faster than shared memory. A process that this one forks does
    not get the mapping, so no write here can move a page away from the one that the device uses. Raises ``OSError``
    where the kernel cannot do this.

    It does not ask for huge pages. A host with enough free ones gives them 2 to 3 times faster, but one whose free
    memory is fragmented first moves other pages away, which took more than 10 times as long.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    memory = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    memory.madvise(mmap.MADV_DONTFORK)
    start = ctypes.addressof(ctypes.c_char.from_buffer(memory))

    def populate(offset: int) -> None:
        # ``mmap.madvise`` keeps the interpreter lock during the call, and a call through ctypes does not.
        if libc.madvise(start + offset, min(POPULATE_BYTES, size - offset), MADV_POPULATE_WRITE):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    with ThreadPoolExecutor(POPULATE_THREADS) as threads:
        list(threads.map(populate, range(0, size, POPULATE_BYTES)))
    return memory


def install_fast_host_memory() -> None:
    """Allocate the KV cache in host memory with :func:`populated_memory`.

    SGLang fills shared memory from one thread, at about 1 to 2.5 GiB/s, and the cache can be twice as large as
    the KV cache of the GPU. An engine with ``SGLANG_HUGEPAGE_SIZE`` keeps SGLang's own allocation.
    """
    import torch
    from sglang.srt.mem_cache.pool_host import common
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def allocate(
        original: Callable[[tuple[int, ...], torch.dtype], torch.Tensor], dims: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        count = math.prod(dims)
        if count == 0 or os.environ.get("SGLANG_HUGEPAGE_SIZE"):
            return original(dims, dtype)
        memory = None
        try:
            memory = populated_memory(count * torch.empty([], dtype=dtype).element_size())
        except OSError as error:
            logger.warning("Allocating the host cache as SGLang does: %s", error)
        # After the error, whose traceback holds the memory that was filled until then.
        if memory is None:
            return original(dims, dtype)
        # The tensor keeps the mapping until it is freed.
        return torch.frombuffer(memory, dtype=dtype, count=count).reshape(dims)

    HookRegistry.register(f"{common.__name__}.alloc_mmap", allocate, HookType.AROUND)


def install_fast_weight_loads() -> None:
    """Read checkpoints with :func:`reef.inference.engines.sglang.weight_reader.read_weights`, at the start and for
    every new version.

    Each GPU process reads whole files with it, and SGLang's reader only the pages of the process's own part. So an
    engine that splits a model over more than ``WHOLE_READ_GPUS`` GPUs keeps SGLang's reader. So does one without a
    CUDA device, and one with a setting that asks for another way to read the files: without a mapping, with a
    prefetch, or without keeping them in the page cache.
    """
    import torch
    from sglang.srt.model_loader import loader
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.runtime_context import get_parallel

    # It imports torch, which a process that only configures engines does not have.
    from reef.inference.engines.sglang.weight_reader import BUFFERS_OF_PROCESS, read_weights

    def read(
        original: Callable[..., Iterator[tuple[str, torch.Tensor]]],
        hf_weights_files: list[str],
        max_workers: int,
        disable_mmap: bool = False,
        prefetch: bool = False,
        prefetch_num_threads: int = 4,
        drop_cache_after_load: bool = False,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        parallel = get_parallel()
        split = parallel.tp_size * parallel.pp_size > WHOLE_READ_GPUS
        if split or disable_mmap or prefetch or drop_cache_after_load or not torch.cuda.is_available():
            return original(
                hf_weights_files,
                max_workers=max_workers,
                disable_mmap=disable_mmap,
                prefetch=prefetch,
                prefetch_num_threads=prefetch_num_threads,
                drop_cache_after_load=drop_cache_after_load,
            )
        return read_weights(hf_weights_files, BUFFERS_OF_PROCESS)

    HookRegistry.register(
        f"{loader.__name__}.buffered_multi_thread_safetensors_weights_iterator", read, HookType.AROUND
    )


def install_sglang_plugin() -> None:
    """Install hooks when a Reef-configured SGLang process loads plugins."""
    if os.environ.get(REEF_SGLANG_PLUGIN_ENV) != "1":
        return
    install_runtime_load_id_updates()
    # This patch is dormant unless generation is paused in retract mode, so
    # installing it for both Reef layouts keeps one native plugin lifecycle.
    install_colocated_retract_offload()
    if os.environ.get(OPTIONAL_HOST_CACHE_ENV) == "1":
        install_optional_host_cache()
    install_fast_host_memory()
    install_fast_weight_loads()
