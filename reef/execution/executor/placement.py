"""Reef-owned GPU reservations on Ray.

A component reserves its GPUs in one placement group and schedules its
workers on the ordered bundles. Bundles are ordered by node address and
device id, so a tensor-parallel engine or a Megatron group always lands on
contiguous devices of one node. Training and serving never share a bundle.
``DeploymentResources`` is the allocation that a training or inference
component starts and closes. ``host_cache_fraction`` divides a host's memory
among the engines placed on it.

Ray is imported lazily so the base installation stays CPU-only.
"""

from __future__ import annotations

import logging
import socket
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

#: How often a reservation that cannot be placed yet logs the cluster's GPU counts.
WAIT_LOG_INTERVAL_S = 30.0
#: The SGLang ``ServerArgs`` fields that size SGLang's KV cache in host memory, with the values that leave the size to
#: SGLang: each engine then takes up to 80% of the memory that its host has free when it starts, as if it were the only
#: one.
HOST_CACHE_SIZES = {"hicache_size": 0, "hicache_ratio": None, "hicache_host_memory_fraction": 0.8}
#: The share of a host's free memory for the KV caches of all its engines. An engine reads the free memory and then
#: fills its cache for a while, so others can start in between. At 0.75 or less the caches fit in any order of starts
#: and exits, also while the memory of one dead engine is not free yet: for an engine with the share ``s``, they take at
#: most ``0.75 + 0.75 * s * (1 - 0.75 * s)``, which is at most 1.
HOST_CACHE_FRACTION = 0.75
#: The same share for the engines whose deployment did not ask for a cache in host memory. Reef turns it on for them,
#: so at least half of the free memory stays for what else runs on the host.
DEFAULT_HOST_CACHE_FRACTION = 0.5
#: ``1`` in an engine's environment when Reef, and not the deployment, turned on ``enable_hierarchical_cache``: the
#: engine then starts without that cache where SGLang cannot build it (``reef.inference.engines.sglang.plugin``).
OPTIONAL_HOST_CACHE_ENV = "SGLANG_REEF_OPTIONAL_HOST_CACHE"
#: The SGLang ``ServerArgs`` fields that exclude ``enable_hierarchical_cache``, or choose another place for the KV, when
#: they are set. ``enable_memory_saver`` marks engines that share their GPUs with a trainer, which then keeps its own
#: state in host memory.
HOST_CACHE_CONFLICTS = (
    "disable_radix_cache",
    "enable_memory_saver",
    "enable_lmcache",
    "enable_flexkv",
    "enable_unified_cache_external_linker",
    "enable_int8_mamba_checkpoint",
    "radix_cache_backend",
    "dllm_algorithm",
    "hicache_storage_backend",
)
NVIDIA_GPUS = Path("/proc/driver/nvidia/gpus")


def host_gpu_count(at_least: int, gpus: Path = NVIDIA_GPUS) -> int:
    """The GPUs of this host, or ``at_least`` where the driver lists fewer or none."""
    try:
        return max(at_least, sum(1 for _ in gpus.iterdir()))
    except OSError:
        return at_least


def host_cache_fraction(gpus_per_engine: int, host_gpus: int, total: float = HOST_CACHE_FRACTION) -> float:
    """The ``hicache_host_memory_fraction`` of an engine: the part of ``total`` for its share of the host's GPUs.

    Engines hold GPUs of their own, so the fractions of a host's engines add up to at most the largest ``total`` among
    them, whichever group, size or deployment they belong to. ``gpus_per_engine`` and ``host_gpus`` are positive, and
    ``total`` is at most ``HOST_CACHE_FRACTION``.
    """
    return total * min(gpus_per_engine / host_gpus, 1)


def host_cache_by_default(options: Mapping[str, Any]) -> bool:
    """Whether Reef turns on the KV cache in host memory for an engine with these ``ServerArgs`` fields: the deployment
    set no option of that cache, and none that excludes it. ``None`` and ``False`` in ``HOST_CACHE_CONFLICTS`` and the
    values of ``HOST_CACHE_SIZES`` count as not set."""
    return (
        "enable_hierarchical_cache" not in options
        and all(options.get(name, unset) in (unset, None) for name, unset in HOST_CACHE_SIZES.items())
        and not any(options.get(name) for name in HOST_CACHE_CONFLICTS)
        and options.get("disaggregation_mode") in (None, "null")
    )


class GpuBundles(NamedTuple):
    """A placement group with the ordered bundles one component schedules on.

    Unpacks as ``(group, bundle_indices, gpu_ids)``: the shape Reef's SGLang
    engine groups and Slime's training launcher schedule their actors with.
    """

    group: Any
    bundle_indices: list[int]
    gpu_ids: list[int]

    def slice(self, start: int, stop: int | None = None) -> GpuBundles:
        return GpuBundles(self.group, self.bundle_indices[start:stop], self.gpu_ids[start:stop])


@dataclass(frozen=True)
class ModelGpuLayout:
    """The GPUs one reservation holds: ``training_gpus`` training bundles, then ``inference_gpus`` inference bundles.

    Both are non-negative ints and at least one is positive. The training
    bundles come first, so inference's share starts at ``training_gpus``.
    Its one purpose is the input of ``reserve_model_gpus``: an inference
    component's server makes it with ``training_gpus`` 0.
    """

    training_gpus: int
    inference_gpus: int

    def __post_init__(self) -> None:
        for name, value in (("training_gpus", self.training_gpus), ("inference_gpus", self.inference_gpus)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if self.total == 0:
            raise ValueError("a GPU reservation needs at least one GPU")

    @property
    def total(self) -> int:
        """GPUs in the placement group."""
        return self.training_gpus + self.inference_gpus

    @property
    def inference_offset(self) -> int:
        """First bundle inference may use; equal to ``total`` when it gets none."""
        return self.training_gpus


class ModelGpuReservation:
    """One placement group, sliced into its training and inference bundles."""

    def __init__(self, bundles: GpuBundles, layout: ModelGpuLayout) -> None:
        if len(bundles.bundle_indices) != layout.total:
            raise ValueError("reserved bundles do not match the model GPU layout")
        self._bundles = bundles
        self.layout = layout
        self._released = False

    @property
    def training(self) -> GpuBundles:
        return self._bundles.slice(0, self.layout.training_gpus)

    @property
    def inference(self) -> GpuBundles:
        return self._bundles.slice(self.layout.inference_offset)

    def release(self) -> None:
        """Return the placement group to the cluster; safe to call more than once."""
        if self._released:
            return
        self._released = True
        from ray.util.placement_group import remove_placement_group

        remove_placement_group(self._bundles.group)


def reserve_model_gpus(
    layout: ModelGpuLayout, *, wait_log_interval_s: float = WAIT_LOG_INTERVAL_S
) -> ModelGpuReservation:
    """Reserve ``layout.total`` GPUs in one placement group and order its bundles.

    The wait for placement is unbounded: on an autoscaling cluster the
    pending group is what drives scale-up. Progress is logged so a group that
    can never be placed is visible rather than a silent hang.
    """
    import ray
    from ray.util.placement_group import placement_group

    group = placement_group([{"GPU": 1, "CPU": 1} for _ in range(layout.total)], strategy="PACK")
    _wait_until_placed(ray, group, layout.total, wait_log_interval_s)
    identities = _bundle_identities(ray, group, layout.total)
    order = sorted(
        range(layout.total),
        key=lambda index: _bundle_sort_key(identities[index].node_address, identities[index].gpu_id),
    )
    for position, index in enumerate(order):
        identity = identities[index]
        logger.info(
            "bundle %4d: placement bundle %4d, node %s, gpu %s",
            position,
            index,
            identity.node_address,
            identity.gpu_id,
        )
    bundles = GpuBundles(group, order, [identities[index].gpu_id for index in order])
    return ModelGpuReservation(bundles, layout)


def _wait_until_placed(ray: Any, group: Any, count: int, log_interval_s: float) -> None:
    ready = group.ready()
    started = time.monotonic()
    while not ray.wait([ready], timeout=log_interval_s)[0]:
        logger.info(
            "waiting for a placement group of %d GPUs (%.0fs): %g GPUs registered with Ray, %g available",
            count,
            time.monotonic() - started,
            ray.cluster_resources().get("GPU", 0),
            ray.available_resources().get("GPU", 0),
        )


class BundleIdentity(NamedTuple):
    """Where one placement bundle landed: the node's address and the device."""

    node_address: str
    gpu_id: int


class _BundleProbe:
    """Runs inside each bundle to report which node and device it received."""

    def identity(self) -> BundleIdentity:
        import ray

        return BundleIdentity(ray.util.get_node_ip_address(), int(ray.get_gpu_ids()[0]))


def _bundle_identities(ray: Any, group: Any, count: int) -> list[BundleIdentity]:
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    probe = ray.remote(num_gpus=1)(_BundleProbe)
    actors = [
        probe.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=group, placement_group_bundle_index=index
            )
        ).remote()
        for index in range(count)
    ]
    try:
        return ray.get([actor.identity.remote() for actor in actors])
    finally:
        for actor in actors:
            ray.kill(actor)


def _bundle_sort_key(node: str, gpu: int) -> tuple[list[int], int]:
    """Order bundles by node address, then device id, so neighbours share a node."""
    try:
        return [int(part) for part in node.split(".")], gpu
    except ValueError:
        pass
    try:
        return [int(part) for part in socket.gethostbyname(node).split(".")], gpu
    except (socket.gaierror, TypeError, ValueError):
        # Not an IPv4 address; any stable total order keeps one node's bundles together.
        return [ord(character) for character in node], gpu


class DeploymentResources(ABC):
    """A coordinated allocation and its runtime connection, owned by Reef."""

    @abstractmethod
    def start(self) -> None:
        """Acquire resources; close must also handle a partially failed start."""

    @abstractmethod
    def close(self) -> None:
        """Release owned reservations and connections, idempotently."""
