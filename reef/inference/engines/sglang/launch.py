"""Ray placement and native SGLang launch, independent of any trainer."""

from __future__ import annotations

import logging
import random
from functools import partial
from typing import Any

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from reef.execution.executor.placement import GpuBundles
from reef.inference.engines.process import (
    PORT_CONFLICT_ATTEMPTS,
    PORT_CONFLICT_SPREAD,
    EngineGroup,
    EngineStartup,
    PortConflictError,
    check_server_owner,
    node_address_and_port,
    ports_in_use,
    wait_ready,
)
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.engine import ReefSGLangEngine
from reef.inference.engines.sglang.option_types import coerce_option_values, option_field_types
from reef.inference.engines.sglang.process import launch_router

logger = logging.getLogger(__name__)


class SGLangEngineGroup(EngineGroup):
    """One model's engines: identical single-node replicas, one actor each, on the reserved GPUs.

    ``placement`` is the deployment's inference reservation: the placement
    group, one bundle index per GPU and the physical GPU ids in bundle order.
    ``router`` is the host and port of the router that every engine registers with.
    """

    def __init__(self, config: SGLangSettings, placement: GpuBundles, router: tuple[str, int]) -> None:
        self.config, self.placement = config, placement
        self.router = router
        self.all_engines: list[Any] = [None] * config.engine_count
        self.port_ranges: dict[int, tuple[str, range]] = {}

    @property
    def engines(self) -> list[Any]:
        """Live engine actors; a ``None`` slot is an engine awaiting recovery."""
        return [engine for engine in self.all_engines if engine is not None]

    def init_engines(self, slots: list[int], cursors: dict[str, int]) -> dict[int, Any]:
        pending = {}
        width = 34 + int(self.config.options.get("dp_size") or 1)
        for index in slots:
            actor = self.all_engines[index]
            host, _ = ray.get(actor._get_current_node_ip_and_free_port.remote())
            _, port = ray.get(
                actor._get_current_node_ip_and_free_port.remote(start_port=cursors.get(host, 15000), consecutive=width)
            )
            cursors[host] = port + width
            self.port_ranges[index] = (host, range(port, port + width))
            pending[index] = actor.init.remote(
                host=host,
                port=port,
                nccl_port=port + 1,
                dist_init_addr=f"{host}:{port + 3}",
                router_ip=self.router[0],
                router_port=self.router[1],
            )
        return pending

    def launch_actor(self, index: int) -> Any:
        """Start the actor of engine ``index`` on the bundle and the GPUs reserved for it."""
        devices = self.placement.gpu_ids
        width = self.config.gpus_per_engine
        offset = index * width
        if offset + width > len(devices):
            raise ValueError("inference placement is smaller than its SGLang engines")
        base_gpu = int(devices[offset])
        if [int(device) for device in devices[offset : offset + width]] != list(range(base_gpu, base_gpu + width)):
            raise ValueError("SGLang engines require contiguous GPUs within each node")
        strategy = PlacementGroupSchedulingStrategy(
            placement_group=self.placement.group,
            placement_group_bundle_index=self.placement.bundle_indices[offset],
            placement_group_capture_child_tasks=True,
        )
        return (
            ray.remote(ReefSGLangEngine)
            .options(
                num_cpus=0.2,
                num_gpus=0.2,
                runtime_env={"env_vars": self.config.engine_environment()},
                scheduling_strategy=strategy,
            )
            .remote(self.config, rank=index, base_gpu_id=base_gpu)
        )


class SGLangCluster:
    """Own the router and the engine group, and track each of them before startup can fail.

    ``group`` is ``None`` and ``endpoint`` is ``None`` until ``start`` made the
    router; ``endpoint`` is then the router's URL, which serves every engine.
    """

    def __init__(self, config: SGLangSettings, placement: GpuBundles) -> None:
        self.config, self.placement = config, placement
        self.group: SGLangEngineGroup | None = None
        self.routers: list[Any] = []
        self.endpoint: str | None = None

    def router_defaults(self) -> dict[str, Any]:
        """The router options that place requests on more than one engine, by their ``RouterArgs`` names. The
        deployment's ``router_options`` replace them.

        The router sends a request to the engine that holds its prompt prefix. It takes the engine with the fewest
        requests instead when the busiest one has more than ``balance_abs_threshold`` requests above it, and more than
        ``balance_rel_threshold`` times its number. The router's own values, 64 and 1.5, leave the other engines idle
        while agent sessions with one system prompt run up to 65 requests. Engines that share prefixes get the values
        that Slime sets for this router. Engines without a prefix cache gain nothing from the prefix, so each request
        goes to the engine with the fewest requests. The router's ``power_of_two`` policy does not start before the
        engines register.
        """
        if self.config.engine_count == 1:
            return {}
        if self.config.options["disable_radix_cache"]:
            return {"policy": "cache_aware", "balance_abs_threshold": 0, "balance_rel_threshold": 1.0}
        return {
            "policy": "cache_aware",
            "model_path": self.config.model_path,
            "balance_abs_threshold": 10,
            "balance_rel_threshold": 1.2,
        }

    def _router(self) -> tuple[str, int]:
        from dataclasses import fields

        from sglang_router.launch_router import RouterArgs

        configured_port = self.config.router_port
        names = {item.name for item in fields(RouterArgs)}
        # A router version without one of these options does not get it; quoted
        # options are coerced to the types RouterArgs declares.
        options = coerce_option_values(
            {
                key: value
                for key, value in {**self.router_defaults(), **self.config.router_options}.items()
                if key in names
            },
            option_field_types(RouterArgs),
            source="SGLang router options",
        )
        # Probe, bind and connect on the same address, including when the deployment selects loopback.
        probe_port = partial(node_address_and_port, host=self.config.router_options.get("host"))
        start_port, metrics_start_port, attempt = 3000, 4000, 1
        while True:
            host, probed_port = probe_port(start_port=start_port)
            port = probed_port if configured_port is None else configured_port
            # Metrics stay near 4000: the port above a configured router port can be another stack's router port.
            _, probed_metrics_port = probe_port(start_port=metrics_start_port)
            if probed_metrics_port == port:
                # The router has not bound its HTTP port yet, so the probe cannot see it.
                _, metrics_port = probe_port(start_port=port + 1)
            else:
                metrics_port = probed_metrics_port
            options.update(
                host=host.strip("[]"),
                port=port,
                # Without prometheus_host, the router serves metrics on loopback, where the probe cannot see it.
                prometheus_host=host.strip("[]"),
                prometheus_port=metrics_port,
                pd_disaggregation=False,
                disable_circuit_breaker=True,
                disable_health_check=True,
            )
            process = launch_router(options)
            self.routers.append(process)
            try:
                wait_ready(f"http://{host}:{port}", process, self.config.startup_timeout, path="/health")
                # Another stack's router can answer on a port that this router failed to bind.
                check_server_owner(host, port, process.pid)
                return host, port
            except RuntimeError as error:
                # Stop the router first: its own sockets must not count as held.
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
                self.routers.remove(process)
                if isinstance(error, PortConflictError):
                    held_ports = [port]
                else:
                    held_ports = ports_in_use(host, [port, metrics_port])
                if not held_ports or (configured_port is not None and port in held_ports):
                    raise
                held_addresses = ", ".join(f"{host}:{held_port}" for held_port in held_ports)
                if attempt == PORT_CONFLICT_ATTEMPTS:
                    raise RuntimeError(
                        f"inference router ports {held_addresses} were held by other processes "
                        f"after {attempt} startup attempts"
                    ) from error
                logger.warning(
                    "inference router ports %s are held by other processes; starting attempt %d of %d on new ports",
                    held_addresses,
                    attempt + 1,
                    PORT_CONFLICT_ATTEMPTS,
                )
                # Skip ports at random so two stacks that collided usually pick different ports.
                # A fresh generator seeds from the OS; a trainer may seed the global one identically in every stack.
                skipped_ports = random.Random().randrange(1, PORT_CONFLICT_SPREAD)
                start_port, metrics_start_port = port + skipped_ports, metrics_port + skipped_ports
                attempt += 1

    def start(self) -> None:
        router = self._router()
        self.endpoint = f"http://{router[0]}:{router[1]}"
        self.group = SGLangEngineGroup(self.config, self.placement, router)
        startup = EngineStartup()
        startup.start(self.group)
        startup.wait()
