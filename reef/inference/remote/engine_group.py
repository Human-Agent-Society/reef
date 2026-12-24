"""Per-group engine stack state for ``RemoteInferenceServer``.

Split out from ``reef.inference.remote.server`` with zero back-references.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web

from reef.core.http.remote import ENGINE_GROUP_NAME
from reef.inference.deployment import InferenceResources, InferenceService, inference_service_for
from reef.inference.engine_contracts import InferenceBackend
from reef.inference.remote.pins import RequestPins
from reef.inference.types import RuntimeLoadId

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedAdapter:
    """One adapter loaded into an engine group and whether this component owns its directory.

    Values: ``path`` is the directory passed to the engines. ``uploaded`` is True when this component extracted
    the files under ``work_dir`` and removes them on unload, replace, or shutdown; False when ``path`` points at
    a shared control-plane directory that the component must never delete.
    Purpose: ``EngineGroup.adapters`` stores one entry per loaded adapter name.
    """

    path: Path
    uploaded: bool


class EngineGroup:
    """The engines of one engine group on a component, and the state that keeps each request on its weights.

    Values: ``name`` matches ``ENGINE_GROUP_NAME``. ``lock`` orders the group's control operations. ``pins``
    tracks the acknowledged bindings and the admitted requests of these engines; once a start turns pinning on, it
    stays on for the group until the component restarts. ``resources``, ``service``, ``backend`` and
    ``inference_url`` are all None (no engines run) or all set (one started engine stack). Each ``adapters``
    entry maps the name of an adapter that the engines loaded to its ``LoadedAdapter``; the map is empty when no
    engines run. ``reserved_gpus`` is the number of the
    component's GPUs that the group holds: from the check of a start until that start fails, it is the start's
    GPU count; otherwise it is the GPU count of the running stack, or 0 when no engines run. Only the event loop
    writes it, so the check of a start and its reservation happen with no other check between them.
    ``load_requests`` maps each runtime load ID that a running load request names to the token of the newest such
    request. Only the holder of that token may load, so a repeated load retires the earlier request. A full-weight
    load that starts also retires the older loads (``retire_older_loads``).

    Purpose: ``RemoteInferenceServer`` makes one the first time a control route names the group, and keeps it
    until the component stops. Its control routes call ``start_stack`` and ``stop_stack`` in a worker thread.
    """

    def __init__(self, name: str) -> None:
        if not ENGINE_GROUP_NAME.fullmatch(name):
            raise ValueError(f"engine group name {name!r} must match {ENGINE_GROUP_NAME.pattern}")
        self.name = name
        self.lock = asyncio.Lock()
        self.pins = RequestPins()
        self.resources: InferenceResources | None = None
        self.service: InferenceService | None = None
        self.backend: InferenceBackend | None = None
        self.inference_url: str | None = None
        self.adapters: dict[str, LoadedAdapter] = {}
        self.reserved_gpus = 0
        self.load_requests: dict[str, object] = {}

    def retire_older_loads(self, runtime_load_id: str) -> None:
        """Remove each load request whose ID has the incarnation of ``runtime_load_id`` and a smaller sequence.

        Control numbers its loads in order, so such a request belongs to an activation that control gave up. A
        request with a larger sequence stays: its files can still travel while a recovery loads the served weights
        again. An ID without the form ``<incarnation>:<sequence>`` has no order and retires nothing.
        """
        try:
            started = RuntimeLoadId.parse(runtime_load_id)
        except ValueError:
            return
        for requested_id in list(self.load_requests):
            try:
                requested = RuntimeLoadId.parse(requested_id)
            except ValueError:
                continue
            if requested.incarnation == started.incarnation and requested.sequence < started.sequence:
                self.load_requests.pop(requested_id)

    def running_backend(self) -> InferenceBackend:
        if self.backend is None:
            raise web.HTTPConflict(
                text=f"engine group {self.name!r} runs no engines; the control plane starts them with PUT engines"
            )
        return self.backend

    def settle_reserved_gpus(self) -> None:
        """Set ``reserved_gpus`` to the GPUs of the running stack, or 0, after an operation that ended."""
        self.reserved_gpus = 0 if self.resources is None else self.resources.num_gpus

    def start_stack(self, backend_name: str, config: Mapping[str, Any], num_gpus: int) -> None:
        self.stop_stack()
        resources = InferenceResources(num_gpus)
        service: InferenceService | None = None
        try:
            resources.start()
            service = inference_service_for(backend_name, config)
            connection = service.start(resources)
            service.check_health()
            backend = service.backend(connection)
            # The engines start paused; the control plane decides when they serve.
            backend.pause()
            inference_url = backend.inference_url().rstrip("/")
        except BaseException:
            if service is not None:
                with suppress(Exception):
                    service.close()
            with suppress(Exception):
                resources.close()
            raise
        self.resources, self.service, self.backend, self.inference_url = resources, service, backend, inference_url
        logger.info(
            "engine group %s started %s engines on %d GPUs; serving %s",
            self.name,
            backend_name,
            num_gpus,
            inference_url,
        )

    def stop_stack(self) -> None:
        service, resources = self.service, self.resources
        self.service = self.resources = self.backend = self.inference_url = None
        try:
            if service is not None:
                service.close()
        finally:
            if resources is not None:
                resources.close()
            for adapter in self.adapters.values():
                if adapter.uploaded:
                    shutil.rmtree(adapter.path, ignore_errors=True)
            self.adapters.clear()
