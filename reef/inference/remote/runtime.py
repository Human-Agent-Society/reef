"""The Reef server's inference runtimes for engines that run on inference components.

Requests go to an engine group of a component, which forwards them to the group's engines. The control plane
controls the groups and serves published snapshots (kind ``remote_serving``), as the training component's
``ArtifactFormat`` says: each served full-weight checkpoint in an engine group of its own
(``reef.inference.engine_groups.EngineGroupsRuntime``), or each scenario's adapter in the adapter group of its base
model (``reef.inference.engine_groups.AdapterGroupsRuntime``). Each group starts with its scenario's model on any
component with room for it. The runtime builds the engines' input from the deployment's ``inference`` settings and
that format; no training backend takes part.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
from typing import Any

from reef.core.config import config_metadata, config_option
from reef.core.errors import RuntimeConfigError
from reef.core.http import remote
from reef.core.http.remote import DEFAULT_ENGINE_GROUP, ENGINE_GROUP_NAME, ENGINE_GROUPS_PATH, engine_group_url
from reef.core.weight_layout import ArtifactFormat, ArtifactWeights, WeightLayout
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.deployment import BUILTIN_ENGINES, InferenceConnection
from reef.inference.engine_groups import (
    ENGINE_CONTROL_ERRORS,
    AdapterGroupsRuntime,
    EngineGroupLauncher,
    EngineGroupsRuntime,
    engine_group_model,
)
from reef.inference.http import ProviderRequestHeaders
from reef.inference.registry import RuntimeFactory
from reef.inference.remote.config import RemoteInferenceSettings, require_no_external_kv_cache
from reef.inference.remote.service import RemoteControl, RemoteInferenceService
from reef.inference.serving import (
    AdapterServingRuntime,
    FullWeightServingRuntime,
    OpenedEngines,
    SavedWeightServingRuntime,
    ServingEngines,
)
from reef.inference.types import InferenceOwnerLostError
from reef.protocol.base import ReefError

logger = logging.getLogger(__name__)

#: Bound on one stop of a group's engines, which kills their processes. A load can wait for it, so a component that does
#: not answer must not hold the load for the hours of an upload (``CONTROL_TIMEOUT_S``). The stop is sent again later.
STOP_TIMEOUT_S = 600.0


#: The least time that the SGLang router gives one request, in seconds. Slime sets the same value for this router.
ROUTER_REQUEST_TIMEOUT_SECONDS = 14400
#: How much longer the SGLang router waits for a request than Reef does, in seconds.
ROUTER_TIMEOUT_MARGIN_SECONDS = 60


def loras_per_batch(options: Mapping[str, object], capacity: int) -> int:
    """SGLang can keep more adapters on the host than it admits to one batch."""
    limit = options.get("max_loras_per_batch", capacity)
    if isinstance(limit, str) and limit.strip().isdecimal():
        limit = int(limit)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= capacity:
        raise ValueError(f"max-loras-per-batch must be an integer between 1 and max-loaded-adapters ({capacity})")
    overlap = options.get("enable_lora_overlap_loading")
    if isinstance(overlap, str):
        overlap = overlap.strip().lower() == "true"
    if overlap and capacity > 2 * limit:
        raise ValueError("enable-lora-overlap-loading requires max-loaded-adapters <= 2 * max-loras-per-batch")
    return limit


def serving_engine_config(
    engine: str,
    *,
    model_path: str,
    num_gpus: int,
    tensor_parallel_size: int,
    options: Mapping[str, Any],
    artifact_format: ArtifactFormat,
    adapter_capacity: int,
    prefix_sharing: bool,
    executor: str,
    executor_options: Mapping[str, Any],
    inference_timeout_s: float,
    environ: Mapping[str, str],
) -> dict[str, Any]:
    """The input of ``engine``'s inference service for serving engines on one inference component's host.

    The engines load ``model_path`` on ``num_gpus`` GPUs of one node, as
    tensor-parallel engines of ``tensor_parallel_size`` GPUs. ``options`` are
    the engine's native options; Reef adds the ones its serving needs, and
    SGLang's ``router-*`` options configure the router (``router-port`` binds
    the first one). ``inference_timeout_s`` is the positive, finite time in
    seconds that Reef waits for one call; the router waits longer, so it ends
    no call that Reef still waits for. An
    ``adapter`` artifact format enables the engine's adapter table, of
    ``adapter_capacity`` adapters. ``prefix_sharing`` selects the retracting
    pause, which clears the prefix cache before each load, so the engines
    keep their prefix cache where that is safe (the engine's settings decide;
    see ``SGLangSettings`` and ``VLLMSettings``). A component that keeps each
    request on its weights drains its requests before that pause, so the
    pause retracts none. ``vllm`` serves full
    weights only, with one engine. Any other engine, such as a
    ``module:ClassName``, gets SGLang's input. Raise ``ValueError`` for an
    input the engine cannot serve.
    """
    values = {key.replace("-", "_"): value for key, value in options.items()}
    if "max_loras_per_batch" in values and (engine != "sglang" or artifact_format.layout != "adapter"):
        raise ValueError("max-loras-per-batch requires SGLang with adapter artifacts")
    placement = {
        "model_path": model_path,
        "num_gpus": num_gpus,
        "gpus_per_engine": tensor_parallel_size,
        "gpus_per_node": max(num_gpus, tensor_parallel_size),
        "pause_mode": "retract" if prefix_sharing else "in_place",
        "executor": executor,
        "executor_options": dict(executor_options),
    }
    if engine == "vllm":
        # The serving assembly already refused more than one vLLM engine (``prepare_engine_serving``).
        if artifact_format.layout != "full":
            raise ValueError("inference.backend: vllm serves full weights only, not PEFT adapter artifacts")
        values.setdefault("trust_remote_code", True)
        return {**placement, "options": values, "env_vars": {}}
    # Router options keep their native names after the router- prefix; the first router binds router-port.
    router_options = {
        name.removeprefix("router_"): values.pop(name) for name in list(values) if name.startswith("router_")
    }
    # A deployment file can quote the port ("23000"), as it quotes the other options; the router takes an int.
    router_port = router_options.pop("port", None)
    # At this time the router ends a stream, and it sends a call without a stream to an engine again, up to five times
    # in all. The component reads each call to its end, also after Reef stopped waiting, so this time bounds the
    # longest generation and not only the longest wait.
    router_options.setdefault(
        "request_timeout_secs",
        max(ROUTER_REQUEST_TIMEOUT_SECONDS, math.ceil(inference_timeout_s) + ROUTER_TIMEOUT_MARGIN_SECONDS),
    )
    placement.update(router_port=None if router_port is None else int(router_port), router_options=router_options)
    values.update(
        model_path=model_path,
        trust_remote_code=True,
        skip_server_warmup=True,
        enable_metrics=True,
        incremental_streaming_output=True,
    )
    if artifact_format.layout == "adapter":
        values.update(
            enable_lora=True,
            max_lora_rank=artifact_format.adapter_rank,
            max_loaded_loras=adapter_capacity,
            max_loras_per_batch=loras_per_batch(values, adapter_capacity),
            lora_target_modules=list(artifact_format.adapter_target_modules),
            tokenizer_worker_num=1,
        )
    # SGLang reads its own variables on the component's host.
    env_vars = {name: value for name, value in environ.items() if name.startswith("SGLANG_")}
    return {**placement, "options": values, "env_vars": env_vars}


@dataclass(frozen=True)
class RemoteServingRuntimeSettings:
    """Options of the inference service's runtime for published weights that engines on an inference component serve.

    Values: ``remote`` is an ``inference.remote`` section that
    ``RemoteInferenceSettings.from_mapping`` accepts. ``artifact_format`` is a
    ``ArtifactFormat`` as ``to_dict`` writes it. ``engine`` is the non-empty
    engine backend the component starts. ``num_gpus``,
    ``tensor_parallel_size``, ``adapter_capacity`` and ``inference_timeout_s``
    are positive, and ``num_gpus`` is a multiple of ``tensor_parallel_size``.
    ``num_gpus``, ``tensor_parallel_size`` and ``options`` describe one engine group, which every component of
    ``remote`` runs with the same values: each group uses ``num_gpus`` GPUs of its component.
    ``options`` holds the engine's native options and
    ``inference_handler_config`` the request handler's own options.
    ``executor`` and ``executor_options`` select the engines' executor (the
    ``rollout`` role). ``weights`` is ``None``, which reads each snapshot's own
    files (``ArtifactWeightFiles``), or a ``ArtifactWeights`` plugin reference.
    ``prefix_sharing`` is a bool. When true, requests on the same weights share their prefix cache: the component
    drains its requests, then the engines clear the cache, before each change of weights. The engine's config
    refuses a cache that it cannot keep to one set of weights, and the factory refuses ``options`` that keep KV
    outside the engines. The component keeps each request on its weights, with no setting to turn that off.
    Purpose: the serving assembly writes the value from the deployment's
    ``inference`` settings and the training backend's engine weights;
    ``RemoteServingRuntimeFactory`` reads it.
    """

    remote: Mapping[str, Any] = field(metadata=config_metadata("The inference.remote section."))
    artifact_format: Mapping[str, Any] = field(
        metadata=config_metadata("The format of the weights the engines load, as ArtifactFormat.to_dict writes it.")
    )
    engine: str = config_option("sglang", help="Engine backend that the component starts.")
    num_gpus: int = config_option(1, help="GPUs of one engine group.")
    tensor_parallel_size: int = config_option(1, help="GPUs of one tensor-parallel engine.")
    options: Mapping[str, Any] = field(default_factory=dict, metadata=config_metadata("Native engine options."))
    adapter_capacity: int = config_option(1, help="Adapters the engines keep resident.")
    prefix_sharing: bool = config_option(
        True, help="Share the prefix cache among requests on the same weights; each change of weights clears it."
    )
    executor: str = config_option("auto", help="Executor backend of the serving engines.")
    executor_options: Mapping[str, Any] = field(
        default_factory=dict, metadata=config_metadata("Options of the engines' executor.")
    )
    inference_timeout_s: float = config_option(300.0, help="Inference request timeout in seconds.")
    inference_handler_config: Mapping[str, Any] = field(
        default_factory=dict, metadata=config_metadata("Inference adapter-owned options.")
    )
    weights: str | Mapping[str, Any] | None = config_option(
        None, help="A ArtifactWeights plugin that gives each snapshot's weight files; unset reads the snapshot's own."
    )

    def __post_init__(self) -> None:
        RemoteInferenceSettings.from_mapping(self.remote)
        ArtifactFormat.from_dict(self.artifact_format)
        if not isinstance(self.prefix_sharing, bool):
            raise ValueError("runtime.prefix_sharing must be a bool")
        if self.weights is not None:
            ArtifactWeights.reference(self.weights, setting="runtime.weights")
        if not isinstance(self.engine, str) or not self.engine.strip():
            raise ValueError("runtime.engine must be a non-empty string")
        for name, options in (
            ("options", self.options),
            ("executor_options", self.executor_options),
            ("inference_handler_config", self.inference_handler_config),
        ):
            if not isinstance(options, Mapping):
                raise ValueError(f"runtime.{name} must be an object")
        for name, value in (
            ("num_gpus", self.num_gpus),
            ("tensor_parallel_size", self.tensor_parallel_size),
            ("adapter_capacity", self.adapter_capacity),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"runtime.{name} must be a positive integer")
        if self.num_gpus % self.tensor_parallel_size:
            raise ValueError("runtime.num_gpus must be a multiple of runtime.tensor_parallel_size")
        if self.inference_timeout_s <= 0:
            raise ValueError("runtime.inference_timeout_s must be positive")


class ComponentEngines(ServingEngines):
    """The engines of a remote inference component, which outlive control.

    ``open`` starts a new engine stack, which replaces the engines that the component runs. After an earlier
    ``open`` that raised once the service had started, the call restarts the engines of that service. A new
    serving owner, such as a restarted inference worker or one that takes over, therefore ends the requests in
    flight: the engines' load IDs cannot prove which weights they hold, and a late operation of the previous owner
    could still change them. ``close`` stops no engine: the component's engines are the inference service's, and
    stop with the component.

    ``request_pinning`` is the service's own. A service that requests the protection requires the component to
    confirm it at every engine start and health check, so the declaration holds only for a component that
    enforces it.
    """

    def __init__(self, service: RemoteInferenceService) -> None:
        self.service = service

    @property
    def base_url(self) -> str:
        """The URL of the service's engine group on the component, which takes the engines' requests."""
        return self.service.control.url

    @property
    def request_pinning(self) -> bool:
        return self.service.request_pinning

    def set_owner_sequence(self, sequence: int) -> None:
        self.service.set_owner_sequence(sequence)

    def open(self) -> OpenedEngines:
        if self.service.started and not self.service.closed:
            # A prior open may have failed after startup but before initialization or pause was acknowledged.
            self.service.restart_engines()
            connection = InferenceConnection(None)
        else:
            # Adoption cannot prove adapter residency or exclude a late operation from the previous owner.
            connection = self.service.start()
        return OpenedEngines(self.service.backend(connection), attached=False)

    def check_health(self) -> None:
        self.service.check_health()

    def check_engines_health(self) -> None:
        self.service.check_engines_health()


def with_model(engine_config: Mapping[str, Any], model: str) -> dict[str, Any]:
    """``engine_config``, the input of a serving engine (``serving_engine_config``), with the engines loading
    ``model``: its ``model_path`` and, where the engine's native options name the model, theirs."""
    options = dict(engine_config["options"])
    if "model_path" in options:
        options["model_path"] = model
    return {**engine_config, "model_path": model, "options": options}


class RemoteEngineGroupLauncher(EngineGroupLauncher):
    """Start the engine groups of a deployment's serving on its inference components.

    Values: ``remote`` names the components; component ``i`` holds ``remote.components[i].engine_groups(num_gpus)``
    groups at once, at least one, and ``capacity`` is their sum. ``engine`` and ``engine_config`` are the engine and
    the input that every group starts with, on ``num_gpus`` GPUs, with the group's model (``with_model``).
    ``layout`` is the weight layout of the snapshots: a group runs a ``FullWeightServingRuntime`` for ``full``,
    and an ``AdapterServingRuntime`` of ``adapter_capacity`` adapters for ``adapter``. ``model_path`` is the
    deployment's model, or empty (``ServiceSettings.model_path``). Each group loads and tokenizes its model as it is
    named, so it is a Hugging Face repository or a path that both hosts see. ``control_token`` and ``inference_token`` are the components'
    tokens. ``handler_factory`` builds the request handler of a group's URL with the group's model,
    ``inference_timeout_s`` and ``handler_config``, and ``weights`` gives each group the snapshots' weight files.
    ``inference_handler`` is the handler of the deployment's model at the first component's default group, which
    the launcher builds at construction, so a handler that refuses its configuration fails before any engine starts.
    ``placements`` maps the name of each group that this launcher started and did not stop to the index of its
    component. ``unstarted`` maps the name of each group whose start and stop both failed to its runtime: its engines
    may still hold their GPUs, so it keeps its placement until ``stop_unstarted`` stops it.
    ``owner_sequence`` is None before ``set_owner_sequence``, else the positive serving-owner sequence
    that every control call carries. ``group_handlers`` maps a group's URL to the handler that ``handler_for`` built
    for it, least recently used first, and holds at most twice ``capacity`` URLs; ``group_handlers_lock`` guards it.

    A group starts on the first component, in the order of ``remote``, that holds fewer of the launcher's groups
    than it has room for. Each group's engines keep each request on its weights (``request_pinning``).

    Purpose: ``RemoteServingRuntimeFactory`` makes one; ``EngineGroupsRuntime`` or ``AdapterGroupsRuntime`` drives it.
    """

    def __init__(
        self,
        remote: RemoteInferenceSettings,
        *,
        engine: str,
        engine_config: Mapping[str, Any],
        num_gpus: int,
        layout: WeightLayout,
        adapter_capacity: int,
        control_token: str,
        inference_token: str,
        handler_factory: type[InferenceHandler],
        handler_config: Mapping[str, Any],
        model_path: str,
        inference_timeout_s: float,
        weights: ArtifactWeights | None,
    ) -> None:
        if any(component.engine_groups(num_gpus) < 1 for component in remote.components):
            raise RuntimeConfigError(
                f"an engine group uses {num_gpus} GPUs, more than inference.remote.components[].num-gpus gives "
                "a component"
            )
        self.remote = remote
        self.engine = engine
        self.engine_config = dict(engine_config)
        self.num_gpus = num_gpus
        self.layout = layout
        self.adapter_capacity = adapter_capacity
        self.control_token = control_token
        self.inference_token = inference_token
        self.handler_factory = handler_factory
        self.handler_config = dict(handler_config)
        self._model_path = model_path
        self._inference_timeout_s = inference_timeout_s
        self.weights = weights
        self.placements: dict[str, int] = {}
        self.unstarted: dict[str, SavedWeightServingRuntime] = {}
        self.owner_sequence: int | None = None
        self.group_handlers: OrderedDict[str, InferenceHandler] = OrderedDict()
        self.group_handlers_lock = threading.Lock()
        self.default_handler = self.handler(engine_group_url(remote.url, DEFAULT_ENGINE_GROUP), model_path)

    @property
    def capacity(self) -> int:
        return sum(component.engine_groups(self.num_gpus) for component in self.remote.components)

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def inference_timeout_s(self) -> float:
        return self._inference_timeout_s

    @property
    def base_url(self) -> str:
        return self.remote.url

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.default_handler

    def handler(self, url: str, model: str) -> InferenceHandler:
        """The request handler of the group at ``url``, whose engines run ``model``."""
        return self.handler_factory.from_config(
            url,
            model_path=model,
            timeout_s=self.inference_timeout_s,
            **self.handler_config,
            request_headers=ProviderRequestHeaders(self.inference_token),
        )

    def handler_for(self, url: str) -> InferenceHandler | None:
        """The handler of the group at ``url``, the same one for every call while ``group_handlers`` holds it.

        An inference service asks for the handler of each request. A handler loads its tokenizer on first use, so a
        new handler for each request would load the tokenizer again each time. A group's name is not used again
        after the group stops, so the handlers of stopped groups leave ``group_handlers`` as newer URLs arrive.
        """
        for component in self.remote.components:
            name = url.removeprefix(f"{component.url}{ENGINE_GROUPS_PATH}/")
            if name != url and ENGINE_GROUP_NAME.fullmatch(name):
                with self.group_handlers_lock:
                    kept = self.group_handlers.get(url)
                    if kept is None:
                        model = engine_group_model(name)
                        kept = self.handler(url, self.model_path if model is None else model)
                        self.group_handlers[url] = kept
                        # Twice the groups that run at once: the running groups and the ones that they replace.
                        while len(self.group_handlers) > 2 * self.capacity:
                            self.group_handlers.popitem(last=False)
                    else:
                        self.group_handlers.move_to_end(url)
                    return kept
        return None

    def set_owner_sequence(self, sequence: int) -> None:
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
            raise ValueError("the serving-owner sequence must be positive")
        self.owner_sequence = sequence

    def control(self, url: str) -> RemoteControl:
        control = RemoteControl(url, self.control_token)
        control.owner_sequence = self.owner_sequence
        return control

    def stop_all(self) -> None:
        """Stop the engines of every group on the components. ``RuntimeError`` before ``set_owner_sequence``: only
        a serving owner changes the engines.

        A new owner must stop every group of an earlier one, because it takes over none and needs their GPUs. So one
        component that does not stop its engines in ``STOP_TIMEOUT_S`` fails the call.

        A component refuses the requests of an earlier owner's groups from its first call by this owner. So the call
        lists the groups of every component before it stops one, and a failure at one component does not keep the
        others from their listing and their stops. The first failure is raised at the end, and each later one is
        logged. ``InferenceOwnerLostError`` is raised at once."""
        if self.owner_sequence is None:
            raise RuntimeError("the engine groups need a serving-owner sequence before they stop or start engines")
        failures: list[Exception] = []
        group_urls: list[str] = []
        for component in self.remote.components:
            try:
                with closing(self.control(component.url)) as listing_control:
                    listing = listing_control.call(*remote.LIST_GROUPS, timeout_s=self.remote.startup_timeout_s)
            except InferenceOwnerLostError:
                raise
            except ENGINE_CONTROL_ERRORS as error:
                logger.warning("the inference component %s did not list its engine groups: %s", component.url, error)
                failures.append(error)
            else:
                # A group whose stop still runs has no engines any more, but holds its GPUs until that stop ends.
                group_urls += [
                    engine_group_url(component.url, group["name"])
                    for group in listing["groups"]
                    if group["engines"] or group["num_gpus"]
                ]
        for group_url in group_urls:
            try:
                with closing(self.control(group_url)) as group_control:
                    group_control.call(*remote.STOP, timeout_s=STOP_TIMEOUT_S)
            except InferenceOwnerLostError:
                raise
            except ENGINE_CONTROL_ERRORS as error:
                logger.warning("the engine group at %s did not stop: %s", group_url, error)
                failures.append(error)
        if failures:
            raise failures[0]
        self.placements.clear()
        self.unstarted.clear()

    def start_group(self, name: str, model: str) -> SavedWeightServingRuntime:
        held = [list(self.placements.values()).count(index) for index in range(len(self.remote.components))]
        free = [
            index
            for index, component in enumerate(self.remote.components)
            if held[index] < component.engine_groups(self.num_gpus)
        ]
        if not free:
            raise ReefError(f"the {self.capacity} engine groups that the inference components hold all run")
        component = self.remote.components[free[0]]
        service = RemoteInferenceService(
            # The settings of one group name only the group's component.
            replace(self.remote, components=(component,)),
            engine=self.engine,
            engine_config=with_model(self.engine_config, model),
            num_gpus=self.num_gpus,
            control_token=self.control_token,
            request_pinning=True,
            weight_layout=self.layout,
            drain_timeout_s=self.inference_timeout_s,
            group=name,
        )
        handler = self.handler(service.control.url, model)
        group: SavedWeightServingRuntime
        if self.layout == "adapter":
            group = AdapterServingRuntime(
                ComponentEngines(service),
                handler,
                adapter_capacity=self.adapter_capacity,
                model_path=model,
                inference_timeout_s=self.inference_timeout_s,
                weights=self.weights,
            )
        else:
            group = FullWeightServingRuntime(
                ComponentEngines(service),
                handler,
                model_path=model,
                inference_timeout_s=self.inference_timeout_s,
                weights=self.weights,
            )
        if self.owner_sequence is not None:
            group.set_owner_sequence(self.owner_sequence)
        self.placements[name] = free[0]
        try:
            group.open()
        except BaseException:
            # No caller knows this group, so the launcher stops it again when the stop fails (``stop_unstarted``).
            self.unstarted[name] = group
            self.stop_unstarted_group(name)
            raise
        return group

    @property
    def unstarted_group_count(self) -> int:
        return len(self.unstarted)

    def stop_unstarted(self) -> None:
        for name in tuple(self.unstarted):
            self.stop_unstarted_group(name)
            if name not in self.unstarted:
                return

    def stop_unstarted_group(self, name: str) -> None:
        """Stop the group ``name`` of ``unstarted`` and forget it, or log why it did not stop. Raise
        ``InferenceOwnerLostError`` when another owner took the engines."""
        try:
            self.stop_group(name, self.unstarted[name])
        except InferenceOwnerLostError:
            raise
        except ENGINE_CONTROL_ERRORS:
            logger.exception("the engine group %s, whose start failed, did not stop", name)
        else:
            self.unstarted.pop(name)

    def stop_group(self, name: str, group: SavedWeightServingRuntime) -> None:
        try:
            group.shutdown()
        finally:
            engines = group.engines
            if not isinstance(engines, ComponentEngines):
                raise TypeError(f"engine group {name} runs no component engines")
            # A group's engines hold its GPUs until they stop; the component then frees them for the next group.
            with closing(self.control(engines.base_url)) as control:
                control.call(*remote.STOP, timeout_s=STOP_TIMEOUT_S)
            # Only after the stop: until then the component's GPUs are not free for another group.
            self.placements.pop(name, None)


class RemoteServingRuntimeFactory(RuntimeFactory):
    """Start the component's engines and serve published snapshots on them, in the layout of their snapshot format.

    The engine's own request handler speaks to the component, with the
    inference token as a bearer header. The engines outlive the runtime
    (``ComponentEngines``).

    The engine groups start on the components of the ``inference.remote`` section (``RemoteEngineGroupLauncher``),
    each with the model of its scenario. For full-weight artifacts the factory returns an ``EngineGroupsRuntime``,
    with a group for each served checkpoint; for adapter artifacts an ``AdapterGroupsRuntime``, with a group for
    each base model, which serves the adapters of every scenario of that model.

    The factory always requests the component's request protection (``ServingEngines.request_pinning``), and the
    component must confirm it. Only the built-in engines with their built-in request handlers qualify: the
    component knows their generation routes, and their handlers name the selected weights on every request. The
    factory raises ``RuntimeConfigError`` for any other engine or handler, so published weights never serve
    without the protection. It raises the same error for an engine option that keeps KV outside the engines
    (``require_no_external_kv_cache``), because no pause clears that KV before a change of weights.
    """

    kind = "remote_serving"

    def config_type(self) -> type:
        return RemoteServingRuntimeSettings

    def parse_config(self, config: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
        injected = {key: config[key] for key in ("inference_handler_factory",) if key in config}
        parsed = super().parse_config({key: value for key, value in config.items() if key not in injected}, environ)
        return {**parsed, **injected}

    def __call__(
        self,
        config: Mapping[str, Any],
        model_path: str,
        environ: Mapping[str, str],
    ) -> InferenceRuntime:
        remote = RemoteInferenceSettings.from_mapping(config["remote"])
        engine = config["engine"]
        handler_factory = (
            InferenceHandler.resolve_class(BUILTIN_ENGINES[engine].handler, setting="inference handler")
            if engine in BUILTIN_ENGINES
            else None
        )
        if handler_factory is None or config.get("inference_handler_factory") not in (None, handler_factory):
            raise RuntimeConfigError(
                f"remote engine {engine!r} cannot serve published weights: the inference component keeps each "
                "request on its weights only for the built-in sglang and vllm engines with their built-in "
                "request handlers"
            )
        try:
            control_token = remote.token(remote.control_token_env, environ)
            inference_token = remote.token(remote.inference_token_env, environ)
        except ValueError as exc:
            raise RuntimeConfigError(str(exc)) from exc
        artifact_format = ArtifactFormat.from_dict(config["artifact_format"])
        weights = (
            None
            if config.get("weights") is None
            else ArtifactWeights.from_setting(config["weights"], setting="runtime.weights")
        )
        try:
            engine_config = serving_engine_config(
                engine,
                model_path=model_path,
                num_gpus=config["num_gpus"],
                tensor_parallel_size=config["tensor_parallel_size"],
                options=config["options"],
                artifact_format=artifact_format,
                adapter_capacity=config["adapter_capacity"],
                prefix_sharing=config["prefix_sharing"],
                executor=config["executor"],
                executor_options=config["executor_options"],
                inference_timeout_s=config["inference_timeout_s"],
                environ=environ,
            )
            require_no_external_kv_cache(engine, engine_config)
        except ValueError as exc:
            raise RuntimeConfigError(str(exc)) from exc
        # Building the runtime touches no engine: only the inference owner opens it, in every layout.
        launcher = RemoteEngineGroupLauncher(
            remote,
            engine=engine,
            engine_config=engine_config,
            num_gpus=config["num_gpus"],
            layout=artifact_format.layout,
            adapter_capacity=config["adapter_capacity"],
            control_token=control_token,
            inference_token=inference_token,
            handler_factory=handler_factory,
            handler_config=config["inference_handler_config"],
            model_path=model_path,
            inference_timeout_s=config["inference_timeout_s"],
            weights=weights,
        )
        if artifact_format.layout == "full":
            return EngineGroupsRuntime(launcher)
        return AdapterGroupsRuntime(launcher)
