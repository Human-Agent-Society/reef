"""Tinker's hosted sampler as a Reef inference runtime.

The trainer in ``reef.train.tinker_backend`` publishes checkpoints as
artifacts holding a ``tinker-checkpoint.json`` manifest that names the
immutable remote sampler; this module serves whatever sampler a frozen
artifact names, through Tinker's SDK, as an OpenAI text chat endpoint. The
service returns and records no training tensors (``provider_response`` of
``reef.inference.api.service``). The sampling itself is
``reef.integration.tinker.sampling``, which the trainer's rollouts use too, with their
training tensors;
the manifest in the artifact is the whole contract about which sampler
serves.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock
from typing import Any

from reef_client.sse import synthesize_sse_events

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import read_base_root
from reef.artifact.sources import read_reference
from reef.core.config import config_option
from reef.core.errors import UpstreamStatusError
from reef.core.evaluation.policy import ArtifactKind, PolicyModel
from reef.core.reasoning import ClosingTagWarning
from reef.core.serving import ServedArtifact
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.registry import RuntimeFactory, config_secret
from reef.inference.types import (
    InferenceArtifact,
    InferenceStream,
    RuntimeLoadId,
    converted_apis,
    new_runtime_load_id_incarnation,
)
from reef.integration.tinker.checkpoint import MANIFEST, TinkerArtifact
from reef.integration.tinker.sampling import TinkerSamplers, TinkerSDKSamplers, sample_chat
from reef.protocol.base import JsonValue

#: The hosted Tinker service, which ``service=None`` names.
TINKER_URL = "https://tinker.thinkingmachines.ai"

#: The prefix of every name that ``tinker_route_name`` makes; a name without it is a sampler path or a base model.
TINKER_ROUTE_PREFIX = "reef-tinker-"

#: The scheme of every sampler path that a Tinker checkpoint manifest names (``TinkerArtifact``).
TINKER_SAMPLER_SCHEME = "tinker://"


def tinker_route_name(base_model: str, sampler_path: str | None) -> str:
    """The route model name of one Tinker sampler: ``sampler_path`` of ``base_model``, or None for the base model's
    own weights.

    The name is ``TINKER_ROUTE_PREFIX``, the unpadded base64url form of ``base_model``, a ``.`` and the sampler path
    (empty for the base model), so ``parse_tinker_route_name`` returns both values. The name carries the base model,
    so every inference replica samples the route with that model's sampler, also one that never activated the
    scenario. Raise ``ValueError`` for an empty ``base_model`` or an empty ``sampler_path``.
    """
    if not base_model:
        raise ValueError("a Tinker route needs a base model")
    if sampler_path is not None and not sampler_path:
        raise ValueError("a Tinker route's sampler path is non-empty or None")
    encoded = base64.urlsafe_b64encode(base_model.encode()).decode().rstrip("=")
    return f"{TINKER_ROUTE_PREFIX}{encoded}.{sampler_path or ''}"


def parse_tinker_route_name(name: str) -> tuple[str, str | None] | None:
    """The ``(base_model, sampler_path)`` of a name that ``tinker_route_name`` made; ``sampler_path`` is None for the
    base model's own weights.

    None for a name without ``TINKER_ROUTE_PREFIX``, which is a sampler path or a base model. Raise ``ValueError``
    for any other name that ``tinker_route_name`` does not make.
    """
    if not name.startswith(TINKER_ROUTE_PREFIX):
        return None
    encoded, separator, sampler_path = name[len(TINKER_ROUTE_PREFIX) :].partition(".")
    if not separator or not encoded:
        raise ValueError(f"invalid Tinker route name {name!r}")
    try:
        base_model = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True).decode()
    except ValueError as exc:
        raise ValueError(f"invalid Tinker route name {name!r}") from exc
    if not base_model or tinker_route_name(base_model, sampler_path or None) != name:
        raise ValueError(f"invalid Tinker route name {name!r}")
    return base_model, sampler_path or None


def checkpoint_sampler(
    artifact: Artifact, model: str | None, service: str | None, *, full: bool = False
) -> tuple[str, str | None]:
    """The base model of a snapshot and the sampler that its checkpoint manifest names; None for the base model's
    own weights.

    The snapshot names its base model: a base root (``reef.artifact.base_root``) by its model, a manifest by its
    ``base_model``, and a reference to the base revision by its repository. ``model`` is the model that the snapshot
    must be of, or None for the model that it names. A base root on ``service`` is the base model: a LoRA's default
    start. A root of an older Reef holds the untrained adapter's manifest, whose sampler serves the base model's
    outputs. Under full-parameter training (``full``), a snapshot without a manifest has the base model's weights:
    the component's base, a reference to the base revision, or an import of the base's files (RFC #996); an import
    names no model, so it is of ``model``.
    ``ValueError``: the snapshot is not materialized; its base file is not readable, or names another model than
    ``model`` or another service; it has no manifest and is not full-parameter, refers to another repository than
    ``model``, or names no model when ``model`` is None; or its manifest names another model or another service.
    """
    path = artifact.materialize().local_path
    if path is None:
        raise ValueError("Tinker requires a materialized checkpoint manifest")
    base = read_base_root(path)
    if base is not None:
        if (model is not None and base.model != model) or base.inputs.get("service") != service:
            raise ValueError(
                f"the base root stands for {base.model} on {base.inputs.get('service') or 'hosted Tinker'}, "
                f"not for {model or 'a model'} on {service or 'hosted Tinker'}"
            )
        return base.model, None
    if not (path / MANIFEST).exists():
        if not full:
            raise ValueError(f"artifact is missing {MANIFEST}")
        revision = read_reference(path)
        if revision is not None:
            if model is not None and revision.repo != model:
                raise ValueError(f"the artifact refers to {revision.uri}, not to the base model {model}")
            return revision.repo, None
        if model is None:
            raise ValueError("the artifact holds a model's files but names no model; its scenario names none either")
        return model, None
    tinker_artifact = TinkerArtifact.read(path)
    tinker_artifact.check_compatible(model or tinker_artifact.base_model, service=service)
    return tinker_artifact.base_model, tinker_artifact.sampler_path


@dataclass(frozen=True)
class ActiveSampler:
    """The sampler that serves one scenario after its last activation.

    Values: ``artifact_id`` is the activated artifact. ``model`` is its non-empty base model. ``sampler_path`` is the
    sampler that its manifest names, or None for the base model's own weights. ``runtime_load_id`` is the load under
    which the sampler serves since that activation.

    Purpose: ``TinkerInferenceRuntime.activate_checkpoint`` makes one for each activation, and the runtime's routes
    read it.
    """

    artifact_id: str
    model: str
    sampler_path: str | None
    runtime_load_id: str

    @property
    def served_name(self) -> str:
        """The name that a route gives it (``tinker_route_name``): its base model and its sampler path."""
        return tinker_route_name(self.model, self.sampler_path)


class TinkerInferenceRuntime(InferenceRuntime):
    """Serve the sampler each snapshot names, on the Tinker-compatible service ``service`` (None: hosted Tinker).

    Values: ``samplers`` sample each base model. ``base_model`` is the deployment's model, or None when the
    deployment names none. ``models`` maps each scenario that names a model to that model (``set_scenario_model``);
    any other scenario's model is ``base_model`` (``model_of``). ``active`` maps each activated scenario, None for an
    activation without a scenario, to its ``ActiveSampler``. ``names`` maps each sampler path or base model that
    this process served to its base model, for a request that names it without its route name.
    ``sample_threads`` waits for at most ``max_concurrent_samples`` samples at once.

    ``served_weight_kind`` is ``model_adapter`` for a LoRA's snapshots, and ``model`` for the snapshots of
    Spindle's full-parameter training, whose base serves the base model (``checkpoint_sampler``). Each snapshot
    names its base model, so the runtime serves each scenario the model that it names (``serves_scenario_models``),
    binds each scenario separately (``binds_per_scenario``), and several training scenarios share it
    (``shared_by_training_scenarios``). Every sampler served in this process gets a runtime
    load ID of this incarnation; activating a snapshot whose sampler is not the one that the scenario serves mints a
    new one. A snapshot of another service is refused.

    ``served_artifact`` gives a route only for the artifact that the scenario activated last. A sampler is
    immutable, so a route's name keeps its weights after a later activation. A route's name carries its base model
    and its sampler (``tinker_route_name``), so every inference replica serves it, also one that never activated its
    scenario.
    """

    def __init__(
        self,
        samplers: TinkerSamplers,
        *,
        base_model: str | None,
        service: str | None = None,
        inference_timeout_s: float = 300.0,
        weight_kind: ArtifactKind = "model_adapter",
        max_concurrent_samples: int = 64,
    ) -> None:
        super().__init__(base_url=service or TINKER_URL, inference_timeout_s=inference_timeout_s)
        if isinstance(max_concurrent_samples, bool) or not isinstance(max_concurrent_samples, int):
            raise ValueError("a Tinker runtime's max_concurrent_samples is an integer")
        if max_concurrent_samples < 1:
            raise ValueError("a Tinker runtime's max_concurrent_samples is at least 1")
        if weight_kind not in ("model", "model_adapter"):
            raise ValueError(f"a Tinker sampler serves a model or a model_adapter, not {weight_kind!r}")
        if base_model is not None and (not isinstance(base_model, str) or not base_model):
            raise ValueError("a Tinker runtime's base model is a non-empty string or None")
        self.samplers = samplers
        self._model = base_model
        self._service = service
        self._kind = weight_kind
        self._handler = TinkerInferenceHandler(self)
        #: The threads that wait for Tinker samples. A sample holds its thread until Tinker answers, so these are
        #: apart from the default executor, which the service's routing reads also use.
        self.sample_threads = ThreadPoolExecutor(
            max_workers=max_concurrent_samples, thread_name_prefix="tinker-sample"
        )
        self.lock = RLock()
        self._incarnation = new_runtime_load_id_incarnation()
        self._load_count = 0
        self.models: dict[str, str] = {}
        self.active: dict[str | None, ActiveSampler] = {}
        self.names: dict[str, str] = {} if base_model is None else {base_model: base_model}
        #: The runtime load ID that each sampler served under last, by base model and sampler path.
        self._versions: dict[tuple[str, str | None], str] = {}
        self._closed = False

    @property
    def served_weight_kind(self) -> ArtifactKind:
        return self._kind

    @property
    def serves_scenario_models(self) -> bool:
        return True

    @property
    def binds_per_scenario(self) -> bool:
        return True

    @property
    def shared_by_training_scenarios(self) -> bool:
        """True: each scenario samples its own immutable sampler, so a snapshot of one replaces no other's."""
        return True

    def set_scenario_model(self, scenario: str, model: str | None) -> None:
        with self.lock:
            if model is None:
                self.models.pop(scenario, None)
            else:
                self.models[scenario] = model

    def model_of(self, scenario: str | None) -> str | None:
        """The base model of ``scenario``: the one that it names, else the deployment's, which may be None."""
        return self._model if scenario is None else self.models.get(scenario, self._model)

    def artifact_sampler(self, artifact: Artifact, scenario: str | None = None) -> tuple[str, str | None]:
        """The base model and the sampler that serve ``artifact`` for ``scenario`` (``checkpoint_sampler``): the
        artifact must be of the scenario's model when the scenario or the deployment names one."""
        return checkpoint_sampler(artifact, self.model_of(scenario), self._service, full=self._kind == "model")

    def active_of(self, scenario: str) -> ActiveSampler | None:
        """The sampler that ``scenario`` activated last, else the last activation without a scenario, or None."""
        return self.active.get(scenario, self.active.get(None))

    def served_model_name(self, scenario: str) -> str:
        """The route name (``tinker_route_name``) of the sampler that serves ``scenario`` now, encoding its base
        model and its sampler path (or None before any snapshot). A request under this name reaches that sampler on
        the service at ``base_url``, from any inference replica. ``ValueError`` for a scenario without a snapshot
        that names no model, on a deployment that names none."""
        with self.lock:
            active = self.active_of(scenario)
            if active is not None:
                return active.served_name
            model = self.model_of(scenario)
            if model is None:
                raise ValueError(f"scenario {scenario!r} names no model and has no snapshot to serve")
            return tinker_route_name(model, None)

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        """The activated artifact's sampler, never the active sampler relabelled with an arbitrary artifact ID.

        None for any other artifact. Also None when ``base_url`` is no HTTP(S) URL: the service then has no route
        that another process can call.
        """
        with self.lock:
            active = self.active_of(scenario)
            if active is None or active.artifact_id != artifact_id:
                return None
            try:
                return ServedArtifact(artifact_id, self.base_url, active.served_name)
            except ValueError:
                # The service URL is no HTTP(S) URL that another process can call.
                return None

    def sampler_load(self, model_name: str) -> tuple[str, str | None, str]:
        """The base model and the sampler that ``model_name`` names (None for the base model) and its runtime load
        ID.

        A route name (``tinker_route_name``) names both, so any process reads them from it. Another name is a
        sampler path or a base model: one that this process served has the base model that it served with; another
        name without the ``tinker://`` scheme of a sampler path is a base model; and another sampler path is of the
        deployment's model. ``UpstreamStatusError`` (400) for an empty name, a malformed route name, and an unknown
        sampler path on a deployment that names no model.
        """
        if not model_name:
            raise UpstreamStatusError(f"no Tinker model serves {model_name!r}", status=400)
        try:
            route = parse_tinker_route_name(model_name)
        except ValueError as exc:
            raise UpstreamStatusError(f"no Tinker model serves {model_name!r}", status=400) from exc
        with self.lock:
            if route is not None:
                model, sampler_path = route
            else:
                known = self.names.get(model_name)
                if known is None and not model_name.startswith(TINKER_SAMPLER_SCHEME):
                    known = model_name
                if known is None:
                    known = self._model
                if known is None:
                    raise UpstreamStatusError(f"no Tinker model serves {model_name!r}", status=400)
                model = known
                sampler_path = None if model_name == model else model_name
            for active in self.active.values():
                if (active.model, active.sampler_path) == (model, sampler_path):
                    return model, sampler_path, active.runtime_load_id
            return self._remember(model, sampler_path)

    @property
    def serves_any_artifact(self) -> bool:
        return True

    def serve_artifact(
        self, artifact: Artifact, *, scenario: str, serving_config: Mapping[str, JsonValue]
    ) -> ServedArtifact | None:
        """``artifact``'s own sampler on the service: a call that names it samples that artifact's weights. The
        service has no engine field, so ``serving_config`` changes nothing."""
        model, sampler_path = self.artifact_sampler(artifact, scenario)
        with self.lock:
            self.names[sampler_path or model] = model
        try:
            return ServedArtifact(artifact.artifact_id, self.base_url, tinker_route_name(model, sampler_path))
        except ValueError:
            # The base URL is no HTTP(S) URL that another process can call.
            return None

    def artifact_model(self, artifact: Artifact) -> PolicyModel:
        """The model that serves ``artifact``: each call samples its own artifact.

        A LoRA's artifact is its base model with the adapter that its manifest names. A full-parameter artifact is a
        model of its own, which Spindle serves under its sampler path; its base is its base model.
        """
        model, sampler_path = self.artifact_sampler(artifact)
        if self._kind == "model":
            return PolicyModel(sampler_path or model)
        return PolicyModel(model, sampler_path)

    @property
    def inference_handler(self) -> InferenceHandler:
        return self._handler

    @property
    def client_apis(self) -> tuple[str, ...]:
        return converted_apis(self._handler.native_apis)

    @property
    def model_path(self) -> str:
        return self._model or ""

    # -- Snapshots

    def _remember(self, model: str, sampler_path: str | None) -> tuple[str, str | None, str]:
        """The load ID a sampler already serves under in this incarnation, else a new one."""
        version = self._versions.get((model, sampler_path))
        if version is None:
            version = self._new_load()
            self._versions[(model, sampler_path)] = version
        return model, sampler_path, version

    def _new_load(self) -> str:
        version = str(RuntimeLoadId(self._incarnation, self._load_count))
        self._load_count += 1
        return version

    # -- Serving artifacts

    def activate_checkpoint(self, artifact: Artifact, *, scenario: str | None = None) -> str:
        """Serve the snapshot's sampler for ``scenario``; a sampler other than the one that the scenario serves is a
        new serving update."""
        with self.lock:
            model, sampler_path = self.artifact_sampler(artifact, scenario)
            previous = self.active.get(scenario)
            if previous is not None and (previous.model, previous.sampler_path) == (model, sampler_path):
                version = previous.runtime_load_id
            else:
                # Even a sampler served earlier in this incarnation, as after an activation, serves under a new load.
                version = self._new_load()
                self._versions[(model, sampler_path)] = version
            self.active[scenario] = ActiveSampler(artifact.artifact_id, model, sampler_path, version)
            self.names[sampler_path or model] = model
            return version

    def shutdown(self) -> None:
        self.close_admission()
        with self.lock:
            if self._closed:
                return
            self._closed = True
        self.sample_threads.shutdown(wait=False, cancel_futures=True)
        self.samplers.close()


class TinkerInferenceHandler(InferenceHandler):
    """Serve text chat from the sampler the frozen artifact resolves to, with the sampler of its base model.

    ``closing_tag_warning`` reads each reply that the handler splits (``sample_chat``)."""

    def __init__(self, runtime: TinkerInferenceRuntime) -> None:
        self._runtime = runtime
        self.closing_tag_warning = ClosingTagWarning()

    @property
    def native_apis(self) -> tuple[str, ...]:
        return ("openai",)

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Sample from the sampler that the request's ``model`` names (``address_model``)."""
        if path != "/v1/chat/completions":
            raise UpstreamStatusError("Tinker supports /v1/chat/completions", status=400)
        return await asyncio.get_running_loop().run_in_executor(self._runtime.sample_threads, self.sample, payload)

    def sample(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Answer ``payload`` from the sampler that its ``model`` names (``sampler_load``), else the deployment's
        model. The response names the sampler path, or the base model, never the route name that carries them."""
        name = payload.get("model") or self._runtime.model_path
        if not name:
            raise UpstreamStatusError(
                "a request to a Tinker deployment that names no model names its model", status=400
            )
        model, sampler_path, version = self._runtime.sampler_load(str(name))
        return sample_chat(
            self._runtime.samplers.sampler(model),
            sampler_path,
            {**payload, "model": sampler_path or model},
            model=model,
            runtime_load_id=version,
            closing_tag_warning=self.closing_tag_warning,
        )

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        return chat_stream(await self.inference(artifact, path, payload), payload)


# -- Request and response shaping ---------------------------------------------


def chat_stream(response: dict[str, Any], payload: dict[str, Any]) -> InferenceStream:
    """Emit a completed response as buffered OpenAI SSE, keeping it as the record. The stream carries every field
    that a client of the whole response gets: all of it but the private ``training`` block, which the service keeps
    from clients (``provider_response``)."""
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
    sent = {field: value for field, value in response.items() if field != "training"}

    async def chunks() -> AsyncIterator[bytes]:
        for event in synthesize_sse_events(sent, include_usage=include_usage):
            yield event.encode()

    return InferenceStream(
        status=200, headers={"Content-Type": "text/event-stream"}, chunks=chunks(), record_response=response
    )


# -- Factory ------------------------------------------------------------------


@dataclass(frozen=True)
class TinkerInferenceSettings:
    """What the sampler needs; the trainer passes these from its own ``training.options``."""

    api_key: str | None = config_option(None, help="Tinker API key; prefer api_key_env.")
    api_key_env: str | None = config_option("TINKER_API_KEY", help="Environment variable holding the Tinker API key.")
    project_id: str | None = config_option(None, help="Optional Tinker project ID.")
    base_url: str | None = config_option(
        None, help="Base URL of the Tinker-compatible service; unset is Thinking Machines' hosted Tinker."
    )
    timeout_s: float = config_option(300.0, help="Sampling request timeout in seconds.")
    max_concurrent_samples: int = config_option(
        64, help="Most Tinker samples that one inference process waits for at once; a further request waits."
    )
    parameterization: str = config_option(
        "lora", help="lora: each snapshot is a LoRA's manifest; full: Spindle's full-parameter snapshots."
    )

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("runtime.timeout_s must be positive")
        if self.max_concurrent_samples < 1:
            raise ValueError("runtime.max_concurrent_samples must be at least 1")
        if self.parameterization not in ("lora", "full"):
            raise ValueError("runtime.parameterization must be lora or full")
        if self.base_url is not None and not self.base_url.startswith(("https://", "http://")):
            raise ValueError("runtime.base_url must be an http(s) URL")


class TinkerInferenceRuntimeFactory(RuntimeFactory):
    """Build the Tinker sampling runtime of the deployment's model, or of none; the SDK loads only here."""

    kind = "tinker"

    def config_type(self) -> type:
        return TinkerInferenceSettings

    def __call__(
        self,
        config: Mapping[str, Any],
        model_path: str,
        environ: Mapping[str, str],
    ) -> InferenceRuntime:
        key = config_secret(config, environ, "api_key", "api_key_env")
        if not key:
            raise ValueError(f"Tinker requires the environment variable {config.get('api_key_env')}")
        samplers = TinkerSDKSamplers(
            api_key=key,
            project_id=config.get("project_id"),
            base_url=config.get("base_url"),
            timeout_s=config["timeout_s"],
        )
        try:
            return TinkerInferenceRuntime(
                samplers,
                base_model=model_path or None,
                service=config.get("base_url"),
                inference_timeout_s=config["timeout_s"],
                weight_kind="model" if config.get("parameterization") == "full" else "model_adapter",
                max_concurrent_samples=config["max_concurrent_samples"],
            )
        except BaseException:
            samplers.close()
            raise
