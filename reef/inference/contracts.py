"""Inference request handler and runtime contracts.

Who implements what:

- Control and the inference service *use* ``InferenceRuntime``.
- An inference integration *implements* ``InferenceHandler`` for requests.
- A runtime whose serving fields depend on the artifact also *implements* ``ArtifactServingConfigurer``.
- Wire identities, errors, admission, and stream/artifact values live in ``reef.inference.types``.
- Native engine and client contracts live in ``reef.inference.engine_contracts``.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Collection, Mapping
from typing import Any

from reef.artifact.artifact import Artifact
from reef.core.evaluation.policy import ArtifactKind, PolicyModel
from reef.core.plugins import Plugin
from reef.core.serving import ServedArtifact
from reef.inference.connections import ProviderConnections
from reef.inference.replicas import EngineReplicas, StartupSteps
from reef.inference.types import (
    EngineState,
    InferenceAdmissionController,
    InferenceAdmissionHandle,
    InferenceArtifact,
    InferenceStream,
    RuntimeEndpoint,
)
from reef.protocol.base import JsonValue, ReefError


class InferenceHandler(Plugin, ABC):
    """Execute inference for a selected artifact without implicitly materializing it."""

    # Set only for URLs whose callers all register in the shared route store. The owner can then
    # retire a withdrawn endpoint as soon as the last call (including any stream) closes.
    tracks_requests: bool = False

    @classmethod
    def from_config(
        cls,
        upstream_url: str,
        *,
        model_path: str,
        timeout_s: float,
        **config: Any,
    ) -> InferenceHandler:
        """Construct a configured handler; direct injection needs only inference().

        Reef passes the options of ``inference.handler-config`` in ``config``.
        """
        raise ValueError(f"{cls.__name__} does not support deployment configuration")

    @property
    def native_apis(self) -> tuple[str, ...] | None:
        """The API dialects that the backend serves itself, in preference order.

        Values: a non-empty tuple of distinct names from :data:`PROVIDER_APIS`, or None, the default, for a handler
        that does not declare them. Reef sends a call in a native dialect to the handler unchanged. When ``openai``
        (Chat Completions) is native, Reef converts a call in any other dialect to Chat Completions and converts the
        answer back (``reef.inference.dialects``), so ``inference`` gets only calls of the native dialects. With
        None, or without ``openai``, every call goes to the handler unchanged.

        A handler of a self-hosted engine declares ``("openai",)``. A provider or a gateway declares each dialect that
        it serves, because its own answer keeps what a conversion loses, such as signed thinking.
        """
        return None

    @abstractmethod
    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Return the provider response for one native request payload."""

    def use_connections(self, connections: ProviderConnections) -> None:
        """Send the later HTTP calls of this handler through ``connections``, the inference service's shared session
        (``ProviderConnections``). The default does nothing: a handler that sends no HTTP calls of its own ignores it.

        A handler that gives its calls to an ``HttpInferenceHandler`` needs no override. That handler uses the
        service's session when it got no connections itself, until the call ends and its stream is read
        (``ProviderConnections.while_call_runs``). This holds on the service's event loop only. To use other
        connections, open them and give them to the inner handler with its ``use_connections``: they come first.
        The calls of the inner handler count against the limit of the service's pool (``inference.connection-limit``).
        A handler that keeps a stream open while it waits for a second call holds two connections, so with a limit it
        reads or closes the first stream before it waits.
        """

    def address_model(self, payload: Mapping[str, Any], model_name: str) -> dict[str, Any]:
        """``payload`` addressed to ``model_name``, the name under which the engine serves an artifact
        (``ServedArtifact.model_name``). The default names it as the request's ``model``."""
        return {**payload, "model": model_name}

    def serving_config(self, override: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """The request fields that a scenario may set (RFC #1097), with their effective values under ``override``.

        ``override`` maps field names to the values that one scenario sets. The result maps each field that has a
        value to its value: the override's value when it sets the field, else the handler's own value. A field with
        neither value has no key. ``ValueError`` when ``override`` sets a field that the handler does not have, or a
        value that the field does not take. The default handler has no field: it gives ``{}`` for an empty
        ``override`` and refuses any other.
        """
        if override:
            raise ValueError(f"{type(self).__name__} has no serving fields; got {sorted(override)}")
        return {}

    def request_payload(
        self, payload: Mapping[str, Any], *, serving_config: Mapping[str, JsonValue]
    ) -> dict[str, Any]:
        """The provider request body that the engine receives for the client's body ``payload``, before
        ``address_model``: a new dict, with the values that the handler sets itself, such as fixed sampling values.

        ``serving_config`` is the override of the scenario that the request is for, which its runtime's
        ``serving_config`` accepted. The handler applies the fields of it that are its own and leaves the rest,
        which the runtime applies to the engine. The inference service sends the body and records it.
        ``ValueError`` for a body that the handler refuses. The default is ``payload`` unchanged."""
        return dict(payload)

    def engine_state(self, served: ServedArtifact) -> EngineState | None:
        """The state of the engine that answers at ``served`` (``EngineState``), or None when the handler cannot tell.

        It must not start an engine. It may block: the inference service calls it in a thread, for the status of a
        ready artifact. The default is None.
        """
        return None

    def engine_replicas(self, served: ServedArtifact) -> EngineReplicas | None:
        """The engine replicas that answer at ``served`` (``EngineReplicas``), or None when the handler cannot tell,
        the default. It must not start an engine. It may block: the inference service calls it in a thread, for the
        status of a ready artifact, in every ``engine_state``."""
        return None

    def engine_detail(self, served: ServedArtifact) -> str | None:
        """What the starting engine at ``served`` does now, as one short line for a person, such as "Loading weights
        · 0:42"; None when the handler cannot tell, the default. Reef asks it only while ``engine_state`` is
        ``starting``, or while ``engine_replicas`` has replicas that start, under the same rules."""
        return None

    def engine_steps(self, served: ServedArtifact) -> StartupSteps | None:
        """The ``start`` and ``load`` phases of the starting engine at ``served`` (RFC #1283), when a ready artifact's
        engine starts again from zero, or of a replica that starts beside one that answers; None when the handler
        cannot tell, the default. Reef asks it only while ``engine_state`` is ``starting``, or while
        ``engine_replicas`` has replicas that start, under the same rules."""
        return None

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        """Return a stream for one native request payload.

        Custom handlers that only implement buffered inference keep working: the
        default implementation exposes their JSON response as one chunk. HTTP
        handlers override this method to preserve provider-native streaming.
        """
        value = await self.inference(artifact, path, payload)

        async def chunks() -> AsyncIterator[bytes]:
            yield json.dumps(value, ensure_ascii=False).encode()

        return InferenceStream(status=200, headers={"Content-Type": "application/json"}, chunks=chunks())


# -- Runtime contracts --------------------------------------------------------


class InferenceRuntime(RuntimeEndpoint, ABC):
    """Own inference requests, serving weights and admission.

    An InferenceHandler executes individual requests. This runtime owns that
    handler and its endpoint, weight activation and serving version state;
    training and optimizer state belong to a training component.

    Values: ``base_url`` is the non-empty endpoint URL without a trailing slash, and ``inference_timeout_s`` is the
    positive timeout in seconds of one model call through this endpoint. The constructor checks both.

    A concrete runtime gives ``inference_handler``, ``activate_checkpoint`` and ``served_artifact``. A runtime that
    serves snapshots without weights also overrides ``endpoint_model_name``, whose default refuses them. Each other
    member has a default for a runtime that serves the full weights of one model to one scenario, with one engine and
    no engine fields. A runtime overrides only the members whose default is not true for it:

    - Capabilities, which Reef reads before it serves: ``serves_requests``, ``serving_slots``, ``model_path``,
      ``api``, ``provider_key``, ``served_weight_kind``, ``serves_any_artifact``, ``served_artifact_capacity``,
      ``per_scenario_adapters``, ``serves_scenario_models``, ``binds_per_scenario``,
      ``shared_by_training_scenarios``.
    - Routes and models: ``handler_for``, ``served_model_name``, ``set_scenario_model``, ``artifact_model``,
      ``serve_artifact``.
    - Serving fields: ``serving_config``, ``evaluation_serving_config``, ``apply_serving_config``. A runtime whose
      engine fields depend on the artifact also implements ``ArtifactServingConfigurer``.
    - Engine life: ``set_owner_sequence``, ``open``, ``adopt``, ``stop_serving``,
      ``release_unreferenced_artifacts``, ``shutdown``.
    - Status: ``serving_adapter_runtime_load_id``, ``adapter_residency_status``, ``dropped_scenarios``,
      ``acknowledge_dropped_scenarios``.

    The host coordinates engine startup and shutdown across serving leases.

    The base class owns request admission: ``acquire_inference`` admits one request, ``close_admission`` admits no
    more, and ``inference_admission_status`` reports both. A runtime that never answers requests, or that also closes
    the admission of a runtime it wraps, overrides them.
    """

    def __init__(self, *, base_url: str, inference_timeout_s: float = 300.0) -> None:
        super().__init__(base_url=base_url, inference_timeout_s=inference_timeout_s)
        self._inference_admission = InferenceAdmissionController()

    # -- Requests

    @property
    def serves_requests(self) -> bool:
        """Whether this runtime supports model requests. False keeps offline training deployments out of startup."""
        return True

    @property
    def serving_slots(self) -> int:
        """How many serving works the serving worker runs at once (RFC #1299): a positive int, 1 by default. With
        more than one, the runtime gets concurrent calls for different scenarios, and for the artifacts of one
        scenario, so it must lock what they share, such as an engine that scenarios share."""
        return 1

    @property
    @abstractmethod
    def inference_handler(self) -> InferenceHandler:
        """The inference request handler owned by this runtime."""

    def retire_when_idle(self, url: str) -> bool:
        """Whether the owner may stop a withdrawn URL after its last registered call.

        Enable only after all readers track requests and earlier readers have drained. Disable before
        rolling back readers. The existing deadline remains the fallback if a reader disappears.
        """
        return False

    def handler_for(self, url: str) -> InferenceHandler | None:
        """The handler of the engine at ``url`` that this runtime serves, for a process that did not open the
        runtime, or None when the runtime serves nothing at ``url``.

        A separate inference service calls it for the URL of each ``served_models`` row, and reaches a URL with no
        handler as a plain proxy. The default gives ``inference_handler`` for ``base_url`` and None for any other
        URL. A runtime that serves artifacts at several URLs, or whose engines need credentials or retries that a
        plain proxy does not send, gives a handler for each of them. The inference worker also calls it when it
        takes over the runtime, before ``open``: it removes each row at a URL with no handler, and offers ``adopt``
        only the other rows.
        """
        return self.inference_handler if url == self.base_url else None

    @abstractmethod
    def activate_checkpoint(self, artifact: Artifact, *, scenario: str | None = None) -> str:
        """Serve the published snapshot ``artifact``; return the runtime load ID that serves it.

        Reef calls it for the weight component of a snapshot, at a commit that
        activates the snapshot, at an activation and at a start, before traffic
        routes to the snapshot; a snapshot without one gets no activation
        (``endpoint_model_name``). The artifacts that the scenario serves beside it start first (``serve_artifact``),
        so the activation must leave each of them as it is, also one that was the active artifact until now. Only a
        runtime with more than one of ``serving_slots`` can get both calls at once, for a scenario without a route.
        ``scenario`` names
        the snapshot's scenario exactly when the runtime binds each scenario's
        weights separately (``binds_per_scenario``). A raise reports a
        failed activation without promising rollback: callers cannot assume that
        the previous artifact is still loaded. Implementations document their
        recovery behavior; a cached activation alone cannot establish a binding
        after failure. A runtime that loads weights makes a new runtime load ID
        for each load. A runtime that serves requests but can neither load nor
        select the snapshot's weights, such as a generic proxy, raises, so that
        no route claims them; a runtime that serves no requests returns the
        artifact ID.
        """

    def served_model_name(self, scenario: str) -> str:
        """The model name that the runtime gives ``scenario``'s route now; ``model_path`` unless a runtime serves each
        scenario under its own name.

        A runtime that binds weights uses this name in ``served_artifact``. The built-in proxy returns this name
        through ``endpoint_model_name`` without claiming a weight binding.
        """
        return self.model_path

    @abstractmethod
    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        """The route to ``artifact_id``'s weights as ``scenario`` serves them now, for a caller in another process.

        The result is ``ServedArtifact(artifact_id, url, model_name)``: at this call, the HTTP(S) ``url`` answers under
        ``model_name`` from a weight binding of this artifact that is already established. The
        runtime establishes it in ``activate_checkpoint``, with weights that the engines loaded and verified or with an
        immutable sampler or provider revision that the activation selected; or the runtime knows an immutable
        provider revision of the artifact. This call establishes nothing and loads no weights. A runtime with one
        binding for every scenario, such as a full-weight runtime, answers from that binding whatever ``scenario`` is;
        a runtime that binds each scenario separately (``binds_per_scenario``) answers from ``scenario``'s binding.

        None when the runtime holds no such binding: the artifact is unknown, the binding is
        unavailable or uncertain (for example after a failed load or a restart), or the endpoint has no HTTP(S) address
        or model name. The inference worker asks only for the snapshot of a scenario with a weight component, publishes
        the result as the scenario's route, and fails the startup on None; a snapshot without one routes through
        ``endpoint_model_name``. Before an activation, the worker calls it to tell whether its earlier activation
        of the same artifact still serves.

        The result describes the binding at this call and reserves it for no request. A request that the route
        answers must use only this artifact's weights until its generation completes, and a request that selects a
        binding which is stale or unavailable must fail instead of running on other weights. The runtime's serving
        path keeps that guarantee in one of two ways. An immutable revision behind the route, such as a provider
        or sampler revision, never changes. A runtime that replaces weights in running engines needs a receiver
        that admits each request only under the name of weights that it serves now, and that changes no weights
        before every admitted request ended or its engine stopped. The built-in saved-weight runtimes refuse
        engines without such a receiver (``ServingEngines.request_pinning``).
        """

    def endpoint_model_name(self, scenario: str, model: str | None = None) -> str | None:
        """The non-empty model name at ``base_url`` for ``scenario``'s snapshot without weights, or None.

        ``model`` is the model that the scenario names (``ServeRequest.model``), or None: then the runtime's configured
        model answers. A runtime that cannot answer for ``model`` returns None.

        A snapshot without a weight component (``ScenarioComponents.loaded_component`` is None), such as a record-only
        or harness snapshot, gets no activation. The inference worker routes it to this model under the snapshot's own
        artifact ID, and each artifact that the scenario serves beside it under that artifact's ID. Such a route
        associates the deployment's configured model with the artifact; it identifies no weights, and Reef does not
        check what the endpoint serves under the name. The default, None, refuses such snapshots, so their startup
        fails. The worker never calls it for a scenario with a weight component.
        """
        return None

    def serving_config(self, override: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """The serving fields that a scenario may set (RFC #1097), with their effective values under ``override``.

        As ``InferenceHandler.serving_config``, over the fields of the engine and of the handler: ``override`` maps
        field names to one scenario's values, and the result maps each field that has a value to the override's
        value, else the deployment's. ``ValueError`` names a field that neither has, or a value that its field does
        not take. Control calls it without opening the runtime. The default has the handler's fields only.
        """
        return self.inference_handler.serving_config(override)

    def evaluation_serving_config(
        self, artifact: Artifact, override: Mapping[str, JsonValue]
    ) -> Mapping[str, JsonValue]:
        """The serving fields to queue with each rollout of ``artifact``. Control calls this without opening an
        engine. A runtime with settings for many artifacts can return only the fields this artifact uses."""
        return override

    def apply_serving_config(self, scenario: str, override: Mapping[str, JsonValue]) -> None:
        """Make the engine fields of ``override``, which ``serving_config`` accepted, hold for ``scenario``: for the
        engine that serves it now, and for each engine that starts for it later. A field that ``override`` does not
        set takes the deployment's value again. The inference worker calls it before each activation, and when only
        the override changed, so a second call with the same values changes nothing. After it, the worker reads the scenario's route again (``served_artifact``), so a runtime may move
        the scenario to another engine. The default has no engine field and does nothing; the handler applies
        request fields to each request.

        The call does not name the artifact that the activation loads. For a scenario with a weight component, a
        runtime that is also an ``ArtifactServingConfigurer`` gets ``apply_artifact_serving_config`` instead."""
        return

    def open(self) -> None:
        """Open the engines before the inference worker adopts or activates artifacts. A second call does nothing.

        Other service processes build the same runtime without opening it. The default has no engine to open.
        """
        return

    def set_owner_sequence(self, sequence: int) -> None:
        """Set the durable serving-owner take sequence before opening; runtimes without remote control ignore it."""
        return

    def adopt(self, served: ServedArtifact) -> bool:
        """Take over ``served``, which a ``served_models`` row names for this runtime's engine, from before this
        runtime existed (an inference worker restart), and return whether the engine still serves it. Then the route
        stays while the new owner serves the scenario again, and the next activation of the same artifact loads
        nothing. The default can tell nothing about the engine: it returns False, so the route goes until the
        scenario serves again, and the next activation loads.

        The inference worker calls it after ``open``, and only for a row at a URL that ``handler_for`` gives a
        handler for. A row at another URL goes before the open, and its requests get ``inference_starting`` until
        the scenario serves again."""
        return False

    def stop_serving(self, served: ServedArtifact) -> None:
        """Stop serving ``served``, which no ``served_models`` row names any more: the engine frees what it holds
        for it. The engines may stay allocated. A value the runtime does not know is no error. The default holds
        nothing per value: a runtime that loads full weights in place replaced them at the next activation."""
        return

    def release_unreferenced_artifacts(self, retained: Collection[ServedArtifact]) -> None:
        """Stop serving each artifact that this runtime holds and that no value of ``retained`` uses. The default
        holds nothing per value, so it releases nothing.

        ``retained`` holds every value that a ``served_models`` row names and the value of every scheduled stop,
        also of a stop that is not due yet. A value of ``retained`` uses what the runtime holds at its URL under
        its model name, whatever its artifact ID is (as ``ServedModels.is_referenced``). So the call releases only
        what a serving work loaded and did not publish, because the work failed or stopped, and what waits for its
        scheduled stop stays. Only the inference worker that owns the runtime calls it, while no serving work runs:
        after each work with one slot, and whenever all slots are idle with more than one slot. A release that
        fails raises, and the next call tries it again. The call adds no way to serve an artifact that is not
        deployed (``serves_any_artifact``).
        """
        return

    def shutdown(self) -> None:
        """Release owned resources after all users of this runtime have stopped.

        Shared or injected runtimes are closed by their owner, never by an
        individual scenario. Proxy-only runtimes have no local resources.
        """
        return

    # -- Admission

    async def acquire_inference(self) -> InferenceAdmissionHandle:
        """Wait until this runtime may freeze and execute a new inference."""
        return await self._inference_admission.acquire()

    @property
    def inference_admission_status(self) -> Mapping[str, Any]:
        """``{"open": bool, "active": int}``: whether the runtime admits new requests, and how many it admitted that
        have not ended (``InferenceAdmissionController.status``)."""
        return self._inference_admission.status

    def close_admission(self) -> None:
        """Admit no new request, before shutdown; admitted requests continue."""
        self._inference_admission.close()

    # -- Scenarios

    @property
    def served_weight_kind(self) -> ArtifactKind:
        """The kind of the weights that this runtime serves from a snapshot.

        ``model_adapter`` is a LoRA adapter on the runtime's base model, and ``model`` is a whole model's weights,
        which is the default.
        """
        return "model"

    @property
    def serves_any_artifact(self) -> bool:
        """Whether this runtime answers each call from the artifact that the call names, without loading it.

        It is the one statement of that capability. False, the default, for a runtime that serves only the artifact
        it has loaded. A runtime that returns True overrides ``artifact_model`` and ``serve_artifact``;
        the defaults of both refuse.
        """
        return False

    @property
    def served_artifact_capacity(self) -> int | None:
        """How many weight artifacts of one scenario this runtime keeps bound at once: a positive int, or None for
        unlimited capacity.

        The count holds the scenario's active artifact and each artifact that serves beside it
        (``serve_artifact``), until ``stop_serving`` releases it. It bounds deployed artifacts only: whether the
        runtime answers from an artifact that is not deployed, as a candidate evaluation needs, is
        ``serves_any_artifact`` alone. The default is None for a runtime that answers from any artifact without a
        load, and 1 for a runtime that serves only the artifact it has loaded.
        """
        return None if self.serves_any_artifact else 1

    def evaluation_model(self, artifact: Artifact, *, serving_config: Mapping[str, JsonValue]) -> PolicyModel:
        """The model identity for the harness, resolved from the same snapshot as the evaluation engine.

        Control calls this before queueing work. It holds no live engine. Runtimes whose identity depends
        only on the artifact use the existing artifact lookup.
        """
        return self.artifact_model(artifact)

    def artifact_model(self, artifact: Artifact) -> PolicyModel:
        """The model that an evaluation rollout names to sample ``artifact`` on request, without a load.

        Raise ``ReefError`` when ``serves_any_artifact`` is False, and ``ValueError`` when ``artifact`` is
        not one that this runtime can serve.
        """
        raise ReefError("this runtime serves only the artifact it has loaded, so it serves no artifact on request")

    def serve_artifact(
        self, artifact: Artifact, *, scenario: str, serving_config: Mapping[str, JsonValue]
    ) -> ServedArtifact | None:
        """Make an engine answer for ``artifact`` of ``scenario``, and return the value that reaches it: the engine's
        URL and the model name that samples that artifact. None when the engine has no address that another process
        can call.

        ``serving_config`` is the override that the engine of ``artifact`` starts with, as ``serving_config``
        accepted it: the inference worker gives the config of the scenario's newest serving request. The call reads
        no other config, and it does not change the config of what serves the scenario now (``apply_serving_config``).

        Return only when the engine is ready. A second call for a served artifact starts nothing. Only the inference
        owner calls it, one call at a time.

        The call deploys the artifact: it serves beside the scenario's active artifact until ``stop_serving``, and
        it takes one place of ``served_artifact_capacity``. That differs from ``artifact_model``, which names an
        artifact without a load and needs ``serves_any_artifact``. So a runtime with a capacity above 1 implements
        this method and can leave ``serves_any_artifact`` False: it serves deployed artifacts beside the active
        one, and it still evaluates no candidate. The default refuses, for a runtime with a capacity of 1.

        Raise ``ReefError`` when the runtime cannot deploy the artifact beside what it serves, as the default does
        and as a runtime does whose places all hold other artifacts. Raise ``ValueError`` when ``artifact`` is not
        one that this runtime can serve.
        """
        raise ReefError("this runtime serves only the artifact it has loaded, so it serves no artifact on request")

    @property
    def per_scenario_adapters(self) -> bool:
        """Whether the runtime serves each scenario its own adapter, which requests name per scenario."""
        return False

    @property
    def serves_scenario_models(self) -> bool:
        """Whether the runtime serves each scenario the model that the scenario names (``set_scenario_model``).

        False, the default, for a runtime that serves its own one model: the deployment then gives it no scenario
        whose weights are of another model.
        """
        return False

    def set_scenario_model(self, scenario: str, model: str | None) -> None:
        """Serve the weights of ``scenario`` with ``model``, the model that the scenario names, from its next
        activation on; None serves them with the runtime's own model (``model_path``).

        The inference worker calls it before each activation of a scenario with a weight component, with the
        scenario's ``ServeRequest.model``. A scenario's model never changes. The default serves its own model and
        ignores the call: only a runtime that ``serves_scenario_models`` gets a model other than None.
        """
        return

    @property
    def binds_per_scenario(self) -> bool:
        """Whether the runtime binds each scenario's weights separately, so that ``activate_checkpoint`` needs the
        scenario. True for a runtime that serves each scenario its own adapter (``per_scenario_adapters``), the
        default, and for one that serves each scenario's full weights in engines of their own."""
        return self.per_scenario_adapters

    @property
    def shared_by_training_scenarios(self) -> bool:
        """Whether several training scenarios can share this runtime, each served its own weights.

        A runtime that loads one model into its engines serves one training
        scenario: a second scenario's snapshot would replace the first one's
        weights.
        """
        return False

    # -- Adapters

    def serving_adapter_runtime_load_id(self, scenario: str) -> str | None:
        """The serving runtime load ID of ``scenario``'s resident adapter.

        ``None`` when the runtime does not serve per-scenario adapters or the
        scenario has published nothing yet (requests then sample the base).
        """
        return None

    def adapter_residency_status(self) -> Mapping[str, Any] | None:
        """What the runtime reports about the adapters that its engines hold now, for the status route; None, the
        default, when it reports nothing."""
        return None

    def dropped_scenarios(self) -> Mapping[str, int]:
        """Snapshot each scenario whose resident weights recovery permanently dropped, mapped to its drop generation.

        Each drop of a scenario records a monotonic generation so acknowledgements only clear the drop they observed.
        Empty by default, for runtimes that do not drop resident scenario weights during recovery.
        """
        return {}

    def acknowledge_dropped_scenarios(self, acknowledged: Mapping[str, int]) -> None:
        """Clear acknowledged scenarios whose recorded drop generation still matches ``acknowledged``.

        A scenario whose current generation differs stays recorded so a newer drop is preserved. The default does
        nothing.
        """
        return


class ArtifactServingConfigurer(ABC):
    """What an ``InferenceRuntime`` also implements when its engine fields depend on the artifact that it serves.

    Purpose: the same override can be valid for one artifact and invalid for another. The inference worker calls
    ``apply_artifact_serving_config`` in place of ``InferenceRuntime.apply_serving_config`` when it starts a
    scenario with a weight component. A scenario without one, and a runtime that is no
    ``ArtifactServingConfigurer``, keep ``apply_serving_config``.
    """

    @abstractmethod
    def apply_artifact_serving_config(
        self, scenario: str, artifact: Artifact, override: Mapping[str, JsonValue]
    ) -> None:
        """Accept the engine fields of ``override`` for ``artifact``, which ``scenario`` serves next.

        ``artifact`` is the weight component that the activation loads (``InferenceRuntime.activate_checkpoint``),
        and ``override`` is as in ``InferenceRuntime.apply_serving_config``. The worker calls it after
        ``set_scenario_model``, and before the start of any artifact beside it and the activation. When only the
        override changed, ``artifact`` is the one that serves already and no activation follows, so the runtime
        applies the fields now. For another artifact, check the fields against ``artifact`` and leave the engine
        that serves now as it is until the activation. A second call with the same values changes nothing.

        Raise ``ValueError`` for a value that ``artifact`` does not take. A raise fails the startup before it replaces
        an artifact that a route names, and no route changes. That holds too for a raise on a group of the engine
        groups whose checkpoint serves beside the active one.
        """


def apply_startup_config(
    runtime: InferenceRuntime, scenario: str, artifact: Artifact, override: Mapping[str, JsonValue]
) -> None:
    """Apply ``override`` to ``runtime`` before it activates ``artifact`` for ``scenario``: with the artifact when the
    runtime is an ``ArtifactServingConfigurer``, else by ``InferenceRuntime.apply_serving_config``."""
    if isinstance(runtime, ArtifactServingConfigurer):
        runtime.apply_artifact_serving_config(scenario, artifact, override)
    else:
        runtime.apply_serving_config(scenario, override)
