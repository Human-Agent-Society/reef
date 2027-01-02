"""A serving runtime: what answers the model calls of a scenario and serves its artifacts.

The inference service asks the deployment's ``InferenceRuntime`` to serve an artifact, and sends each model call
through an ``InferenceHandler`` to the engine that serves it. A deployment names a ``RuntimeFactory`` in
``inference.serving``. A runtime reads the context of its serving work with ``stopping``, ``redeploying`` and
``serving_evaluation``, and reports its progress with ``report_startup``. A serving worker of a deployment, or a
test of a runtime, gives that context with ``serving_work`` and ``reporting_startup``.
When control admits an artifact evaluation, ``InferenceRuntime.evaluation_serving_config`` selects the
settings to keep with the candidate. Override ``evaluation_model`` if the harness needs a model name that
depends on those settings. The default calls ``artifact_model``. Each rollout gives the saved settings to
both ``InferenceHandler.request_payload`` and ``InferenceArtifact.serving_config``, even if the scenario
changes while the evaluation waits.
A runtime whose engine fields depend on the artifact also implements ``ArtifactServingConfigurer``, which gets
the artifact with the scenario's settings before each activation.
An ``HttpInferenceHandler`` takes the headers of each call from an ``UpstreamRequestHeaders``, and starts each call
under an ``UpstreamCallPolicy`` when it has one.
A handler that knows the token IDs of a call puts them in the ``training`` object of its answer: ``tokens`` holds the
IDs of the prompt and then of the reply, and ``prompt_length`` the number of the prompt's. Reef records them and takes
the object out of the client's answer.

The base classes of this kind: ``InferenceRuntime``, ``RuntimeFactory``, ``InferenceHandler``,
``ArtifactServingConfigurer``, ``UpstreamRequestHeaders``, ``UpstreamCallPolicy``, ``StartupReporter``.
"""

from reef.artifact.artifact import (
    Artifact,
    ArtifactConflictError,
    ArtifactError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactRepository,
    ArtifactSourceError,
)
from reef.core.components import ComponentEntry, SnapshotComponents
from reef.core.config import ConfiguredFactory
from reef.core.errors import (
    INFERENCE_ABORT_ERROR,
    InternalError,
    RuntimeConfigError,
    UpstreamLimit,
    UpstreamStatusError,
)
from reef.core.evaluation.policy import PolicyModel
from reef.core.messages import DeclarativeMessage, Message
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import Plugin, PluginReference
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.trajectory.atif_calls import payload_provider
from reef.core.weight_layout import WeightFiles
from reef.core.work.harness import CONTEXT_WINDOW_ENV, MAX_OUTPUT_TOKENS_ENV
from reef.core.work.inference import StartupReport
from reef.inference.chat_streaming import sse_failure
from reef.inference.connections import ProviderConnections
from reef.inference.contracts import ArtifactServingConfigurer, InferenceHandler, InferenceRuntime
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.http import (
    ArtifactRequestHeaders,
    HttpInferenceHandler,
    InferenceProxyRuntime,
    ProviderRequestHeaders,
    UpstreamCallPolicy,
    UpstreamRequestHeaders,
    upstream_limit,
)
from reef.inference.registry import RuntimeFactory
from reef.inference.replicas import EngineReplica, EngineReplicaLoad, EngineReplicas, StartupStep, StartupSteps
from reef.inference.startup import (
    StartupFailedError,
    StartupReporter,
    StartupStoppedError,
    redeploying,
    report_startup,
    reporting_startup,
    serving_evaluation,
    serving_work,
    stopping,
)
from reef.inference.types import (
    REQUEST_SESSION_KEY,
    EngineState,
    InferenceAdmissionController,
    InferenceAdmissionHandle,
    InferenceArtifact,
    InferenceOwnerLostError,
    InferenceStream,
    RuntimeContractError,
    RuntimeEndpoint,
    RuntimeLoadId,
    RuntimeLoadMismatchError,
    converted_apis,
    new_runtime_load_id_incarnation,
)
from reef.protocol.headers import (
    ARTIFACT_HEADER,
    ATTEMPT_HEADER,
    BINDING_HEADER,
    CLIENT_RECORDS_CUT_HEADER,
    PARENT_HEADER,
    RECORD_HEADER,
    ROLLOUT_HEADER,
    SCENARIO_HEADER,
    SERVED_MODEL_HEADER,
    SESSION_KEY_HEADER,
    TAG_HEADER_PREFIX,
)

__all__ = [
    "ARTIFACT_HEADER",
    "ATTEMPT_HEADER",
    "BINDING_HEADER",
    "CLIENT_RECORDS_CUT_HEADER",
    "CONTEXT_WINDOW_ENV",
    "INFERENCE_ABORT_ERROR",
    "MAX_OUTPUT_TOKENS_ENV",
    "PARENT_HEADER",
    "RECORD_HEADER",
    "REQUEST_SESSION_KEY",
    "ROLLOUT_HEADER",
    "SCENARIO_HEADER",
    "SERVED_MODEL_HEADER",
    "SESSION_KEY_HEADER",
    "TAG_HEADER_PREFIX",
    "Artifact",
    "ArtifactConflictError",
    "ArtifactError",
    "ArtifactMaterializationError",
    "ArtifactNotFoundError",
    "ArtifactPublicationError",
    "ArtifactRepository",
    "ArtifactRequestHeaders",
    "ArtifactServingConfigurer",
    "ArtifactSourceError",
    "ComponentEntry",
    "ConfiguredFactory",
    "DeclarativeMessage",
    "EngineReplica",
    "EngineReplicaLoad",
    "EngineReplicas",
    "EngineState",
    "FixedEngineClients",
    "HttpInferenceHandler",
    "InferenceAdmissionController",
    "InferenceAdmissionHandle",
    "InferenceArtifact",
    "InferenceHandler",
    "InferenceOwnerLostError",
    "InferenceProxyRuntime",
    "InferenceRuntime",
    "InferenceStream",
    "InternalError",
    "Message",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PolicyModel",
    "ProviderConnections",
    "ProviderRequestHeaders",
    "RuntimeConfigError",
    "RuntimeContractError",
    "RuntimeEndpoint",
    "RuntimeFactory",
    "RuntimeLoadId",
    "RuntimeLoadMismatchError",
    "SGLangInferenceHandler",
    "ServedArtifact",
    "SnapshotComponents",
    "SnapshotRef",
    "StartupFailedError",
    "StartupReport",
    "StartupReporter",
    "StartupStep",
    "StartupSteps",
    "StartupStoppedError",
    "UpstreamCallPolicy",
    "UpstreamLimit",
    "UpstreamRequestHeaders",
    "UpstreamStatusError",
    "WeightFiles",
    "converted_apis",
    "new_runtime_load_id_incarnation",
    "payload_provider",
    "redeploying",
    "report_startup",
    "reporting_startup",
    "serving_evaluation",
    "serving_work",
    "sse_failure",
    "stopping",
    "upstream_limit",
]
