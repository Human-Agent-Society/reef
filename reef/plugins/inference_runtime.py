"""A serving runtime: what answers the model calls of a scenario and serves its artifacts.

The inference service asks the deployment's ``InferenceRuntime`` to serve an artifact, and sends each model call
through an ``InferenceHandler`` to the engine that serves it. A deployment names a ``RuntimeFactory`` in
``inference.serving``. A runtime reads the context of its serving work with ``stopping``, ``redeploying`` and
``serving_evaluation``, and reports its progress with ``report_startup``. A serving worker of a deployment, or a
test of a runtime, gives that context with ``serving_work`` and ``reporting_startup``.

The base classes of this kind: ``InferenceRuntime``, ``RuntimeFactory``, ``InferenceHandler``,
``RequestHeadersFactory``, ``EngineClients``, ``InferenceEngine``, ``AdapterEngine``, ``InferenceBackend``,
``StartupReporter``.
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
from reef.core.messages import Message
from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.trajectory.payloads import payload_provider
from reef.core.weight_layout import WeightFiles
from reef.core.work.harness import CONTEXT_WINDOW_ENV, MAX_OUTPUT_TOKENS_ENV
from reef.core.work.inference import StartupReport
from reef.inference.api.streaming import sse_failure
from reef.inference.contracts import (
    REQUEST_SESSION_KEY,
    AdapterEngine,
    EngineClients,
    EngineReplica,
    EngineReplicaLoad,
    EngineReplicas,
    EngineState,
    FixedEngineClients,
    InferenceAdmissionController,
    InferenceAdmissionHandle,
    InferenceArtifact,
    InferenceBackend,
    InferenceEngine,
    InferenceHandler,
    InferenceOwnerLostError,
    InferenceRuntime,
    InferenceStream,
    ProviderConnections,
    RuntimeContractError,
    RuntimeLoadId,
    RuntimeLoadMismatchError,
    StartupStep,
    StartupSteps,
    new_runtime_load_id_incarnation,
)
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.http import (
    ArtifactRequestHeaders,
    HttpInferenceHandler,
    InferenceProxyRuntime,
    ProviderRequestHeaders,
    RequestHeadersFactory,
    upstream_limit,
)
from reef.inference.registry import RuntimeFactory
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

__all__ = [
    "CONTEXT_WINDOW_ENV",
    "INFERENCE_ABORT_ERROR",
    "MAX_OUTPUT_TOKENS_ENV",
    "REQUEST_SESSION_KEY",
    "AdapterEngine",
    "Artifact",
    "ArtifactConflictError",
    "ArtifactError",
    "ArtifactMaterializationError",
    "ArtifactNotFoundError",
    "ArtifactPublicationError",
    "ArtifactRepository",
    "ArtifactRequestHeaders",
    "ArtifactSourceError",
    "ComponentEntry",
    "ConfiguredFactory",
    "EngineClients",
    "EngineReplica",
    "EngineReplicaLoad",
    "EngineReplicas",
    "EngineState",
    "FixedEngineClients",
    "HttpInferenceHandler",
    "InferenceAdmissionController",
    "InferenceAdmissionHandle",
    "InferenceArtifact",
    "InferenceBackend",
    "InferenceEngine",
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
    "RequestHeadersFactory",
    "RuntimeConfigError",
    "RuntimeContractError",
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
    "UpstreamLimit",
    "UpstreamStatusError",
    "WeightFiles",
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
