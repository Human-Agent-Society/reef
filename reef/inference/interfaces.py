"""The names of ``reef.inference`` for code outside Reef that implements a serving runtime.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.inference.contracts import (
    REQUEST_SESSION_KEY,
    EngineReplica,
    EngineReplicaLoad,
    EngineReplicas,
    EngineState,
    InferenceArtifact,
    InferenceHandler,
    InferenceOwnerLostError,
    InferenceRuntime,
    InferenceStream,
    ProviderConnections,
    RuntimeLoadId,
    StartupStep,
    StartupSteps,
    new_runtime_load_id_incarnation,
)
from reef.inference.http import (
    ArtifactRequestHeaders,
    HttpInferenceHandler,
    InferenceProxyRuntime,
    ProviderRequestHeaders,
    RequestHeadersFactory,
)
from reef.inference.registry import RuntimeFactory
from reef.inference.startup import (
    StartupFailedError,
    StartupStoppedError,
    redeploying,
    report_startup,
    serving_evaluation,
    stopping,
)

__all__ = [
    "REQUEST_SESSION_KEY",
    "ArtifactRequestHeaders",
    "EngineReplica",
    "EngineReplicaLoad",
    "EngineReplicas",
    "EngineState",
    "HttpInferenceHandler",
    "InferenceArtifact",
    "InferenceHandler",
    "InferenceOwnerLostError",
    "InferenceProxyRuntime",
    "InferenceRuntime",
    "InferenceStream",
    "ProviderConnections",
    "ProviderRequestHeaders",
    "RequestHeadersFactory",
    "RuntimeFactory",
    "RuntimeLoadId",
    "StartupFailedError",
    "StartupStep",
    "StartupSteps",
    "StartupStoppedError",
    "new_runtime_load_id_incarnation",
    "redeploying",
    "report_startup",
    "serving_evaluation",
    "stopping",
]
