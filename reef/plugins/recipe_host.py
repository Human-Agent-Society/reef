"""The recipe directories of a deployment: where Reef keeps each one that a client uploads.

``RecipeSources`` keeps the source of each uploaded recipe directory by its digest, and a recipe run names that digest.
The deployment setting ``reef.recipe-sources`` names the class. The built-in ``DirectorySources`` keeps the sources as
files of a directory.

The other classes run recipe classes. Control gives each event of a scenario (``RecipeEvent``) to its recipe
(``RecipeAlgorithm``) and carries out the decisions (``RecipeDecision``) that the recipe returns; the recipe reads the
scenario through ``ControlQueries``. A ``RecipeHost`` says where each recipe runs: in control's process, in a child
process, or, for a ``ProcessHost`` of a deployment, in a process that the deployment starts and reaches through a
``RecipeConnection``.

The base classes of this kind: ``RecipeAlgorithm``, ``RecipeHost``, ``ProcessHost``, ``RecipeConnection``,
``RecipeSources``.
"""

from reef.control.recipe.channel import (
    FRAME_TIMEOUT_SECONDS,
    RecipeChannel,
    RecipeConnection,
    RecipeFailedError,
    RecipeHostError,
    SocketConnection,
)
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.host import ProcessHost, RecipeHost
from reef.control.recipe.interface.algorithm import (
    ControlQueries,
    RecipeAlgorithm,
    RecipeFacts,
    RecipeProgress,
    SampleSummary,
)
from reef.control.recipe.interface.decisions import (
    CallModel,
    GenerateTasks,
    LogMetrics,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    ProcessTrajectories,
    PutState,
    RecipeDecision,
    RequestSamples,
    RequestTraining,
    SaveTaskResults,
    SkipRecords,
    StartEvaluation,
    StartJob,
    StorePublishedTasks,
    WithdrawSamples,
    WriteTaskDocuments,
)
from reef.control.recipe.interface.events import RecipeEvent
from reef.control.recipe.sources import (
    MAX_SOURCE_BYTES,
    DirectorySources,
    RecipeSourceError,
    RecipeSourceNotFoundError,
    RecipeSources,
    check_source,
    check_source_digest,
    source_digest,
)
from reef.control.recipe.stages import NamedStage, PipelineSettings, PipelineSpec
from reef.core.activation import Activate, KeepInactive
from reef.core.config import Settings
from reef.core.plugins import Plugin, PluginConfigError, PluginReference, PluginSettings
from reef.core.trajectory.index import RecordLink
from reef.observability.base import ExperimentLogger
from reef.samples.base import ReadyUnit, SampleRequests, Samples, SampleStage, SetResult
from reef.samples.context import PipelineContext, RecordReader
from reef.samples.generated_tasks.settings import GenerationSettings
from reef.samples.sets import RecordSet, RecordSetUnit
from reef.samples.staleness import ServedArtifacts
from reef.storage.data.tasks import (
    GenerationState,
    StoredTask,
    TaskCandidate,
    TaskConflictError,
    TaskFilesNotFoundError,
    TaskReads,
    TaskStoreError,
    TaskStoreReads,
)
from reef.storage.scenario.data_service import (
    DataServiceCredentials,
    DataServiceReads,
    ServiceSampleListing,
    ServiceTaskReads,
    ServiceTaskStoreReads,
)
from reef.storage.scenario.samples import ListedSample, SampleListing
from reef.train.jobs.base import Jobs, JobsSettings

__all__ = [
    "FRAME_TIMEOUT_SECONDS",
    "MAX_SOURCE_BYTES",
    "Activate",
    "CallModel",
    "CompositeRecipe",
    "ControlQueries",
    "DataServiceCredentials",
    "DataServiceReads",
    "DirectorySources",
    "ExperimentLogger",
    "GenerateTasks",
    "GenerationSettings",
    "GenerationState",
    "HarnessEvolutionRecipe",
    "Jobs",
    "JobsSettings",
    "KeepInactive",
    "ListedSample",
    "LogMetrics",
    "MakeNamedSample",
    "MakeSamples",
    "MarkStale",
    "NamedStage",
    "PipelineContext",
    "PipelineSettings",
    "PipelineSpec",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PluginSettings",
    "ProcessHost",
    "ProcessTrajectories",
    "PutState",
    "ReadyUnit",
    "RecipeAlgorithm",
    "RecipeChannel",
    "RecipeConnection",
    "RecipeDecision",
    "RecipeEvent",
    "RecipeFacts",
    "RecipeFailedError",
    "RecipeHost",
    "RecipeHostError",
    "RecipeProgress",
    "RecipeSourceError",
    "RecipeSourceNotFoundError",
    "RecipeSources",
    "RecordLink",
    "RecordReader",
    "RecordSet",
    "RecordSetUnit",
    "RequestSamples",
    "RequestTraining",
    "SampleListing",
    "SampleRequests",
    "SampleStage",
    "SampleSummary",
    "Samples",
    "SaveTaskResults",
    "ServedArtifacts",
    "ServiceSampleListing",
    "ServiceTaskReads",
    "ServiceTaskStoreReads",
    "SetResult",
    "Settings",
    "SkipRecords",
    "SocketConnection",
    "StartEvaluation",
    "StartJob",
    "StorePublishedTasks",
    "StoredTask",
    "TaskCandidate",
    "TaskConflictError",
    "TaskFilesNotFoundError",
    "TaskReads",
    "TaskStoreError",
    "TaskStoreReads",
    "WithdrawSamples",
    "WriteTaskDocuments",
    "check_source",
    "check_source_digest",
    "source_digest",
]
