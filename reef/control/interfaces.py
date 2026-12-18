"""The names of ``reef.control`` for code outside Reef that hosts Control or extends its operations.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.control.candidates import ScenarioCandidates
from reef.control.dispatcher import Dispatcher
from reef.control.ingest import resolve_selection
from reef.control.operations.data import KINDS, MAX_ITEMS_PER_CREATE, DataAccess, DataStoreUnavailableError
from reef.control.operations.data_transfer import (
    ArchiveWriter,
    ArchiveWriters,
    FileWriter,
    S3Writer,
    start_transfer,
    transfer_json,
)
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.evaluation_results import EvaluationResults, rollout_work, template_work
from reef.control.operations.recipe_calls import TrajectoryProcessor
from reef.control.operations.scenario_files import artifact_directory
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.directed import Directed
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.history import action_json
from reef.control.recipe.host import (
    FRAME_TIMEOUT_SECONDS,
    HostedSampleWorkers,
    ProcessHost,
    RecipeChannel,
    RecipeConnection,
    RecipeFailedError,
    RecipeHost,
    RecipeHostError,
    SocketConnection,
    recipe_host,
)
from reef.control.recipe.interface.algorithm import (
    ControlQueries,
    RecipeAlgorithm,
    RecipeFacts,
    RecipeProgress,
    SampleSummary,
)
from reef.control.recipe.interface.decisions import (
    Activate,
    CallModel,
    GenerateTasks,
    KeepInactive,
    LogMetrics,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    ProcessTrajectories,
    PutState,
    RecipeDecision,
    RequestSamples,
    RequestTraining,
    SampleSet,
    SaveTaskResults,
    SkipRecords,
    StartEvaluation,
    StartJob,
    StorePublishedTasks,
    WithdrawSamples,
    WriteTaskDocuments,
)
from reef.control.recipe.interface.events import RecipeEvent
from reef.control.recipe.program import Sequence, advance
from reef.control.recipe.registry import recipe_class_for
from reef.control.recipe.research import AutoResearcher, TrainAndScore
from reef.control.recipe.rounds import Rounds
from reef.control.recipe.runs import RunSettings
from reef.control.recipe.sources import (
    MAX_SOURCE_BYTES,
    RecipeSourceError,
    RecipeSourceNotFoundError,
    RecipeSources,
    check_source,
    check_source_digest,
    recipe_sources,
    source_digest,
)
from reef.control.recipe.stages import NamedStage, PipelineSettings, PipelineSpec
from reef.control.scenario.admission import LoadAdmission, LoadedScenario, ScenarioAdmission, ScenarioLimits
from reef.control.scenario.live_objects import close_runtimes, names_no_model, root_model
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.workers.scenario_deletes import AnswerPendingError, DeletedScenarioFollower

__all__ = [
    "FRAME_TIMEOUT_SECONDS",
    "KINDS",
    "MAX_ITEMS_PER_CREATE",
    "MAX_SOURCE_BYTES",
    "Activate",
    "AnswerPendingError",
    "ArchiveWriter",
    "ArchiveWriters",
    "AutoResearcher",
    "CallModel",
    "CompositeRecipe",
    "ControlQueries",
    "DataAccess",
    "DataStoreUnavailableError",
    "DeletedScenarioFollower",
    "Directed",
    "Dispatcher",
    "EvaluationReads",
    "EvaluationResults",
    "FileWriter",
    "GenerateTasks",
    "HarnessEvolutionRecipe",
    "HostedSampleWorkers",
    "KeepInactive",
    "LoadAdmission",
    "LoadedScenario",
    "LogMetrics",
    "MakeNamedSample",
    "MakeSamples",
    "MarkStale",
    "NamedStage",
    "PipelineSettings",
    "PipelineSpec",
    "ProcessHost",
    "ProcessTrajectories",
    "PutState",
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
    "RequestSamples",
    "RequestTraining",
    "Rounds",
    "RunSettings",
    "S3Writer",
    "SampleSet",
    "SampleSummary",
    "SaveTaskResults",
    "ScenarioAdmission",
    "ScenarioCandidates",
    "ScenarioLimits",
    "Sequence",
    "SkipRecords",
    "SocketConnection",
    "StartEvaluation",
    "StartJob",
    "StorePublishedTasks",
    "TrainAndScore",
    "TrainingPipeline",
    "TrajectoryProcessor",
    "WeightTrainingRecipe",
    "WithdrawSamples",
    "WriteTaskDocuments",
    "action_json",
    "advance",
    "artifact_directory",
    "check_source",
    "check_source_digest",
    "close_runtimes",
    "names_no_model",
    "recipe_class_for",
    "recipe_host",
    "recipe_sources",
    "resolve_selection",
    "rollout_work",
    "root_model",
    "source_digest",
    "start_transfer",
    "template_work",
    "transfer_json",
]
