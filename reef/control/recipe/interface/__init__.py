"""The decision interface between control and a recipe (RFC #1861).

A recipe is control's algorithm. Control gives it the events of one scenario, in order; the recipe answers each
with decisions, and may read the scenario through control while it does. Control checks each decision before it
acts on it. Every event and decision has a JSON form, so a recipe in its own process sees the same interface as a
recipe in control's process.

- ``events``: ``RecipeEvent`` and its kinds: a record, time, the training mode, the start of the samples service, the served artifacts, a job's end, a made or evaluated
  artifact, a training request, the records that a commit consumed, a free job slot, the samples that the samples
  service made, a finished call, a client's command.
- ``decisions``: ``RecipeDecision`` and its kinds: samples of record sets, a named sample, skipped records, stale
  samples, a request for the samples service, the results, published tasks, documents and withdrawn samples of a generated-task stage, a job, an activation, a model call, a generation round, an evaluation, a training request, a run of the trajectory processor, the recipe's
  state, metrics.
- ``plan``: ``JobPlan``, the samples of a job by ID, with their groups and patches. Control writes the job's data.
- ``algorithm``: ``RecipeAlgorithm``, the recipe's side, ``RecipeFacts``, what control reads of it once,
  ``RecipeProgress``, what control reads after each event, and ``ControlQueries``, the reads that control answers.
"""

from reef.control.recipe.interface.algorithm import (
    ControlQueries,
    RecipeAlgorithm,
    RecipeFacts,
    RecipeProgress,
    SampleOrigin,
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
    decision_from_json,
)
from reef.control.recipe.interface.events import (
    ArtifactEvaluated,
    ArtifactMade,
    CallFinished,
    CommandGiven,
    JobEnded,
    JobSlotFree,
    RecipeEvent,
    RecordArrived,
    RecordsConsumed,
    SampleServiceStarted,
    SamplesMade,
    ServedChanged,
    TimePassed,
    TrainingModeChanged,
    TrainingRequested,
    event_from_json,
)
from reef.control.recipe.interface.plan import JobPlan, JobPlanEntry, SamplePatch

__all__ = [
    "Activate",
    "ArtifactEvaluated",
    "ArtifactMade",
    "CallFinished",
    "CallModel",
    "CommandGiven",
    "ControlQueries",
    "GenerateTasks",
    "JobEnded",
    "JobPlan",
    "JobPlanEntry",
    "JobSlotFree",
    "KeepInactive",
    "LogMetrics",
    "MakeNamedSample",
    "MakeSamples",
    "MarkStale",
    "ProcessTrajectories",
    "PutState",
    "RecipeAlgorithm",
    "RecipeDecision",
    "RecipeEvent",
    "RecipeFacts",
    "RecipeProgress",
    "RecordArrived",
    "RecordsConsumed",
    "RequestSamples",
    "RequestTraining",
    "SampleOrigin",
    "SamplePatch",
    "SampleServiceStarted",
    "SampleSet",
    "SampleSummary",
    "SamplesMade",
    "SaveTaskResults",
    "ServedChanged",
    "SkipRecords",
    "StartEvaluation",
    "StartJob",
    "StorePublishedTasks",
    "TimePassed",
    "TrainingModeChanged",
    "TrainingRequested",
    "WithdrawSamples",
    "WriteTaskDocuments",
    "decision_from_json",
    "event_from_json",
]
