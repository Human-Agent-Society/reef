"""The names of ``reef.samples`` for code outside Reef that implements a samples class or a task generator.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.samples.base import NoSamples, ReadyUnit, SampleRequests, Samples, SampleStage, SetResult
from reef.samples.context import PipelineContext, RecordReader
from reef.samples.distill import DemonstrationSamples, StudentSequenceSamples
from reef.samples.generated_tasks.generator import (
    FailedTask,
    GeneratedTaskResult,
    GeneratorState,
    HeldOutTask,
    RejectedTask,
    RolledOutTask,
    TaskGenerator,
    TaskValidationResult,
)
from reef.samples.generated_tasks.samples import GeneratedTaskSamples, GenerationSettings
from reef.samples.generator.harbor import OracleUnavailableError, oracle_check
from reef.samples.generator.inputs import record_document
from reef.samples.generator.terminus import VerifiedTerminus2
from reef.samples.grid import GridSamples
from reef.samples.reports import ReportContext, ReportSamples, SkippedReport, report_score
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.samples.sets import RecordSet, RecordSetUnit
from reef.samples.sft import SFTSamples
from reef.samples.staleness import ServedArtifacts
from reef.samples.traces import FinishedRunSamples, InferenceSamples

__all__ = [
    "DemonstrationSamples",
    "FailedTask",
    "FinishedRunSamples",
    "GeneratedTaskResult",
    "GeneratedTaskSamples",
    "GenerationSettings",
    "GeneratorState",
    "GridSamples",
    "HeldOutTask",
    "InferenceSamples",
    "NoSamples",
    "OracleUnavailableError",
    "PipelineContext",
    "ReadyUnit",
    "RecordReader",
    "RecordSet",
    "RecordSetUnit",
    "RejectedTask",
    "ReportContext",
    "ReportSamples",
    "RolledOutTask",
    "SFTSamples",
    "SampleRequests",
    "SampleStage",
    "Samples",
    "ScoredRolloutSamples",
    "ServedArtifacts",
    "SetResult",
    "SkippedReport",
    "StudentSequenceSamples",
    "TaskGenerator",
    "TaskValidationResult",
    "VerifiedTerminus2",
    "oracle_check",
    "record_document",
    "report_score",
]
