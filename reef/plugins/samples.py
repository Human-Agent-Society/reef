"""A samples class and a jobs class: how the records of a scenario become samples, and samples become jobs.

A recipe's pipeline gives the records of a scenario to a ``Samples`` class, which makes the samples of each record set,
and to a ``Jobs`` class, which cuts the samples into jobs. A recipe file names both in its ``pipeline`` section. Most
recipes subclass a built-in class of this module.

The base classes of this kind: ``Samples``, ``SampleStage``, ``RecordSet``, ``RecordSetUnit``, ``RecordReader``,
``SampleRequests``, ``Jobs``.
"""

from reef.control.recipe.base import WeightTrainingRecipe
from reef.core.config import Settings
from reef.core.plugins import Plugin, PluginConfigError, PluginReference, PluginSettings
from reef.core.reports.grid_rollout import GridRolloutReport
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.reports.tttd import TTTDGroupedRolloutReport
from reef.core.trajectory.index import RecordLink
from reef.observability.base import ExperimentLogger
from reef.samples.base import NoSamples, ReadyUnit, SampleRequests, Samples, SampleStage, SetResult
from reef.samples.context import PipelineContext, RecordReader
from reef.samples.distill import DemonstrationSamples, StudentSequenceSamples
from reef.samples.generated_tasks.samples import GeneratedTaskSamples
from reef.samples.generator.inputs import record_document
from reef.samples.grid import GridSamples
from reef.samples.reports import ReportContext, ReportSamples, SkippedReport, report_score
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.samples.sets import RecordSet, RecordSetUnit
from reef.samples.sft import SFTSamples
from reef.samples.traces import FinishedRunSamples, InferenceSamples
from reef.samples.tttd import TTTDSamples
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
from reef.storage.scenario.samples import ListedSample, SampleListing
from reef.train.jobs.base import Jobs, JobsSettings, NoJobData
from reef.train.jobs.dataset import DatasetJobData
from reef.train.jobs.distill import DistillJobData
from reef.train.jobs.generated_tasks import GeneratedTaskJobData
from reef.train.jobs.grid import SiblingDemonstrationJobData
from reef.train.jobs.sft import SFTJobData
from reef.train.jobs.traces import TrainTaskJobData
from reef.train.jobs.tttd import TTTDJobData

__all__ = [
    "DatasetJobData",
    "DemonstrationSamples",
    "DistillJobData",
    "ExperimentLogger",
    "FinishedRunSamples",
    "GeneratedTaskJobData",
    "GeneratedTaskSamples",
    "GenerationState",
    "GridRolloutReport",
    "GridSamples",
    "InferenceSamples",
    "Jobs",
    "JobsSettings",
    "ListedSample",
    "NoJobData",
    "NoSamples",
    "PipelineContext",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PluginSettings",
    "ReadyUnit",
    "RecordLink",
    "RecordReader",
    "RecordSet",
    "RecordSetUnit",
    "ReportContext",
    "ReportSamples",
    "SFTJobData",
    "SFTSamples",
    "SampleListing",
    "SampleRequests",
    "SampleStage",
    "Samples",
    "ScoredRolloutReport",
    "ScoredRolloutSamples",
    "SetResult",
    "Settings",
    "SiblingDemonstrationJobData",
    "SkippedReport",
    "StoredTask",
    "StudentSequenceSamples",
    "TTTDGroupedRolloutReport",
    "TTTDJobData",
    "TTTDSamples",
    "TaskCandidate",
    "TaskConflictError",
    "TaskFilesNotFoundError",
    "TaskReads",
    "TaskStoreError",
    "TaskStoreReads",
    "TeacherContextReport",
    "TrainTaskJobData",
    "WeightTrainingRecipe",
    "record_document",
    "report_score",
]
