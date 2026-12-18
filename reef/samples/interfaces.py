"""The names of ``reef.samples`` for code outside Reef that implements a samples class or a task generator.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.samples.context import PipelineContext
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
from reef.samples.generator.harbor import OracleUnavailableError, oracle_check
from reef.samples.generator.inputs import record_document
from reef.samples.reports import ReportContext, SkippedReport, report_score
from reef.samples.sft import SFTSamples

__all__ = [
    "FailedTask",
    "GeneratedTaskResult",
    "GeneratorState",
    "HeldOutTask",
    "OracleUnavailableError",
    "PipelineContext",
    "RejectedTask",
    "ReportContext",
    "RolledOutTask",
    "SFTSamples",
    "SkippedReport",
    "TaskGenerator",
    "TaskValidationResult",
    "oracle_check",
    "record_document",
    "report_score",
]
