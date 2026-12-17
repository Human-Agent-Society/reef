"""Compatibility imports for the training messages now defined in reef.core.work.jobs."""

from reef.core.work import jobs
from reef.core.work.jobs import (
    ArchiveCheckPayload,
    ArtifactCheckPayload,
    CheckPayload,
    CheckResult,
    JobCheckPayload,
    JobPayload,
    JobRequestSummary,
    JobResult,
    StoredCheckpoint,
    TrainingCheck,
)

check_tag = jobs.check_tag
read_source_counts = jobs.read_source_counts

__all__ = [
    "ArchiveCheckPayload",
    "ArtifactCheckPayload",
    "CheckPayload",
    "CheckResult",
    "JobCheckPayload",
    "JobPayload",
    "JobRequestSummary",
    "JobResult",
    "StoredCheckpoint",
    "TrainingCheck",
]
