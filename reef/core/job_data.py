"""Compatibility imports for the definitions in reef.protocol.training.job_data."""

from reef.protocol.training.job_data import (
    FILES_DIGEST_PATTERN,
    SAMPLE_KINDS,
    JobData,
    JobOutcome,
    Sample,
    SampleKind,
    TaskFiles,
    TaskSample,
    TrajectorySample,
    WrittenSamples,
    check_record_ids,
    sample_from_dict,
    sample_to_dict,
    trajectories,
    trajectory_groups,
)

__all__ = [
    "FILES_DIGEST_PATTERN",
    "SAMPLE_KINDS",
    "JobData",
    "JobOutcome",
    "Sample",
    "SampleKind",
    "TaskFiles",
    "TaskSample",
    "TrajectorySample",
    "WrittenSamples",
    "check_record_ids",
    "sample_from_dict",
    "sample_to_dict",
    "trajectories",
    "trajectory_groups",
]
