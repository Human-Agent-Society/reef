"""Samples, the data of one SFT job: its samples as they come.

Control calls ``SFTJobData.make_job_data`` with the samples of the next job, and submits the data to the training
service. A job holds the samples that ``SFTSamples`` makes of reports and of uploaded ATIF trajectories, or
imported train tasks.
"""

from __future__ import annotations

from reef.train.jobs.distill import DistillJobData


class SFTJobData(DistillJobData):
    """``DistillJobData`` that also takes uploaded ATIF trajectories, which the training component renders, and
    imported train tasks, which train only for a request that gives their job's parameters."""

    accepts_trajectories = True
    accepts_imported_tasks = True


__all__ = ["SFTJobData"]
