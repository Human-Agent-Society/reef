"""The data of one GEPA job: one minibatch of reported runs."""

from __future__ import annotations

from reef.core.plugins import PluginConfigError
from reef.samples.context import PipelineContext
from reef.train.sample2job.traces import TraceJobData


class MinibatchJobData(TraceJobData):
    """One job is one GEPA minibatch: the next ``job_samples`` reported runs of the served tree.

    Values: as ``TraceJobData``, with two more conditions. ``job_samples`` is set: it is the method's
    ``minibatch_size``, which ``GEPARecipe.stages`` gives, so the stage has no default of 1. ``buffer_size`` is
    ``job_samples``, so an automatic job never takes a run that the minibatch does not hold. The constructor
    refuses other values with ``PluginConfigError``.
    Purpose: ``GEPARecipe.jobs`` names it. In ``auto``, control starts a job when ``job_samples`` runs wait, and the
    job holds exactly those runs: ``GEPA.run`` reads them as the served parent's minibatch. A training request
    names its own runs (``manual``, or a request in ``auto``), possibly more or fewer; ``GEPA.run`` then takes the
    first ``minibatch_size`` of them.
    """

    def __init__(
        self,
        context: PipelineContext,
        buffer_size: int | None,
        job_samples: int | None,
        *,
        max_job_samples: int | None = None,
        evaluation_split: bool = False,
    ) -> None:
        if job_samples is None:
            raise PluginConfigError(
                "MinibatchJobData needs job_samples, the size of GEPA's minibatch: GEPARecipe sets it from "
                "evolution.method.config.minibatch_size"
            )
        if buffer_size is not None and buffer_size != job_samples:
            raise PluginConfigError(
                f"MinibatchJobData buffer_size {buffer_size} is not job_samples {job_samples}: one job of GEPA is "
                "one minibatch. Remove recipe.jobs.buffer-size"
            )
        super().__init__(
            context, job_samples, job_samples, max_job_samples=max_job_samples, evaluation_split=evaluation_split
        )


__all__ = ["MinibatchJobData"]
