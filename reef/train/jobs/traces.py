"""Job data of harness evolution: trace samples as they come, and offline runs of the imported train tasks.

``TraceJobData`` puts the trace samples of the next job into one job's data.
``TrainTaskJobData`` also trains the scenario's imported train tasks: they
are samples of the next job, and the harness backend rolls a job's tasks out on the
head tree as the step's material. That is offline harness evolution: a step
needs no traffic, so uploaded train tasks start a run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from reef.core.config import config_option
from reef.core.training_request import request_parameter
from reef.protocol.records import RequestType
from reef.protocol.training.job_data import JobData
from reef.samples.base import Samples
from reef.samples.context import PipelineContext
from reef.train.jobs.base import JobsSettings, request_over_recipe
from reef.train.jobs.distill import DistillJobData


@dataclass(frozen=True)
class TraceJobDataSettings(JobsSettings):
    """The config of a harness stage: ``JobsSettings``, and whether each job names the eval split."""

    evaluation_split: bool = config_option(
        False,
        help=(
            "Whether each job names the task paths of the scenario's eval split, which a harness step evaluates on. "
            "A harness recipe sets it from evolution.evaluation.imported_tasks."
        ),
    )


class TraceJobData(DistillJobData):
    """Put trace samples into job data unmodified; the backends consume them without more processing.

    Values: as ``DistillJobData``, except that ``job_samples`` defaults to 1,
    so each trace starts a step unless the recipe file sets
    ``recipe.jobs.job-samples``.
    In ``manual`` a queued request takes the samples that it names,
    possibly none, so the method reads the request beside them. Uploaded ATIF trajectories are trace samples too
    (``accepts_trajectories``): a step reads each one as a client's trace.

    ``job_parameters(data, evaluation_tasks)`` is the stage's parameters (``Jobs.job_parameters``); data with no sample, such as a
    request's, takes the recipe's parameters of trajectory jobs, since a harness recipe gives every kind the same
    (``HarnessEvolutionRecipe.parameters_by_kind``), with the request's parameters over them (``request_over_recipe``). It adds what a harness step reads beside its data:
    ``request``, the job's training request (``request_parameter``), or None; and, with ``evaluation_split``,
    ``evaluation_tasks``, the task paths of the eval split of the scenario's imported tasks in arrival order, which
    the step evaluates on instead of its configured tasks. Control reads those paths and passes them
    (``reads_evaluation_tasks``); the class reads no store.
    """

    reads_requests = True
    # An uploaded ATIF trajectory is a traffic trace, as a reported run is (``write_traffic_trace``).
    accepts_trajectories = True
    required_request_types = frozenset(RequestType)
    settings_type = TraceJobDataSettings
    settings: TraceJobDataSettings

    def __init__(
        self,
        context: PipelineContext,
        buffer_size: int | None,
        job_samples: int | None,
        *,
        max_job_samples: int | None = None,
        evaluation_split: bool = False,
    ) -> None:
        super().__init__(
            context, buffer_size, 1 if job_samples is None else job_samples, max_job_samples=max_job_samples
        )
        self.reads_evaluation_tasks = evaluation_split

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        samples: Samples,
        environ: Mapping[str, str],
    ) -> Self:
        settings = TraceJobDataSettings.parse(config, plugin_class=cls)
        stage = cls(context, settings.buffer_size, settings.job_samples, evaluation_split=settings.evaluation_split)
        stage.settings = settings
        return stage

    def job_parameters(self, data: JobData, evaluation_tasks: tuple[str, ...]) -> Mapping[str, Any]:
        if data.sample_kind is not None:
            merged = super().job_parameters(data, evaluation_tasks)
        else:
            # A request's parameters go over the recipe's, as they do for data with samples.
            overrides = {} if data.request is None else data.request.parameters
            merged = request_over_recipe(self.context.job_parameters.get("trajectory", {}), overrides)
        parameters = {**merged, "request": None if data.request is None else request_parameter(data.request)}
        if self.reads_evaluation_tasks:
            parameters["evaluation_tasks"] = list(evaluation_tasks)
        return parameters


class TrainTaskJobData(TraceJobData):
    """``TraceJobData`` that also trains the scenario's imported train tasks: offline harness evolution.

    Values: as ``TraceJobData``, and the stage accepts imported tasks
    (``accepts_imported_tasks``). Each imported ``train`` task is a buffer
    sample, in upload order. One job's data holds samples of one kind, so a
    step either reads traces or rolls out train tasks; ``job_samples`` and
    ``buffer_size`` set how many tasks one step rolls out. The scenario's training
    state counts how many jobs held each task, and ``auto`` trains a task once.
    Purpose: a deployment names the class in ``pipeline.jobs`` for an
    offline run. The harness backend rolls a job's tasks out on the head tree
    before the method runs, and the method reads the runs as traces.
    """

    accepts_imported_tasks = True


__all__ = ["TraceJobData", "TraceJobDataSettings", "TrainTaskJobData"]
