"""Samples, the data of one dataset job, which holds no sample.

Control calls ``DatasetJobData.make_job_data`` once for each training request (``POST /reef/train``), and
``job_parameters`` for the parameters that it submits with the job. The parameters name the ``dataset``. The
training service reads the dataset's prompts, and Slime rolls them out and trains them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.core.plugins import NoSettings
from reef.core.values import deep_merge
from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobData
from reef.samples.base import Samples
from reef.samples.context import PipelineContext
from reef.train.jobs.base import Jobs


class DatasetJobData(Jobs):
    """Make the job of a training request: no samples, and the recipe's parameters under the request's.

    The request's ``parameters`` name the job's ``dataset``, which the
    recipe's ``job_parameters`` can also set; the training component checks
    it. The stage runs in ``manual`` only and takes no samples.
    """

    supported_training_modes = frozenset({"manual"})
    reads_requests = True

    # The stage has a constructor and a ``from_config`` of its own, because it takes no settings: the default
    # ``from_config`` reads ``buffer_size`` and ``job_samples``, and this stage refuses each config key.
    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        samples: Samples,
        environ: Mapping[str, str],
    ) -> Self:
        NoSettings.parse(config, plugin_class=cls)
        return cls(context)

    def __init__(self, context: PipelineContext) -> None:
        # The trainer requires a job size; this stage makes a job per request, in manual only, so the
        # size never makes data ready (an empty buffer holds no sample).
        super().__init__(context, None, 1)

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, ())

    def job_parameters(self, data: JobData, evaluation_tasks: tuple[str, ...]) -> Mapping[str, Any]:
        """The recipe's parameters, which every kind shares, with the request's ``parameters`` merged in."""
        defaults = self.context.job_parameters.get("trajectory") or {}
        overrides = {} if data.request is None else data.request.parameters
        return deep_merge(defaults, overrides)
