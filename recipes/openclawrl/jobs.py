"""Control: the data of one OpenClaw-RL job, the judged turns as they come, and the PRM record file.

When ``job_samples`` judged turns wait, control calls ``make_job_data`` with the samples of the next job. Each
turn stays its own sample: rewards pass through raw (upstream ``--n-samples-per-prompt 1``; no grouping, no
normalization). A deployment sets ``job_samples`` to Slime's ``--global-batch-size``, so a job is one optimizer
step. For each job the stage also adds one line to the PRM record file: what the judge answered since the job
before.
"""

from __future__ import annotations

import collections
import json
import logging
import pathlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, ClassVar, Self

from recipes.openclawrl.samples import OpenClawRLSamples
from reef.core.config import config_option
from reef.core.plugins import PluginConfigError
from reef.core.trajectories import source_record_id, trajectory_reward
from reef.samples import Record2Sample
from reef.samples.context import PipelineContext
from reef.train.sample2job import Sample2Job, Sample2JobSettings
from reef.train.types import JobData, Sample, TrajectorySample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenClawRLJobSettings(Sample2JobSettings):
    """The settings of ``OpenClawRLJobData``, which a deployment sets under ``recipe.jobs``: ``buffer_size``, the
    job size, and the PRM record file."""

    # Upstream's OPENCLAW_PRM_RECORD_FILE.
    prm_record_file: str = config_option(
        "", help="The file that gets one JSON line for each job: the judged population. Empty disables it."
    )


class OpenClawRLJobData(Sample2Job):
    """Judged turns into job data, and the PRM record file.

    Values: the fields of ``Sample2Job``; ``settings`` is an ``OpenClawRLJobSettings``. ``record_path`` is the
    path of the PRM record file, or None without one. ``openclawrl_judging`` is the judging of the scenario's
    ``OpenClawRLSamples``.
    Purpose: ``OpenClawRLRecipe.jobs`` names it. The stage has a constructor and a ``from_config`` of its own
    because it reads a live object: the PRM record file reports what the judging of the samples stage saw, so the
    stage needs the scenario's ``OpenClawRLSamples``.
    """

    settings_type: ClassVar[type[OpenClawRLJobSettings]] = OpenClawRLJobSettings

    def __init__(
        self, context: PipelineContext, settings: OpenClawRLJobSettings, record2sample: OpenClawRLSamples
    ) -> None:
        super().__init__(context, settings.buffer_size, settings.job_samples)
        self.settings = settings
        # What the judge actually saw goes to the PRM record file, one line
        # per job. Upstream persists this per turn; without it a job mean
        # is the only visible number. A file, not a log line: reef configures
        # no logging, so anything below WARNING is discarded.
        record_file = settings.prm_record_file.strip()
        self.record_path = pathlib.Path(record_file) if record_file else None
        self.openclawrl_judging = record2sample.openclawrl_judging

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        record2sample: Record2Sample,
        environ: Mapping[str, str],
    ) -> Self:
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if not isinstance(record2sample, OpenClawRLSamples):
            raise PluginConfigError(
                f"{cls.__name__} needs OpenClawRLSamples as record2sample, not {type(record2sample).__name__}"
            )
        return cls(context, settings, record2sample)

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        turns = tuple(sample for sample in samples if isinstance(sample, TrajectorySample))
        if len(turns) != len(samples):
            raise TypeError("OpenClaw-RL samples must be trajectories")
        # 1. One line of the PRM record file for the job.
        self.write_record_line(turns, data_id)
        # 2. The job's data: each judged turn as it came, as the one source record of its own sample.
        return JobData(
            data_id,
            tuple(replace(sample, source_agent_record_ids=(source_record_id(sample),)) for sample in turns),
        )

    def write_record_line(self, samples: tuple[TrajectorySample, ...], data_id: str) -> None:
        """Append this job's judged population to the PRM record file.

        One line per job: what the judges returned since the previous one,
        the reward mix that reached the trainer, and how correlation is doing
        overall. A job mean alone cannot distinguish "the judges disagree"
        from "the judges never ran", and neither can it show which next
        states are being judged.
        """
        record = {
            "data_id": data_id,
            "scenario": self.scenario,
            "samples": len(samples),
            "rewards": dict(sorted(collections.Counter(f"{trajectory_reward(s):+.0f}" for s in samples).items())),
            "judged": dict(sorted(self.openclawrl_judging.judged.items())),
            # Cumulative, unlike the per-job counters above: these answer
            # "is correlation working" for the run as a whole.
            "correlation": asdict(self.openclawrl_judging.index.stats),
        }
        self.openclawrl_judging.judged.clear()
        if self.record_path is None:
            return
        try:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            with self.record_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError:
            # Diagnostics must never take a training step down with them.
            logger.warning("openclawrl: could not append to %s", self.record_path, exc_info=True)


__all__ = ["OpenClawRLJobData", "OpenClawRLJobSettings"]
