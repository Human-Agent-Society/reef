"""The stages of a training pipeline for tests, by the names of their classes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.control.recipe.stages import PipelineSettings
from reef.core.plugins import PluginReference
from reef.samples.base import NoSamples, Samples
from reef.train.jobs.base import Jobs, NoJobData


@dataclass(frozen=True)
class StageClasses:
    """The samples class and the jobs class of a pipeline."""

    samples: type[Samples] = NoSamples
    jobs: type[Jobs] = NoJobData

    def settings(
        self,
        samples: Mapping[str, Any] | None = None,
        jobs: Mapping[str, Any] | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        max_artifact_lag: int | None = 0,
    ) -> PipelineSettings:
        """The settings of the two classes, with ``samples`` and ``jobs`` as their configs."""
        return PipelineSettings(
            PluginReference(self.samples, dict(samples or {})),
            PluginReference(self.jobs, dict(jobs or {})),
            environ=environ or {},
            max_artifact_lag=max_artifact_lag,
        )
