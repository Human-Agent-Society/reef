"""The stages of a recipe class for tests. This helper ends with the recipe classes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reef.control.recipe.stages import PipelineSettings, PipelineSpec


def job_sized_stages(
    spec: PipelineSpec, section: Mapping[str, Any] | None = None, *, job_samples: int = 1
) -> PipelineSettings:
    """The stages of ``spec`` configured by a deployment ``pipeline`` section, with ``job_samples`` set.

    A weight recipe needs ``pipeline.jobs.config.job_samples``; a ``job_samples`` in ``section`` wins.
    """
    stages = {key: dict(value) for key, value in (section or {}).items()}
    jobs = stages.setdefault("jobs", {})
    jobs["config"] = {"job_samples": job_samples, **jobs.get("config", {})}
    return PipelineSettings.from_setting(stages, spec=spec, environ={})
