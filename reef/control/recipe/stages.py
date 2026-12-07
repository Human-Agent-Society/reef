"""The stage classes of a weight-training recipe: its samples class and its jobs class, with their configs.

``PipelineSpec`` names a recipe's default classes, and ``PipelineSettings`` the classes and configs that a scenario
builds, after the deployment's ``pipeline`` section (``pipeline_section``) and a scenario's ``samples_config``. Control
builds a trainer's pipeline from them (``reef.control.trainers.pipeline.TrainingPipeline.of``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.samples import NoSamples, Samples
from reef.train.jobs import Jobs, NoJobData

logger = logging.getLogger(__name__)

#: The keys of the deployment's ``pipeline`` section, one for each stage: the recipe's samples class and its jobs
#: class.
PIPELINE_STAGES = ("samples", "jobs")
#: The older place of the staleness bound: a key of the samples class's config (``recipe.samples.max-artifact-lag``,
#: or a scenario's ``samples_config``). ``PipelineSettings.with_max_artifact_lag`` reads it as the bound.
OLDER_LAG_KEYS = ("max_artifact_lag", "max-artifact-lag")


@functools.cache
def warn_older_lag_key() -> None:
    """Log once in a process that a recipe still sets the staleness bound under its older key."""
    logger.warning("recipe.samples.max-artifact-lag moved to recipe.algorithm.max-artifact-lag; Reef reads it there")


def check_max_artifact_lag(value: object, setting: str) -> int:
    """``value`` as a staleness bound: a non-negative int, or a string of digits as a recipe file can give it.
    ``PluginConfigError`` names ``setting`` for any other value."""
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PluginConfigError(f"{setting} must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class PipelineSpec:
    """A recipe's default stage classes. A deployment's ``pipeline`` section can name others."""

    samples: type[Samples] = NoSamples
    jobs: type[Jobs] = NoJobData


@dataclass(frozen=True)
class PipelineSettings:
    """The two stages of a recipe's pipeline: each stage's class and its config.

    Values: ``samples`` names a ``Samples`` class and ``jobs`` a ``Jobs`` class, each
    with the config that the class parses. ``environ`` is the environment that the stages read.
    ``max_artifact_lag`` is a non-negative int or None (``WeightAlgorithm.max_artifact_lag``). The constructor
    refuses a reference to another class, and a samples config that sets the removed
    ``max_staleness``, with ``PluginConfigError``.

    It comes from the deployment's ``pipeline`` section over the recipe's
    ``PipelineSpec``. Each key of the section is ``{module, config}``; a key
    without ``module`` configures the recipe's own class, and a missing key
    builds it with no config. Reading the section imports and checks each
    class; a stage parses its config when a scenario builds it, in pipeline
    order.
    """

    samples: PluginReference
    jobs: PluginReference
    environ: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    #: How many artifacts a sample may lag behind the served one before it is stale; None judges no sample stale. The
    #: recipe gives it from its algorithm (``Recipe.stages``).
    max_artifact_lag: int | None = 0

    def __post_init__(self) -> None:
        Samples.referenced_class(self.samples)
        Jobs.referenced_class(self.jobs)
        lag = self.max_artifact_lag
        if lag is not None and (isinstance(lag, bool) or not isinstance(lag, int) or lag < 0):
            raise PluginConfigError(f"max_artifact_lag must be a non-negative int or None, got {lag!r}")
        if {"max_staleness", "max-staleness"} & set(self.samples.config):
            raise PluginConfigError(
                "recipe.samples.max_staleness was removed: the recipe's algorithm says how old a sample may be. "
                "Remove the key from the recipe file, or from a scenario's samples_config with "
                "POST /reef/scenarios/{scenario}/update, and set recipe.algorithm.max-artifact-lag."
            )

    @classmethod
    def from_setting(cls, value: object, *, spec: PipelineSpec, environ: Mapping[str, str]) -> PipelineSettings:
        """Read the ``pipeline`` section over ``spec``; ``None`` is the recipe's stages with no config."""
        section = pipeline_section(value)
        samples, jobs = section.get("samples"), section.get("jobs")
        return cls(
            samples=stage_reference(spec.samples, samples, "samples")
            or Samples.reference(samples, setting="pipeline.samples"),
            jobs=stage_reference(spec.jobs, jobs, "jobs") or Jobs.reference(jobs, setting="pipeline.jobs"),
            environ=dict(environ),
        )

    def with_samples_config(self, config: Mapping[str, Any]) -> PipelineSettings:
        """The same stages, with each key of ``config`` in place of that key of the samples class's config."""
        return replace(self, samples=replace(self.samples, config={**self.samples.config, **config}))

    def with_max_artifact_lag(self, bound: int | None) -> PipelineSettings:
        """The same stages with the staleness bound ``bound``. A samples config that still holds the bound under its
        older key (``OLDER_LAG_KEYS``) gives the bound instead, and loses the key, so the samples class does not
        parse it."""
        config = dict(self.samples.config)
        older = [config.pop(key) for key in OLDER_LAG_KEYS if key in config]
        if older:
            warn_older_lag_key()
            bound = check_max_artifact_lag(older[-1], "recipe.samples.max-artifact-lag")
        return replace(self, samples=replace(self.samples, config=config), max_artifact_lag=bound)


def pipeline_section(value: object) -> dict[str, Any]:
    """A copy of the ``pipeline`` section ``value``. ``None`` is an empty section.

    ``PluginConfigError``: the section is not a mapping, or it has a key that names no stage.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise PluginConfigError(f"pipeline must be a mapping with {', '.join(PIPELINE_STAGES)}")
    unknown = sorted(str(key) for key in value if key not in PIPELINE_STAGES)
    if unknown:
        raise PluginConfigError(
            f"pipeline has unknown key(s) {', '.join(unknown)}; expected {', '.join(PIPELINE_STAGES)}"
        )
    return dict(value)


def staleness_rule(stages: PipelineSettings) -> str:
    """The name of the staleness rule of a pipeline: a digest of its samples class, the class's config and the
    staleness bound, as canonical JSON. Two pipelines with one name judge the same samples alike."""
    stage_class = stages.samples.plugin_class
    text = json.dumps(
        {
            "class": f"{stage_class.__module__}:{stage_class.__qualname__}",
            "config": stages.samples.config,
            "max_artifact_lag": stages.max_artifact_lag,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def stage_reference(default: type[Plugin], value: object, stage: str) -> PluginReference | None:
    """The recipe's class for one stage of the ``pipeline`` section, absent or ``{config}``; None when it names a module."""
    if value is None:
        return PluginReference(default, {})
    if not isinstance(value, Mapping) or "module" in value:
        return None
    unknown = sorted(str(key) for key in value if key != "config")
    if unknown:
        raise PluginConfigError(
            f"pipeline.{stage} has unknown key(s) {', '.join(unknown)}; expected module and config"
        )
    config = value.get("config", {})
    if not isinstance(config, Mapping):
        raise PluginConfigError(f"pipeline.{stage}.config must be a mapping")
    return PluginReference(default, dict(config))
