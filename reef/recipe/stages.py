"""The stage classes of a weight-training recipe: its samples class and its jobs class, with their configs.

``PipelineSpec`` names a recipe's default classes, and ``PipelineSettings`` the classes and configs that a scenario
builds, after the deployment's ``pipeline`` section (``pipeline_section``) and a scenario's ``samples_config``. Control
builds a trainer's pipeline from them (``reef.control.trainers.pipeline.TrainingPipeline.of``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.samples import NoSamples, Samples
from reef.train.sample2job import Jobs, NoJobData

#: The keys of the deployment's ``pipeline`` section, one for each stage: the recipe's samples class and its jobs
#: class.
PIPELINE_STAGES = ("samples", "jobs")
#: The older key of each stage, which a deployment file may still write.
OLDER_PIPELINE_STAGES: Mapping[str, str] = {"record2sample": "samples", "sample2job": "jobs"}


@dataclass(frozen=True)
class PipelineSpec:
    """A recipe's default stage classes. A deployment's ``pipeline`` section can name others."""

    samples: type[Samples] = NoSamples
    sample2job: type[Jobs] = NoJobData


@dataclass(frozen=True)
class PipelineSettings:
    """The two stages of a recipe's pipeline: each stage's class and its config.

    Values: ``samples`` names a ``Samples`` class and ``sample2job`` a ``Jobs`` class, each
    with the config that the class parses. ``environ`` is the environment that the stages read. The constructor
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
    sample2job: PluginReference
    environ: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        Samples.referenced_class(self.samples)
        Jobs.referenced_class(self.sample2job)
        if {"max_staleness", "max-staleness"} & set(self.samples.config):
            raise PluginConfigError(
                "recipe.samples.max_staleness was removed: control's samples worker asks the "
                "samples class which samples are stale. Remove the key from the deployment file, or from a "
                "scenario's samples_config with POST /reef/scenarios/{scenario}/update. On-policy stages train "
                "only data of the served artifact; an SAO stage takes its lag bound as max_artifact_lag."
            )

    @classmethod
    def from_setting(cls, value: object, *, spec: PipelineSpec, environ: Mapping[str, str]) -> PipelineSettings:
        """Read the ``pipeline`` section over ``spec``; ``None`` is the recipe's stages with no config."""
        section = pipeline_section(value)
        samples, jobs = section.get("samples"), section.get("jobs")
        return cls(
            samples=stage_reference(spec.samples, samples, "samples")
            or Samples.reference(samples, setting="pipeline.samples"),
            sample2job=stage_reference(spec.sample2job, jobs, "jobs") or Jobs.reference(jobs, setting="pipeline.jobs"),
            environ=dict(environ),
        )

    def with_record2sample_config(self, config: Mapping[str, Any]) -> PipelineSettings:
        """The same stages, with each key of ``config`` in place of that key of the samples class's config."""
        return replace(self, samples=replace(self.samples, config={**self.samples.config, **config}))


def pipeline_section(value: object) -> dict[str, Any]:
    """The ``pipeline`` section ``value`` with the older key of each stage in its new spelling: ``record2sample`` is
    ``samples`` and ``sample2job`` is ``jobs``. ``None`` is an empty section.

    ``PluginConfigError``: the section is not a mapping, it has a key that names no stage, or it sets one stage under
    both spellings.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise PluginConfigError(f"pipeline must be a mapping with {', '.join(PIPELINE_STAGES)}")
    unknown = sorted(str(key) for key in value if key not in PIPELINE_STAGES and key not in OLDER_PIPELINE_STAGES)
    if unknown:
        raise PluginConfigError(
            f"pipeline has unknown key(s) {', '.join(unknown)}; expected {', '.join(PIPELINE_STAGES)}"
        )
    section: dict[str, Any] = {}
    for key, stage_value in value.items():
        stage = OLDER_PIPELINE_STAGES.get(key, key)
        if stage in section:
            older = next(name for name, new in OLDER_PIPELINE_STAGES.items() if new == stage)
            raise PluginConfigError(f"pipeline sets the {stage} stage under {stage} and under {older}; keep {stage}")
        section[stage] = stage_value
    return section


def staleness_rule(stage: PluginReference) -> str:
    """The name of the staleness rule of a samples class: a digest of its class and its config as
    canonical JSON. Two stages with one name judge the same samples alike (``Samples.is_stale``)."""
    stage_class = stage.plugin_class
    text = json.dumps(
        {"class": f"{stage_class.__module__}:{stage_class.__qualname__}", "config": stage.config},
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
