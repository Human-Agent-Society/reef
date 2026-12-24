"""The stage classes of a trainer's pipeline: its samples class and its jobs class, with their configs.

Control builds a trainer's pipeline from ``PipelineSettings``
(``reef.control.trainers.pipeline.TrainingPipeline.of``). The scenario factory names the classes of a request trainer
(``reef.control.scenario.factory.request_trainer_spec``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from reef.core.plugins import PluginConfigError, PluginReference, class_reference
from reef.samples.base import Samples
from reef.train.jobs.base import Jobs


@dataclass(frozen=True)
class PipelineSettings:
    """The two stages of a trainer's pipeline: each stage's class and its config.

    Values: ``samples`` names a ``Samples`` class and ``jobs`` a ``Jobs`` class, each with the config that the class
    parses. ``environ`` is the environment that the stages read. ``max_artifact_lag`` is a non-negative int: how many
    artifacts a sample may lag behind the served one before it is stale; None judges no sample stale. The constructor
    raises ``PluginConfigError`` for a reference to another class or another bound.

    Purpose: a stage parses its config when a scenario builds its trainer, the samples class first.
    """

    samples: PluginReference
    jobs: PluginReference
    environ: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    max_artifact_lag: int | None = 0

    def __post_init__(self) -> None:
        Samples.referenced_class(self.samples)
        Jobs.referenced_class(self.jobs)
        lag = self.max_artifact_lag
        if lag is not None and (isinstance(lag, bool) or not isinstance(lag, int) or lag < 0):
            raise PluginConfigError(f"max_artifact_lag must be a non-negative int or None, got {lag!r}")


def staleness_rule(stages: PipelineSettings) -> str:
    """The name of the staleness rule of a pipeline: a digest of its samples class, the class's config and the
    staleness bound, as canonical JSON. Two pipelines with one name judge the same samples alike."""
    text = json.dumps(
        {
            "class": class_reference(stages.samples.plugin_class),
            "config": stages.samples.config,
            "max_artifact_lag": stages.max_artifact_lag,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(text.encode()).hexdigest()
