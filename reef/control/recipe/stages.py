"""The stage classes of a weight-training recipe: its samples class and its jobs class, with their configs.

``PipelineSpec`` names a recipe's default classes, and ``PipelineSettings`` the classes and configs that a scenario
builds, after the deployment's ``pipeline`` section (``pipeline_section``) and a scenario's ``samples_config``. Control
builds a trainer's pipeline from them (``reef.control.trainers.pipeline.TrainingPipeline.of``).

A section with ``source`` (``{"sha256": digest}``) names a recipe source, a package that a workspace uploaded
(``reef.control.recipe.sources``). Its stages that name a ``module`` come from that package: control keeps them as
names (``NamedStage``) and never imports them, and the recipe process imports them from the source (gap 7 of RFC
#1861).
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from reef.control.recipe.sources import RecipeSourceError, check_source_digest
from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.protocol.base import JsonValue
from reef.protocol.recipe import Entry
from reef.samples import NoSamples, Samples
from reef.train.jobs import Jobs, NoJobData

logger = logging.getLogger(__name__)

#: The keys of the deployment's ``pipeline`` section, one for each stage: the recipe's samples class and its jobs
#: class.
PIPELINE_STAGES = ("samples", "jobs")
#: The key of a ``pipeline`` section that names the recipe's procedure.
PROCEDURE_KEY = "procedure"
#: The key of the ``pipeline`` section that names the recipe source of its stages.
SOURCE_KEY = "source"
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
class NamedStage:
    """A stage class of a recipe source, by name: control does not import it.

    Values: ``module`` is the class's ``package.module:ClassName``, and ``config`` the config that the class parses.
    Purpose: the stages of a recipe with a source hold one for each stage that names a module; the recipe process
    imports the class from the source (``reef.control.recipe.host``).
    """

    module: str
    config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        name, separator, attribute = self.module.partition(":") if isinstance(self.module, str) else ("", "", "")
        if not separator or not name or not attribute:
            raise PluginConfigError(f"{self.module!r} must be 'package.module:ClassName'")


#: A stage of a pipeline: a class that control imported, or a class of a recipe source by name.
StageReference = PluginReference | NamedStage


def stage_class_name(stage: StageReference) -> str:
    """The ``package.module:ClassName`` of the class of ``stage``."""
    if isinstance(stage, NamedStage):
        return stage.module
    return f"{stage.plugin_class.__module__}:{stage.plugin_class.__qualname__}"


@dataclass(frozen=True)
class PipelineSpec:
    """A recipe's default stage classes. A deployment's ``pipeline`` section can name others."""

    samples: type[Samples] = NoSamples
    jobs: type[Jobs] = NoJobData


@dataclass(frozen=True)
class PipelineSettings:
    """The two stages of a recipe's pipeline, each stage's class and its config, and the recipe's procedure.

    Values: ``samples`` names a ``Samples`` class and ``jobs`` a ``Jobs`` class, each
    with the config that the class parses. ``environ`` is the environment that the stages read.
    ``max_artifact_lag`` is a non-negative int or None (``WeightAlgorithm.max_artifact_lag``). ``source`` is the
    digest of the recipe source of the stages that are ``NamedStage``, or None when every stage is a class that
    control imported. The constructor refuses a reference to another class, a named stage without a source, a
    source that no stage uses, and a samples config that sets the removed ``max_staleness``, with
    ``PluginConfigError``.

    It comes from the deployment's ``pipeline`` section over the recipe's
    ``PipelineSpec``. Each key of the section is ``{module, config}``; a key
    without ``module`` configures the recipe's own class, and a missing key
    builds it with no config. Reading the section imports and checks each
    class; a stage parses its config when a scenario builds it, in pipeline
    order.
    """

    samples: StageReference
    jobs: StageReference
    environ: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    #: How many artifacts a sample may lag behind the served one before it is stale; None judges no sample stale. The
    #: recipe gives it from its algorithm (``Recipe.stages``).
    max_artifact_lag: int | None = 0
    #: The digest of the recipe source whose classes the named stages are; None for a pipeline of installed classes.
    source: str | None = None
    #: The original single-recipe class with its config (``pipeline.procedure``), an installed class; None for a
    #: recipe that takes no steps of its own.
    procedure: PluginReference | None = None
    runs: Mapping[str, Any] | None = None
    algorithm_backend: str | None = None
    #: Public resource limits supplied by the training backend for named runs.
    recipe_resources: Mapping[str, JsonValue] = field(default_factory=dict)

    @property
    def has_runs(self) -> bool:
        """Whether the runtime accepts named calls or starts one recipe automatically."""
        return self.runs is not None or self.procedure is not None

    def __post_init__(self) -> None:
        if not isinstance(self.samples, NamedStage):
            Samples.referenced_class(self.samples)
        if not isinstance(self.jobs, NamedStage):
            Jobs.referenced_class(self.jobs)
        if self.procedure is not None:
            from reef.control.recipe.base import Recipe

            Recipe.referenced_class(self.procedure)
            if self.runs is not None:
                raise PluginConfigError("choose recipes or pipeline.procedure")
        if self.runs is not None:
            from reef.control.recipe.run_state import RunSettings

            RunSettings.from_config(self.runs)
        named = isinstance(self.samples, NamedStage) or isinstance(self.jobs, NamedStage)
        if self.source is None and named:
            raise PluginConfigError("a stage named by its module alone needs pipeline.source")
        if self.source is not None:
            try:
                check_source_digest(self.source)
            except RecipeSourceError as exc:
                raise PluginConfigError(f"pipeline.source.sha256: {exc}") from exc
            if not named:
                raise PluginConfigError("pipeline.source names a recipe source, and no stage names a module of it")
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
        """Read the ``pipeline`` section over ``spec``; ``None`` is the recipe's stages with no config. With a
        ``source``, each stage that names a module is a ``NamedStage``, which imports nothing."""
        section = pipeline_section(value)
        samples, jobs = section.get("samples"), section.get("jobs")
        source = pipeline_source(section.get(SOURCE_KEY))
        from reef.control.recipe.base import Recipe

        configured = section.get(PROCEDURE_KEY)
        procedure = None
        runs = None
        if "recipes" in section or "run_policy" in section:
            if configured is not None:
                raise PluginConfigError("choose recipes or pipeline.procedure")
            policy = section.get("run_policy", {})
            if not isinstance(policy, Mapping) or "recipes" in policy:
                raise PluginConfigError("run_policy must be an object without recipes")
            runs = {"recipes": section.get("recipes"), **policy}
        elif configured is not None:
            try:
                entry = Entry.from_json(configured)
            except ValueError as exc:
                raise PluginConfigError(f"pipeline.procedure: {exc}") from exc
            if entry.binding is None:
                raise PluginConfigError("use recipes for module functions")
            procedure = Recipe.reference(
                {"module": entry.binding, "config": entry.config}, setting="pipeline.procedure"
            )
        if source is not None:
            return cls(
                samples=stage_reference(spec.samples, samples, "samples") or named_stage(samples, "samples"),
                jobs=stage_reference(spec.jobs, jobs, "jobs") or named_stage(jobs, "jobs"),
                environ=dict(environ),
                source=source,
                procedure=procedure,
                runs=runs,
            )
        return cls(
            samples=stage_reference(spec.samples, samples, "samples")
            or Samples.reference(samples, setting="pipeline.samples"),
            jobs=stage_reference(spec.jobs, jobs, "jobs") or Jobs.reference(jobs, setting="pipeline.jobs"),
            environ=dict(environ),
            procedure=procedure,
            runs=runs,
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

    ``PluginConfigError``: the section is not a mapping, or it has a key that names no stage and is neither
    ``procedure`` nor ``source``.
    """
    if value is None:
        return {}
    keys = (*PIPELINE_STAGES, PROCEDURE_KEY, SOURCE_KEY, "recipes", "run_policy")
    if not isinstance(value, Mapping):
        raise PluginConfigError(f"pipeline must be a mapping with {', '.join(keys)}")
    unknown = sorted(str(key) for key in value if key not in keys)
    if unknown:
        raise PluginConfigError(f"pipeline has unknown key(s) {', '.join(unknown)}; expected {', '.join(keys)}")
    return dict(value)


def pipeline_source(value: object) -> str | None:
    """The digest that the ``source`` of a ``pipeline`` section names, ``{"sha256": digest}``; None for no source.
    ``PluginConfigError`` for another value."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"sha256"}:
        raise PluginConfigError('pipeline.source must be {"sha256": digest}, the recipe source of the stages')
    try:
        return check_source_digest(value["sha256"])
    except RecipeSourceError as exc:
        raise PluginConfigError(f"pipeline.source.sha256: {exc}") from exc


def named_stage(value: object, stage: str) -> NamedStage:
    """The stage ``{module, config}`` of a section with a source, by name."""
    if not isinstance(value, Mapping):
        raise PluginConfigError(f"pipeline.{stage} must be a mapping with module and config")
    unknown = sorted(str(key) for key in value if key not in ("module", "config"))
    if unknown:
        raise PluginConfigError(
            f"pipeline.{stage} has unknown key(s) {', '.join(unknown)}; expected module and config"
        )
    config = value.get("config", {})
    if not isinstance(config, Mapping):
        raise PluginConfigError(f"pipeline.{stage}.config must be a mapping")
    try:
        return NamedStage(value["module"], dict(config))
    except PluginConfigError as exc:
        raise PluginConfigError(f"pipeline.{stage}.module {exc}") from exc


def staleness_rule(stages: PipelineSettings) -> str:
    """The name of the staleness rule of a pipeline: a digest of its samples class, the class's config and the
    staleness bound, as canonical JSON, and the recipe source when the pipeline has one. Two pipelines with one name
    judge the same samples alike."""
    rule: dict[str, Any] = {} if stages.source is None else {"source": stages.source}
    text = json.dumps(
        {
            **rule,
            "class": stage_class_name(stages.samples),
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
