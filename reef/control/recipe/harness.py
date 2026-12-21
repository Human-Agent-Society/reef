"""The harness evolution recipe: the base of every harness evolution method's recipe.

``HarnessEvolutionRecipe`` reads the ``evolution`` config section and holds
it as configuration (RFC #1390): the method, the seed tree, the limits and the
evaluation. It builds nothing that runs. The deployment's ``harness`` section
names the adapter, the models, where tasks run and the coding agent; the
training service builds the ``HarnessTrainingComponent``
(``reef.train.harness_backend.component``) from that section. The scenario's
trainer submits each job to the component with the recipe's method, evaluation
and limits in the job's parameters (``HarnessJobSettings``), and the component
builds the method, the scorer and the selection policy of each job.

A recipe file uses this class and names the method in ``evolution.method``: a built-in method by its name
(``reef.train.harness_backend.methods.BUILTIN_METHODS``, such as ``gepa``), or any
``reef.train.harness_backend.contract.HarnessAlgorithm`` by its reference::

    evolution:
      seed: seed/
      method:
        module: gepa                      # or methods.add_tool:AddTool
        config: {minibatch_size: 3}
      evaluation:
        tasks: [...]
        scorer: methods.scoring:ExactAnswer
        policy: compare

A recipe whose control is its own is a subclass that names one class for each service::

    class MyRecipe(HarnessEvolutionRecipe):
        report = ScoredRolloutReport     # control: what a report holds
        samples = ReportSamples          # samples: what a reported run becomes
        jobs = TraceJobData              # control: the runs of one step
        algorithm = "gepa"               # training: the method's built-in name, or its HarnessAlgorithm class
        evaluation = ComparePolicy       # evaluation: the Evaluation that says whether the step's tree is kept

The first three have these defaults. The method takes part in the recipe's checks: the recipe asks its
``check_recipe`` when it loads, and gives the job stage the method's ``job_samples``.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from reef.artifact.backend import DefaultStart
from reef.control.recipe.base import Recipe
from reef.control.recipe.config_fields import ConfigReader, reader_field, section_field
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.stages import PipelineSettings
from reef.core.activation import ActivationRule
from reef.core.config import Settings
from reef.core.errors import ConfigError
from reef.core.plugins import PluginConfigError, PluginReference, class_reference
from reef.core.recipe_references import current_class, move_harness_method
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.values import deep_merge
from reef.evaluation.activation import AlwaysActivate
from reef.evaluation.harness.policy import PublicationPolicy, policy_name_of
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor, DescriptorError
from reef.harness.harbor.agent import can_run_in_task_container
from reef.harness.sync import HARNESS_COMPONENT
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree
from reef.protocol.evaluation.selection import Evaluation
from reef.protocol.reports import Report
from reef.protocol.samples import SAMPLE_KINDS, SampleKind
from reef.samples.base import Samples
from reef.samples.reports import ReportSamples
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.harness_backend.methods import method_reference
from reef.train.harness_backend.settings import (
    EvolutionSettings,
    HarnessDeploymentSettings,
    HarnessJobSettings,
    configured_tasks,
)
from reef.train.jobs.base import Jobs
from reef.train.jobs.traces import TraceJobData, TraceJobDataSettings, TrainTaskJobData


def evolution_section(sections: Mapping[str, Settings]) -> EvolutionSettings:
    """The parsed ``evolution`` section among a harness recipe's ``sections``; ``TypeError`` without it."""
    evolution = sections.get("evolution")
    if not isinstance(evolution, EvolutionSettings):
        raise TypeError("a harness recipe's evolution field holds EvolutionSettings")
    return evolution


class SeedTree(ConfigReader):
    """Reads the seed tree: the files of the directory that ``evolution.seed`` names, the empty tree for none.

    Purpose: ``HarnessEvolutionRecipe.seed`` declares it.
    """

    def read(
        self, config: Mapping[str, Any], environ: Mapping[str, str], sections: Mapping[str, Settings]
    ) -> HarnessTree:
        seed = evolution_section(sections).seed
        try:
            return HarnessTree({}) if seed is None else HarnessTree.read(Path(seed).expanduser())
        except ValueError as exc:
            raise RecipeConfigError(f"evolution.seed: {exc}") from exc


class DeploymentAdapter(ConfigReader):
    """Reads the adapter of the deployment's ``harness`` section (``HarnessDeploymentSettings.adapter``), which the
    server gives the recipe's config under ``harness``; the default adapter without that section.

    Purpose: ``HarnessEvolutionRecipe.adapter`` declares it.
    """

    def read(self, config: Mapping[str, Any], environ: Mapping[str, str], sections: Mapping[str, Settings]) -> str:
        try:
            return HarnessDeploymentSettings.from_config(config.get("harness") or {}, setting="harness").adapter
        except ValueError as exc:
            raise RecipeConfigError(str(exc)) from exc


@dataclass(frozen=True)
class HarnessEvolutionRecipe(Recipe):
    """The configuration of harness evolution of one adapter's harness tree by one method.

    Values: ``evolution`` and ``evaluation_settings`` are the parsed sections ``evolution`` and
    ``evolution.evaluation``, which the loader reads (``section_field``); the loader reads ``seed`` and ``adapter``
    with their readers (``reader_field``).
    ``evolution.method`` names the ``HarnessAlgorithm``, by its built-in name or its reference
    (``method_reference``), and ``evaluation_settings.scorer`` and ``evaluation_settings.collector`` the scorer and
    the collector. The method accepts the recipe (``HarnessAlgorithm.check_recipe``). A subclass that names
    :attr:`algorithm` has that method as its ``evolution.method``, and ``__post_init__`` refuses a config that
    names another method. A subclass that names :attr:`evaluation` has the policy name of that class
    (``policy_name_of``) as the default of ``evolution.evaluation.policy``; a config may name another policy.
    ``seed`` is the first tree of a new scenario.
    ``adapter`` is the deployment's ``harness.adapter``: the adapter whose tree every scenario of the deployment
    evolves, which the seed tree and the activation rule must fit. The recipe builds no method, scorer, executor
    or agent: the harness training component builds them for each job from ``job_settings``, which the trainer
    puts in each job's parameters (``parameters_by_kind``), and from the deployment's ``harness`` section.
    Purpose: a deployment or a scenario names it as its recipe; the scenario factory builds each scenario's
    trainer from it (``reef.control.trainers.builder.build_trainers``), which submits each job to the process's
    harness component.
    """

    evolution: EvolutionSettings = section_field(
        "evolution", required="harness evolution requires an 'evolution' config section"
    )
    evaluation_settings: EvaluationSettings = section_field(
        "evolution.evaluation", required="harness evolution requires an 'evolution' config section"
    )
    seed: HarnessTree = reader_field(SeedTree(), default_factory=lambda: HarnessTree({}))
    adapter: str = reader_field(DeploymentAdapter(), default="pi")
    config_sections: ClassVar[tuple[str, ...]] = ("evolution",)

    trained_component: ClassVar[str | None] = HARNESS_COMPONENT

    # control: a report holds the run's score, and names the run by its references.
    report: ClassVar[type[Report] | None] = ScoredRolloutReport
    # samples: one reported run becomes one trace sample, with its score and the task that it names.
    samples: ClassVar[type[Samples]] = ReportSamples
    # control: the data of one job is the runs of one step of the method.
    jobs: ClassVar[type[Jobs]] = TraceJobData

    algorithm: ClassVar[str | type[HarnessAlgorithm] | None] = None
    """Training: the method whose ``run`` makes the tree of each step: a built-in method's name, such as ``gepa``,
    or a ``HarnessAlgorithm`` class. None leaves the method to the config's ``evolution.method``. The method is the
    default of ``evolution.method``; a config gives the method's own settings in ``evolution.method.config``."""

    evaluation: ClassVar[type[Evaluation] | None] = None
    """Evaluation, a step of each job in the training service, after the method: the ``Evaluation`` class that
    decides whether the tree of the step is kept. The job scores the sides that the class names on the tasks of
    ``evolution.evaluation``, and asks ``accepts`` with those scores. Reef has ``ComparePolicy``, ``FloorPolicy``
    and ``NoEvaluationPolicy``; a recipe names one, a subclass of one, or an ``Evaluation`` of its own. None leaves
    the policy to the deployment's ``evolution.evaluation.policy``. The policy name of the class
    (``policy_name_of``) and, for a publication policy, its ``setting_defaults`` are the defaults of the
    ``evolution.evaluation`` section. A config that sets ``evolution.evaluation.policy`` to another name gets the
    built-in policy of that name."""

    name: str = field(default="harness_evolution", kw_only=True)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared = vars(cls)
        if "algorithm" not in declared and "evaluation" not in declared:
            return
        # The classes that the recipe names become defaults of its config sections, under the class's own
        # ``section_defaults``.
        evolution: dict[str, Any] = {}
        algorithm, evaluation = cls.algorithm, cls.evaluation
        if isinstance(algorithm, str):
            if not algorithm.strip():
                raise TypeError(f"{cls.__name__}.algorithm is a method's name or a HarnessAlgorithm class, not ''")
            evolution["method"] = {"module": algorithm}
        elif algorithm is not None:
            if not (isinstance(algorithm, type) and issubclass(algorithm, HarnessAlgorithm)):
                raise TypeError(
                    f"{cls.__name__}.algorithm is a method's name or a HarnessAlgorithm class, not {algorithm!r}"
                )
            evolution["method"] = {"module": class_reference(algorithm)}
        if evaluation is not None:
            if not (isinstance(evaluation, type) and issubclass(evaluation, Evaluation)):
                raise TypeError(f"{cls.__name__}.evaluation is an Evaluation class, not {evaluation!r}")
            defaults = evaluation.setting_defaults if issubclass(evaluation, PublicationPolicy) else {}
            evolution["evaluation"] = {**defaults, "policy": policy_name_of(evaluation)}
        cls.section_defaults = deep_merge({"evolution": evolution}, cls.section_defaults)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.check_method()
        method = self.method_reference()
        try:
            descriptor = get_adapter(self.adapter)
        except DescriptorError as exc:
            raise RecipeConfigError(str(exc)) from exc
        try:
            HarnessAlgorithm.referenced_class(method).check_recipe(method.config, descriptor, self.evaluation_settings)
        except (PluginConfigError, ValueError) as exc:
            raise RecipeConfigError(str(exc)) from exc
        # The activation section's review_kinds name parts of this tree; a name the tree lacks is refused here.
        self.activation_rule()
        seed_problems = validate_tree(self.seed, descriptor).problems
        if seed_problems:
            raise RecipeConfigError(f"evolution.seed fails validation: {'; '.join(seed_problems)}")
        offline = self.runs_offline()
        task_directories = self.task_directories(descriptor)
        if task_directories and not descriptor.takes_task_directory:
            # An adapter whose command takes text plays each Harbor task in the task's own container.
            if not can_run_in_task_container(descriptor):
                raise RecipeConfigError(
                    f"adapter {descriptor.name!r} cannot play Harbor task directories: Reef installs the agent in "
                    "each task's container with npm, uv or git, and the adapter declares no such install"
                )
            if offline and self.evaluation_settings.tasks:
                raise RecipeConfigError(
                    "offline runs play task directories, so the evaluation tasks must be task directories "
                    "too: use evaluation.imported_tasks or evaluation.task_manifest instead of evaluation.tasks"
                )
        if self.evaluation_settings.collect_failures and task_directories:
            raise RecipeConfigError("evaluation.collect_failures adds prompts, and these tasks are task directories")
        # A task manifest is read now, so a deployment with an unreadable one refuses to start.
        self.configured_tasks()

    def method_reference(self) -> PluginReference:
        """The method class that ``evolution.method`` names, with its config (``method_reference``).
        ``RecipeConfigError``: the section names no method, or a name or a reference that resolves to none."""
        if self.evolution.method is None:
            raise RecipeConfigError("evolution.method must name the HarnessAlgorithm that evolves the tree")
        # A retry must submit the original job parameters, including any retired class paths.
        method = self.evolution.method
        selection = move_harness_method(method if isinstance(method, str) else deepcopy(dict(method)))
        try:
            return method_reference(selection, setting="evolution.method")
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc

    def check_method(self) -> None:
        """Raise ``RecipeConfigError`` when the config names another method than :attr:`algorithm`."""
        algorithm = type(self).algorithm
        if algorithm is None:
            return
        method_class = self.method_reference().plugin_class
        if isinstance(algorithm, str):
            try:
                algorithm_class = method_reference(
                    current_class(algorithm), setting=f"{type(self).__name__}.algorithm"
                ).plugin_class
            except PluginConfigError as exc:
                raise RecipeConfigError(str(exc)) from exc
        else:
            algorithm_class = algorithm
        if method_class is not algorithm_class:
            raise RecipeConfigError(
                f"{type(self).__name__} runs the method {algorithm_class.__name__}: evolution.method names "
                f"{method_class.__name__}. Remove its module, or use the recipe of that method"
            )

    def publication_policy(self) -> type[Evaluation] | None:
        """The recipe's :attr:`evaluation` class when the config keeps its policy, else None: the built-in
        policy of the name that the config sets."""
        evaluation = type(self).evaluation
        if evaluation is None or policy_name_of(evaluation) != self.evaluation_settings.policy:
            return None
        return evaluation

    def runs_offline(self) -> bool:
        """Whether the jobs roll out the imported train tasks (``TrainTaskJobData``)."""
        jobs = self.stages().jobs
        return isinstance(jobs, PluginReference) and issubclass(jobs.plugin_class, TrainTaskJobData)

    def job_settings(self) -> HarnessJobSettings:
        """What each job of the recipe runs with: the method, the evaluation section, the limits, the recipe's
        evaluation class when the config keeps its policy, and whether the jobs are offline."""
        if self.evolution.method is None:
            raise RecipeConfigError("evolution.method must name the HarnessAlgorithm that evolves the tree")
        policy = self.publication_policy()
        return HarnessJobSettings(
            method=self.evolution.method,
            evaluation=self.evaluation_settings,
            limits=self.evolution.limits(),
            evaluation_class=None if policy is None else class_reference(policy),
            offline=self.runs_offline(),
        )

    def parameters_by_kind(self) -> Mapping[SampleKind, Mapping[str, Any]]:
        """The recipe's parameters of each job, by the kind of the job's samples: ``harness``, the JSON of
        ``job_settings`` (``HarnessJobSettings.to_json``), for every kind."""
        settings = self.job_settings().to_json()
        return {kind: {"harness": settings} for kind in SAMPLE_KINDS}

    def task_directories(self, descriptor: AdapterDescriptor) -> bool:
        """Whether the runs play Harbor task directories rather than prompts
        (``HarnessJobSettings.task_directories``)."""
        return self.job_settings().task_directories(descriptor)

    def configured_tasks(self) -> tuple[str, ...]:
        """The configured evaluation tasks: ``evaluation.tasks``, or the eval tasks the task manifest names."""
        try:
            return configured_tasks(self.evaluation_settings)
        except ConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc

    def stages(self) -> PipelineSettings:
        """The pipeline's stages. A trace job stage (``TraceJobData``) also gets two settings:

        - ``evaluation_split``, when the jobs evaluate on the imported tasks (``evolution.evaluation.imported_tasks``):
          each job names the eval split;
        - the method's ``job_samples`` (``HarnessAlgorithm.job_samples``), when it has one, as the stage's
          ``job_samples``: one job holds exactly that many runs, and the recipe file sets the number once, in the
          method's config.

        ``RecipeConfigError``: the method has a ``job_samples``, and ``recipe.jobs`` sets another ``job-samples`` or a
        ``buffer-size`` other than it; or ``evolution.method`` names no method.
        """
        stages = super().stages()
        if stages.source is not None:
            raise RecipeConfigError(
                "a harness recipe names no recipe source: pipeline.source is for the stages of a weight recipe"
            )
        jobs = stages.jobs
        if not isinstance(jobs, PluginReference):
            raise RecipeConfigError("a harness recipe's jobs class is an installed class")
        stage_class = jobs.plugin_class
        if not issubclass(stage_class, TraceJobData):
            return stages
        config = dict(jobs.config)
        if self.evaluation_settings.imported_tasks:
            config["evaluation_split"] = True
        method = self.method_reference()
        method_class = HarnessAlgorithm.referenced_class(method)
        try:
            job_samples = method_class.job_samples(method.config)
            configured = None if job_samples is None else TraceJobDataSettings.parse(config, plugin_class=stage_class)
        except (PluginConfigError, ValueError) as exc:
            raise RecipeConfigError(str(exc)) from exc
        if configured is not None:
            for key, value in (("job-samples", configured.job_samples), ("buffer-size", configured.buffer_size)):
                if value is not None and value != job_samples:
                    raise RecipeConfigError(
                        f"recipe.jobs.{key} is {value}, and one job of {method_class.__name__} holds {job_samples} "
                        f"runs, which its config sets: remove recipe.jobs.{key}"
                    )
            # The stage's config takes the hyphen and the field spelling of a key; the size goes in once.
            config = {
                key: value
                for key, value in config.items()
                if key.replace("-", "_") not in ("job_samples", "buffer_size")
            }
            config["job_samples"] = job_samples
        return replace(stages, jobs=replace(jobs, config=config))

    def activation_rule(self, reference: PluginReference | None = None) -> ActivationRule:
        """The rule ``Recipe.activation_rule`` names, with the adapter's parts checked. It reads the recipe's
        configuration and the adapter's descriptor, and no live object.

        Under ``always``, every name in ``review_kinds`` must be a part of the adapter's tree, and a change to a
        part with ``review: true`` also waits for a person. ``RecipeConfigError`` for a name the tree does not have.
        """
        rule = super().activation_rule(reference)
        if not isinstance(rule, AlwaysActivate):
            return rule
        layout = get_adapter(self.adapter).layout
        unknown = sorted(rule.review_kinds - set(layout.parts))
        if unknown:
            raise RecipeConfigError(
                f"activation.config.review_kinds names {', '.join(unknown)}, not a part of the "
                f"{self.adapter} tree: {', '.join(layout.parts)}"
            )
        reviewed = frozenset(name for name, part in layout.parts.items() if part.review)
        return AlwaysActivate(rule.review_kinds | reviewed)

    def default_start(self) -> DefaultStart:
        """The seed tree, which a new scenario's root snapshot holds unless an artifact item starts it.

        The files are the seed tree's files; the empty seed makes a root with no files. The input is the seed
        tree's checksum.
        """
        return DefaultStart(files=dict(self.seed.files), inputs={"seed": self.seed.checksum()})


__all__ = ["HarnessEvolutionRecipe"]
