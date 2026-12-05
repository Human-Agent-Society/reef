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

A method's recipe is a subclass that names one class for each service::

    class MyRecipe(HarnessEvolutionRecipe):
        report = ScoredRolloutReport     # control: what a report holds
        samples = TraceSamples           # samples: what a reported run becomes
        jobs = TraceJobData              # control: the runs of one step
        algorithm = MyMethod             # training: the HarnessAlgorithm that makes the step's tree
        evaluation = ComparePolicy       # evaluation: the Evaluation that says whether the step's tree is kept

The first three have these defaults. A recipe config may also use the base class and name the
``reef.train.harness_backend.HarnessAlgorithm`` in ``evolution.method``::

    evolution:
      seed: seed/
      method: methods.add_tool:AddTool
      evaluation:
        tasks: [...]
        scorer: methods.scoring:ExactAnswer
        policy: compare
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from reef.artifact.components import ArtifactLayout, ComponentSpec, ScenarioComponents
from reef.artifact.files import ArtifactFiles
from reef.artifact.repository import DefaultStart
from reef.core.activation import ActivationRule
from reef.core.config import Settings
from reef.core.errors import ConfigError
from reef.core.evaluation import Evaluation
from reef.core.job_data import SAMPLE_KINDS, SampleKind
from reef.core.plugins import PluginConfigError, PluginReference
from reef.core.reports import Report, ScoredRolloutReport
from reef.core.values import deep_merge
from reef.evaluation.activation import AlwaysActivate
from reef.evaluation.harness import EvaluationSettings, PublicationPolicy, policy_name_of
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor, DescriptorError
from reef.harness.harbor.agent import can_run_in_task_container
from reef.harness.sync import HARNESS_COMPONENT, HarnessFiles
from reef.harness.tree import HarnessTree, validate_tree
from reef.recipe.base import Recipe
from reef.recipe.config_fields import ConfigReader, reader_field, section_field
from reef.recipe.errors import RecipeConfigError
from reef.recipe.stages import PipelineSettings
from reef.samples.base import Samples
from reef.samples.traces import TraceSamples
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.harness_backend.settings import (
    EvolutionSettings,
    HarnessDeploymentSettings,
    HarnessJobSettings,
    configured_tasks,
)
from reef.train.jobs.base import Jobs
from reef.train.jobs.traces import TraceJobData, TrainTaskJobData
from reef.train.objectives import class_reference


@dataclass(frozen=True)
class HarnessLayout(ArtifactLayout):
    """The layout of a harness artifact for the adapter ``descriptor``, which an import must meet (RFC #980).

    A directory meets it when its files, read as UTF-8 text, form a
    ``HarnessTree`` that passes ``validate_tree`` for ``descriptor``: the
    files a snapshot of the harness component stores.
    Purpose: ``HarnessEvolutionRecipe.build_components`` binds it on the harness
    component; the committer checks an imported harness with it.
    """

    descriptor: AdapterDescriptor

    def check(self, files: ArtifactFiles) -> None:
        tree = HarnessTree({relative: files.read_bytes(relative).decode("utf-8") for relative in files.paths()})
        validation = validate_tree(tree, self.descriptor)
        if not validation.passed:
            raise ValueError(f"the harness tree fails validation: {validation.message()}")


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
    ``evolution.method`` names the ``HarnessAlgorithm``, and ``evaluation_settings.scorer`` and
    ``evaluation_settings.collector`` the scorer and the collector. A subclass that names :attr:`algorithm` has that
    class as its ``evolution.method``, and ``__post_init__`` refuses a config that names another method. A subclass
    that names :attr:`evaluation` has the policy name of that class (``policy_name_of``) as the default of
    ``evolution.evaluation.policy``; a config may name another policy. ``seed`` is the first tree of a new scenario.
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

    # control: a report holds the run's score, and names the run by its references.
    report: ClassVar[type[Report] | None] = ScoredRolloutReport
    # samples: one reported run becomes one trace sample.
    samples: ClassVar[type[Samples]] = TraceSamples
    # control: the data of one job is the runs of one step of the method.
    jobs: ClassVar[type[Jobs]] = TraceJobData

    algorithm: ClassVar[type[HarnessAlgorithm] | None] = None
    """Training: the ``HarnessAlgorithm`` whose ``run`` makes the tree of each step. None leaves the method to the
    config's ``evolution.method``. The class is the default of ``evolution.method``; a config gives the method's
    own settings in ``evolution.method.config``."""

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
        if algorithm is not None:
            if not (isinstance(algorithm, type) and issubclass(algorithm, HarnessAlgorithm)):
                raise TypeError(f"{cls.__name__}.algorithm is a HarnessAlgorithm class, not {algorithm!r}")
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
        if self.evolution.method is None:
            raise RecipeConfigError("evolution.method must name the HarnessAlgorithm that evolves the tree")
        try:
            descriptor = get_adapter(self.adapter)
        except DescriptorError as exc:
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

    def check_method(self) -> None:
        """Raise ``RecipeConfigError`` when the config names another method than :attr:`algorithm`."""
        algorithm = type(self).algorithm
        if algorithm is None:
            return
        try:
            method_class = HarnessAlgorithm.referenced_class(
                HarnessAlgorithm.reference(self.evolution.method, setting="evolution.method")
            )
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc
        if method_class is not algorithm:
            raise RecipeConfigError(
                f"{type(self).__name__} runs the method {algorithm.__name__}: evolution.method names "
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
        return issubclass(self.stages().jobs.plugin_class, TrainTaskJobData)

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
        """The pipeline's stages, whose harness stage names the eval split in each job when the jobs evaluate on the
        imported tasks (``evolution.evaluation.imported_tasks``)."""
        stages = super().stages()
        jobs = stages.jobs
        if not self.evaluation_settings.imported_tasks or not issubclass(jobs.plugin_class, TraceJobData):
            return stages
        config = {**jobs.config, "evaluation_split": True}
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

    def build_components(self, scenario: str) -> ScenarioComponents:
        descriptor = get_adapter(self.adapter)
        harness = ComponentSpec(
            files=HarnessFiles(descriptor), kind="harness_plugin", layout=HarnessLayout(descriptor)
        )
        return ScenarioComponents({HARNESS_COMPONENT: harness})

    def default_start(self) -> DefaultStart:
        """The seed tree, which a new scenario's root snapshot holds unless an artifact item starts it.

        The files are the seed tree's files; the empty seed makes a root with no files. The input is the seed
        tree's checksum.
        """
        return DefaultStart(files=dict(self.seed.files), inputs={"seed": self.seed.checksum()})


__all__ = ["HarnessEvolutionRecipe", "HarnessLayout"]
