"""Base recipe contracts shared by every concrete recipe.

``Recipe`` is both the default record-only recipe and the base class for every
specialized recipe; ``WeightTrainingRecipe`` narrows the contract for recipes whose
backend updates model weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Self, cast

from reef.artifact.artifact import Artifact, ArtifactValidator
from reef.artifact.backend import DefaultStart
from reef.artifact.components import AcceptAnyArtifact
from reef.control.recipe.config_fields import ConfigReader, config_field, reader_field
from reef.control.recipe.context import Checkpoint, Finish, Invocation
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.stages import NamedStage, PipelineSettings, PipelineSpec, check_max_artifact_lag
from reef.core.activation import ActivationRule
from reef.core.config import Settings
from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.evaluation.activation import AlwaysActivate, EvaluationActivation, build_activation_rule
from reef.protocol.base import JsonValue
from reef.protocol.evaluation.selection import Evaluation
from reef.protocol.recipe import Await, Step
from reef.protocol.reports import Report
from reef.protocol.samples import SAMPLE_KINDS, SampleKind
from reef.samples import NoSamples, Samples
from reef.train.jobs import DistillJobData, Jobs, NoJobData
from reef.train.objectives import AlgorithmDeclaration, declared_classes, declared_max_artifact_lag, job_objective


@dataclass(frozen=True)
class EveryCheck(ArtifactValidator):
    """Admit an artifact only when every check admits it, in order."""

    checks: tuple[ArtifactValidator, ...]

    def validate(self, artifact: Artifact) -> None:
        for check in self.checks:
            check.validate(artifact)


def every_check(*checks: ArtifactValidator) -> ArtifactValidator:
    """One check that admits an artifact only when each of ``checks`` does; a check that admits anything is left out."""
    kept = tuple(check for check in checks if not isinstance(check, AcceptAnyArtifact))
    if not kept:
        return AcceptAnyArtifact()
    return kept[0] if len(kept) == 1 else EveryCheck(kept)


@dataclass(frozen=True, kw_only=True)
class Recipe(Plugin):
    """A stateless, configured recipe. Each call has its own inputs, results and runtime limits.

    Implement async run(ctx) to call other recipes or request work. A recipe can return a JSON result
    or a Checkpoint to keep compact state between steps. The default implements the original step
    hooks so installed recipes and their persisted state continue to work.

    Instantiating ``Recipe`` directly records traffic without producing job
    data. Specialized recipes are frozen dataclasses over this base: they
    add their own configuration fields. A recipe holds no runtime, no
    training component and no store (RFC #1390): the process holds them in
    ``reef.control.scenario.live_objects.LiveObjects``. The scenario factory builds
    the trainers from a recipe's values and those objects
    (``reef.control.scenario.factory.read_trainer_specs``). Every member is
    a function of the configuration and its arguments, and a recipe builds no
    runtime, training component or store.

    A subclass names four classes as class attributes: :attr:`report` for what a report holds, :attr:`samples`
    for what a report becomes, and, in ``WeightTrainingRecipe`` and ``HarnessEvolutionRecipe``, ``algorithm`` for
    how a job trains and ``evaluation`` for the decision on each version that training makes. :attr:`jobs`, the
    data of one job, belongs to the samples and has a default. :attr:`report_type` and
    :meth:`pipeline_spec` read them. :attr:`trained_component` names the scenario component that the recipe
    trains, which the deployment declares (``reef.control.scenario.live_objects.scenario_components``). A subclass
    may override :meth:`default_start`.
    It declares its settings as ``config_field`` fields, and its config sections with the class attributes
    ``config_sections``, ``refused_sections`` and ``section_defaults``. The deployment's ``activation`` section
    gives :meth:`activation_rule`.
    """

    commands: ClassVar[frozenset[str]] = frozenset()
    accepts_unpublished_training: ClassVar[bool] = False

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Read a named recipe's config with the same field rules as a mounted recipe."""
        from reef.control.recipe.config import recipe_fields
        from reef.control.recipe.loading import load_declared_recipe

        fields = recipe_fields(config, cls.config_sections, cls.__name__)
        return cast(Self, load_declared_recipe(cls, fields, {}))

    async def run(self, ctx: Invocation) -> JsonValue | Checkpoint:
        """Return the result of this call, or checkpoint the next step and the state that resumes it."""
        if ctx.command is not None:
            return Checkpoint(*self.command(ctx.state, ctx.command, ctx.arguments))
        return Checkpoint(*self.next_step(ctx.state, ctx.completed, ctx.result))

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish | Await, JsonValue]:
        """Resume from compact state. A record-only recipe has no steps."""
        return Finish("record only"), None

    @property
    def deadline(self) -> float | None:
        """The last instant for this invocation, in UTC epoch seconds, or None for no time limit."""
        return None

    def allows_parallel_steps(self, state: JsonValue) -> bool:
        """Opt a named checkpoint into additional guarded steps while work runs.

        Reserve shared capacity in the checkpoint. Associate results by ctx.step_number.
        Return Await on each completion while other attempts remain.
        """
        return False

    def can_stop_early(self, state: JsonValue, step: Step) -> bool:
        """Return True if this named call can accept an early stop of this training or evaluation step.

        On confirmed cancellation, the runner gives the step an early_stopped outcome and the client's reason.
        The recipe must count the trial and handle a result without an artifact or a score.
        """
        return False

    def step_options(self, state: JsonValue) -> dict[str, JsonValue] | None:
        """The allowed step kinds and budgets for a waiting client, if any."""
        return None

    def command(
        self, state: JsonValue, name: str, arguments: Mapping[str, Any]
    ) -> tuple[Step | Finish | Await, JsonValue]:
        """Accept a client command while waiting. Only commands explicitly declared are routed here."""
        raise ValueError(f"the recipe takes no command {name!r}")

    trained_component: ClassVar[str | None] = None
    """The name of the scenario component that the recipe's jobs train: ``weights`` for a weight recipe,
    ``harness`` for a harness recipe, None for a recipe that trains none. The deployment declares the component."""

    report: ClassVar[type[Report] | None] = None
    """Control: the type of the reports that the recipe accepts, or None to check only the score and the references
    of a report. Control parses each report with it and answers 400 for one that does not parse."""

    samples: ClassVar[type[Samples]] = NoSamples
    """Samples: the class that makes training samples from the records, normally a ``ReportSamples`` subclass whose
    ``make_sample`` makes the sample of one report. The default makes no sample."""

    jobs: ClassVar[type[Jobs]] = NoJobData
    """The second step of the samples: the class that makes the data of one job from the samples that wait. Control
    calls it when enough samples wait. Most recipes keep the default of their base class: ``DistillJobData`` for a
    weight recipe and ``TraceJobData`` for a harness recipe, which hold the samples as they come. A recipe names a
    class of its own only when it arranges the samples of a job, such as groups of rollouts. The default of
    ``Recipe`` itself makes no job data: it records traffic and trains nothing."""

    config_sections: ClassVar[tuple[str, ...]] = ()
    """The keys under ``recipe.config`` that the loader keeps as config sections, at the top of the flat recipe
    config, instead of as fields under ``data`` (``reef.control.recipe.config.recipe_config_from_section``). A
    ``section_field`` or ``reader_field`` of the class reads each section: for example ``evolution`` of
    ``HarnessEvolutionRecipe``, or ``components`` of ``CompositeRecipe``, which its loader reads."""

    refused_sections: ClassVar[Mapping[str, str]] = {}
    """Config sections that this recipe refuses, each with the message of the ``RecipeConfigError`` that the loader
    raises when the section is not empty: for example a weight recipe whose objective options belong to the backend
    refuses ``optimization``."""

    section_defaults: ClassVar[Mapping[str, Any]] = {}
    """The class's own defaults for its config sections, by section name. The loader merges the deployment's config
    over them (``reef.core.values.deep_merge``): nested objects merge key by key, and every other value of the
    deployment wins. A class that only sets other defaults for a base class's sections declares them here."""

    name: str = "recipe"
    training_mode: str = config_field(
        "auto",
        help=(
            "auto starts a job when job_samples untrained samples wait; manual starts a job only for a "
            "POST /reef/train request. A request trains in both modes. A scenario runs the mode of the recipe that "
            "it mounts: mount a recipe with another mode to change it. A recipe with pipeline.procedure runs manual, "
            "and refuses auto."
        ),
    )
    #: The deployment's ``pipeline`` section over :meth:`pipeline_spec`; None is the recipe's stages with no config.
    pipeline_stages: PipelineSettings | None = field(default=None, repr=False, compare=False)
    #: The deployment's ``activation`` section: the rule that activates new artifacts; None is ``always``.
    activation: PluginReference | None = field(default=None, repr=False, compare=False)
    #: The deployment's ``report`` setting: the report type that replaces :attr:`report`; None keeps :attr:`report`.
    configured_report: type[Report] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Check ``training_mode`` and the stage classes. A subclass that defines ``__post_init__`` calls this one.

        A recipe with a procedure (``PipelineSettings.procedure``) runs ``manual``: the procedure starts each job
        with a ``train`` step, so a second source of jobs is refused.
        """
        if self.training_mode not in ("auto", "manual"):
            raise ValueError("training_mode must be 'auto' or 'manual'")
        if self.training_mode == "auto" and self.pipeline_stages is not None and self.pipeline_stages.has_runs:
            if self.pipeline_stages.runs is not None:
                raise ValueError("a recipe with named recipes runs training_mode manual")
            raise ValueError(
                "a recipe with pipeline.procedure runs training_mode manual: its procedure starts each job. "
                "Remove training_mode auto, or set it to manual"
            )
        # The stages' classes fail the deployment here, not the first scenario.
        self.stages()

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        """The recipe's stage classes: :attr:`samples` and :attr:`jobs`."""
        return PipelineSpec(samples=cls.samples, jobs=cls.jobs)

    def activation_rule(self, reference: PluginReference | None = None) -> ActivationRule:
        """The rule that decides whether an artifact that the recipe's trainers make serves: the one ``reference``
        names, such as a scenario's own rule, else the ``activation`` section's."""
        try:
            return build_activation_rule(self.activation if reference is None else reference)
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc

    @property
    def max_artifact_lag(self) -> int | None:
        """How many artifacts a sample of the recipe may lag behind the served one before it is stale, or None for a
        sample of any age. A recipe that trains no weights judges no sample stale: a harness method reads what the
        served system did, whatever weights served it."""
        return None

    def stages(self) -> PipelineSettings:
        """The pipeline's stage classes and their configs, with the recipe's staleness bound
        (:attr:`max_artifact_lag`, ``PipelineSettings.with_max_artifact_lag``)."""
        try:
            if self.pipeline_stages is not None:
                stages = self.pipeline_stages
            else:
                stages = PipelineSettings.from_setting(None, spec=type(self).pipeline_spec(), environ={})
            return stages.with_max_artifact_lag(self.max_artifact_lag)
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc

    def with_samples_config(self, config: Mapping[str, Any]) -> Self:
        """This recipe with each key of ``config`` in place of that key of its samples class's config
        (``PipelineSettings.with_samples_config``). An empty ``config`` returns this recipe."""
        if not config:
            return self
        return replace(self, pipeline_stages=Recipe.stages(self).with_samples_config(config))

    @property
    def report_type(self) -> type[Report] | None:
        """The typed external-report contract this recipe accepts: the deployment's ``report`` setting
        (:attr:`configured_report`), else the recipe's :attr:`report`.

        ``None`` keeps ingress open for record-only and computed-feedback recipes.

        A ``CompositeRecipe`` declares none of its own: the contract of a deployment is
        ``reef.control.scenario.factory.scenario_report_type``, which reads each component's.
        """
        return type(self).report if self.configured_report is None else self.configured_report

    def default_start(self) -> DefaultStart:
        """The content of a new scenario's root snapshot when no artifact item starts the scenario, as the recipe's
        configuration gives it; empty by default. The deployment's default start is
        ``reef.control.scenario.live_objects.default_start``."""
        return DefaultStart()


#: The component of a weight-training recipe's weights.
WEIGHTS_COMPONENT = "weights"
#: The config section that holds a weight recipe's ``algorithm_options``.
ALGORITHM_SECTION = "algorithm"
#: The option of the ``algorithm`` section that control reads itself: the algorithm's staleness bound
#: (``WeightAlgorithm.max_artifact_lag``). Jobs do not carry it.
MAX_ARTIFACT_LAG_OPTION = "max-artifact-lag"


def job_algorithm_options(options: Mapping[str, object]) -> dict[str, object]:
    """The options of the ``algorithm`` section that each job carries to its training component: all but the ones
    that control reads itself (``MAX_ARTIFACT_LAG_OPTION``). On Slime, each becomes a flag of the job's driver."""
    return {name: value for name, value in options.items() if name != MAX_ARTIFACT_LAG_OPTION}


class AlgorithmOptionsReader(ConfigReader):
    """Reads a weight recipe's ``algorithm_options``: the ``algorithm`` section of its flat config, or no options
    without one. ``WeightTrainingRecipe.__post_init__`` checks the value."""

    def read(self, config: Mapping[str, Any], environ: Mapping[str, str], sections: Mapping[str, Settings]) -> object:
        return config.get(ALGORITHM_SECTION) or {}


@dataclass(frozen=True, kw_only=True)
class WeightTrainingRecipe(Recipe):
    """Shared recipe contract for backend algorithms that update weights.

    The deployment's training component runs the recipe's training jobs, and
    its runtime serves the weights. The recipe holds neither: the process holds
    them in ``reef.control.scenario.live_objects.LiveObjects``, and
    ``check_recipe_objects`` refuses a deployment without them.

    A job's ``parameters`` belong to its training component, and Reef reads
    none of them. :meth:`default_parameters` gives the recipe's own default
    parameters by sample kind, normally the method as ``objective``. The class
    method keeps the dataclass fields as the recipe's instance configuration.
    :meth:`configured_parameters` adds the ``job_parameters`` config. Both take
    the ``algorithm_backend`` of the deployment's training backend: a job names
    an algorithm class by the reference of the class for that backend.
    ``job_parameter_kinds`` keeps the parameters of some sample kinds only: a job
    of another kind trains only for a request that gives its parameters.

    ``algorithm_options`` are the options of the recipe's :attr:`algorithm`, from the ``algorithm`` section of the
    config (``recipe.algorithm`` of the recipe file): a mapping from a non-empty option name to a string, a number or a
    boolean. :meth:`parameters_by_kind` puts them in the parameters of each job that trains that algorithm, as
    ``algorithm_options``, and the job's training component applies them. A recipe without an algorithm takes no
    options.

    ``pipeline_stages`` is framework-owned configuration derived from an
    optional top-level ``pipeline`` section: each stage's class, the recipe's
    :meth:`pipeline_spec` unless the section names another, and its config.

    Configuration is declared as fields: a config field (see
    :mod:`reef.control.recipe.config_fields`) is simultaneously the YAML key, the
    environment fallback, and the type-aware parser. The loader
    (``reef.control.recipe.loading.load_recipe``) and the training deployment
    (``reef.config.training.training_recipe_config``) derive everything from those fields, so a
    recipe never repeats a setting's name or type anywhere else.
    """

    job_parameters: Mapping[str, Any] | None = config_field(
        None,
        help=(
            "Job parameters that the recipe sends with every job, over its default parameters; the training "
            "component refuses a parameter it does not take."
        ),
    )
    job_parameter_kinds: tuple[str, ...] = config_field(
        SAMPLE_KINDS,
        help=(
            "The sample kinds whose jobs get the recipe's job parameters: trajectory, task, or both. A job of "
            "another kind trains only for a training request that gives its parameters."
        ),
    )
    algorithm_options: Mapping[str, object] = reader_field(AlgorithmOptionsReader(), default_factory=dict)

    jobs: ClassVar[type[Jobs]] = DistillJobData
    trained_component: ClassVar[str | None] = WEIGHTS_COMPONENT
    """The data of one job: the samples as they come, unless the recipe names another class (``Recipe.jobs``)."""

    algorithm: ClassVar[AlgorithmDeclaration] = None
    """Training: the algorithm that trains each job, an ``WeightAlgorithm`` class. A built-in name such as ``sft``, one
    algorithm class, or one class for each backend (``SlimeAlgorithm``, ``TinkerAlgorithm``). Once for each job,
    its ``prepare_job`` decides whether the job trains, and gives the advantages and the algorithm's state; at each
    optimizer step, the class gives the loss and what the loss needs. None gives a job no default algorithm.
    A job names a built-in algorithm by its name, and a class by the reference of the class for the deployment's
    backend (``reef.train.objectives.job_objective``); the backend imports that class. A mount refuses a name that
    the backend does not have (``TrainingBackendFacts.builtin_algorithms``)."""

    evaluation: ClassVar[type[Evaluation]] = AlwaysActivate
    """Evaluation: the class that decides whether a version that training made serves, an ``Evaluation`` class.
    A class without sides decides when training makes the version: Reef asks ``accepts`` with no scores. For a
    class that reads the candidate's scores, the evaluation service scores the version on the scenario's tasks
    (``artifact_evaluation``), and Reef asks ``accepts`` with those scores. A weight recipe has no scores of the
    current version, so the class does not name that side. The default, ``AlwaysActivate``, serves every version at
    once. Reef builds the class without arguments. The deployment's ``activation`` section names a rule, with its
    config, in place of this class, and a scenario can select a built-in rule for itself."""

    config_sections: ClassVar[tuple[str, ...]] = (ALGORITHM_SECTION,)

    async def run(self, ctx: Invocation) -> JsonValue:
        """Train once on the runtime's trainer with the parameters of this invocation's recipe."""
        from reef.control.recipe.training import run_training

        return await run_training(
            ctx, self.parameters_by_kind(ctx.algorithm_backend), task_jobs_only=self.trains_task_jobs
        )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared = vars(cls)
        if "objective" in declared:
            raise TypeError(
                f"{cls.__name__} sets objective, which was removed: name the algorithm class, whose prepare_job "
                "prepares each job, in algorithm"
            )
        declared_classes(cls.algorithm)
        if not (isinstance(cls.evaluation, type) and issubclass(cls.evaluation, Evaluation)):
            raise TypeError(f"{cls.__name__}.evaluation is an Evaluation class, not {cls.evaluation!r}")
        if "current" in cls.evaluation.sides:
            raise TypeError(
                f"{cls.__name__}.evaluation reads the scores of the current version: Reef scores only the new "
                "version of a weight recipe, so the class names the side 'candidate' or no side"
            )

    def __post_init__(self) -> None:
        """Check the fields of ``Recipe``, ``algorithm_options``, and that :attr:`evaluation` builds without config.

        ``RecipeConfigError``: the options are malformed, or the recipe names no algorithm and sets options.
        """
        super().__post_init__()
        kinds = self.job_parameter_kinds
        if len(set(kinds)) != len(kinds) or not set(kinds) <= set(SAMPLE_KINDS):
            raise RecipeConfigError(
                f"job_parameter_kinds names each of {', '.join(SAMPLE_KINDS)} at most once, not {list(kinds)!r}"
            )
        if self.trains_task_jobs and "task" not in kinds:
            raise RecipeConfigError(
                "every job of the recipe's jobs class is a task job, so job_parameter_kinds must name task"
            )
        options = self.algorithm_options
        if not isinstance(options, Mapping) or not all(
            isinstance(name, str) and name and isinstance(value, str | int | float | bool)
            for name, value in options.items()
        ):
            raise RecipeConfigError(
                "recipe.algorithm maps each option name of the recipe's algorithm to a string, a number or a boolean"
            )
        if set(options) - {MAX_ARTIFACT_LAG_OPTION} and type(self).algorithm is None:
            raise RecipeConfigError(
                f"{type(self).__name__} names no algorithm, so recipe.algorithm has no algorithm to configure: "
                "name the algorithm in job-parameters.objective and its options in job-parameters.algorithm_options"
            )
        self.activation_rule()

    def activation_rule(self, reference: PluginReference | None = None) -> ActivationRule:
        """The rule that decides whether a version that the recipe's trainers make serves: the one ``reference``
        names, such as a scenario's own rule, else the ``activation`` section's, else :attr:`evaluation`."""
        if reference is None and self.activation is None:
            evaluation = type(self).evaluation
            if not issubclass(evaluation, ActivationRule):
                return EvaluationActivation(evaluation())
            try:
                return evaluation.from_config({})
            except PluginConfigError as exc:
                raise RecipeConfigError(
                    f"{type(self).__name__}.evaluation names {evaluation.__name__}, which needs config: name the "
                    f"rule and its config in the recipe file's activation section ({exc})"
                ) from exc
        return super().activation_rule(reference)

    @classmethod
    def default_parameters(cls, algorithm_backend: str | None) -> Mapping[SampleKind, Mapping[str, Any]]:
        """The recipe's own parameters of a training job, by the kind of the job's samples, on a training backend
        whose ``TrainingBackendFacts.algorithm_backend`` is ``algorithm_backend``.

        The default gives every kind the ``objective`` of :attr:`algorithm` on that backend (``job_objective``), and
        is empty without an algorithm. ``ValueError``: the algorithm has no class for that backend. Each value
        belongs to the training component, and Reef passes it unread. A recipe whose kinds train other methods, or
        that gives other parameters, overrides it.
        """
        objective = job_objective(cls.algorithm, algorithm_backend)
        return {} if objective is None else {kind: {"objective": objective} for kind in SAMPLE_KINDS}

    @classmethod
    def configured_parameters(
        cls, job_parameters: Mapping[str, Any] | None, algorithm_backend: str | None
    ) -> Mapping[SampleKind, Mapping[str, Any]]:
        """The parameters of each training job, by the kind of the job's samples, for the ``job_parameters`` config
        on a backend whose ``algorithm_backend`` is ``algorithm_backend``.

        The default is :meth:`default_parameters` with ``job_parameters`` over it, key by key, for every kind. A kind
        that a result leaves out trains only for a request that gives its parameters. ``ValueError``: as
        :meth:`default_parameters`.
        """
        defaults = cls.default_parameters(algorithm_backend)
        return {kind: {**defaults.get(kind, {}), **(job_parameters or {})} for kind in SAMPLE_KINDS}

    @property
    def trains_task_jobs(self) -> bool:
        """Whether every job of the recipe is a task job: the ``task_jobs_only`` of the pipeline's jobs class, the
        ``pipeline`` section's class or else the recipe's :attr:`jobs`. False for a jobs class of a recipe source
        (``NamedStage``), which control does not import: the recipe reports it (``RecipeFacts.task_jobs_only``),
        applies its staleness rule itself (``ClassicRecipe.from_stages``), and the mount check checks it
        (``reef.control.scenario.live_objects.check_source_recipe``)."""
        if self.pipeline_stages is None:
            return type(self).jobs.task_jobs_only
        if isinstance(self.pipeline_stages.jobs, NamedStage):
            return False
        return Jobs.referenced_class(self.pipeline_stages.jobs).task_jobs_only

    @property
    def max_artifact_lag(self) -> int | None:
        """The bound of the ``algorithm`` section (``max-artifact-lag``), else the bound that the recipe's algorithm
        declares (``declared_max_artifact_lag``). A recipe whose every job is a task job (:attr:`trains_task_jobs`)
        has none: a task rolls out with the weights that train it, so no sample of it lags. ``PluginConfigError``:
        the option is not a non-negative int."""
        if self.trains_task_jobs:
            return None
        if MAX_ARTIFACT_LAG_OPTION in self.algorithm_options:
            return check_max_artifact_lag(
                self.algorithm_options[MAX_ARTIFACT_LAG_OPTION], f"recipe.algorithm.{MAX_ARTIFACT_LAG_OPTION}"
            )
        return declared_max_artifact_lag(type(self).algorithm)

    def parameters_by_kind(self, algorithm_backend: str | None) -> Mapping[SampleKind, Mapping[str, Any]]:
        """This recipe's ``configured_parameters`` on a backend whose ``algorithm_backend`` is ``algorithm_backend``,
        for the kinds of ``job_parameter_kinds`` only, with ``algorithm_options`` in each kind that trains the recipe's
        :attr:`algorithm`.

        ``algorithm_backend`` is the ``TrainingBackendFacts.algorithm_backend`` of the deployment's training backend.
        A kind trains the algorithm when its ``objective`` parameter is the algorithm's objective on that backend
        (``job_objective``). Its parameters then hold the options as ``algorithm_options``, unless the
        ``job_parameters`` config gives that key itself. The parameters of a recipe without options are
        ``configured_parameters`` alone. ``ValueError``: the algorithm has no class for that backend.

        The pipeline's jobs class gives a job the parameters of its samples' kind, with its request's
        parameters merged in (``Jobs.job_parameters``). The job loop puts the training component's own defaults,
        such as its learning rate, under them when it submits the job (``reef.control.trainers.job_loop.JobLoop.submit``). The
        result must be the same at every call: it is part of each job's identity.
        """
        configured = type(self).configured_parameters(self.job_parameters, algorithm_backend)
        parameters = {kind: values for kind, values in configured.items() if kind in self.job_parameter_kinds}
        options = job_algorithm_options(self.algorithm_options)
        if not options:
            return parameters
        objective = job_objective(type(self).algorithm, algorithm_backend)
        return {
            kind: ({"algorithm_options": options, **values} if values.get("objective") == objective else values)
            for kind, values in parameters.items()
        }
