"""A weight recipe declares four classes: ``report``, ``samples``, ``algorithm`` and ``evaluation``. The data of a
job, ``jobs``, belongs to the samples and has a default."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import pytest

from reef.config.layout import default_activation
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.config import stage_config_in_pipeline
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.stages import PipelineSpec
from reef.core.activation import MadeArtifact
from reef.core.config import config_option
from reef.core.evaluation.policy import PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.plugins import PluginConfigError, PluginSettings
from reef.core.reports.teacher_context import TeacherContextReport
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, EvaluationActivation, NeverActivate
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.protocol.evaluation.selection import Evaluation, VersionScores
from reef.protocol.reports import Report
from reef.protocol.samples import Sample, SampleKind
from reef.protocol.training.job_data import JobData
from reef.samples.base import NoSamples
from reef.samples.context import PipelineContext
from reef.samples.report_context import ReportContext
from reef.samples.reports import GroupDecision, ReportGrouping, ReportSamples, SkippedReport
from reef.testing import OfflinePipeline
from reef.train.jobs.base import Jobs, JobsSettings, NoJobData
from reef.train.jobs.distill import DistillJobData
from reef.train.objectives import TrainingSignal, declared_classes, job_objective
from reef.train.slime_backend import objectives as slime_objectives
from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm


@dataclass(frozen=True)
class ScoredReport(Report):
    """A report with a required score."""

    score: float


@dataclass(frozen=True)
class KeptRunsSettings(PluginSettings):
    """The settings of ``KeptRuns``: the lowest score that trains."""

    min_score: float = config_option(0.5, help="The lowest score whose run trains.")


class KeptRuns(ReportSamples):
    """A stage with settings and no constructor of its own."""

    settings_type = KeptRunsSettings
    settings: KeptRunsSettings

    def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
        if context.score is None or context.score < self.settings.min_score:
            return SkippedReport("below min_score")
        return super().make_sample(context)


@dataclass(frozen=True)
class GroupedRunsSettings(PluginSettings):
    """The settings of ``GroupedRuns``: the runs that train together."""

    group_size: int = config_option(2, help="The runs of one group.")


class RunGroups(ReportGrouping):
    """All runs are of one group key, and a group is ready at ``group_size`` runs."""

    def __init__(self, group_size: int) -> None:
        self.group_size = group_size

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        return "runs", None

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        return GroupDecision.READY if len(members) >= self.group_size else GroupDecision.INCOMPLETE


class GroupedRuns(ReportSamples):
    """A stage whose grouping depends on its settings, with no constructor of its own."""

    settings_type = GroupedRunsSettings
    settings: GroupedRunsSettings

    def make_grouping(self) -> RunGroups:
        return RunGroups(self.settings.group_size)


@dataclass(frozen=True)
class NewestFirstSettings(JobsSettings):
    """The settings of ``NewestFirst``: whether the newest sample comes first."""

    reverse: bool = config_option(True, help="Put the newest sample first.")


class NewestFirst(Jobs):
    """A jobs class with settings and no ``from_config`` of its own."""

    settings_type = NewestFirstSettings
    settings: NewestFirstSettings

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples[::-1] if self.settings.reverse else samples)


class MyAlgorithm(SlimeAlgorithm):
    """An algorithm that trains a job only when it has two samples or more."""

    name = "mine"
    loss_type = "custom_loss"

    def validate_specific_args(self, args: Any, source: str) -> None:
        return None

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        if len(data.samples) < 2:
            return TrainingSignal("skip", {})
        return super().prepare_job(data, state)


class Renamed(MyAlgorithm):
    """``MyAlgorithm`` under another name, with the same loss family."""

    name = "renamed"


class MyTinkerAlgorithm(TinkerAlgorithm):
    name = "mine"
    loss_fn = "importance_sampling"

    def inputs(self, rows: Any, advantages: Any, base_logprobs: Any) -> Any:
        return {}


class PassingVersions(Evaluation):
    """Accept a new version when its mean score on the evaluation tasks is at least a half."""

    # The decision reads the scores of the new version. Reef runs the evaluation tasks with it first.
    sides = ("candidate",)

    def accepts(self, scores: VersionScores) -> bool:
        return scores.mean_score is not None and scores.mean_score >= 0.5


@dataclass(frozen=True, kw_only=True)
class DeclaredRecipe(WeightTrainingRecipe):
    """A recipe in the standard form: one class for each service."""

    name: str = "declared"
    report = ScoredReport
    samples = KeptRuns
    jobs = NewestFirst
    algorithm = (MyAlgorithm, MyTinkerAlgorithm)
    evaluation = PassingVersions


@dataclass(frozen=True, kw_only=True)
class GroupedRecipe(DeclaredRecipe):
    """``DeclaredRecipe`` whose runs train in groups."""

    name: str = "grouped"
    samples = GroupedRuns


@dataclass(frozen=True, kw_only=True)
class AlgorithmOnlyRecipe(WeightTrainingRecipe):
    """A recipe that names only its algorithm classes."""

    name: str = "algorithm-only"
    algorithm = (MyAlgorithm, MyTinkerAlgorithm)


def module_reference(declared: type) -> str:
    return f"{__name__}:{declared.__name__}"


@pytest.mark.unit
def test_the_declared_classes_are_what_each_service_reads() -> None:
    recipe = load_recipe(DeclaredRecipe, {"pipeline": {"jobs": {"config": {"job-samples": 2}}}}, {})
    # control: the report type.
    assert recipe.report_type is ScoredReport
    # samples and control: the two stages.
    assert DeclaredRecipe.pipeline_spec() == PipelineSpec(samples=KeptRuns, jobs=NewestFirst)
    # training: each job names the class of the deployment's backend by its reference, which the backend imports.
    slime = {"objective": module_reference(MyAlgorithm)}
    tinker = {"objective": module_reference(MyTinkerAlgorithm)}
    assert DeclaredRecipe.default_parameters("slime") == {"trajectory": slime, "task": slime}
    assert DeclaredRecipe.default_parameters("tinker") == {"trajectory": tinker, "task": tinker}
    assert recipe.parameters_by_kind("tinker") == {"trajectory": tinker, "task": tinker}


@pytest.mark.unit
def test_the_report_setting_replaces_the_declared_report_type() -> None:
    settings = {"pipeline": {"jobs": {"config": {"job-samples": 2}}}}
    reference = "reef.plugins.samples:TeacherContextReport"
    assert load_recipe(DeclaredRecipe, {**settings, "report": reference}, {}).report_type is TeacherContextReport
    with pytest.raises(RecipeConfigError, match="must name a class that inherits Report"):
        load_recipe(DeclaredRecipe, {**settings, "report": "reef.control.recipe.base:Recipe"}, {})
    with pytest.raises(RecipeConfigError, match=r"must be 'package\.module:ClassName'"):
        load_recipe(DeclaredRecipe, {**settings, "report": "TeacherContextReport"}, {})


@pytest.mark.unit
def test_the_evaluation_class_decides_whether_a_new_version_serves() -> None:
    settings = {"pipeline": {"jobs": {"config": {"job-samples": 2}}}}
    # Without an activation section, the recipe's class decides. It reads scores, so a new version does not serve
    # when training makes it: it serves after the evaluation service scored it, when the class accepts the scores.
    rule = load_recipe(DeclaredRecipe, settings, {}).activation_rule()
    assert isinstance(rule, EvaluationActivation) and isinstance(rule.evaluation, PassingVersions)
    assert rule.reads_scores() and not rule.activates(MadeArtifact("weights"))

    def scored(*values: float) -> PolicyEvaluation:
        scores = RolloutScores((("task", tuple(RolloutScore.scored(value) for value in values)),))
        return PolicyEvaluation(PolicyHarness("terminus-2"), PolicyModel("m"), scores)

    assert rule.activates_evaluated("artifact:1", scored(1.0, 0.0))
    assert not rule.activates_evaluated("artifact:1", scored(0.0, 0.0))
    # The deployment's activation section names another rule in its place.
    never = load_recipe(DeclaredRecipe, {**settings, "activation": {"module": "never"}}, {})
    assert isinstance(never.activation_rule(), NeverActivate)
    # A recipe that names no class serves every version at once.
    assert AlgorithmOnlyRecipe.evaluation is AlwaysActivate
    assert isinstance(load_recipe(AlgorithmOnlyRecipe, settings, {}).activation_rule(), AlwaysActivate)

    with pytest.raises(TypeError, match=r"Broken\.evaluation is an Evaluation class"):
        type("Broken", (WeightTrainingRecipe,), {"evaluation": "always"})

    class BetterThanCurrent(Evaluation):
        sides = ("candidate", "current")

        def accepts(self, scores: VersionScores) -> bool:
            means = scores.paired_means()
            return means is not None and (means.difference or 0.0) > 0

    # Reef scores only the new version of a weight recipe.
    with pytest.raises(TypeError, match=r"Compared\.evaluation reads the scores of the current version"):
        type("Compared", (WeightTrainingRecipe,), {"evaluation": BetterThanCurrent})

    @dataclass(frozen=True, kw_only=True)
    class ThresholdRecipe(DeclaredRecipe):
        evaluation = EvaluatedActivation

    # A rule with settings takes them from the activation section, so the recipe class cannot name it alone.
    with pytest.raises(RecipeConfigError, match=r"ThresholdRecipe\.evaluation names EvaluatedActivation"):
        load_recipe(ThresholdRecipe, settings, {})


@pytest.mark.unit
def test_the_named_activation_of_a_weight_recipe_is_the_rule_of_its_evaluation_class() -> None:
    settings = {"pipeline": {"jobs": {"config": {"job-samples": 2}}}}
    named = default_activation(DeclaredRecipe)
    assert named == {
        "module": "reef.evaluation.activation:EvaluationActivation",
        "config": {"evaluation": "tests.control.recipe.test_recipe_declaration:PassingVersions"},
    }
    rule = load_recipe(DeclaredRecipe, {**settings, "activation": named}, {}).activation_rule()
    assert isinstance(rule, EvaluationActivation) and isinstance(rule.evaluation, PassingVersions)
    assert default_activation(AlgorithmOnlyRecipe) == {"module": "always", "config": {}}
    with pytest.raises(PluginConfigError, match=r"is an activation rule: name it in activation\.module"):
        EvaluationActivation.from_config({"evaluation": "reef.evaluation.activation:NeverActivate"})
    with pytest.raises(PluginConfigError, match="takes one key, evaluation"):
        EvaluationActivation.from_config(
            {"evaluation": "tests.control.recipe.test_recipe_declaration:PassingVersions", "x": 1}
        )


@pytest.mark.unit
def test_the_algorithm_class_prepares_each_job_and_checks_its_schedule() -> None:
    recipe = load_recipe(DeclaredRecipe, {"pipeline": {"jobs": {"config": {"job-samples": 1}}}}, {})
    signals = {}
    for backend in ("slime", "tinker"):
        pipeline = OfflinePipeline(recipe, backend=backend)
        receipt = pipeline.call([{"role": "user", "content": "a"}], "answer")
        pipeline.report([receipt], score=1.0)
        job = pipeline.next_job()
        assert job is not None
        signals[backend] = pipeline.prepare(job, {"steps": 4})
    # Slime: MyAlgorithm.prepare_job skips a job of one sample. Tinker: the default trains every job.
    assert signals["slime"].action == "skip"
    assert (signals["tinker"].action, signals["tinker"].next_algorithm_state) == ("train", {"steps": 5})

    # A job's reference resolves to one instance of the recipe's class: it prepares the job and is its loss.
    algorithm = slime_objectives.resolve_objective(module_reference(MyAlgorithm))
    assert type(algorithm) is MyAlgorithm
    assert (algorithm.name, algorithm.loss_family, algorithm.rollout_unit) == ("mine", "mine", "sample")
    with pytest.raises(ValueError, match="does not support 2 epochs"):
        algorithm.validate_scheduling(StepScheduling(epochs=2))


@pytest.mark.unit
def test_a_job_names_the_class_of_the_deployments_backend_by_its_reference() -> None:
    reference = module_reference(Renamed)
    assert declared_classes(Renamed) == {"slime": Renamed}
    assert job_objective(Renamed, "slime") == reference
    assert slime_objectives.resolve_objective(reference).objective_name() == "renamed"
    # One class for each backend: the deployment's backend picks its own.
    pair = (MyAlgorithm, MyTinkerAlgorithm)
    assert job_objective(pair, "slime") == module_reference(MyAlgorithm)
    assert job_objective(pair, "tinker") == module_reference(MyTinkerAlgorithm)
    # No class for the backend, or a backend that runs only built-in names: no objective.
    with pytest.raises(ValueError, match=r"has a class for slime \(Renamed\), and none for tinker"):
        job_objective(Renamed, "tinker")
    with pytest.raises(ValueError, match="none for a backend that runs only its built-in algorithms"):
        job_objective(pair, None)
    with pytest.raises(ValueError, match="and none for other"):
        AlgorithmOnlyRecipe.default_parameters("other")


@pytest.mark.unit
def test_a_recipe_class_that_sets_the_older_objective_is_refused_when_it_is_defined() -> None:
    with pytest.raises(TypeError, match="Older sets objective, which was removed: name the algorithm class"):

        @dataclass(frozen=True, kw_only=True)
        class Older(WeightTrainingRecipe):
            objective = "sft"
            algorithm = (MyAlgorithm, MyTinkerAlgorithm)

    assert not hasattr(WeightTrainingRecipe, "objective")


@pytest.mark.unit
def test_a_stage_reads_its_settings_without_a_constructor_of_its_own() -> None:
    config = {
        "pipeline": {
            "samples": {"config": {"min-score": 0.8}},
            "jobs": {"config": {"job-samples": 2}},
        }
    }
    pipeline = OfflinePipeline(load_recipe(DeclaredRecipe, config, {}), backend="slime")
    classic = pipeline.pipeline.classic_recipe
    assert classic.samples.settings == KeptRunsSettings(min_score=0.8)
    assert classic.jobs.settings == NewestFirstSettings(job_samples=2)
    for question, score in (("a", 0.9), ("b", 0.7), ("c", 1.0)):
        receipt = pipeline.call([{"role": "user", "content": question}], "answer")
        pipeline.report([receipt], score=score)

    # The run below min-score made no sample, and the job holds the newest sample first.
    first, second = pipeline.samples()
    job = pipeline.next_job()
    assert job is not None and job.data.samples == (second, first)
    assert job.parameters == {"objective": module_reference(MyAlgorithm)}
    assert pipeline.prepare(job).action == "train"


@pytest.mark.unit
def test_a_grouping_reads_the_settings_of_a_stage_without_a_constructor_of_its_own() -> None:
    deployment = {"recipe": {"samples": {"group-size": 3}, "jobs": {"job-samples": 3}}}
    recipe = load_recipe(GroupedRecipe, {"pipeline": stage_config_in_pipeline(deployment)["pipeline"]}, {})
    pipeline = OfflinePipeline(recipe, backend="slime")
    stage = pipeline.pipeline.classic_recipe.samples
    assert isinstance(stage, GroupedRuns) and stage.settings == GroupedRunsSettings(group_size=3)
    assert isinstance(stage.grouping, RunGroups) and stage.grouping.group_size == 3

    # The group of ``recipe.samples`` decides: two runs wait, and the third run makes the group ready.
    for question in ("a", "b"):
        pipeline.report([pipeline.call([{"role": "user", "content": question}], "answer")], score=1.0)
    assert pipeline.samples() == ()
    pipeline.report([pipeline.call([{"role": "user", "content": "c"}], "answer")], score=1.0)
    assert len(pipeline.samples()) == 3

    # Without settings, the grouping reads the defaults of ``settings_type``. A given grouping replaces the hook's.
    default_grouping = GroupedRuns(PipelineContext("s")).grouping
    assert isinstance(default_grouping, RunGroups) and default_grouping.group_size == 2
    given = RunGroups(5)
    assert GroupedRuns(PipelineContext("s"), grouping=given).grouping is given
    with pytest.raises(TypeError, match="GroupedRuns takes GroupedRunsSettings settings, not KeptRunsSettings"):
        GroupedRuns(PipelineContext("s"), KeptRunsSettings())


@pytest.mark.unit
def test_a_stage_refuses_a_setting_that_its_settings_type_does_not_have() -> None:
    recipe = load_recipe(DeclaredRecipe, {"pipeline": {"samples": {"config": {"minimum": 1}}}}, {})
    with pytest.raises(PluginConfigError, match="minimum"):
        OfflinePipeline(recipe, backend="slime")


def test_a_recipe_without_declarations_makes_no_sample_and_names_no_algorithm() -> None:
    # The data of a job has a default, the samples as they come: a recipe names a jobs class only to arrange them.
    assert WeightTrainingRecipe.pipeline_spec() == PipelineSpec(samples=NoSamples, jobs=DistillJobData)
    assert Recipe.pipeline_spec() == PipelineSpec(samples=NoSamples, jobs=NoJobData)
    assert WeightTrainingRecipe.default_parameters("slime") == {}
    assert WeightTrainingRecipe.default_parameters(None) == {}


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["slime", "tinker", None])
def test_a_name_selects_a_built_in_algorithm_on_every_backend(backend: str | None) -> None:
    assert declared_classes("sft") == {}
    assert job_objective("sft", backend) == "sft"
    assert job_objective(None, backend) is None


@pytest.mark.unit
def test_a_hook_that_a_recipe_still_overrides_wins() -> None:
    @dataclass(frozen=True, kw_only=True)
    class OldStyle(WeightTrainingRecipe):
        @classmethod
        def pipeline_spec(cls) -> PipelineSpec:
            return PipelineSpec(samples=ReportSamples, jobs=DistillJobData)

        @classmethod
        def default_parameters(cls, algorithm_backend: str | None) -> Mapping[SampleKind, Mapping[str, Any]]:
            return {"trajectory": {"objective": "other"}}

    assert OldStyle.pipeline_spec().jobs is DistillJobData
    assert OldStyle.default_parameters("slime") == {"trajectory": {"objective": "other"}}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("algorithm", "message"),
    [
        ("", "non-empty name"),
        (PassingVersions, "a name or algorithm classes"),
        ((MyAlgorithm, MyAlgorithm), "two for slime"),
        (SlimeAlgorithm, "declares no name"),
    ],
)
def test_a_declaration_that_does_not_fit_is_refused(algorithm: Any, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        declared_classes(algorithm)


@pytest.mark.unit
def test_a_recipe_class_with_a_wrong_declaration_is_refused_when_it_is_defined() -> None:
    with pytest.raises(TypeError, match="a name or algorithm classes"):

        @dataclass(frozen=True, kw_only=True)
        class Wrong(WeightTrainingRecipe):
            algorithm = PassingVersions  # type: ignore[assignment]  # the refused value


@pytest.mark.unit
def test_job_parameter_kinds_choose_the_kinds_that_get_the_recipe_parameters() -> None:
    def parameters(kinds: list[str] | None) -> Mapping[SampleKind, Mapping[str, Any]]:
        data: dict[str, Any] = {"job_parameters": {"objective": "sft"}}
        if kinds is not None:
            data["job_parameter_kinds"] = kinds
        return load_recipe(WeightTrainingRecipe, {"data": data}, {}).parameters_by_kind(None)

    assert parameters(None) == {"trajectory": {"objective": "sft"}, "task": {"objective": "sft"}}
    # A job of a kind that the recipe leaves out trains only for a request that gives its parameters.
    assert parameters(["trajectory"]) == {"trajectory": {"objective": "sft"}}
    assert parameters([]) == {}
    for kinds in (["trajectories"], ["task", "task"]):
        with pytest.raises(RecipeConfigError, match="job_parameter_kinds names each of trajectory, task at most once"):
            parameters(kinds)


@pytest.mark.unit
def test_a_pipeline_of_task_jobs_makes_a_recipe_of_task_jobs() -> None:
    task_jobs = {"pipeline": {"jobs": {"module": "reef.train.jobs.generated_tasks:GeneratedTaskJobData"}}}

    assert not load_recipe(WeightTrainingRecipe, {}, {}).trains_task_jobs
    recipe = load_recipe(WeightTrainingRecipe, task_jobs, {})
    assert recipe.trains_task_jobs
    # A task rolls out with the weights that train it, so no sample of it lags.
    assert recipe.max_artifact_lag is None
    with pytest.raises(RecipeConfigError, match="job_parameter_kinds must name task"):
        load_recipe(WeightTrainingRecipe, {**task_jobs, "data": {"job_parameter_kinds": ["trajectory"]}}, {})
