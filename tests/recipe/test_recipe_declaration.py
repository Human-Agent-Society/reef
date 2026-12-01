"""A weight recipe declares four classes: ``report``, ``samples``, ``algorithm`` and ``evaluation``. The data of a
job, ``jobs``, belongs to the samples and has a default."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

import pytest

from reef.core.activation import MadeArtifact
from reef.core.config import config_option
from reef.core.evaluation import (
    Evaluation,
    PolicyEvaluation,
    PolicyHarness,
    PolicyModel,
    RolloutScore,
    RolloutScores,
    VersionScores,
)
from reef.core.job_data import JobData, Sample, SampleKind
from reef.core.plugins import PluginConfigError, PluginSettings
from reef.core.reports import ReportBase
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, EvaluationActivation, NeverActivate
from reef.recipe import Recipe, WeightTrainingRecipe, load_recipe
from reef.recipe.config import stage_config_in_pipeline
from reef.recipe.errors import RecipeConfigError
from reef.samples import (
    GroupDecision,
    NoSamples,
    Record2Sample,
    ReportContext,
    ReportGrouping,
    ReportSamples,
    SkippedReport,
)
from reef.samples.context import PipelineContext
from reef.testing import OfflinePipeline
from reef.train.objectives import RecipeObjectives, declared_algorithms, declared_objectives
from reef.train.pipeline import PipelineSpec
from reef.train.sample2job import DistillJobData, NoJobData, Sample2Job, Sample2JobSettings
from reef.train.slime_backend import objectives as slime_objectives
from reef.train.slime_backend.algorithm import SlimeAlgorithm
from reef.train.slime_backend.objectives import SlimeObjective
from reef.train.slime_backend.schedule import StepScheduling
from reef.train.slime_backend.signals import TrainingSignal as SlimeSignal
from reef.train.tinker_backend.losses import TinkerAlgorithm
from reef.train.tinker_backend.objectives import TinkerObjective
from reef.train.tinker_backend.signals import TrainingSignal as TinkerSignal


@dataclass(frozen=True)
class ScoredReport(ReportBase):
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
class NewestFirstSettings(Sample2JobSettings):
    """The settings of ``NewestFirst``: whether the newest sample comes first."""

    reverse: bool = config_option(True, help="Put the newest sample first.")


class NewestFirst(Sample2Job):
    """A job-data stage with settings and no ``from_config`` of its own."""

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

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> SlimeSignal:
        if len(data.samples) < 2:
            return SlimeSignal("skip", {})
        return super().prepare_job(data, state)


class MySlimeObjective(SlimeObjective):
    name = "mine"
    loss_family = "mine"

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> SlimeSignal:
        return SlimeSignal("train", {})


class MyTinkerAlgorithm(TinkerAlgorithm):
    name = "mine"

    def inputs(self, rows: Any, advantages: Any, base_logprobs: Any) -> Any:
        return {}


class MyTinkerObjective(TinkerObjective):
    name = "mine"
    loss_family = "mine"

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TinkerSignal:
        return TinkerSignal("train", {})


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
class OlderRecipe(WeightTrainingRecipe):
    """A recipe in the older form: a separate objective class prepares each job."""

    name: str = "older"
    objective = (MySlimeObjective, MyTinkerObjective)
    algorithm = (MyAlgorithm, MyTinkerAlgorithm)


def module_reference(declared: type) -> str:
    return f"{__name__}:{declared.__name__}"


@pytest.mark.unit
def test_the_declared_classes_are_what_each_service_reads() -> None:
    recipe = load_recipe(DeclaredRecipe, {"pipeline": {"sample2job": {"config": {"job-samples": 2}}}}, {})
    # control: the report type.
    assert recipe.report_type is ScoredReport
    # samples and control: the two stages.
    assert DeclaredRecipe.pipeline_spec() == PipelineSpec(record2sample=KeptRuns, sample2job=NewestFirst)
    # training: each job names the algorithm, and each backend imports its class by reference.
    assert DeclaredRecipe.default_parameters() == {"trajectory": {"objective": "mine"}, "task": {"objective": "mine"}}
    assert DeclaredRecipe.objectives == {
        "slime": RecipeObjectives({"mine": module_reference(MyAlgorithm)}, {"mine": module_reference(MyAlgorithm)}),
        "tinker": RecipeObjectives(
            {"mine": module_reference(MyTinkerAlgorithm)}, {"mine": module_reference(MyTinkerAlgorithm)}
        ),
    }


@pytest.mark.unit
def test_the_evaluation_class_decides_whether_a_new_version_serves() -> None:
    settings = {"pipeline": {"sample2job": {"config": {"job-samples": 2}}}}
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
    assert OlderRecipe.evaluation is AlwaysActivate
    assert isinstance(load_recipe(OlderRecipe, settings, {}).activation_rule(), AlwaysActivate)

    with pytest.raises(TypeError, match=r"Broken\.evaluation is an Evaluation class"):
        type("Broken", (WeightTrainingRecipe,), {"evaluation": "always"})

    class BetterThanCurrent(Evaluation):
        sides = ("candidate", "current")

        def accepts(self, scores: VersionScores) -> bool:
            return (scores.mean_score or 0.0) > (scores.current_mean_score or 0.0)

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
def test_the_algorithm_class_prepares_each_job_and_checks_its_schedule() -> None:
    recipe = load_recipe(DeclaredRecipe, {"pipeline": {"sample2job": {"config": {"job-samples": 1}}}}, {})
    pipeline = OfflinePipeline(recipe)
    receipt = pipeline.call([{"role": "user", "content": "a"}], "answer")
    pipeline.report([receipt], score=1.0)
    job = pipeline.next_job()
    assert job is not None
    # Slime: MyAlgorithm.prepare_job skips a job of one sample. Tinker: the default trains every job.
    assert pipeline.prepare(job, "slime").action == "skip"
    tinker_signal = pipeline.prepare(job, "tinker", {"steps": 4})
    assert (tinker_signal.action, tinker_signal.next_algorithm_state) == ("train", {"steps": 5})

    objective = slime_objectives.resolve_objective("mine", DeclaredRecipe.objectives["slime"])
    assert (objective.name, objective.loss_family, objective.rollout_unit) == ("mine", "mine", "sample")
    with pytest.raises(ValueError, match="does not support 2 epochs"):
        objective.validate_scheduling(StepScheduling(epochs=2))


@pytest.mark.unit
def test_an_algorithm_with_a_name_of_its_own_is_selected_by_that_name() -> None:
    class Renamed(MyAlgorithm):
        name = "renamed"

    name, provided = declared_algorithms(Renamed)
    reference = f"{__name__}:{Renamed.__qualname__}"
    assert name == "renamed"
    assert provided == {"slime": RecipeObjectives({"renamed": reference}, {"mine": reference})}


@pytest.mark.unit
def test_a_recipe_in_the_older_form_keeps_its_objective_classes() -> None:
    assert OlderRecipe.default_parameters()["trajectory"] == {"objective": "mine"}
    assert OlderRecipe.objectives == {
        "slime": RecipeObjectives(
            {"mine": module_reference(MySlimeObjective)}, {"mine": module_reference(MyAlgorithm)}
        ),
        "tinker": RecipeObjectives(
            {"mine": module_reference(MyTinkerObjective)}, {"mine": module_reference(MyTinkerAlgorithm)}
        ),
    }
    # The objective class prepares the job, not the algorithm's prepare_job.
    objective = slime_objectives.resolve_objective("mine", OlderRecipe.objectives["slime"])
    assert isinstance(objective, MySlimeObjective)


@pytest.mark.unit
def test_a_stage_reads_its_settings_without_a_constructor_of_its_own() -> None:
    config = {
        "pipeline": {
            "record2sample": {"config": {"min-score": 0.8}},
            "sample2job": {"config": {"job-samples": 2}},
        }
    }
    pipeline = OfflinePipeline(load_recipe(DeclaredRecipe, config, {}))
    assert pipeline.pipeline.record2sample.settings == KeptRunsSettings(min_score=0.8)
    assert pipeline.pipeline.sample2job.settings == NewestFirstSettings(job_samples=2)
    for question, score in (("a", 0.9), ("b", 0.7), ("c", 1.0)):
        receipt = pipeline.call([{"role": "user", "content": question}], "answer")
        pipeline.report([receipt], score=score)

    # The run below min-score made no sample, and the job holds the newest sample first.
    first, second = pipeline.samples()
    job = pipeline.next_job()
    assert job is not None and job.data.samples == (second, first)
    assert job.parameters == {"objective": "mine"}
    assert pipeline.prepare(job, "slime").action == "train"
    assert pipeline.prepare(job, "tinker").action == "train"


@pytest.mark.unit
def test_a_grouping_reads_the_settings_of_a_stage_without_a_constructor_of_its_own() -> None:
    deployment = {"recipe": {"samples": {"group-size": 3}, "jobs": {"job-samples": 3}}}
    recipe = load_recipe(GroupedRecipe, {"pipeline": stage_config_in_pipeline(deployment)["pipeline"]}, {})
    pipeline = OfflinePipeline(recipe)
    stage = pipeline.pipeline.record2sample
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
    recipe = load_recipe(DeclaredRecipe, {"pipeline": {"record2sample": {"config": {"minimum": 1}}}}, {})
    with pytest.raises(PluginConfigError, match="minimum"):
        OfflinePipeline(recipe)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("base", "old_reference", "new_reference"),
    [
        (Record2Sample, "reef.recipe.sft.stages:SFTSamples", "reef.recipe.sft.samples:SFTSamples"),
        (Sample2Job, "reef.recipe.sft.stages:SFTJobData", "reef.recipe.sft.jobs:SFTJobData"),
        (Sample2Job, "reef.recipe.dataset.stages:DatasetJobData", "reef.recipe.dataset.jobs:DatasetJobData"),
        (
            Record2Sample,
            "reef.recipe.generated_tasks.stages:GeneratedTaskSamples",
            "reef.recipe.generated_tasks.samples:GeneratedTaskSamples",
        ),
        (
            Sample2Job,
            "reef.recipe.generated_tasks.stages:GeneratedTaskJobData",
            "reef.recipe.generated_tasks.jobs:GeneratedTaskJobData",
        ),
    ],
)
def test_a_deployment_file_can_name_a_built_in_stage_by_its_old_path(
    base: type[Record2Sample] | type[Sample2Job], old_reference: str, new_reference: str
) -> None:
    old_class = base.resolve_class(old_reference, setting="pipeline")
    assert old_class is base.resolve_class(new_reference, setting="pipeline")
    assert f"{old_class.__module__}:{old_class.__name__}" == new_reference


def test_a_recipe_without_declarations_makes_no_sample_and_names_no_algorithm() -> None:
    # The data of a job has a default, the samples as they come: a recipe names a jobs class only to arrange them.
    assert WeightTrainingRecipe.pipeline_spec() == PipelineSpec(record2sample=NoSamples, sample2job=DistillJobData)
    assert Recipe.pipeline_spec() == PipelineSpec(record2sample=NoSamples, sample2job=NoJobData)
    assert WeightTrainingRecipe.default_parameters() == {}
    assert WeightTrainingRecipe.objectives == {}


@pytest.mark.unit
def test_a_name_selects_a_built_in_algorithm() -> None:
    assert declared_algorithms("sft") == ("sft", {})
    assert declared_objectives(None, "sft") == ("sft", {})
    # The older form: a named objective, alone or with the name of its algorithm.
    assert declared_objectives("sft", None) == ("sft", {})
    assert declared_objectives("sft", "sft") == ("sft", {})
    # One objective class with the built-in algorithm that it names.
    name, provided = declared_objectives(MySlimeObjective, "mine")
    assert name == "mine" and provided == {"slime": RecipeObjectives({"mine": module_reference(MySlimeObjective)})}


@pytest.mark.unit
def test_a_hook_that_a_recipe_still_overrides_wins() -> None:
    @dataclass(frozen=True, kw_only=True)
    class OldStyle(WeightTrainingRecipe):
        objective = MySlimeObjective
        objectives = {"slime": RecipeObjectives({"other": "pkg.module:Other"})}

        @classmethod
        def pipeline_spec(cls) -> PipelineSpec:
            return PipelineSpec(record2sample=ReportSamples, sample2job=DistillJobData)

        @classmethod
        def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
            return {"trajectory": {"objective": "other"}}

    assert OldStyle.pipeline_spec().sample2job is DistillJobData
    assert OldStyle.default_parameters() == {"trajectory": {"objective": "other"}}
    assert OldStyle.objectives == {"slime": RecipeObjectives({"other": "pkg.module:Other"})}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("objective", "algorithm", "message"),
    [
        (None, "", "non-empty name"),
        (None, MySlimeObjective, "a name or algorithm classes"),
        (None, (MyAlgorithm, MyAlgorithm), "two for slime"),
        (None, SlimeAlgorithm, "declares no name"),
        ("", None, "non-empty name"),
        ("sft", MyAlgorithm, "name the objective's class"),
        (MyAlgorithm, None, "a name or objective classes"),
        ((MySlimeObjective, MySlimeObjective), None, "two for slime"),
        (MySlimeObjective, "sft", "trains the algorithm 'mine'"),
        (MySlimeObjective, MyTinkerAlgorithm, "no algorithm of the recipe's objective on tinker"),
        (MySlimeObjective, MySlimeObjective, "a name or algorithm classes"),
    ],
)
def test_a_declaration_that_does_not_fit_is_refused(objective: Any, algorithm: Any, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        declared_objectives(objective, algorithm)


@pytest.mark.unit
def test_a_recipe_class_with_a_wrong_declaration_is_refused_when_it_is_defined() -> None:
    with pytest.raises(TypeError, match="a name or algorithm classes"):

        @dataclass(frozen=True, kw_only=True)
        class Wrong(WeightTrainingRecipe):
            algorithm = MySlimeObjective  # type: ignore[assignment]  # the refused value
