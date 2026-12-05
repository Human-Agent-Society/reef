"""Config fields: one dataclass field is the whole configuration surface.

Covers the field-metadata mechanism (``reef.recipe.config_fields``): key and env
derivation, type-aware casting from the annotation, precedence, and the loud
failures for values nothing would consume.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

import pytest
import yaml
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT, live_objects
from tests.support.staged_recipe import StagedRecipe
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples
from tests.support.trainers import recipe_trainer

from recipes.tttd.slime.algorithm import TttdAlgorithm
from recipes.tttd.tinker import TttdTinkerAlgorithm
from reef.config.layout import translate_override_key
from reef.config.training import training_recipe_config
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.config import config_arguments
from reef.core.plugins import PluginConfigError
from reef.evaluation.activation import AlwaysActivate
from reef.recipe import RecipeConfigError, config_field
from reef.recipe.base import WeightTrainingRecipe
from reef.recipe.config import stage_config_in_pipeline
from reef.recipe.config_fields import resolve_config_field_values
from reef.recipe.loading import load_recipe
from reef.recipe.stages import PipelineSettings, PipelineSpec, pipeline_section
from reef.samples import NoSamples
from reef.samples.context import PipelineContext
from reef.train.jobs import NoJobData
from reef.train.jobs.traces import TraceJobData, TraceJobDataSettings


@dataclass(frozen=True)
class ConfiguredRecipe(WeightTrainingRecipe):
    """Every supported config field annotation on one recipe."""

    _: KW_ONLY
    batch_size: int = config_field(4, env="REEF_CONFIGURED_BATCH_SIZE")
    temperature: float = config_field(1.0, env="REEF_CONFIGURED_TEMPERATURE")
    strict: bool = config_field(False, env="REEF_CONFIGURED_STRICT")
    label: str = config_field("default", env="REEF_CONFIGURED_LABEL")
    name: str = "configured"

    @classmethod
    def default_parameters(cls, algorithm_backend):
        return {kind: {"objective": "sft"} for kind in ("trajectory", "task")}


@pytest.mark.unit
def test_config_fields_declare_the_whole_configuration_surface() -> None:
    config_fields = {argument.name: argument for argument in config_arguments(ConfiguredRecipe)}

    assert sorted(config_fields) == [
        "batch_size",
        "job_parameters",
        "label",
        "strict",
        "temperature",
        "training_mode",
    ]
    assert config_fields["batch_size"].env == "REEF_CONFIGURED_BATCH_SIZE"
    assert config_fields["batch_size"].default == 4


@pytest.mark.unit
def test_config_field_precedence_is_config_over_environment_over_default() -> None:
    environ = {"REEF_CONFIGURED_BATCH_SIZE": "8"}

    assert resolve_config_field_values(ConfiguredRecipe, {}, {})["batch_size"] == 4
    assert resolve_config_field_values(ConfiguredRecipe, {}, environ)["batch_size"] == 8
    assert resolve_config_field_values(ConfiguredRecipe, {"batch_size": 2}, environ)["batch_size"] == 2


@pytest.mark.unit
def test_config_field_casting_is_type_aware_for_every_annotation() -> None:
    values = resolve_config_field_values(
        ConfiguredRecipe,
        {"batch_size": "16", "temperature": "0.25", "strict": "true", "label": "run-a"},
        {},
    )

    assert values == {
        "batch_size": 16,
        "job_parameters": None,
        "training_mode": "auto",
        "temperature": 0.25,
        "strict": True,
        "label": "run-a",
    }


@pytest.mark.unit
def test_float_config_field_parses_negative_infinity_from_yaml_and_env() -> None:
    # An accept-everything score bar is float("-inf"); the operator must be
    # able to spell it explicitly through both config field channels. YAML's native
    # spelling is `-.inf` (parsed as a float by safe_load), and the
    # environment fallback arrives as the string "-inf" — both must reach the
    # recipe as float("-inf") rather than needing a sentinel.
    yaml_value = yaml.safe_load("temperature: -.inf")
    assert yaml_value == {"temperature": float("-inf")}

    assert resolve_config_field_values(ConfiguredRecipe, yaml_value, {})["temperature"] == float("-inf")
    environ = {"REEF_CONFIGURED_TEMPERATURE": "-inf"}
    assert resolve_config_field_values(ConfiguredRecipe, {}, environ)["temperature"] == float("-inf")


@pytest.mark.unit
def test_float_config_field_survives_service_config_uncast() -> None:
    # The old service layer int()-cast every recipe setting, silently
    # truncating floats; the config field's annotation now owns the cast.
    config = training_recipe_config(ConfiguredRecipe, {"temperature": 0.25}, model_path="/models/demo")
    assert config["data"]["temperature"] == 0.25

    interpolated = training_recipe_config(ConfiguredRecipe, {"temperature": "0.25"}, model_path="/models/demo")
    assert interpolated["data"]["temperature"] == "0.25"  # Translation leaves parsing to field resolution.

    recipe = load_recipe(ConfiguredRecipe, interpolated, {})
    assert recipe.temperature == 0.25
    assert isinstance(recipe.temperature, float)


@pytest.mark.unit
def test_the_loader_resolves_every_config_field_source() -> None:
    recipe = load_recipe(
        ConfiguredRecipe,
        {"data": {"batch_size": 2}},
        {"REEF_CONFIGURED_TEMPERATURE": "0.5", "REEF_CONFIGURED_STRICT": "1"},
    )

    assert (recipe.batch_size, recipe.temperature, recipe.strict, recipe.label) == (2, 0.5, True, "default")


@pytest.mark.unit
def test_service_config_rejects_settings_no_config_field_consumes() -> None:
    with pytest.raises(RecipeConfigError) as excinfo:
        training_recipe_config(ConfiguredRecipe, {"group_size": 2, "batch_size": 1}, model_path="/models/demo")

    message = str(excinfo.value)
    assert "ConfiguredRecipe does not consume reef.group_size" in message
    # The error lists what the recipe does consume.
    for known in (
        "reef.batch_size",
        "reef.temperature",
        "reef.strict",
        "reef.label",
    ):
        assert known in message


@pytest.mark.unit
def test_data_section_reads_either_spelling_and_refuses_both() -> None:
    """A deployment file writes group-size where the field is group_size; naming a field twice is a mistake."""
    resolved = resolve_config_field_values(ConfiguredRecipe, {"batch-size": 2, "temperature": 0.5}, {})
    assert resolved["batch_size"] == 2 and resolved["temperature"] == 0.5
    with pytest.raises(RecipeConfigError, match="names the field 'batch_size' twice"):
        resolve_config_field_values(ConfiguredRecipe, {"batch-size": 2, "batch_size": 3}, {})


@pytest.mark.unit
def test_data_section_rejects_keys_no_config_field_consumes() -> None:
    with pytest.raises(
        RecipeConfigError, match=r"does not consume config key.*'group_size'.*known ConfiguredRecipe config fields"
    ):
        load_recipe(ConfiguredRecipe, {"data": {"group_size": 2}}, {})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"batch_size": "eight"}, r"reef\.batch_size must be a valid int"),
        ({"batch_size": 2.5}, r"reef\.batch_size must be a valid int"),
        ({"temperature": "warm"}, r"reef\.temperature must be a valid float"),
        ({"strict": "maybe"}, r"reef\.strict must be a valid bool"),
        ({"label": 3}, r"reef\.label must be a string"),
    ],
)
def test_service_config_names_the_setting_and_the_expected_type(settings, match) -> None:
    with pytest.raises(RecipeConfigError, match=match):
        config = training_recipe_config(ConfiguredRecipe, settings, model_path="/models/demo")
        resolve_config_field_values(ConfiguredRecipe, config["data"], {})


@pytest.mark.unit
def test_invalid_field_values_surface_as_recipe_config_errors() -> None:
    # __post_init__ range checks (ValueError on direct construction) become
    # RecipeConfigError on the configuration path.
    with pytest.raises(RecipeConfigError, match="invalid ConfiguredRecipe configuration: training_mode must be"):
        load_recipe(ConfiguredRecipe, {"data": {"training_mode": "never"}}, {})


@pytest.mark.unit
def test_the_recipe_config_refuses_max_staleness() -> None:
    with pytest.raises(RecipeConfigError, match=r"does not consume config key.*'max_staleness'"):
        load_recipe(ConfiguredRecipe, {"data": {"max-staleness": 2}}, {})


@pytest.mark.unit
def test_a_stage_setting_in_the_recipe_config_is_refused_with_its_pipeline_key() -> None:
    from recipes.sao import SAORecipe
    from reef.samples.context import PipelineContext

    with pytest.raises(RecipeConfigError, match="does not consume"):
        load_recipe(SAORecipe, {"data": {"batch_size": 4}}, {})
    # The stage's own range check fails when the pipeline builds.
    recipe = load_recipe(SAORecipe, {"pipeline": {"sample2job": {"config": {"buffer_size": -1}}}}, {})
    with pytest.raises(PluginConfigError, match="buffer_size must be None or a positive int"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("math"))


@pytest.mark.unit
def test_config_field_annotations_outside_the_supported_scalars_fail_at_declaration() -> None:
    @dataclass(frozen=True)
    class BadRecipe(WeightTrainingRecipe):
        _: KW_ONLY
        sizes: list = config_field(None)  # noqa: RUF009 - the invalid declaration under test

    with pytest.raises(TypeError, match="unsupported config field type: sizes"):
        config_arguments(BadRecipe)


@pytest.mark.unit
def test_default_build_uses_declared_stages_and_their_pipeline_config() -> None:
    stages = PipelineSettings.from_setting(
        {"sample2job": {"config": {"job_samples": 2, "buffer_size": 8}}}, spec=StagedRecipe.pipeline_spec(), environ={}
    )
    recipe = StagedRecipe(pipeline_stages=stages)
    trainer = recipe_trainer(recipe, live_objects(), "scenario", memory_records("scenario"), root=STUB_ROOT)

    assert isinstance(trainer.pipeline.samples, ThresholdSamples)
    assert isinstance(trainer.pipeline.jobs, ThresholdJobData)
    assert trainer.job_loop is not None
    # With no activation section, every artifact that training makes serves.
    assert isinstance(recipe.activation_rule(), AlwaysActivate)
    assert trainer.pipeline.context.job_parameters["trajectory"]["objective"] == "sft"
    # The job size and the buffer size come from the stage config.
    assert (trainer.job_samples, trainer.pipeline.buffer_size) == (2, 8)


@pytest.mark.unit
def test_the_pipeline_section_names_its_stages_samples_and_jobs_and_reads_their_older_keys() -> None:
    spec = PipelineSpec(samples=ThresholdSamples, jobs=ThresholdJobData)
    new = PipelineSettings.from_setting({"jobs": {"config": {"job_samples": 2}}}, spec=spec, environ={})
    older = PipelineSettings.from_setting({"sample2job": {"config": {"job_samples": 2}}}, spec=spec, environ={})
    assert new == older and new.jobs.config == {"job_samples": 2}
    assert pipeline_section({"record2sample": {}, "sample2job": {}}) == {"samples": {}, "jobs": {}}
    with pytest.raises(PluginConfigError, match="sets the jobs stage under jobs and under sample2job; keep jobs"):
        pipeline_section({"jobs": {}, "sample2job": {}})
    with pytest.raises(PluginConfigError, match=r"unknown key\(s\) record2record; expected samples, jobs"):
        pipeline_section({"record2record": {}})
    # A file's section, and a command-line override, get the new keys.
    resolved = stage_config_in_pipeline({"recipe": {"jobs": {"job-samples": 4}}, "pipeline": {"record2sample": {}}})
    assert resolved["pipeline"] == {"samples": {}, "jobs": {"config": {"job-samples": 4}}}
    assert translate_override_key("pipeline.sample2job.config.job_samples") == "pipeline.jobs.config.job_samples"
    assert translate_override_key("pipeline.record2sample") == "pipeline.samples"
    assert translate_override_key("pipeline.samples.config.window") == "pipeline.samples.config.window"


@pytest.mark.unit
def test_a_harness_jobs_class_holds_the_settings_that_it_parsed() -> None:
    stage = TraceJobData.from_config(
        {"job_samples": 3, "evaluation_split": True},
        context=PipelineContext("s", job_parameters={"trajectory": {}}),
        samples=NoSamples(),
        environ={},
    )
    assert stage.settings == TraceJobDataSettings(job_samples=3, evaluation_split=True)
    assert (stage.job_samples, stage.evaluation_split) == (3, True)


@pytest.mark.unit
def test_the_default_recipe_sends_the_configured_job_parameters_with_every_job() -> None:
    config = {"job_parameters": {"scheduling": {"packing_length": 4096}, "save_interval": 50}}
    job_parameters = resolve_config_field_values(StagedRecipe, config, {})["job_parameters"]
    recipe = StagedRecipe(job_parameters=job_parameters)

    expected = {
        "scheduling": {"packing_length": 4096},
        "save_interval": 50,
        "objective": "sft",
    }
    assert recipe.parameters_by_kind("slime") == {"trajectory": expected, "task": expected}
    # Reef reads no parameter: the configured parameters win over the recipe's, key by key.
    other = StagedRecipe(job_parameters={"objective": "other"})
    assert other.parameters_by_kind("slime")["trajectory"] == {"objective": "other"}


@dataclass(frozen=True)
class SftRecipe(StagedRecipe):
    """A staged recipe that names its algorithm, so it takes the algorithm's options."""

    algorithm = "sft"


@dataclass(frozen=True, kw_only=True)
class ClassAlgorithmRecipe(WeightTrainingRecipe):
    """A recipe whose algorithm is one class for each backend."""

    algorithm = (TttdAlgorithm, TttdTinkerAlgorithm)


@pytest.mark.unit
def test_the_recipes_algorithm_options_reach_each_job_that_trains_its_algorithm() -> None:
    options = {"label-smoothing": 0.1, "skip-response-tokens": "3", "normalize": True}
    recipe = load_recipe(SftRecipe, {"data": {}, "algorithm": options}, {})
    assert recipe.algorithm_options == options
    expected = {"objective": "sft", "algorithm_options": options}
    assert recipe.parameters_by_kind("slime") == {"trajectory": expected, "task": expected}
    # The options belong to the recipe's algorithm: a kind that the config gives another objective has none.
    other = SftRecipe(job_parameters={"objective": "other"}, algorithm_options=options)
    assert other.parameters_by_kind("slime")["trajectory"] == {"objective": "other"}
    # The job_parameters config may give the options itself.
    configured = SftRecipe(job_parameters={"algorithm_options": {"normalize": False}}, algorithm_options=options)
    assert configured.parameters_by_kind("slime")["task"] == {
        "objective": "sft",
        "algorithm_options": {"normalize": False},
    }
    # A class algorithm's options go with the reference of the backend's class, which each job names.
    classes = ClassAlgorithmRecipe(algorithm_options=options)
    for backend, algorithm in (("slime", TttdAlgorithm), ("tinker", TttdTinkerAlgorithm)):
        reference = f"{algorithm.__module__}:{algorithm.__qualname__}"
        assert classes.parameters_by_kind(backend)["trajectory"] == {
            "objective": reference,
            "algorithm_options": options,
        }
    named = ClassAlgorithmRecipe(job_parameters={"objective": "tttd"}, algorithm_options=options)
    assert named.parameters_by_kind("slime")["trajectory"] == {"objective": "tttd"}


@pytest.mark.unit
def test_a_recipe_without_algorithm_options_keeps_its_job_parameters_and_job_ids() -> None:
    from tests.support.runtime_stubs import StubTrainingComponent

    from reef.control.trainers.job_loop import JobLoop, JobLoopState
    from reef.core.job_data import JobData

    recipe = load_recipe(SftRecipe, {"data": {}}, {})
    assert recipe.algorithm_options == {}
    # A built-in name is the objective on every backend: its jobs keep their parameters and their IDs.
    for backend in ("slime", "tinker", None):
        assert (
            recipe.parameters_by_kind(backend)
            == SftRecipe.configured_parameters(None, backend)
            == {
                "trajectory": {"objective": "sft"},
                "task": {"objective": "sft"},
            }
        )
    loop, state, data = JobLoop(StubTrainingComponent(), scenario="s"), JobLoopState("w0"), JobData("s:1")
    parameters = recipe.parameters_by_kind("tinker")["trajectory"]
    assert loop.job_id(state, "w0", data, parameters) == loop.job_id(state, "w0", data, {"objective": "sft"})
    with_options = SftRecipe(algorithm_options={"label-smoothing": 0.1}).parameters_by_kind("slime")["trajectory"]
    assert loop.job_id(state, "w0", data, with_options) != loop.job_id(state, "w0", data, parameters)
    # A class algorithm's jobs name the backend's class: the job of each backend is another job.
    classes = ClassAlgorithmRecipe()
    slime, tinker = (classes.parameters_by_kind(backend)["trajectory"] for backend in ("slime", "tinker"))
    assert loop.job_id(state, "w0", data, slime) != loop.job_id(state, "w0", data, tinker)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("recipe_class", "options", "message"),
    [
        (StagedRecipe, {"label-smoothing": 0.1}, r"StagedRecipe names no algorithm, so recipe\.algorithm"),
        (SftRecipe, ["label-smoothing"], "maps each option name"),
        (SftRecipe, {"label-smoothing": [0.1]}, "maps each option name"),
        (SftRecipe, {"": 0.1}, "maps each option name"),
    ],
)
def test_malformed_algorithm_options_or_options_without_an_algorithm_are_refused(
    recipe_class, options, message
) -> None:
    with pytest.raises(RecipeConfigError, match=message):
        load_recipe(recipe_class, {"data": {}, "algorithm": options}, {})


@pytest.mark.unit
def test_a_weight_recipe_without_job_samples_fails_its_build() -> None:
    with pytest.raises(PluginConfigError, match=r"set recipe\.jobs\.job-samples"):
        recipe_trainer(StagedRecipe(), live_objects(), "scenario", memory_records("scenario"), root=STUB_ROOT)


@pytest.mark.unit
def test_default_build_requires_a_jobs_stage() -> None:

    @dataclass(frozen=True)
    class NoJobsRecipe(WeightTrainingRecipe):
        # A weight recipe's default holds the samples as they come; this recipe names the class that makes no job.
        jobs = NoJobData

        @classmethod
        def default_parameters(cls, algorithm_backend):
            return {kind: {"objective": "sft"} for kind in ("trajectory", "task")}

    with pytest.raises(TypeError, match=r"names the jobs class NoJobData.*keep the default$"):
        recipe_trainer(NoJobsRecipe(), live_objects(), "scenario", memory_records("scenario"), root=STUB_ROOT)


@pytest.mark.unit
def test_opd_config_keeps_objective_options_out_of_recipe_fields() -> None:
    from recipes.opd import OPDRecipe

    # The stage settings belong to the pipeline section, and the objective options to the backend.
    for name in ("batch_size", "max_teacher_tokens", "teacher_checkpoint", "tokenizer_path"):
        assert name not in {argument.name for argument in config_arguments(OPDRecipe)}
