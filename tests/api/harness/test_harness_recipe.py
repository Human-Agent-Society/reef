"""Guarantees of the harness evolution recipe: the ``evolution`` section and its ``evaluation`` section, the seed, the
task sources, the stages, and the trainer it builds. ``test_harness_jobs.py`` tests the jobs themselves, which need no
recipe."""

from __future__ import annotations

import dataclasses
import json
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from tests.api.harness.test_harness_jobs import AnyCandidateScore, KeepByMean
from tests.support.harness_jobs import (
    COMPONENT,
    MODEL,
    PI_SEED,
    FixedScorer,
    IdleMethod,
    NoCollection,
    TreeArtifacts,
    changed_rules,
    harness_component,
    head_of,
    job_policy,
    make_pi_binary,
    objects_of,
    runtime,
)
from tests.support.harness_recipes import (
    build_harness_backend,
    configured_live,
    evolution_config,
    harness_recipe,
    seed_root,
)
from tests.support.harness_service import job_backend
from tests.support.records import memory_records
from tests.support.samples import sample_store
from tests.support.task_split import write_split_manifest
from tests.support.trainers import recipe_trainer
from tests.support.trajectories import recorded_trajectory

from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.registry import recipe_class_for
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import Trainer
from reef.core.errors import ConfigError
from reef.core.plugins import PluginConfigError
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.tasks.harbor import HarborTask, write_harbor_task
from reef.core.tasks.split import TaskSplit
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.evaluation.harness.policy import ComparePolicy, FloorPolicy
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.inference.contracts import InferenceRuntime
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.storage.data.items import NewItem
from reef.storage.scenario.samples import StoredSample
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.harness_backend.job_values import ComponentArtifacts
from reef.train.harness_backend.settings import EvolutionSettings, HarnessJobSettings
from reef.train.harness_backend.state import HarnessState
from reef.train.jobs.traces import TraceJobData, TrainTaskJobData

MARKER = TreePatch(changed_rules("marker rules\n"))
#: The models a scorer receives in a run worker's tests: the deployment's served model alone.
MODELS = ModelBindings(served=MODEL)
#: Where the run worker launches the harness; the tests spy on it.
RUN_RUN = "reef.evaluation.harness.runner.run_task"
#: The module of the test plugins that ``evolution_config`` names.
SUPPORT = "tests.support.harness_jobs"


def from_config(
    settings: dict[str, Any], runtime: InferenceRuntime | None = None
) -> tuple[HarnessEvolutionRecipe, LiveObjects]:
    """The recipe of ``settings``, and the live objects with ``runtime`` and the recipe's harness training
    component, as the service builds them."""
    recipe = load_recipe(HarnessEvolutionRecipe, settings, {})
    assert isinstance(recipe, HarnessEvolutionRecipe)
    live = configured_live(
        recipe,
        LiveObjects(runtime=runtime),
        harness=settings.get("harness"),
        execution=settings,
        sandbox=settings.get("sandbox"),
    )
    return recipe, live


def artifacts_for(recipe: HarnessEvolutionRecipe) -> ComponentArtifacts:
    return ComponentArtifacts(TreeArtifacts(recipe.seed), COMPONENT)


def backend_of(recipe: HarnessEvolutionRecipe, live: LiveObjects) -> HarnessBackend:
    return build_harness_backend(recipe, live)


def write_task(root: Path, name: str) -> Path:
    return write_harbor_task(
        HarborTask(
            name=name,
            files={
                "instruction.md": f"task {name}",
                "tests/test.sh": "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n",
                "environment/Dockerfile": "FROM python:3.12-slim\n",
            },
        ),
        root,
    )


# -- the evolution section and its plugins -------------------------------------------------------


def test_recipe_resolves_by_dotted_reference() -> None:
    assert recipe_class_for("reef.control.recipe.harness:HarnessEvolutionRecipe") is HarnessEvolutionRecipe
    assert recipe_class_for("harness_evolve") is None


def test_a_deployment_names_its_plugins_by_reference_or_by_module_and_config() -> None:
    built, live = from_config(evolution_config())
    component = harness_component(live)
    assert isinstance(objects_of(component).method, IdleMethod) and isinstance(
        objects_of(component).scorer, FixedScorer
    )
    assert (
        objects_of(component).collector is None and built.seed == HarnessTree({}) and built.default_start().files == {}
    )
    _, collecting = from_config(
        evolution_config(
            method={"module": f"{SUPPORT}:IdleMethod", "config": {}},
            evaluation={"collect_failures": True, "collector": f"{SUPPORT}:NoCollection"},
        )
    )
    component = harness_component(collecting)
    assert isinstance(objects_of(component).method, IdleMethod) and isinstance(
        objects_of(component).collector, NoCollection
    )
    # The harness training component builds the plugins, so it refuses a setting that names none.
    with pytest.raises(ConfigError, match="IdleMethod takes no config"):
        from_config(evolution_config(method={"module": f"{SUPPORT}:IdleMethod", "config": {"depth": 2}}))
    with pytest.raises(ConfigError, match=r"evolution\.method"):
        from_config(evolution_config(method=f"{SUPPORT}:Missing"))
    with pytest.raises(RecipeConfigError, match="'evolution' config section"):
        from_config({})


def test_the_sections_parse_into_their_settings_over_the_defaults() -> None:
    defaults, _ = from_config(evolution_config())
    assert defaults.evolution == EvolutionSettings(method=f"{SUPPORT}:IdleMethod")
    assert defaults.evaluation_settings == EvaluationSettings(tasks=("t",), scorer=f"{SUPPORT}:FixedScorer")
    evolution = {
        "max_steps": 3,
        "max_failure_streak": 2,
        "max_model_calls_per_step": 4,
        "max_runs_per_step": 5,
    }
    evaluation = {
        "statistic": "mean",
        "min_margin": 0.5,
        "repeats": 2,
        "task_timeout_s": 5,
        "forbid_residue": True,
        "collect_failures": True,
        "max_collected_tasks": 10,
        "max_collected_per_client": 0,
    }
    built, _ = from_config(evolution_config(evaluation=evaluation, adapter="codex", **evolution))
    # The adapter is the deployment's harness section's.
    assert built.adapter == "codex"
    assert built.evolution == dataclasses.replace(
        defaults.evolution,
        **evolution,
    )
    assert built.evaluation_settings == dataclasses.replace(
        defaults.evaluation_settings, **{**evaluation, "task_timeout_s": 5.0}
    )


#: Settings that refuse boot, by what is wrong, each with the words of its refusal.
INVALID_SETTINGS = {
    "unknown-field": ({"adaptor": "pi"}, "unknown config fields: adaptor"),
    "no-method": ({"method": None}, r"evolution\.method must name the HarnessAlgorithm"),
    # The jobs class's job_samples sets the size of a step; the evolution section has no batch_size.
    "batch-size": ({"batch_size": 2}, "evolution: unknown config fields: batch_size"),
    "run-budget": ({"max_runs_per_step": -1}, r"evolution\.max_runs_per_step must be at least 0"),
    "state-dir": ({"state_dir": " "}, r"harness\.state-dir must be a non-empty path"),
    # The activation section decides whether a kept tree serves; these evolution settings are gone.
    "served-model": ({"models": {"served": {"url": "http://x", "model": "m"}}}, "may not name a model 'served'"),
    "policy": ({"evaluation": {"policy": "best"}}, r"evaluation\.policy must be one of compare, floor, none"),
    "statistic": ({"evaluation": {"statistic": "median"}}, r"evaluation\.statistic must be one of wins, mean"),
    "margin": ({"evaluation": {"min_margin": -1}}, r"evaluation\.min_margin must be at least 0"),
    "floor-score": ({"evaluation": {"floor_score": 0}}, r"evaluation\.floor_score must be positive"),
    "repeats": ({"evaluation": {"repeats": 0}}, r"evaluation\.repeats must be at least 1"),
    "timeout": ({"evaluation": {"task_timeout_s": 0}}, r"evaluation\.task_timeout_s must be positive"),
    "residue-type": ({"evaluation": {"forbid_residue": "maybe"}}, r"evaluation\.forbid-residue must be a valid bool"),
    "collector-alone": (
        {"evaluation": {"collector": f"{SUPPORT}:NoCollection"}},
        r"collector applies only with evaluation\.collect_failures",
    ),
    "no-tasks": (
        {"evaluation": {"tasks": []}},
        "needs tasks, a task_manifest or imported_tasks unless its policy is none",
    ),
    "no-scorer": ({"evaluation": {"scorer": None}}, "requires a scorer unless the evaluation policy is none"),
}


@pytest.mark.parametrize(("section", "message"), INVALID_SETTINGS.values(), ids=INVALID_SETTINGS.keys())
def test_an_invalid_setting_refuses_boot_naming_it(section: dict, message: str) -> None:
    evaluation = section.get("evaluation")
    evolution = {key: value for key, value in section.items() if key != "evaluation"}
    # The recipe refuses a bad setting, and the harness training component a setting that names nothing it can build.
    with pytest.raises(ConfigError, match=message):
        from_config(evolution_config(evaluation=evaluation, **evolution))


def test_the_activation_section_names_the_rule_that_decides_whether_a_kept_tree_serves() -> None:
    """Whether a kept tree serves is the top-level ``activation`` section's rule, not an ``evolution`` setting."""

    def config(activation: dict | None = None, **evolution: Any) -> dict:
        built = evolution_config(**evolution)
        if activation is not None:
            built["activation"] = activation
        return built

    reviewed, _ = from_config(config({"module": "always", "config": {"review_kinds": ["extension"]}}))
    rule = reviewed.activation_rule()
    assert isinstance(rule, AlwaysActivate) and rule.review_kinds == {"extension"}
    default = from_config(config())[0].activation_rule()
    assert isinstance(default, AlwaysActivate) and default.review_kinds == frozenset()
    assert isinstance(from_config(config({"module": "never"}))[0].activation_rule(), NeverActivate)
    with pytest.raises(RecipeConfigError, match="review_kinds must be a list"):
        from_config(config({"module": "always", "config": {"review_kinds": "rules"}}))
    # review_kinds names parts of the adapter's tree; a name the tree does not have is refused.
    with pytest.raises(
        RecipeConfigError, match=r"activation\.config\.review_kinds names plugin, not a part of the pi tree"
    ):
        from_config(config({"module": "always", "config": {"review_kinds": ["plugin"]}}))[0].activation_rule()


class OtherMethod(IdleMethod):
    """A method that a deployment names in place of the recipe's own."""


class DeclaredRecipe(HarnessEvolutionRecipe):
    """A harness recipe in the standard form: it names its method and its publication policy."""

    algorithm = IdleMethod
    evaluation = KeepByMean


def declared_harness(tmp_path: Path) -> dict[str, Any]:
    """The deployment's harness section of ``declared_config``."""
    return declared_config(tmp_path)["harness"]


def declared_config(tmp_path: Path, **evaluation: Any) -> dict[str, Any]:
    """A deployment config of ``DeclaredRecipe`` that names neither the method nor the policy."""
    settings = evolution_config(
        evaluation=evaluation, binary=str(make_pi_binary(tmp_path)), state_dir=str(tmp_path / "state")
    )
    settings["evolution"].pop("method")
    return settings


def test_a_recipe_class_names_one_class_for_each_service(tmp_path: Path) -> None:
    built = load_recipe(DeclaredRecipe, declared_config(tmp_path, min_margin=0.5), {})
    assert isinstance(built, DeclaredRecipe)
    # Without a scored share, the job's settings have no min_scored_share; with one, they keep it.
    assert "min_scored_share" not in built.job_settings().to_json()["evaluation"]
    shared = load_recipe(DeclaredRecipe, declared_config(tmp_path, min_scored_share=0.5), {})
    assert isinstance(shared, DeclaredRecipe)
    assert shared.job_settings().to_json()["evaluation"]["min_scored_share"] == 0.5
    assert HarnessJobSettings.from_json(shared.job_settings().to_json()) == shared.job_settings()
    live = configured_live(built, LiveObjects(runtime=runtime()), harness=declared_harness(tmp_path))
    # control and samples: the report, the samples and the jobs of every harness recipe.
    assert built.report_type is ScoredRolloutReport
    stages = built.stages()
    assert (stages.samples.plugin_class, stages.jobs.plugin_class) == (ReportSamples, TraceJobData)
    # training: the recipe's method, without evolution.method in the deployment.
    assert type(objects_of(live).method) is IdleMethod
    # evaluation: the recipe's policy class, with its own default over the section's and the deployment's setting.
    assert (built.evaluation_settings.policy, built.evaluation_settings.statistic) == ("compare", "mean")
    trainer = recipe_trainer(
        built, live, "demo", memory_records("demo"), artifacts=artifacts_for(built), root=seed_root(built)
    )
    try:
        selection = job_policy(live, job_backend(trainer))
        assert type(selection) is KeepByMean
        assert (selection.statistic, selection.min_margin) == ("mean", 0.5)
    finally:
        trainer.close()


class OwnEvaluationRecipe(HarnessEvolutionRecipe):
    """A harness recipe whose evaluation is no publication policy."""

    algorithm = IdleMethod
    evaluation = AnyCandidateScore


def test_a_recipe_class_whose_evaluation_is_no_publication_policy_decides_on_a_floor(tmp_path: Path) -> None:
    built = load_recipe(OwnEvaluationRecipe, declared_config(tmp_path, min_scored_share=0.5), {})
    assert isinstance(built, OwnEvaluationRecipe) and built.evaluation_settings.policy == "floor"
    assert built.job_settings().evaluation_class == f"{AnyCandidateScore.__module__}:AnyCandidateScore"


def test_a_deployment_names_no_other_method_than_the_recipe_class(tmp_path: Path) -> None:
    other_method = declared_config(tmp_path)
    other_method["evolution"]["method"] = f"{__name__}:OtherMethod"
    with pytest.raises(RecipeConfigError, match="DeclaredRecipe runs the method IdleMethod"):
        load_recipe(DeclaredRecipe, other_method, {})
    # The deployment may name the recipe's own method, for example to give its config.
    same_method = declared_config(tmp_path)
    same_method["evolution"]["method"] = {"module": f"{SUPPORT}:IdleMethod", "config": {}}
    assert isinstance(load_recipe(DeclaredRecipe, same_method, {}), DeclaredRecipe)


def test_a_deployment_that_names_another_policy_gets_the_built_in_policy_of_that_name(tmp_path: Path) -> None:
    built = load_recipe(DeclaredRecipe, declared_config(tmp_path, policy="floor"), {})
    assert isinstance(built, DeclaredRecipe)
    assert built.evaluation_settings.policy == "floor" and built.publication_policy() is None
    live = configured_live(built, LiveObjects(runtime=runtime()), harness=declared_harness(tmp_path))
    trainer = recipe_trainer(
        built, live, "demo", memory_records("demo"), artifacts=artifacts_for(built), root=seed_root(built)
    )
    try:
        assert type(job_policy(live, job_backend(trainer))) is FloorPolicy
    finally:
        trainer.close()


def test_a_recipe_class_with_a_wrong_declaration_is_refused_when_it_is_defined() -> None:
    with pytest.raises(TypeError, match="algorithm is a method's name or a HarnessAlgorithm class"):

        class WrongAlgorithm(HarnessEvolutionRecipe):
            algorithm = ComparePolicy  # type: ignore[assignment]  # the refused value

    with pytest.raises(TypeError, match="evaluation is an Evaluation class"):

        class WrongEvaluation(HarnessEvolutionRecipe):
            evaluation = IdleMethod  # type: ignore[assignment]  # the refused value


def test_the_trainer_of_a_harness_recipe_submits_each_step_to_the_harness_component(tmp_path: Path) -> None:
    built, live = harness_recipe(tmp_path, lambda workspace, services: None)
    trainer = recipe_trainer(
        built, live, "demo", memory_records("demo"), artifacts=artifacts_for(built), root=seed_root(built)
    )
    # The trainer submits each step as a job of the deployment's harness component.
    assert isinstance(trainer, Trainer) and trainer.job_loop_required().component is live.harness_component
    assert isinstance(live.harness_component, HarnessTrainingComponent)
    assert live.job_components() == (live.harness_component,)
    assert trainer.pipeline.context.report_type is ScoredRolloutReport
    trainer.close()


# -- the seed ------------------------------------------------------------------------------------


def test_the_seed_is_a_directory_whose_tree_is_the_root_snapshot(tmp_path: Path) -> None:
    seed = tmp_path / "seed"
    PI_SEED.write(seed)
    built, _ = from_config(evolution_config(seed=str(seed)))
    assert built.seed == PI_SEED and built.default_start().files == dict(PI_SEED.files)
    with pytest.raises(RecipeConfigError, match=r"evolution\.seed must be a string"):
        from_config(evolution_config(seed=["rules.md"]))
    with pytest.raises(RecipeConfigError, match=r"evolution\.seed: harness tree directory .* does not exist"):
        from_config(evolution_config(seed=str(tmp_path / "missing")))


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        ({"rules.md": ""}, "rules.md: the file is empty"),
        ({"notes.txt": "x"}, "notes.txt: not a path of the pi harness tree"),
        ({"native/tools/shout.py": "NAME = 'shout'\n"}, "native/tools/shout.py: not a path of the pi harness tree"),
        (
            {"config/models.json": json.dumps({"providers": {"qwen": {"apiKey": "sk-476-inline"}}})},
            r"inline credential.*reef\.upstream_api_key",
        ),
        ({"config/models.json": json.dumps({"apiKeys": ["sk-476-list"]})}, "inline credential"),
        ({"config/models.json": json.dumps({"providers": {"a": {"tokens": ["sk-476-plural"]}}})}, "inline credential"),
    ],
    ids=["empty-file", "off-the-tree", "part-pi-does-not-take", "inline-key", "list-valued-key", "plural-key"],
)
def test_a_seed_that_fails_validation_refuses_boot_naming_the_problem(
    tmp_path: Path, files: dict, problem: str
) -> None:
    """A tree persists into every snapshot, so a seed the checks refuse never boots; a credential's refusal
    names the channels a key goes through instead."""
    with pytest.raises(RecipeConfigError, match=rf"evolution\.seed fails validation: .*{problem}"):
        harness_recipe(tmp_path, lambda workspace, services: None, seed=HarnessTree(files))


# -- the task sources ------------------------------------------------------------------------------


def test_a_split_manifest_gives_the_evaluation_its_eval_task_directories(tmp_path: Path) -> None:
    """An adapter with an npm install plays task directories, each in the task's own container. Collection, which
    adds prompts, does not apply."""
    root = tmp_path / "tasks"
    for name in ("held-1", "held-2", "train-1"):
        write_task(root, name)
    write_split_manifest(tmp_path / "split.json", TaskSplit(("train-1",), ("held-1", "held-2"), 0, 0.5))
    manifest = {"tasks": [], "task_manifest": str(tmp_path / "split.json"), "tasks_root": str(root)}

    def boot(adapter: str = "pi", **evaluation: Any) -> HarnessEvolutionRecipe:
        return from_config(
            evolution_config(evaluation={**manifest, **evaluation}, adapter=adapter), runtime=runtime()
        )[0]

    assert boot().configured_tasks() == (str(root / "held-1"), str(root / "held-2"))
    assert boot().task_directories(get_adapter("pi"))
    with pytest.raises(RecipeConfigError, match="'native' cannot play Harbor task directories"):
        boot(adapter="native")
    with pytest.raises(RecipeConfigError, match="collect_failures adds prompts"):
        boot(collect_failures=True)
    with pytest.raises(RecipeConfigError, match="one task source, not tasks and task_manifest"):
        boot(tasks=["x"])
    with pytest.raises(RecipeConfigError, match=r"task_manifest and evaluation\.tasks_root go together"):
        boot(tasks_root=None)
    write_split_manifest(tmp_path / "empty.json", TaskSplit(("train-1",), (), 0, 0))
    with pytest.raises(RecipeConfigError, match="names no eval tasks"):
        boot(task_manifest=str(tmp_path / "empty.json"))
    (root / "held-2" / "instruction.md").write_text("changed")
    with pytest.raises(RecipeConfigError, match=r"held-2.*does not match its digest"):
        boot()


def test_each_step_evaluates_on_the_eval_split_of_the_imported_tasks_as_the_step_reads_it(
    tmp_path: Path,
) -> None:
    store_settings = {"tasks": [], "imported_tasks": True}
    built, live = from_config(
        evolution_config(
            evaluation=store_settings, binary=str(make_pi_binary(tmp_path)), state_dir=str(tmp_path / "state")
        ),
        runtime=runtime(),
    )
    assert built.configured_tasks() == ()
    # The recipe's harness stage names the eval split in each job; without imported tasks it names none.
    assert built.stages().jobs.config["evaluation_split"] is True
    configured, _ = from_config(evolution_config(binary=str(make_pi_binary(tmp_path)), state_dir=str(tmp_path / "c")))
    assert "evaluation_split" not in configured.stages().jobs.config
    root = tmp_path / "tasks"
    with closing(SQLiteScenarioStorage()) as storage, closing(storage.open("s")) as session:
        samples = sample_store(storage, "s", session)

        def import_task(name: str, split: str) -> StoredSample:
            metadata = {"kind": "task", "scenarios": {"s": split}}
            samples.data.create(samples.owner, [NewItem(name, write_task(root, name), metadata)])
            (task,) = samples.read([name])
            return task

        backend = build_harness_backend(built, live, "s")
        batch = JobData("s:1", (recorded_trajectory("a1", {"messages": []}, 0.0),))
        # Control reads the eval split when the recipe makes the job's parameters, the harness stage names it, and
        # the step evaluates on it.
        trainer_samples = samples.for_trainer("")
        context = PipelineContext("s", sample_listing=trainer_samples.store, job_parameters={"trajectory": {}})
        stage = TraceJobData(context, None, None, evaluation_split=True)
        pipeline = TrainingPipeline(context, jobs=stage, stores=PipelineStores(samples=trainer_samples))

        def evaluation_tasks() -> list[str]:
            tasks = pipeline.recipe.job_parameters(batch, pipeline.queries)["evaluation_tasks"]
            prepared = backend.prepare_job(
                batch, HarnessState().to_json(), 0, head=head_of(backend), seed_tasks=tuple(tasks)
            )
            assert prepared.metrics["evaluation_task_count"] == len(tasks)
            return tasks

        # The scenario uses no task at first; a task it uses later is in the next job's list, and a train task is not.
        assert evaluation_tasks() == []
        first = import_task("held-1", "eval")
        import_task("train-1", "train")
        assert evaluation_tasks() == [str(first.sample.task_path)]
        second = import_task("held-2", "eval")
        assert evaluation_tasks() == [str(task.sample.task_path) for task in (first, second)]


def test_offline_runs_need_task_directories_to_evaluate_on_and_a_scorer() -> None:
    """A prompt adapter's offline steps play train task directories, so its evaluation tasks are directories too."""
    offline = {"pipeline": {"jobs": {"module": "reef.train.jobs.traces:TrainTaskJobData"}}}
    store = {"tasks": [], "imported_tasks": True}
    built, _ = from_config({**evolution_config(evaluation=store), **offline}, runtime=runtime())
    assert built.stages().jobs.plugin_class is TrainTaskJobData and built.runs_offline()
    with pytest.raises(RecipeConfigError, match="the evaluation tasks must be task directories too"):
        from_config({**evolution_config(), **offline}, runtime=runtime())
    unscored = evolution_config(evaluation={"scorer": None, "policy": "none", "tasks": []})
    with pytest.raises(ConfigError, match=r"they need evaluation\.scorer"):
        from_config({**unscored, **offline}, runtime=runtime())


# -- the pipeline ---------------------------------------------


def test_recipe_builds_the_stages_its_pipeline_section_names(tmp_path: Path) -> None:
    """The deployment's pipeline section sets the buffer and the job size and can swap in the record-driven
    stages; without it the recipe trains on reports. The old recipe keys are refused with the new place."""
    proxy = InferenceProxyRuntime(model_path="m", base_url="http://localhost:8000")
    binary = str(make_pi_binary(tmp_path))

    def settings(data: dict | None = None, pipeline: dict | None = None, **evolution: Any) -> dict:
        built = {
            "data": data or {},
            **evolution_config(binary=binary, state_dir=str(tmp_path / "state"), **evolution),
        }
        if pipeline is not None:
            built["pipeline"] = pipeline
        return built

    def trainer_of(recipe: HarnessEvolutionRecipe, live: LiveObjects) -> Trainer:
        return recipe_trainer(
            recipe, live, "demo", memory_records("demo"), artifacts=artifacts_for(recipe), root=seed_root(recipe)
        )

    records = trainer_of(
        *from_config(
            settings(
                pipeline={
                    "samples": {"module": "reef.samples.traces:InferenceSamples"},
                    "jobs": {"config": {"buffer_size": 6, "job_samples": 2}},
                },
            ),
            runtime=proxy,
        )
    )
    stages = (records.pipeline.classic_recipe.samples, records.pipeline.classic_recipe.jobs)
    assert [type(stage).__name__ for stage in stages] == ["InferenceSamples", "TraceJobData"]
    # The stage config sets job_samples and the buffer.
    assert (records.job_samples, records.pipeline.facts.buffer_size) == (2, 6)

    reported = trainer_of(*from_config(settings(), runtime=proxy))
    stages = (reported.pipeline.classic_recipe.samples, reported.pipeline.classic_recipe.jobs)
    assert [type(stage).__name__ for stage in stages] == ["ReportSamples", "TraceJobData"]
    # A job takes one sample by default, and the default buffer holds the data of one job.
    assert (reported.job_samples, reported.pipeline.facts.buffer_size) == (1, 1)
    sized = trainer_of(*from_config(settings(pipeline={"jobs": {"config": {"job_samples": 3}}}), runtime=proxy))
    assert (sized.job_samples, sized.pipeline.facts.buffer_size) == (3, 3)

    with pytest.raises(RecipeConfigError, match="does not consume"):
        from_config(settings({"batch_size": 2}))
    with pytest.raises(RecipeConfigError, match="batch_policy"):
        from_config(settings({"batch_policy": "records"}))
    # The record-to-record stage merged into the samples stage, so its key is unknown.
    with pytest.raises(RecipeConfigError, match="pipeline has unknown key"):
        from_config(settings(pipeline={"record2record": {}}), runtime=proxy)
    # A bad stage config fails when the scenario's pipeline builds.
    for stage_config, message in (
        ({"batch_size": 2}, "unknown config fields: batch_size"),
        ({"buffer_size": 0}, "buffer_size must be None or a positive int"),
        # The stage refuses a buffer that cannot hold one job's data.
        ({"buffer_size": 1, "job_samples": 2}, "buffer_size 1 is smaller than job_samples 2"),
    ):
        with pytest.raises(PluginConfigError, match=message):
            trainer_of(*from_config(settings(pipeline={"jobs": {"config": stage_config}}), runtime=proxy))
    with pytest.raises(PluginConfigError, match="batch_policy"):
        trainer_of(*from_config(settings(pipeline={"jobs": {"config": {"batch_policy": "records"}}}), runtime=proxy))
