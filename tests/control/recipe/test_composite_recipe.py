"""A composite recipe binds one recipe to each component of the deployment; the weights here hold a settings file."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from tests.control.test_deployment_components import (
    CONFIG_FILE,
    LOCAL_TRAINING,
    composite_live,
    config_facts,
    file_jobs_live,
    tree_facts,
)
from tests.support.component_trainers import checked_commit
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.harness_jobs import TEST_METHOD
from tests.support.harness_recipes import evolution_config
from tests.support.polling import wait_until
from tests.support.recipe_files import recipe_config_from_file_layout
from tests.support.recipe_stages import job_sized_stages
from tests.support.runtime_stubs import StubTrainingComponent
from tests.support.samples_service import make_samples
from tests.support.serving import wait_for_serving
from tests.support.slime_builtin_recipe import SLIME_BUILTIN_RECIPE, SlimeBuiltinRecipe
from tests.support.step_recipe import StepReport
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples

from reef.artifact.artifact import Artifact, ArtifactValidator
from reef.artifact.backend import DefaultStart
from reef.artifact.composite import compose_snapshot
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_manifest
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import build_recipe, weight_training_selection
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.factory import read_trainer_specs, scenario_report_type, with_samples_configs
from reef.control.scenario.live_objects import LiveObjects, check_recipe_components, default_start, scenario_components
from reef.control.trainers import builder as trainer_builder
from reef.core.plugins import PluginReference
from reef.core.reports.any_component import AnyComponentReport
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.snapshot import RootSource
from reef.evaluation.activation import AlwaysActivate, NeverActivate
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import resolve_proxy_runtime
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError
from reef.samples.base import NoSamples
from reef.storage.scenario.samples import consumed_sample_id, stage_item_id
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.settings import EvolutionSettings
from reef.train.types.results import TrainingCommit


def serve(
    recipe: Recipe,
    tmp_path: Path,
    *,
    live: LiveObjects,
    hold_local_cycles: bool = False,
) -> Dispatcher:
    """A dispatcher over ``recipe`` and the objects of ``live``, with a data store of its own."""
    storage = SQLiteScenarioStorage(tmp_path / "records")
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=replace(live, data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        coordination=memory_coordination(),
        hold_local_cycles=hold_local_cycles,
        recipes=FixedRecipe(recipe),
    ).start()


@dataclass(frozen=True)
class _TreeRecipe(Recipe):
    """The recipe of the harness tree, which it does not evolve: its trainer only reads records. A test commits a
    tree for it."""


@dataclass(frozen=True)
class _ConfigRecipe(Recipe):
    """The recipe of the weights component, which holds one settings file: its trainer only reads records."""


COMPOSITE = "reef.control.recipe.composite:CompositeRecipe"
TREE = "tests.control.recipe.test_composite_recipe:_TreeRecipe"
HARNESS = "reef.control.recipe.harness:HarnessEvolutionRecipe"
CONFIG = "tests.control.recipe.test_composite_recipe:_ConfigRecipe"


def build_trainers(recipe: Recipe, scenario: str, records, *, live: LiveObjects, **arguments):
    """The trainers that a dispatcher builds for ``recipe`` on the objects of ``live``."""
    specs = read_trainer_specs(recipe, live)
    return trainer_builder.build_trainers(specs, scenario, records, **arguments)


@dataclass(frozen=True)
class _ScoredTreeRecipe(_TreeRecipe):
    """The same tree recipe, consuming scored rollout reports."""

    @property
    def report_type(self) -> type[ScoredRolloutReport]:
        return ScoredRolloutReport


def composite_config(harness: Mapping[str, Any], *, name: str = "harness", **sections: Any) -> dict[str, Any]:
    """The config of a composite of ``harness`` (named ``name``) and the config recipe on the weights, with
    ``sections`` added."""
    return {
        "implementation": COMPOSITE,
        "model": {"path": "served-model"},
        **sections,
        "components": {name: harness, "weights": {"implementation": CONFIG}},
    }


def _composite() -> CompositeRecipe:
    return CompositeRecipe(components={"harness": _TreeRecipe(), "weights": _ConfigRecipe()})


def _trained_composite(tmp_path: Path, *, config_first: bool = False) -> tuple[CompositeRecipe, LiveObjects]:
    """A composite of a harness recipe and the config recipe, and the live objects that run the harness jobs
    (``file_jobs_live``). The harness recipe's seed tree is ``rules.md``, and its trainer makes one job of one
    report. ``config_first`` lists the weights component first."""
    harness = HarnessEvolutionRecipe(
        evolution=EvolutionSettings(method=TEST_METHOD),
        evaluation_settings=EvaluationSettings(policy="none"),
        seed=HarnessTree({"rules.md": "seed"}),
        pipeline_stages=job_sized_stages(PipelineSpec(ThresholdSamples, ThresholdJobData)),
    )
    components: dict[str, Recipe] = {"harness": harness, "weights": _ConfigRecipe()}
    if config_first:
        components = dict(reversed(components.items()))
    return CompositeRecipe(components=components), file_jobs_live(tmp_path)


def _root_of(recipe: CompositeRecipe, live: LiveObjects, directory: Path) -> ScenarioRoot:
    """The root snapshot of a scenario created from the default start of ``recipe`` on the deployment of ``live``,
    composed under ``directory``."""
    start = default_start(recipe, live)
    (directory / "start").mkdir(parents=True)
    start.write(directory / "start")
    components = {name: Artifact.local(directory / "start" / name) for name in scenario_components(live).names}
    return ScenarioRoot(
        compose_snapshot(components, directory=directory / "root"), RootSource("default", inputs=start.inputs)
    )


@pytest.mark.unit
def test_composite_recipe_merges_components_seeds_and_trainers(tmp_path: Path) -> None:
    recipe = _composite()
    live = composite_live({"AGENTS.md": "seed"})
    components = scenario_components(live)
    assert components.names == ("weights", "harness")
    assert components.files_component == "harness"
    # Neither recipe trains its component, so each component starts from the facts of its backend.
    base = default_start(recipe, live)
    assert base.files == {
        f"weights/{CONFIG_FILE}": json.dumps({"request_defaults": {"temperature": 0.2}}),
        "harness/AGENTS.md": "seed",
    }
    assert scenario_report_type(recipe) is None
    # A harness recipe's trainer submits jobs; the config recipe's trainer only reads records.
    trained, live = _trained_composite(tmp_path)
    trainers = build_trainers(
        trained,
        "agent",
        SQLiteScenarioStorage().open("agent").records,
        live=live,
        components=scenario_components(live),
        algorithm_states={},
        root=_root_of(trained, live, tmp_path / "root"),
    )
    assert [component_trainer.component for component_trainer in trainers] == ["harness", "weights"]
    assert trainers[0].trainer.trains
    assert not trainers[1].trainer.trains


@pytest.mark.unit
def test_each_component_trainer_takes_only_its_own_samples_keys(tmp_path: Path) -> None:
    trajectories = {"samples": {"module": "reef.samples.trajectories:TrajectorySamples"}}
    stages = PipelineSettings.from_setting(trajectories, spec=PipelineSpec(), environ={})
    recipe = CompositeRecipe(components={"harness": _TreeRecipe(), "weights": _ConfigRecipe(pipeline_stages=stages)})
    live = composite_live()
    components = scenario_components(live)
    configured = with_samples_configs(recipe, components, {"weights": {"trajectory_idle_seconds": 7}})
    trainers = build_trainers(
        configured,
        "agent",
        SQLiteScenarioStorage().open("agent").records,
        live=live,
        components=components,
        algorithm_states={},
        root=_root_of(recipe, live, tmp_path / "root"),
    )
    samples = trainers[1].trainer.pipeline.classic_recipe.samples
    assert samples.trajectory_idle_seconds == 7
    # The other component's stage is its recipe's own.
    assert not isinstance(trainers[0].trainer.pipeline.classic_recipe.samples, type(samples))


@pytest.mark.unit
def test_composite_recipe_rejects_incoherent_components() -> None:
    with pytest.raises(RecipeConfigError, match="at least two"):
        CompositeRecipe(components={"harness": _TreeRecipe()})
    with pytest.raises(RecipeConfigError, match="shares one mode"):
        CompositeRecipe(components={"harness": _TreeRecipe(training_mode="manual"), "weights": _ConfigRecipe()})
    with pytest.raises(RecipeConfigError, match="not itself"):
        CompositeRecipe(components={"harness": _composite(), "weights": _ConfigRecipe()})
    with pytest.raises(RecipeConfigError, match="reserves"):
        CompositeRecipe(components={"step": _TreeRecipe(), "weights": _ConfigRecipe()})
    # A harness recipe binds the harness component, so the mapping holds at most one harness recipe.
    harness = HarnessEvolutionRecipe(
        evolution=EvolutionSettings(method=TEST_METHOD), evaluation_settings=EvaluationSettings(policy="none")
    )
    with pytest.raises(
        RecipeConfigError, match="component 'second' binds a HarnessEvolutionRecipe, which trains harness"
    ):
        CompositeRecipe(components={"harness": harness, "second": harness})
    # The deployment declares the components: a composite binds none that it does not declare.
    with pytest.raises(
        RecipeConfigError, match="binds the component 'weights', which the deployment does not declare"
    ):
        check_recipe_components(_composite(), LiveObjects(harness=tree_facts()))


@pytest.mark.unit
def test_composite_recipe_builds_from_config() -> None:
    # No runtime is injected: the deployment relies on REEF_UPSTREAM_URL, as a flat recipe may.
    environ = {"REEF_UPSTREAM_URL": "http://upstream.test"}
    recipe = build_recipe(COMPOSITE, environ, config=composite_config({"implementation": TREE}))
    assert isinstance(recipe, CompositeRecipe)
    assert sorted(recipe.components) == ["harness", "weights"]
    assert isinstance(recipe.components["harness"], _TreeRecipe)
    # The components share the one runtime of the deployment, resolved from the environment.
    assert resolve_proxy_runtime(environ, None) is not None
    with pytest.raises(RecipeConfigError, match=r"components\.step is a metric prefix .*rename the component"):
        build_recipe(COMPOSITE, {}, config=composite_config({"implementation": TREE}, name="step"))
    with pytest.raises(RecipeConfigError, match="components"):
        build_recipe(COMPOSITE, {}, config={"implementation": "x", "model": {}})
    with pytest.raises(RecipeConfigError, match="different training modes"):
        build_recipe(
            COMPOSITE, {}, config=composite_config({"implementation": TREE, "config": {"training_mode": "manual"}})
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reference", "report"),
    [
        ("reef.core.reports:TeacherContextReport", TeacherContextReport),
        ("reef.core.reports:AnyComponentReport", AnyComponentReport),
    ],
)
def test_stored_composite_resolves_retired_component_classes(reference: str, report: type) -> None:
    options = {"feedback": "reef.samples:NoSamples", "module": "reef.train.jobs:NoJobData"}
    component = {
        "implementation": "reef.control.recipe:WeightTrainingRecipe",
        "report": reference,
        "config": {"pipeline": {"samples": {"module": "reef.samples:NoSamples", "config": dict(options)}}},
    }
    config = composite_config({"implementation": TREE})
    config["components"]["weights"] = component
    recipe = build_recipe("reef.control.recipe:CompositeRecipe", {}, config=config)
    child = recipe.components["weights"]
    assert isinstance(child, WeightTrainingRecipe)
    assert child.report_type is report
    assert child.stages().samples.plugin_class is NoSamples
    assert child.stages().samples.config == options
    assert component["config"]["pipeline"]["samples"]["module"] == "reef.samples:NoSamples"


@pytest.mark.unit
def test_each_component_of_a_composite_sets_its_own_report_type() -> None:
    environ = {"REEF_UPSTREAM_URL": "http://upstream.test"}
    report = "reef.plugins.samples:TeacherContextReport"
    recipe = build_recipe(COMPOSITE, environ, config=composite_config({"implementation": TREE, "report": report}))
    assert recipe.components["harness"].report_type is TeacherContextReport
    with pytest.raises(RecipeConfigError, match=r"no report type of its own: set components\.<name>\.report"):
        build_recipe(COMPOSITE, environ, config=composite_config({"implementation": TREE}, report=report))


_WEIGHTS_AND_HARNESS = {
    "weights": {"implementation": SLIME_BUILTIN_RECIPE},
    "harness": {"implementation": TREE},
}


@pytest.mark.unit
def test_composite_recipe_names_its_weight_training_component() -> None:
    selected = weight_training_selection(CompositeRecipe, {"components": _WEIGHTS_AND_HARNESS})
    assert selected is not None
    # The selected component's config comes back flat, as its recipe reads it.
    assert selected == (SlimeBuiltinRecipe, {"implementation": SLIME_BUILTIN_RECIPE, "data": {}})
    assert (
        weight_training_selection(CompositeRecipe, {"components": {"harness": _WEIGHTS_AND_HARNESS["harness"]}})
        is None
    )
    assert weight_training_selection(_TreeRecipe, {}) is None
    assert weight_training_selection(SlimeBuiltinRecipe, {"data": {}}) == (SlimeBuiltinRecipe, {"data": {}})
    # A snapshot loads one component, so two weight components are refused before any runtime is connected.
    with pytest.raises(RecipeConfigError, match=r"\['weights', 'weights2'\] all train weights"):
        weight_training_selection(
            CompositeRecipe, {"components": {**_WEIGHTS_AND_HARNESS, "weights2": _WEIGHTS_AND_HARNESS["weights"]}}
        )


@pytest.mark.unit
def test_service_connects_the_training_component_of_a_composite_weight_component(tmp_path) -> None:
    from tests.support.training_deployment import LocalRuntime

    from reef.config.parsing import service_config_from_mapping
    from reef.core.errors import DeployConfigError
    from reef.deploy.server.startup_recipes import DeploymentRecipes, deployment_objects

    settings = service_config_from_mapping({"reef": {"model_path": "demo-model", "training_backend": LOCAL_TRAINING}})
    recipes = DeploymentRecipes(settings, {})
    composite = {"implementation": COMPOSITE, "config": {"components": _WEIGHTS_AND_HARNESS}}
    recipe = recipes.load(composite)
    live = deployment_objects(settings, {}, runs_training=True)
    assert isinstance(recipe, CompositeRecipe)
    assert isinstance(live.training_component, LocalRuntime)
    assert live.training_component.received_model_path == "demo-model"

    # The components share one job component; a replacement reaches every component that submits its jobs.
    shared = live.training_component
    assert live.job_components() == (shared,)
    queued = StubTrainingComponent(name=shared.facts.name)
    moved = replace(live, training=queued)
    assert moved.job_components() == (queued,)

    # A weight recipe's setting has no place at the top of a composite: it goes in the component's config.
    with pytest.raises(DeployConfigError, match=r"unknown recipe\.config field: job_parameters"):
        recipes.load({**composite, "config": {**composite["config"], "job_parameters": {"marker": "x"}}})

    # A top level activation section is the composite's own: one rule activates the artifacts of every component.
    never = recipes.load({**composite, "activation": {"module": "never"}})
    assert isinstance(never.activation_rule(), NeverActivate)
    with pytest.raises(RecipeConfigError, match=r"cannot import activation 'no\.such\.module:Rule'"):
        recipes.load({**composite, "activation": {"module": "no.such.module:Rule"}})


@pytest.mark.unit
def test_the_recipes_algorithm_options_reach_the_recipe_that_trains_weights() -> None:
    from reef.config.parsing import service_config_from_mapping
    from reef.deploy.server.startup_recipes import DeploymentRecipes

    options = {"lambda-alpha": 1.5, "length-adaptive-lambda": True}
    settings = service_config_from_mapping({"reef": {"model_path": "demo-model", "training_backend": LOCAL_TRAINING}})
    recipes = DeploymentRecipes(settings, {})
    alone = recipes.load({"implementation": SLIME_BUILTIN_RECIPE, "algorithm": options})
    composite = recipes.load(
        {"implementation": COMPOSITE, "config": {"components": _WEIGHTS_AND_HARNESS}, "algorithm": options}
    )
    assert isinstance(composite, CompositeRecipe)
    for recipe in (alone, composite.components["weights"]):
        assert isinstance(recipe, WeightTrainingRecipe)
        assert recipe.algorithm_options == options
        assert recipe.parameters_by_kind("slime")["trajectory"]["algorithm_options"] == options


@pytest.mark.unit
def test_deployment_trains_by_its_backend_and_a_composite_names_its_weight_component(tmp_path: Path) -> None:
    from reef.deploy.execution import validate_processes
    from reef.deploy.orchestrator import resolve_deployment_config

    raw = {"training": {"backend": LOCAL_TRAINING}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    assert config["reef"]["training_backend"] == LOCAL_TRAINING
    assert [process["name"] for process in validate_processes(config, "test")] == ["reef"]
    # The service trains the weight component's class and loss family.
    mounted = {"reef": {"recipe": COMPOSITE, "components": _WEIGHTS_AND_HARNESS}}
    selected = weight_training_selection(CompositeRecipe, mounted["reef"])
    assert selected is not None and selected[0] is SlimeBuiltinRecipe

    # An unimportable component is refused the way an unimportable recipe is.
    broken = {
        "reef": {
            "recipe": COMPOSITE,
            "components": {"weights": {"implementation": "no.such.module:Recipe"}},
        }
    }
    with pytest.raises(RecipeConfigError, match=r"cannot import recipe reference 'no\.such\.module:Recipe'"):
        weight_training_selection(CompositeRecipe, broken["reef"])


@pytest.mark.unit
def test_composite_recipe_reads_components_from_the_file_layout() -> None:
    harness = {
        "implementation": TREE,
        "config": {"training-mode": "auto"},
    }

    def file_layout(harness_section: Any) -> dict[str, Any]:
        return {
            "recipe": {
                "implementation": COMPOSITE,
                "config": {
                    "components": {
                        "harness": harness_section,
                        "weights": {"implementation": CONFIG},
                    }
                },
            },
        }

    settings = recipe_config_from_file_layout(file_layout(harness))
    assert sorted(settings["components"]) == ["harness", "weights"]
    recipe = build_recipe(settings["implementation"], {}, config=settings)
    assert isinstance(recipe, CompositeRecipe)
    assert recipe.components["harness"].training_mode == "auto"

    # The flat recipe config a component used to take is refused with the place its fields now go.
    flat = recipe_config_from_file_layout(
        file_layout({"implementation": harness["implementation"], "data": {"training_mode": "auto"}})
    )
    with pytest.raises(
        RecipeConfigError, match=r"components\.harness\.data is not accepted: .*components\.harness\.config"
    ):
        build_recipe(flat["implementation"], {}, config=flat)
    # Every component shares the deployment's runtime.
    own_runtime = recipe_config_from_file_layout(file_layout({**harness, "runtime": {"type": "upstream"}}))
    with pytest.raises(RecipeConfigError, match=r"components\.harness\.runtime is not accepted"):
        build_recipe(own_runtime["implementation"], {}, config=own_runtime)


@pytest.mark.unit
def test_composite_scenario_serves_its_config_and_reports_components(tmp_path: Path) -> None:
    recipe, live = _trained_composite(tmp_path)
    with closing(serve(recipe, tmp_path, hold_local_cycles=True, live=live)) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        # Automatic training waits until the runtime serves the selected weights.
        wait_for_serving(dispatcher, "agent")
        artifact = Artifact(scenario.repository.require_current_artifact(), scenario.repository)
        local = artifact.component("weights").materialize().local_path
        assert json.loads((local / CONFIG_FILE).read_text()) == {"request_defaults": {"temperature": 0.2}}

        scenario.records.append(
            AgentRecord.create(
                scenario="agent",
                request_type=RequestType.INFERENCE,
                payload={
                    "tokens": [1, 2],
                    "loss_mask": [0, 1],
                    "rollout_log_probs": [-0.2],
                    # The served artifact answered the call, so its sample is not stale.
                    "artifact_id": scenario.serving_artifact_id(),
                },
                agent_record_id="i1",
            )
        )
        scenario.records.append(
            AgentRecord.create(
                scenario="agent",
                request_type=RequestType.REPORT,
                payload={"score": 1.0, "references": ["i1"]},
                agent_record_id="r1",
                references=("i1",),
            )
        )
        make_samples(scenario)
        result = checked_commit(scenario, "harness")
        assert result is not None
        scenario.training_commits.commit(result, component="harness")

        rows = scenario.snapshot_queries.snapshot_rows(scenario.commit_number)
        assert rows[0]["component"] == "harness"
        assert "component" not in rows[1]
        # The weights component runs no step: the one commit is the harness's job submission, naming the rows it
        # consumed and the harness's sample of them.
        assert scenario.store.history()[-1].consumed_ids == {
            "i1",
            "r1",
            consumed_sample_id(stage_item_id("agent", "harness:r1:0")),
        }
        # The training worker runs the job: its checkpoint and its end follow, and consume nothing.
        polled: list[TrainingCommit] = []

        def job_reported() -> bool:
            result = scenario.next_commit("harness")
            if result is not None:
                polled.append(result)
            return result is not None

        while scenario.trainer_for("harness").job_running:
            wait_until(job_reported, message="the training worker did not report the running job")
            scenario.training_commits.commit(polled[-1], component="harness")
        assert any(result.artifact is not None for result in polled)
        assert all(record.consumed_ids == frozenset() for record in scenario.store.history()[1:])
        status = dispatcher.training_status.build()["scenarios"]["agent"]
        assert status["components"]["harness"]["last_training_commit"]["commit_number"] == 3
        assert status["components"]["weights"]["last_training_commit"] is None
        manifest = harness_manifest(dispatcher, "agent", form="source")
        assert manifest["files"] == {"harness.txt": "harness step 1"}
        assert set(manifest["components"]) == {"harness", "weights"}
        assert manifest["components"]["harness"] == scenario.artifact_status()["harness"]["active"]


@dataclass(frozen=True)
class _GridTreeRecipe(_TreeRecipe):
    """The same tree recipe, consuming rollouts addressed to a place in a step."""

    @property
    def report_type(self) -> type[ScoredRolloutReport]:
        return StepReport


@dataclass(frozen=True)
class _GridConfigRecipe(_ConfigRecipe):
    """The config recipe, declaring the report of a step's rollout."""

    @property
    def report_type(self) -> type[ScoredRolloutReport]:
        return StepReport


@pytest.mark.unit
def test_components_with_different_report_contracts_admit_what_any_of_them_accepts(tmp_path: Path) -> None:
    """A weights recipe's grid report and a harness recipe's scored report share one scenario's ingress."""
    recipe = CompositeRecipe(
        components={
            "weights": _GridTreeRecipe(),
            "harness": _ScoredTreeRecipe(),
        }
    )
    report_type = scenario_report_type(recipe)
    assert report_type is not None
    plain = {"score": 1.0, "references": ["i1"]}
    grid = {
        "score": 1.0,
        "references": ["i1"],
        "metadata": {"step": 0, "group": 0, "rollout": 1},
    }
    assert isinstance(report_type.from_dict(plain), ScoredRolloutReport)
    assert isinstance(report_type.from_dict(grid), StepReport)
    with pytest.raises(ReportValidationError, match=r"StepReport.*ScoredRolloutReport"):
        report_type.from_dict({"references": ["i1"]})
    # Two components with the same contract keep it as is.
    same = CompositeRecipe(
        components={
            "harness": _ScoredTreeRecipe(),
            "weights": _ConfigRecipe(),
        }
    )
    assert scenario_report_type(same) is ScoredRolloutReport
    # Every trainer of a composite is told what its scenario's ingress admits.
    mixed = CompositeRecipe(
        components={
            "harness": _ScoredTreeRecipe(),
            "weights": _GridConfigRecipe(),
        }
    )
    mixed_report_type = scenario_report_type(mixed)
    assert mixed_report_type is not None and mixed_report_type.__name__.startswith("AnyOf")
    live = composite_live()
    trainers = build_trainers(
        mixed,
        "agent",
        SQLiteScenarioStorage().open("agent").records,
        live=live,
        components=scenario_components(live),
        algorithm_states={},
        root=_root_of(mixed, live, tmp_path / "root"),
    )
    assert [
        component_trainer.trainer.pipeline.context.admitted_report_type is mixed_report_type
        for component_trainer in trainers
    ] == [
        True,
        True,
    ]
    assert trainers[0].trainer.pipeline.context.report_type is ScoredRolloutReport


@pytest.mark.unit
def test_composite_scenario_enforces_the_agreed_report_type_whatever_the_component_order(tmp_path: Path) -> None:
    # The component with no report contract is listed first; the harness contract still guards ingress.
    recipe = CompositeRecipe(
        components={
            "weights": _ConfigRecipe(),
            "harness": _ScoredTreeRecipe(),
        }
    )
    assert scenario_report_type(recipe) is ScoredRolloutReport
    with closing(serve(recipe, tmp_path, live=composite_live({"AGENTS.md": "seed"}))) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        assert scenario.report_type is ScoredRolloutReport
        scoreless = AgentRecord.create(
            scenario="agent",
            request_type=RequestType.REPORT,
            payload={"references": ["i1"]},
            agent_record_id="r1",
            references=("i1",),
        )
        with pytest.raises(ReportValidationError):
            dispatcher.records.accept_record(scoreless)


class _RefuseUnvetted(ArtifactValidator):
    """Refuse a tree any file of which says unvetted."""

    def validate(self, artifact: Artifact) -> None:
        root = artifact.materialize().local_path
        files = [] if root is None else [path for path in Path(root).rglob("*") if path.is_file()]
        if any("unvetted" in path.read_text(encoding="utf-8", errors="ignore") for path in files):
            raise ValueError("validator refused the artifact")


def _tree(tmp_path: Path, name: str, text: str) -> Artifact:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "notes.txt").write_text(text, encoding="utf-8")
    return Artifact.local(directory)


@pytest.mark.unit
def test_inside_a_composite_the_deployments_check_admits_each_step_of_its_component(tmp_path: Path) -> None:
    """The facts of the harness backend declare the check of the harness component: inside a composite, the check
    admits each step of that component, and a step that it refuses is not published."""
    live = composite_live(harness=tree_facts(validator=_RefuseUnvetted()))
    with pytest.raises(ValueError, match="validator refused the artifact"):
        scenario_components(live).components["harness"].validator.validate(_tree(tmp_path, "u", "unvetted"))
    with closing(serve(_composite(), tmp_path / "svc", live=live)) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        seed = scenario.repository.require_current_artifact()
        with pytest.raises(ValueError, match="validator refused the artifact"):
            scenario.training_commits.commit(
                TrainingCommit(state={}, artifact=_tree(tmp_path, "c", "unvetted")), component="harness"
            )
        assert scenario.repository.require_current_artifact() == seed
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=_tree(tmp_path, "v", "vetted")), component="harness"
        )
        assert scenario.repository.require_current_artifact() != seed


class _CountedChecks(_RefuseUnvetted):
    """Refuse what the parent refuses, and count the trees it judged."""

    def __init__(self) -> None:
        self.count = 0

    def validate(self, artifact: Artifact) -> None:
        self.count += 1
        super().validate(artifact)


@pytest.mark.unit
def test_an_activation_never_judges_a_component_again(tmp_path: Path) -> None:
    """A component whose backend seeds nothing starts empty, and the other component's steps carry it as it is. An
    activation of one of those steps, or of a held one, runs no check: each component was admitted when its step
    published it, and judging the carried one would refuse snapshots their commits admitted."""
    checks = _CountedChecks()
    composite = CompositeRecipe(
        components={"harness": _TreeRecipe(), "weights": _ConfigRecipe()},
        # A step that changes the "held" kind waits for a person to activate it.
        activation=PluginReference(AlwaysActivate, {"review_kinds": ["held"]}),
    )
    live = composite_live(
        training=config_facts(DefaultStart()),
        harness=tree_facts({"AGENTS.md": "seed"}, validator=checks),
    )
    with closing(serve(composite, tmp_path / "svc", live=live)) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=_tree(tmp_path, "a", "one")), component="harness"
        )
        first = scenario.repository.require_current_artifact()
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=_tree(tmp_path, "b", "two")), component="harness"
        )
        checks.count = 0
        dispatcher.serving.activate(
            "agent", scenario.repository.materialize(first).component("harness").artifact_id, "harness"
        )
        served = scenario.repository.materialize(scenario.repository.require_current_artifact()).components
        assert served is not None
        current = scenario.repository.require_current_artifact()
        assert served.artifact_ids(current.revision) == scenario.store.history()[0].components
        assert checks.count == 0
        head = scenario.repository.require_current_artifact()
        scenario.training_commits.commit(
            TrainingCommit(state={}, artifact=_tree(tmp_path, "c", "three"), changed_kinds=frozenset({"held"})),
            component="harness",
        )
        assert scenario.repository.require_current_artifact() == head
        held = scenario.repository.materialize(scenario.store.history()[-1].snapshot).component("harness").artifact_id
        assert dispatcher.serving.activate("agent", held, "harness").artifact_id == held
        assert checks.count == 1


@pytest.mark.unit
@pytest.mark.parametrize("component_config", [[["training_mode", "manual"]], "manual", [], "", None])
def test_a_component_config_that_is_not_an_object_is_refused_under_a_composite_mode(component_config: Any) -> None:
    harness = {"implementation": TREE, "config": component_config}
    with pytest.raises(RecipeConfigError, match=r"components\.harness\.config must be an object"):
        build_recipe(COMPOSITE, {}, config=composite_config(harness, data={"training_mode": "manual"}))


@pytest.mark.unit
def test_status_and_contract_speak_of_the_trainer_that_steps(tmp_path: Path) -> None:
    """A component listed first that runs no step does not lend its mode and processor to the whole scenario: the
    weights component builds no batch, so the harness alone decides whether training requests are taken."""
    recipe, live = _trained_composite(tmp_path, config_first=True)
    components = {name: replace(component, training_mode="manual") for name, component in recipe.components.items()}
    recipe = replace(recipe, components=components, training_mode="manual")
    with closing(serve(recipe, tmp_path, live=live)) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        assert scenario.training_mode == "manual"
        assert scenario.trainer_for("weights").pipeline.context.training_mode == "auto"
        harness = scenario.trainer_for("harness")
        assert harness.pipeline.context.training_mode == "manual"
        assert scenario.trainer is harness
        block = dispatcher.training_status.build()["scenarios"]["agent"]
        assert block["training_mode"] == "manual"
        assert block["pipeline"] == {
            **harness.pipeline_status(),
            "pending_requests": scenario.pending_requests(),
        }
        contract = dispatcher.settings.scenario_contract("agent")
        assert contract["training_mode"] == "manual"
        assert contract["jobs"] == type(harness.pipeline.classic_recipe.jobs).__name__


@pytest.mark.unit
@pytest.mark.parametrize(
    ("data", "harness_config"),
    [
        ({"training_mode": "manual"}, None),
        # ``data.training-mode`` is the spelling every flat recipe accepts; a component naming the same mode in it
        # is not refused for naming the field twice.
        ({"training-mode": "manual"}, {"training-mode": "manual"}),
    ],
)
def test_a_composite_mode_is_every_components_mode_and_a_stepless_component_runs_auto(
    tmp_path: Path, data: dict[str, str], harness_config: dict[str, str] | None
) -> None:
    """The documented composite takes training requests from its config: the mode reaches every component, and the
    weights component, which runs no step, keeps its bare processor in auto."""
    # The harness component is a harness recipe: its trainer submits jobs, so it runs in the composite's mode.
    harness = {"implementation": HARNESS, "config": {**evolution_config(), **(harness_config or {})}}
    recipe = build_recipe(COMPOSITE, {}, config=composite_config(harness, data=data))
    assert isinstance(recipe, CompositeRecipe)
    assert recipe.training_mode == "manual"
    assert [component.training_mode for component in recipe.components.values()] == ["manual", "manual"]
    with closing(serve(recipe, tmp_path, live=file_jobs_live(tmp_path))) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("agent")
        assert scenario is not None
        assert scenario.training_mode == "manual"
        assert scenario.trainer_for("harness").pipeline.context.training_mode == "manual"
        assert scenario.trainer_for("weights").pipeline.context.training_mode == "auto"
