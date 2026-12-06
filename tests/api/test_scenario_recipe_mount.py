"""A scenario mounts its own weight recipe over HTTP (RFC #1861, step 1): the deployment's assembly loads it, control
checks it, and every service runs it after a reload."""

from __future__ import annotations

import asyncio
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer
from tests.support.harness_jobs import evolution_config

from reef.api.app import get_dispatcher
from reef.api.assembly import server as assembly
from reef.api.auth import evaluation_token_for
from reef.artifact import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.scenario.live_objects import close_runtimes
from reef.deploy.orchestrator import resolve_deployment_config
from reef.recipe.sft import SFTRecipe
from reef.train.tinker_backend.objectives import TinkerAlgorithm

MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"
TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SFT = "reef.recipe.sft:SFTRecipe"
HARNESS = "reef.recipe.harness:HarnessEvolutionRecipe"
#: The deployment's recipe: SFT, whose jobs carry the marker ``deployment``.
DEPLOYMENT_RECIPE = {
    "implementation": SFT,
    "config": {"job_parameters": {"marker": "deployment"}},
    "jobs": {"job-samples": 2},
}
#: A recipe that a scenario mounts: SFT with other job parameters, another training mode and another activation rule.
MOUNTED = {
    "implementation": SFT,
    "config": {"job_parameters": {"marker": "mounted"}, "training_mode": "manual"},
    "jobs": {"job_samples": 1},
    "activation": {"module": "never"},
}
SAO_EXAMPLE = Path(__file__).parents[2] / "recipes" / "sao" / "examples" / "imo_answerbench" / "serve.yaml"


class TinkerOnlyAlgorithm(TinkerAlgorithm):
    """An algorithm with a class for Tinker only."""

    name = "tinker-only"

    def inputs(self, rows: Any, advantages: Any, base_logprobs: Any) -> Any:
        return {}


@dataclass(frozen=True, kw_only=True)
class TinkerOnlyRecipe(SFTRecipe):
    """SFT on an algorithm that a Slime backend cannot run."""

    algorithm = TinkerOnlyAlgorithm


def deployment(
    tmp_path: Path, recipe: dict[str, Any], *, backend: str = "tests.support.training_deployment:LocalDeployment"
) -> ServiceSettings:
    """The settings of a deployment file with the ``recipe`` section, on the CPU training ``backend``, whose stores
    are under ``tmp_path``."""
    raw = {"recipe": recipe, "inference": {"model-path": "/models/test"}, "training": {"backend": backend}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    return replace(
        service_config_from_mapping(config),
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={"module": MEMORY_BACKEND, "config": {"label": "memory"}},
        tokens=(TOKEN,),
    )


async def settings_of(client: TestClient, scenario: str) -> dict[str, Any]:
    response = await client.get(f"/reef/scenarios/{scenario}/settings", headers=AUTH)
    assert response.status == 200, await response.text()
    return await response.json()


@pytest.mark.unit
def test_a_scenario_mounts_replaces_and_unmounts_its_recipe(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path, DEPLOYMENT_RECIPE), environ={})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": MOUNTED})
            assert created.status == 201, await created.text()
            stored = (await created.json())["recipe"]
            assert stored["implementation"] == SFT and stored["activation"] == {"module": "never"}
            settings = await settings_of(client, "math")
            assert settings["recipe"] == stored
            assert settings["job_parameters"]["trajectory"]["marker"] == "mounted"
            assert settings["training_mode"] == "manual"
            assert settings["effective_activation"] == {"module": "never", "config": {}}

            # An update replaces the recipe, and null unmounts it.
            replaced = {**MOUNTED, "config": {"job_parameters": {"marker": "replaced"}}}
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": replaced})
            assert response.status == 200, await response.text()
            assert (await response.json())["recipe"]["config"] == {"job_parameters": {"marker": "replaced"}}
            settings = await settings_of(client, "math")
            assert settings["job_parameters"]["trajectory"]["marker"] == "replaced"
            assert settings["training_mode"] == "auto"
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": None})
            assert response.status == 200 and (await response.json())["recipe"] is None
            settings = await settings_of(client, "math")
            assert settings["recipe"] is None
            assert settings["job_parameters"]["trajectory"]["marker"] == "deployment"
            assert settings["effective_activation"] == {"module": "always", "config": {}}

            # Only the service token mounts a recipe: an evaluation token does not open the route.
            evaluation = {"Authorization": f"Bearer {evaluation_token_for((TOKEN,))}"}
            response = await client.post("/reef/scenarios/math/update", headers=evaluation, json={"recipe": MOUNTED})
            assert response.status == 401
            assert get_dispatcher(app).stored_settings("math").recipe is None

    asyncio.run(run())


#: The recipes that control's checks refuse before it stores anything.
CHECKED_REFUSALS = [
    pytest.param({"implementation": SFT, "colour": "red"}, "takes the keys", id="unknown-key"),
    pytest.param({"implementation": "no_such_package.recipe:Recipe"}, "cannot import", id="unknown-class"),
    pytest.param({"implementation": SFT, "config": {"no_such_field": 1}}, "no_such_field", id="unknown-field"),
    pytest.param(
        {"implementation": HARNESS, "config": evolution_config()},
        "trains the harness component, which the deployment does not declare",
        id="harness-on-weights",
    ),
    pytest.param({"implementation": "reef.recipe.composite:CompositeRecipe"}, "'components'", id="composite-empty"),
    pytest.param(
        {"implementation": f"{__name__}:TinkerOnlyRecipe", "jobs": {"job_samples": 1}},
        "cannot train on the stub training backend",
        id="algorithm-of-another-backend",
    ),
]
REFUSED = [
    *CHECKED_REFUSALS,
    # The trainers check the stages' config when the scenario loads again: the load fails, and the old setting stays.
    pytest.param({"implementation": SFT}, "job_samples", id="no-job-size"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("recipe", "message"), REFUSED)
def test_a_refused_recipe_stores_nothing(tmp_path: Path, recipe: dict[str, Any], message: str) -> None:
    app = assembly.build_app(deployment(tmp_path, DEPLOYMENT_RECIPE), environ={})
    dispatcher = get_dispatcher(app)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": MOUNTED})
            assert created.status == 201, await created.text()
            loaded = dispatcher.registry.require("math")
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": recipe})
            assert response.status == 400 and message in await response.text()
            assert dispatcher.stored_settings("math").recipe == loaded.recipe_setting
            assert loaded.recipe_setting is not None and loaded.recipe_setting["implementation"] == SFT
            assert dispatcher.registry.require("math") is loaded

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(("recipe", "message"), CHECKED_REFUSALS)
def test_a_scenario_that_a_refused_recipe_would_create_is_not_registered(
    tmp_path: Path, recipe: dict[str, Any], message: str
) -> None:
    app = assembly.build_app(deployment(tmp_path, DEPLOYMENT_RECIPE), environ={})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": recipe})
            assert refused.status == 400 and message in await refused.text()
            assert not get_dispatcher(app).has_scenario("math")

    asyncio.run(run())


@pytest.mark.unit
def test_a_new_scenario_whose_recipe_fails_its_first_load_runs_the_deployment_recipe(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path, DEPLOYMENT_RECIPE), environ={})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post(
                "/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": {"implementation": SFT}}
            )
            assert refused.status == 400 and "job_samples" in await refused.text()
            settings = await settings_of(client, "math")
            assert settings["recipe"] is None
            assert settings["job_parameters"]["trajectory"]["marker"] == "deployment"

    asyncio.run(run())


def harness_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ServiceSettings:
    """The settings of a harness deployment: its recipe runs ``IdleMethod`` (``evolution_config``), and its
    ``harness`` section names pi and a state directory under ``tmp_path``."""
    monkeypatch.setattr(
        assembly, "build_artifact_backend", lambda settings: InMemoryRepositoryBackend.factory(directory=tmp_path)
    )
    return replace(
        deployment(tmp_path, DEPLOYMENT_RECIPE),
        recipe=HARNESS,
        recipe_settings=evolution_config(),
        harness_settings={"adapter": "pi", "state_dir": str(tmp_path / "state")},
        pipeline_settings=None,
        report_setting=None,
        activation_settings=None,
    )


@pytest.mark.unit
def test_a_harness_deployment_mounts_a_harness_recipe_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each job of a scenario carries the method, the evaluation and the limits of the scenario's own recipe; the
    deployment's harness section stays the deployment's."""
    app = assembly.build_app(harness_deployment(tmp_path, monkeypatch), environ={})
    mounted = {"implementation": HARNESS, "config": evolution_config(max_steps=7, evaluation={"repeats": 3})}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "agents", "recipe": mounted})
            assert created.status == 201, await created.text()
            harness = (await settings_of(client, "agents"))["job_parameters"]["trajectory"]["harness"]
            assert harness["limits"]["max_steps"] == 7 and harness["evaluation"]["repeats"] == 3
            # A scenario without a mount runs the deployment's recipe.
            default = await client.post("/reef/scenarios", headers=AUTH, json={"name": "plain"})
            assert default.status == 201, await default.text()
            harness = (await settings_of(client, "plain"))["job_parameters"]["trajectory"]["harness"]
            assert harness["limits"]["max_steps"] == 0 and harness["evaluation"]["repeats"] == 1
            # A weight recipe trains a weights component, which a harness deployment does not declare.
            refused = await client.post("/reef/scenarios/agents/update", headers=AUTH, json={"recipe": MOUNTED})
            assert refused.status == 400 and "trains the weights component" in await refused.text()
            # A recipe that trains no component fits every deployment.
            records = await client.post(
                "/reef/scenarios/agents/update", headers=AUTH, json={"recipe": {"implementation": "recipe"}}
            )
            assert records.status == 200, await records.text()
            # A harness key of the recipe is the deployment's.
            moved = {"implementation": HARNESS, "config": evolution_config(adapter="codex")}
            refused = await client.post("/reef/scenarios/agents/update", headers=AUTH, json={"recipe": moved})
            assert refused.status == 400, await refused.text()

    asyncio.run(run())


def composite_section(**evolution: Any) -> dict[str, Any]:
    """The ``recipe`` section of a composite of an SFT recipe of the weights and a harness recipe that runs
    ``IdleMethod`` with ``evolution``."""
    return {
        "components": {
            "weights": {
                "implementation": SFT,
                "config": {
                    "job_parameters": {"marker": "deployment"},
                    "pipeline": {"jobs": {"config": {"job_samples": 1}}},
                },
            },
            "harness": {"implementation": HARNESS, "config": evolution_config(**evolution)},
        }
    }


@pytest.mark.unit
def test_a_composite_deployment_mounts_a_composite_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = replace(
        harness_deployment(tmp_path, monkeypatch),
        recipe="reef.recipe.composite:CompositeRecipe",
        recipe_settings=composite_section(),
    )
    mounted = {"implementation": "reef.recipe.composite:CompositeRecipe", "config": composite_section(max_steps=5)}
    with closing(assembly.build_dispatcher(settings, environ={})) as dispatcher:
        assert dispatcher.get_or_create_scenario("agents") is not None
        dispatcher.set_recipe("agents", mounted)
        harness = dispatcher.registry.require("agents").trainer_for("harness")
        job_parameters = harness.pipeline.jobs.context.job_parameters
        assert job_parameters["trajectory"]["harness"]["limits"]["max_steps"] == 5
        # A composite of a component that the deployment does not declare does not mount.
        other = {"implementation": "reef.recipe.composite:CompositeRecipe", "config": composite_section()}
        other["config"]["components"]["tools"] = {"implementation": "recipe"}
        with pytest.raises(ValueError, match="'tools', which the deployment does not declare"):
            dispatcher.check_recipe("agents", other)


@pytest.mark.unit
@pytest.mark.parametrize(
    "section",
    [
        pytest.param({**MOUNTED, "report": "reef.core.reports:TeacherContextReport"}, id="sft"),
        # The cookbook's SAO example, with a job size in place of its reference to the training config.
        pytest.param(
            {**yaml.safe_load(SAO_EXAMPLE.read_text())["recipe"], "jobs": {"job-samples": 1}},
            id="sao-cookbook",
            marks=pytest.mark.skipif(not SAO_EXAMPLE.exists(), reason="the cookbook does not ship with the package"),
        ),
    ],
)
def test_a_mounted_recipe_equals_the_deployment_recipe_of_the_same_sections(
    tmp_path: Path, section: dict[str, Any]
) -> None:
    recipe_section = {key: value for key, value in section.items() if key != "activation"}
    own = deployment(tmp_path / "own", recipe_section)
    if "activation" in section:
        own = replace(own, activation_settings=section["activation"])
    expected, live = assembly.load_deployment(own, {}, runs_training=False)
    close_runtimes(live.job_components(), live.runtime)
    # Another deployment's settings load the mounted recipe: only its recipe sections change.
    mounted = assembly.DeploymentRecipes(deployment(tmp_path / "other", DEPLOYMENT_RECIPE), {}).load(section)

    assert type(mounted) is type(expected) and mounted == expected
    assert mounted.stages() == expected.stages()
    assert mounted.report_type is expected.report_type
    assert mounted.activation == expected.activation
    assert mounted.algorithm_options == expected.algorithm_options
    assert mounted.parameters_by_kind("slime") == expected.parameters_by_kind("slime")


@pytest.mark.unit
def test_another_process_runs_the_mounted_recipe_after_control_mounts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = deployment(tmp_path, DEPLOYMENT_RECIPE, backend="tests.support.training_deployment:FactsDeployment")
    # The two processes reach the same artifact repository, as two processes reach one store.
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    control = assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))
    data = assembly.build_dispatcher(settings, environ={}, components=frozenset({"data"}))
    try:
        control.create_scenario("math")
        before = data.scenario_settings("math")
        assert before["recipe"] is None and before["job_parameters"]["trajectory"]["marker"] == "deployment"

        control.set_recipe("math", MOUNTED)
        # The data service loads the scenario again when it reads it: control mounted the recipe without a commit.
        after = data.scenario_settings("math")
        assert after["recipe"] == control.stored_settings("math").recipe
        assert after["job_parameters"]["trajectory"]["marker"] == "mounted"
        assert after["effective_activation"] == {"module": "never", "config": {}}
        with data.locked_scenario("math") as current:
            assert current.recipe_setting == after["recipe"]
            assert current.trainer.pipeline.training_mode == "manual"
    finally:
        data.close()
        control.close()
