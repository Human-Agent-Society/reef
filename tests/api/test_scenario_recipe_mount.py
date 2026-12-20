"""A scenario mounts its own recipe over HTTP (RFC #1861): the deployment's assembly loads it, control checks it, and
every service runs it after a reload. A scenario without a mount runs the record-only recipe."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer
from tests.support.harness_jobs import evolution_config
from tests.support.recipe_files import SFT_MOUNT, WEIGHT_TRAINING_RECIPE
from tests.support.recipe_sources import tar_gz

from reef.artifact import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api.app import get_dispatcher
from reef.control.recipe import WeightTrainingRecipe
from reef.control.recipe.sources import source_digest
from reef.core.http.auth import evaluation_token_for
from reef.core.values import deep_merge
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server import startup as assembly
from reef.train.jobs.sft import SFTJobData
from reef.train.tinker_backend.objectives import TinkerAlgorithm

MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"
TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SFT = WEIGHT_TRAINING_RECIPE
HARNESS = "reef.control.recipe.harness:HarnessEvolutionRecipe"
#: A recipe that a scenario mounts: SFT with other job parameters, another training mode and another activation rule.
MOUNTED = deep_merge(
    SFT_MOUNT,
    {
        "config": {"job_parameters": {"marker": "mounted"}, "training_mode": "manual"},
        "jobs": {"job_samples": 1},
        "activation": {"module": "never"},
    },
)
SAO_EXAMPLE = Path(__file__).parents[2] / "recipes" / "sao" / "examples" / "imo_answerbench" / "recipe.yaml"


class TinkerOnlyAlgorithm(TinkerAlgorithm):
    """An algorithm with a class for Tinker only."""

    name = "tinker-only"

    def inputs(self, rows: Any, advantages: Any, base_logprobs: Any) -> Any:
        return {}


@dataclass(frozen=True, kw_only=True)
class TinkerOnlyRecipe(WeightTrainingRecipe):
    """A weight recipe on an algorithm that a Slime backend cannot run."""

    algorithm = TinkerOnlyAlgorithm


class ManualOnlyJobData(SFTJobData):
    """SFT job data that implements only the ``manual`` training mode."""

    supported_training_modes = frozenset({"manual"})


#: SFT whose jobs start only for a training request.
MANUAL_ONLY = deep_merge(
    SFT_MOUNT,
    {
        "config": {"training_mode": "manual"},
        "jobs": {"job_samples": 1},
        "pipeline": {"jobs": {"module": f"{__name__}:ManualOnlyJobData"}},
    },
)


def deployment(
    tmp_path: Path, *, backend: str = "tests.support.training_deployment:LocalDeployment"
) -> ServiceSettings:
    """The settings of a deployment that trains weights on the CPU training ``backend``, whose stores are under
    ``tmp_path``."""
    raw = {"training": {"backend": backend}}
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
    app = assembly.build_app(deployment(tmp_path), environ={})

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

            # An update replaces the recipe, and null unmounts it. The scenario runs the new recipe's mode, the
            # default ``auto``.
            replaced = {
                **MOUNTED,
                "config": deep_merge(SFT_MOUNT["config"], {"job_parameters": {"marker": "replaced"}}),
            }
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": replaced})
            assert response.status == 200, await response.text()
            assert (await response.json())["recipe"]["config"] == replaced["config"]
            settings = await settings_of(client, "math")
            assert settings["job_parameters"]["trajectory"]["marker"] == "replaced"
            assert settings["training_mode"] == "auto"
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": None})
            assert response.status == 200 and (await response.json())["recipe"] is None
            settings = await settings_of(client, "math")
            # The scenario runs the record-only recipe again.
            assert settings["recipe"] is None
            assert settings["job_parameters"] == {"trajectory": {}, "task": {}}
            assert settings["effective_activation"] == {"module": "always", "config": {}}

            # Only the service token mounts a recipe: an evaluation token does not open the route.
            evaluation = {"Authorization": f"Bearer {evaluation_token_for((TOKEN,))}"}
            response = await client.post("/reef/scenarios/math/update", headers=evaluation, json={"recipe": MOUNTED})
            assert response.status == 401
            assert get_dispatcher(app).settings.stored_settings("math").recipe is None

    asyncio.run(run())


@pytest.mark.unit
def test_the_training_mode_follows_each_mount_and_an_update_cannot_set_it(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    auto = {**SFT_MOUNT, "jobs": {"job_samples": 1}}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": auto})
            assert created.status == 201, await created.text()
            assert (await settings_of(client, "math"))["training_mode"] == "auto"

            # A recipe in another mode changes the mode, in both directions. Settings and status give one mode.
            for recipe, mode in ((MANUAL_ONLY, "manual"), (auto, "auto"), (MANUAL_ONLY, "manual")):
                response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": recipe})
                assert response.status == 200, await response.text()
                assert (await settings_of(client, "math"))["training_mode"] == mode
                status = await (await client.get("/reef/status", headers=AUTH)).json()
                assert status["scenarios"]["math"]["training_mode"] == mode

            # The recipe is the one source of the mode: an update refuses it, and changes nothing.
            for mode in ("auto", "manual", "hybrid"):
                response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"training_mode": mode})
                assert response.status == 400
                assert "mount a recipe with config.training_mode" in await response.text()
            assert (await settings_of(client, "math"))["training_mode"] == "manual"
            assert get_dispatcher(app).settings.stored_settings("math").training_mode is None

            # A recipe that does not implement its own mode does not mount.
            refused = deep_merge(MANUAL_ONLY, {"config": {"training_mode": "auto"}})
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": refused})
            assert response.status == 400
            assert "does not implement training_mode='auto'" in await response.text()
            assert (await settings_of(client, "math"))["recipe"] == MANUAL_ONLY

    asyncio.run(run())


#: A procedure that takes no step: it finishes at once.
NO_STEPS = {
    "protocol": "reef.recipe/v1",
    "entrypoint": "tests.support.procedures:ListedSteps.run",
    "config": {"steps": []},
}


@pytest.mark.unit
def test_a_recipe_with_a_procedure_runs_manual_and_refuses_auto(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    procedure = deep_merge(SFT_MOUNT, {"jobs": {"job_samples": 1}, "pipeline": {"procedure": NO_STEPS}})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": procedure})
            assert created.status == 201, await created.text()
            assert (await settings_of(client, "math"))["training_mode"] == "manual"

            auto = deep_merge(procedure, {"config": {"training_mode": "auto"}})
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": auto})
            assert response.status == 400
            assert "pipeline.procedure runs training_mode manual" in await response.text()
            settings = await settings_of(client, "math")
            assert settings["recipe"] == procedure and settings["training_mode"] == "manual"

    asyncio.run(run())


@pytest.mark.unit
def test_weight_and_record_only_mounts_accept_the_same_versioned_program(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    agent = {
        "protocol": "reef.recipe/v1",
        "entrypoint": "reef.control.recipe.directed:Directed.run",
        "config": {"max_steps": 2},
    }
    direct = {"implementation": "recipe", "recipes": {"Directed": agent}}
    study = {
        **SFT_MOUNT,
        "jobs": {"job_samples": 1},
        "recipes": {"advisor": agent},
        "run_policy": {"entrypoints": ["advisor"], "kinds": ["evaluate"]},
    }

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": study})
            assert created.status == 201, await created.text()
            for name, mounted, mode in (("advisor", study, "manual"), ("Directed", direct, "auto")):
                if mounted is direct:
                    changed = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": direct})
                    assert changed.status == 200, await changed.text()
                settings = await settings_of(client, "math")
                assert settings["recipe"] == mounted
                assert settings["training_mode"] == mode
                route = "/reef/scenarios/math/recipe/commands"
                start = {"command": "run", "arguments": {"name": name, "request_id": f"start-{name}"}}
                response = await client.post(route, headers=AUTH, json=start)
                assert response.status == 200, await response.text()
                status = (await response.json())["status"]["procedure"]
                assert status["status"] == "waiting" and "step" in status["available_commands"]
                assert status["step_options"]["remaining_steps"] == 2
                finish = {"command": "finish", "arguments": {"reason": "done"}}
                response = await client.post(route, headers=AUTH, json=finish)
                assert response.status == 200, await response.text()
                assert (await response.json())["status"]["procedure"]["procedure"]["runs"][0]["status"] == "finished"

    asyncio.run(run())


@pytest.mark.unit
def test_a_guarded_start_checks_the_mounted_recipe_before_it_uses_the_request_id(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    recipe = {
        **MOUNTED,
        "recipes": {
            "研究": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    # The same named call and policy, but a change to the trainer that Python dict equality would miss.
    original = deep_merge(recipe, {"config": {"job_parameters": {"marker": True}}})
    changed = deep_merge(recipe, {"config": {"job_parameters": {"marker": 1}}})

    def digest(mount: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(mount, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": original})
            assert created.status == 201, await created.text()
            updated = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": changed})
            assert updated.status == 200, await updated.text()
            route = "/reef/scenarios/math/recipe/commands"
            arguments = {"request_id": "trial", "name": "研究"}
            for stale in (digest(original), None, "invalid"):
                start = {"command": "run", "arguments": {**arguments, "expected_recipe_sha256": stale}}
                refused = await client.post(route, headers=AUTH, json=start)
                assert refused.status == 400 and "expected_recipe_sha256" in await refused.text()
            start = {
                "command": "run",
                "arguments": {**arguments, "inputs": {"attempt": 2}, "expected_recipe_sha256": digest(changed)},
            }
            accepted = await client.post(route, headers=AUTH, json=start)
            assert accepted.status == 200, await accepted.text()
            assert (await accepted.json())["status"]["procedure"]["procedure"]["runs"][0]["name"] == "研究"
            unmounted = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": None})
            assert unmounted.status == 200, await unmounted.text()
            refused = await client.post(route, headers=AUTH, json=start)
            assert refused.status == 400 and "expected_recipe_sha256" in await refused.text()

    asyncio.run(run())


#: The recipes that control's checks refuse before it stores anything.
CHECKED_REFUSALS = [
    pytest.param({"implementation": SFT, "recipes": []}, "recipes must be an object", id="non-object-recipes"),
    pytest.param({"implementation": SFT, "run_policy": {}}, "requires recipes", id="policy-without-recipes"),
    pytest.param(
        {
            "implementation": SFT,
            "recipes": {
                "a": {"protocol": "reef.recipe/v1", "entrypoint": "reef.control.recipe.directed:Directed.run"}
            },
        },
        "max_steps",
        id="invalid-named-recipe",
    ),
    pytest.param(
        {"implementation": "recipe", "recipes": {"fit": {"protocol": "reef.recipe/v1", "entrypoint": SFT + ".run"}}},
        "requires a mounted weight trainer",
        id="training-on-a-trainer-without-jobs",
    ),
    pytest.param(
        {
            "implementation": SFT,
            "recipes": {"fit": {"protocol": "reef.recipe/v1", "entrypoint": f"{__name__}:TinkerOnlyRecipe.run"}},
        },
        "cannot train on the stub training backend",
        id="named-recipe-for-another-backend",
    ),
    pytest.param(
        {
            "implementation": "reef.control.recipe.directed:Directed",
            "config": {"max_steps": 1},
            "run_policy": {"kinds": ["train"], "live_training": True},
        },
        "run_policy requires recipes",
        id="training-on-direct-agent",
    ),
    pytest.param({"implementation": SFT, "colour": "red"}, "takes the keys", id="unknown-key"),
    pytest.param({"implementation": "no_such_package.recipe:Recipe"}, "cannot import", id="unknown-class"),
    pytest.param({"implementation": SFT, "config": {"no_such_field": 1}}, "no_such_field", id="unknown-field"),
    pytest.param(
        {"implementation": HARNESS, "config": evolution_config()},
        "trains the harness component, which the deployment does not declare",
        id="harness-on-weights",
    ),
    pytest.param(
        {"implementation": "reef.control.recipe.composite:CompositeRecipe"}, "'components'", id="composite-empty"
    ),
    pytest.param(
        {"implementation": f"{__name__}:TinkerOnlyRecipe", "jobs": {"job_samples": 1}},
        "cannot train on the stub training backend",
        id="algorithm-of-another-backend",
    ),
]
REFUSED = [
    *CHECKED_REFUSALS,
    # The trainers check the stages' config when the scenario loads again: the load fails, and the old setting stays.
    pytest.param(dict(SFT_MOUNT), "job_samples", id="no-job-size"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("recipe", "message"), REFUSED)
def test_a_refused_recipe_stores_nothing(tmp_path: Path, recipe: dict[str, Any], message: str) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    dispatcher = get_dispatcher(app)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": MOUNTED})
            assert created.status == 201, await created.text()
            loaded = dispatcher.registry.require("math")
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": recipe})
            assert response.status == 400 and message in await response.text()
            assert dispatcher.settings.stored_settings("math").recipe == loaded.recipe_setting
            assert loaded.recipe_setting is not None and loaded.recipe_setting["implementation"] == SFT
            assert dispatcher.registry.require("math") is loaded

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(("recipe", "message"), CHECKED_REFUSALS)
def test_a_scenario_that_a_refused_recipe_would_create_is_not_registered(
    tmp_path: Path, recipe: dict[str, Any], message: str
) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": recipe})
            assert refused.status == 400 and message in await refused.text()
            assert not get_dispatcher(app).has_scenario("math")

    asyncio.run(run())


@pytest.mark.unit
def test_a_new_scenario_whose_recipe_fails_its_first_load_runs_the_record_only_recipe(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post(
                "/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": dict(SFT_MOUNT)}
            )
            assert refused.status == 400 and "job_samples" in await refused.text()
            settings = await settings_of(client, "math")
            assert settings["recipe"] is None
            assert settings["job_parameters"] == {"trajectory": {}, "task": {}}

    asyncio.run(run())


def harness_deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, weights: bool = False) -> ServiceSettings:
    """The settings of a harness deployment, whose ``harness`` section names pi and a state directory under
    ``tmp_path``. With ``weights``, it also trains weights on the CPU training backend."""
    monkeypatch.setattr(
        assembly, "build_artifact_backend", lambda settings: InMemoryRepositoryBackend.factory(directory=tmp_path)
    )
    return replace(
        deployment(tmp_path),
        training_backend=deployment(tmp_path).training_backend if weights else None,
        harness_settings={"adapter": "pi", "state_dir": str(tmp_path / "state")},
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
            # A scenario without a mount runs the record-only recipe, whose jobs carry no harness.
            default = await client.post("/reef/scenarios", headers=AUTH, json={"name": "plain"})
            assert default.status == 201, await default.text()
            assert (await settings_of(client, "plain"))["job_parameters"] == {"trajectory": {}, "task": {}}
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
    """The ``config`` of a composite of an SFT recipe of the weights and a harness recipe that runs ``IdleMethod``
    with ``evolution``."""
    return {
        "components": {
            "weights": {
                "implementation": SFT,
                "report": SFT_MOUNT["report"],
                "config": deep_merge(
                    SFT_MOUNT["config"],
                    {
                        "job_parameters": {"marker": "deployment"},
                        "pipeline": deep_merge(SFT_MOUNT["pipeline"], {"jobs": {"config": {"job_samples": 1}}}),
                    },
                ),
            },
            "harness": {"implementation": HARNESS, "config": evolution_config(**evolution)},
        }
    }


@pytest.mark.unit
def test_a_composite_deployment_mounts_a_composite_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = harness_deployment(tmp_path, monkeypatch, weights=True)
    mounted = {
        "implementation": "reef.control.recipe.composite:CompositeRecipe",
        "config": composite_section(max_steps=5),
    }
    with closing(assembly.build_dispatcher(settings, environ={})) as dispatcher:
        assert dispatcher.get_or_create_scenario("agents") is not None
        dispatcher.set_recipe("agents", mounted)
        harness = dispatcher.registry.require("agents").trainer_for("harness")
        job_parameters = harness.pipeline.jobs.context.job_parameters
        assert job_parameters["trajectory"]["harness"]["limits"]["max_steps"] == 5
        # A composite of a component that the deployment does not declare does not mount.
        other = {"implementation": "reef.control.recipe.composite:CompositeRecipe", "config": composite_section()}
        other["config"]["components"]["tools"] = {"implementation": "recipe"}
        with pytest.raises(ValueError, match="'tools', which the deployment does not declare"):
            dispatcher.check_recipe("agents", other)


@pytest.mark.unit
def test_a_composite_runs_named_recipes_only_on_the_configured_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = harness_deployment(tmp_path, monkeypatch, weights=True)
    recipes = {
        "agent": {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe.directed:Directed.run",
            "config": {"max_steps": 2},
        }
    }
    mounted = {
        "implementation": "reef.control.recipe.composite:CompositeRecipe",
        "config": {**composite_section(), "training_mode": "manual"},
    }
    with closing(assembly.build_dispatcher(settings, environ={})) as dispatcher:
        assert dispatcher.get_or_create_scenario("agents") is not None
        with pytest.raises(ValueError, match="set recipes on the trainer"):
            dispatcher.check_recipe("agents", {**mounted, "recipes": recipes})
        mounted["config"]["components"]["weights"]["config"]["recipes"] = recipes
        dispatcher.set_recipe("agents", mounted)
        arguments = {"name": "agent", "request_id": "first"}
        result = dispatcher.commands.give_recipe_command("agents", "run", arguments, component="weights")
        assert result["status"]["procedure"]["step_options"]["remaining_steps"] == 2
        with pytest.raises(ValueError, match="takes no command"):
            dispatcher.commands.give_recipe_command("agents", "run", arguments, component="harness")


@pytest.mark.unit
@pytest.mark.parametrize(
    "section",
    [
        pytest.param({**MOUNTED, "report": "reef.core.reports:TeacherContextReport"}, id="sft"),
        # The cookbook's SAO recipe file, with a job size in place of its reference to the training config.
        pytest.param(
            {**yaml.safe_load(SAO_EXAMPLE.read_text())["recipe"], "jobs": {"job-samples": 1}},
            id="sao-cookbook",
            marks=pytest.mark.skipif(not SAO_EXAMPLE.exists(), reason="the cookbook does not ship with the package"),
        ),
    ],
)
def test_a_mounted_recipe_loads_the_same_in_each_deployment_of_its_backend(
    tmp_path: Path, section: dict[str, Any]
) -> None:
    from reef.deploy.server.startup_recipes import DeploymentRecipes

    own = DeploymentRecipes(deployment(tmp_path / "own"), {}).load(section)
    # Another deployment's settings load the mounted recipe: only the stores differ.
    mounted = DeploymentRecipes(deployment(tmp_path / "other"), {}).load(section)

    assert type(mounted) is type(own) and mounted == own
    assert mounted.stages() == own.stages()
    assert mounted.report_type is own.report_type
    assert mounted.activation == own.activation
    assert mounted.algorithm_options == own.algorithm_options
    assert mounted.parameters_by_kind("slime") == own.parameters_by_kind("slime")


@pytest.mark.unit
def test_another_process_runs_the_mounted_recipe_after_control_mounts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    # The two processes reach the same artifact repository, as two processes reach one store.
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    control = assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))
    data = assembly.build_dispatcher(settings, environ={}, components=frozenset({"data"}))
    try:
        control.create_scenario("math")
        before = data.settings.scenario_settings("math")
        assert before["recipe"] is None and before["job_parameters"] == {"trajectory": {}, "task": {}}

        control.set_recipe("math", MOUNTED)
        # The data service loads the scenario again when it reads it: control mounted the recipe without a commit.
        after = data.settings.scenario_settings("math")
        assert after["recipe"] == control.settings.stored_settings("math").recipe
        assert after["job_parameters"]["trajectory"]["marker"] == "mounted"
        assert after["effective_activation"] == {"module": "never", "config": {}}
        assert after["training_mode"] == "manual"
        with data.locked_scenario("math") as current:
            assert current.recipe_setting == after["recipe"]
            assert current.trainer.pipeline.training_mode == "manual"

        # A mount in another mode reaches the other process at its next read.
        control.set_recipe("math", deep_merge(MOUNTED, {"config": {"training_mode": "auto"}}))
        assert data.settings.scenario_settings("math")["training_mode"] == "auto"
    finally:
        data.close()
        control.close()


@pytest.mark.unit
def test_a_restart_runs_the_recipes_mode_and_ignores_a_stored_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    dispatcher = assembly.build_dispatcher(settings, environ={})
    try:
        dispatcher.create_scenario("math", recipe=MANUAL_ONLY)
        # A mode that a release before RFC #2117 stored. Reef ignores it, and writes no mode of its own.
        stored = replace(dispatcher.settings.stored_settings("math"), training_mode="auto")
        dispatcher.storage.write_settings("math", stored)
        assert dispatcher.registry.reload("math").trainer.pipeline.training_mode == "manual"
        assert dispatcher.settings.scenario_settings("math")["training_mode"] == "manual"
        assert dispatcher.settings.stored_settings("math") == stored
    finally:
        dispatcher.close()
    restarted = assembly.build_dispatcher(settings, environ={})
    try:
        assert restarted.settings.scenario_settings("math")["training_mode"] == "manual"
        with restarted.locked_scenario("math") as current:
            assert current.trainer.pipeline.training_mode == "manual"
    finally:
        restarted.close()


#: The package of an uploaded recipe source: SFT stages of its own. The test process never imports it.
UPLOADED = "uploaded_sft_recipe_pkg"
UPLOADED_STAGES = b'''
from reef.samples.sft import SFTSamples
from reef.train.jobs.sft import SFTJobData


class UploadedSamples(SFTSamples):
    """SFT samples of an uploaded recipe."""


class UploadedJobs(SFTJobData):
    """SFT jobs of an uploaded recipe."""


class UploadedTaskJobs(SFTJobData):
    """SFT jobs of an uploaded recipe that says each of its jobs is a task job."""

    task_jobs_only = True
'''


def uploaded_recipe(digest: str, jobs: str = "UploadedJobs") -> dict[str, Any]:
    """SFT with its samples and jobs classes from the recipe source ``digest``."""
    return deep_merge(
        SFT_MOUNT,
        {
            "jobs": {"job_samples": 1},
            "pipeline": {
                "source": {"sha256": digest},
                "samples": {"module": f"{UPLOADED}.stages:UploadedSamples"},
                "jobs": {"module": f"{UPLOADED}.stages:{jobs}"},
            },
        },
    )


@pytest.mark.unit
def test_a_scenario_mounts_a_recipe_of_a_source_that_control_keeps_and_never_imports(tmp_path: Path) -> None:
    source = tar_gz({f"{UPLOADED}/__init__.py": b"", f"{UPLOADED}/stages.py": UPLOADED_STAGES})
    digest = source_digest(source)
    host = {"module": "subprocess", "config": {"sources": {"module": "directory", "config": {"path": str(tmp_path)}}}}
    app = assembly.build_app(replace(deployment(tmp_path), recipe_host=host), environ={})

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post(
                "/reef/scenarios", headers=AUTH, json={"name": "a", "recipe": uploaded_recipe(digest)}
            )
            assert refused.status == 400 and "keeps no recipe source" in await refused.text()
            assert (await client.get(f"/reef/recipe-sources/{digest}", headers=AUTH)).status == 404
            wrong = await client.put(f"/reef/recipe-sources/{source_digest(b'x')}", headers=AUTH, data=source)
            assert wrong.status == 422
            assert (await client.put("/reef/recipe-sources/not-a-digest", headers=AUTH, data=source)).status == 400
            put = await client.put(f"/reef/recipe-sources/{digest}", headers=AUTH, data=source)
            assert put.status == 200, await put.text()
            assert (await client.get(f"/reef/recipe-sources/{digest}", headers=AUTH)).status == 200

            created = await client.post(
                "/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": uploaded_recipe(digest)}
            )
            assert created.status == 201, await created.text()
            settings = await settings_of(client, "math")
            assert settings["recipe"]["pipeline"]["source"] == {"sha256": digest}
            # Control reads the recipe's facts, not its classes, which run in the recipe's process.
            contract = await client.get("/reef/scenarios/math/contract", headers=AUTH)
            assert contract.status == 200, await contract.text()
            assert (await contract.json())["jobs"] == "UploadedJobs"

            # The recipe process reports that every job is a task job: the recipe must keep task parameters.
            tasks = await client.post(
                "/reef/scenarios",
                headers=AUTH,
                json={"name": "tasks", "recipe": uploaded_recipe(digest, "UploadedTaskJobs")},
            )
            assert tasks.status == 400 and "job_parameter_kinds must name task" in await tasks.text()
            missing = await client.post(
                "/reef/scenarios", headers=AUTH, json={"name": "b", "recipe": uploaded_recipe(digest, "Missing")}
            )
            assert missing.status == 400 and "does not start" in await missing.text()

    asyncio.run(run())
    assert UPLOADED not in sys.modules


@pytest.mark.unit
def test_durable_recipe_commands_replay_and_refuse_a_stale_step(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    recipe = {
        **MOUNTED,
        "recipes": {
            "study": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    base = "/reef/scenarios/math/recipe"
    route = f"{base}/commands/queue"

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": recipe})
            assert created.status == 201, await created.text()

            async def snapshot() -> dict[str, Any]:
                async with asyncio.timeout(5):
                    while True:
                        response = await client.get(f"{base}/snapshot", headers=AUTH)
                        if response.status != 404:
                            assert response.status == 200, await response.text()
                            return await response.json()
                        await asyncio.sleep(0.05)

            async def submit(body: dict[str, Any]) -> str:
                response = await client.post(route, headers=AUTH, json=body)
                assert response.status == 202, await response.text()
                return (await response.json())["command_id"]

            async def wait(identifier: str) -> dict[str, Any]:
                async with asyncio.timeout(5):
                    while True:
                        response = await client.get(f"{route}/{identifier}", headers=AUTH)
                        assert response.status == 200, await response.text()
                        value = await response.json()
                        if value["status"] not in ("queued", "processing"):
                            return value
                        await asyncio.sleep(0.05)

            before = await snapshot()
            start = {
                "command": "run",
                "arguments": {"name": "study", "request_id": "trial"},
                "idempotency_key": "first",
                "expected_recipe_sha256": before["recipe_sha256"],
                "expected_version": before["version"],
            }
            identifier = await submit(start)
            assert await submit(start) == identifier
            receipt = await wait(identifier)
            assert receipt["status"] == "applied", receipt
            after = await snapshot()
            assert after["state"] == receipt["result"]["status"]["procedure"]
            assert after["version"] == receipt["version"] == before["version"] + 1
            assert after["state"]["available_commands"] and "step" in after["state"]["available_commands"]
            stale = await wait(await submit({**start, "command": "stop", "arguments": {}, "idempotency_key": "other"}))
            assert stale["status"] == "rejected"
            assert await snapshot() == after
            assert await wait(await submit(start)) == receipt

    asyncio.run(run())


@pytest.mark.integration
def test_applied_command_survives_unmount_before_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.control.api.routes.recipe_commands import command_status, enqueue_command
    from reef.control.operations.recipe_snapshot import read_snapshot
    from reef.control.workers.recipe_commands import RecipeCommandWorker
    from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMANDS

    monkeypatch.setattr(RecipeCommandWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "study": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    with closing(assembly.build_dispatcher(deployment(tmp_path), environ={})) as control:
        control.create_scenario("math", recipe=recipe)
        requests = []
        monkeypatch.setattr(control, "request_samples", lambda current, trigger: requests.append(current.name))
        control.commands.give_recipe_command("math", "run", {"name": "study", "request_id": "trial"})
        snapshot = read_snapshot(control, "math")
        assert snapshot
        body = {
            "command": "finish",
            "arguments": {"reason": "done"},
            "idempotency_key": "finish",
            "expected_recipe_sha256": snapshot["recipe_sha256"],
            "expected_version": snapshot["version"],
        }
        command_id = enqueue_command(control, "math", body)["command_id"]
        queue = control.queue
        first = queue.take(RECIPE_COMMANDS, "first", [RECIPE_COMMAND.kind])
        assert first and first.id == command_id
        applied = control.commands.apply_recipe_command(first)
        assert applied.result is not None
        after_commands = requests.copy()
        control.set_recipe("math", None)
        queue.give_back(RECIPE_COMMANDS, command_id, "first", claim=first)
        second = queue.take(RECIPE_COMMANDS, "second", [RECIPE_COMMAND.kind])
        assert second and second.id == command_id
        replay = control.commands.apply_recipe_command(second)
        assert replay == applied
        queue.finish(RECIPE_COMMANDS, command_id, "second", replay.to_json(), claim=second)
        assert command_status(control, "math", command_id)["status"] == "applied"
        assert after_commands == ["math", "math"]


@pytest.mark.integration
@pytest.mark.parametrize("reloading", [False, True], ids=["load", "reload"])
def test_failed_journal_read_never_exposes_an_unbound_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reloading: bool
) -> None:
    from reef.control.scenario.scenario import Scenario
    from reef.control.trainers import procedure
    from reef.storage.sql.scenario.tasks import SQLTaskStore

    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    recipe = {
        **MOUNTED,
        "recipes": {
            "study": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        registry = control.registry
        original = control.create_scenario("math", recipe=recipe)[0] if reloading else None
        visible: list[Scenario | None] = []
        closed: list[Scenario] = []
        close = Scenario.close

        def fail_read(store: SQLTaskStore, key: str) -> None:
            # The sample worker reads the table without the per-scenario lock.
            visible.append(registry.get_loaded("math"))
            raise OSError("journal unavailable")

        def record_close(instance: Scenario) -> None:
            closed.append(instance)
            close(instance)

        with monkeypatch.context() as patch:
            patch.setattr(procedure, "read_journal", fail_read)
            patch.setattr(Scenario, "close", record_close)
            with pytest.raises(OSError, match="journal unavailable"):
                if reloading:
                    registry.reload("math")
                else:
                    control.create_scenario("math", recipe=recipe)
        assert visible == [original]
        assert registry.get_loaded("math") is original
        assert len(closed) == 1 and closed[0] is not original
        current = registry.require("math")
        assert current.trainer.pipeline.transitions is not None
        control.commands.give_recipe_command("math", "run", {"name": "study", "request_id": "trial"})


@pytest.mark.integration
def test_data_takes_a_command_while_control_is_down_and_recovers_a_lost_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from reef.control.api.routes.recipe_commands import command_status, enqueue_command
    from reef.control.operations.recipe_snapshot import read_snapshot
    from reef.control.trainers.recipe_calls import RecipeCalls
    from reef.control.workers.recipe_commands import RecipeCommandWorker
    from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMANDS
    from reef.storage.coordination.served_models import ControlLeaseConflictError
    from reef.storage.coordination.work_queue import WorkLeaseLostError
    from reef.storage.sql.scenario.recipe_journal import read_journal

    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    # Place failures precisely between claim, commit and acknowledgement.
    monkeypatch.setattr(RecipeCommandWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "study": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"data"}))) as data:
        queue = data.queue
        kinds = [RECIPE_COMMAND.kind]
        options = {"environ": {}, "components": frozenset({"control"})}
        with closing(assembly.build_dispatcher(settings, **options)) as first:
            first.create_scenario("math", recipe=recipe)
            first.commands.give_recipe_command("math", "run", {"name": "study", "request_id": "trial"})
            snapshot = read_snapshot(data, "math")
            assert snapshot and not snapshot["stale"]
        offline = read_snapshot(data, "math")
        assert offline and offline["stale"] and offline["version"] == snapshot["version"]
        body = {
            "command": "step",
            "arguments": {
                "kind": "evaluate",
                "request": {"artifact_id": "a0", "harness": {"name": "terminus-2"}},
                "expected_step": snapshot["state"]["number"],
            },
            "idempotency_key": "now",
            "expected_recipe_sha256": snapshot["recipe_sha256"],
            "expected_version": snapshot["version"],
        }
        submitted = enqueue_command(data, "math", dict(body))
        identifier = submitted["command_id"]
        assert command_status(data, "math", identifier)["status"] == "queued"
        calls = RecipeCalls()
        with closing(assembly.build_dispatcher(settings, recipe_calls=calls, **options)) as second:
            lost = queue.take(RECIPE_COMMANDS, "lost", kinds)
            assert lost is not None
            queue.give_back(RECIPE_COMMANDS, lost.id, "lost", claim=lost)
            claim = queue.take(RECIPE_COMMANDS, "second", kinds)
            assert claim is not None
            with pytest.raises(WorkLeaseLostError):
                second.commands.apply_recipe_command(lost)
            assert read_snapshot(data, "math")["version"] == snapshot["version"]
            assert calls.submitted.empty()
            # Even with the right queue claim, a former lease epoch cannot publish a transition.
            trainer = second.registry.require("math").trainer_for(None)
            transitions = trainer.pipeline.transitions
            assert transitions is not None
            transitions.journal = replace(transitions.journal, epoch=transitions.journal.epoch - 1)
            with pytest.raises(ControlLeaseConflictError):
                second.commands.apply_recipe_command(claim)
            assert read_snapshot(data, "math")["version"] == snapshot["version"]
            assert command_status(data, "math", identifier)["status"] == "processing"
            assert calls.submitted.empty()
            decision = second.commands.apply_recipe_command(claim)
            assert decision.result is not None, decision
            call = calls.submitted.get(timeout=5)
            assert call is not None
            # The process stops without queue.finish. Data already knows the outcome.
        assert command_status(data, "math", identifier)["status"] == "applied"
        assert enqueue_command(data, "math", dict(body)) == submitted
        queue.give_back(RECIPE_COMMANDS, claim.id, "second", claim=claim)
        resumed = RecipeCalls()
        with closing(assembly.build_dispatcher(settings, recipe_calls=resumed, **options)) as third:
            retry = queue.take(RECIPE_COMMANDS, "third", kinds)
            assert retry is not None
            assert third.commands.apply_recipe_command(retry) == decision
            queue.finish(RECIPE_COMMANDS, retry.id, "third", decision.to_json(), claim=retry)
            assert resumed.submitted.get(timeout=5) == call
            latest = read_snapshot(data, "math")
            assert latest and not latest["stale"]
            assert latest["version"] == decision.version == snapshot["version"] + 1
            assert latest["state"]["status"] == "running"
            assert latest["state"]["attempt"] == 0
            # The same logical run under a fresh transport key has no decisions. It must keep the
            # in-flight evaluation, without resubmitting it or retaining a second copy of the old reply.
            duplicate = enqueue_command(
                data,
                "math",
                {
                    **body,
                    "command": "run",
                    "expected_version": decision.version,
                    "arguments": {"name": "study", "request_id": "trial"},
                    "idempotency_key": "duplicate",
                },
            )
            noop = queue.take(RECIPE_COMMANDS, "third", kinds)
            assert noop and noop.id == duplicate["command_id"]
            outcome = third.commands.apply_recipe_command(noop)
            assert outcome.result is not None
            queue.finish(RECIPE_COMMANDS, noop.id, "third", outcome.to_json(), claim=noop)
            journal = third.registry.require("math").trainer_for(None).pipeline.transitions.journal
            assert read_journal(journal.store, "outbox") == call.decision.to_json()
            assert resumed.submitted.empty()
            assert read_journal(journal.store, identifier) is None
            assert command_status(data, "math", identifier)["status"] == "applied"


@pytest.mark.integration
def test_a_queued_command_checks_the_restored_run_after_a_downgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.control.api.routes.recipe_commands import enqueue_command
    from reef.control.operations.recipe_snapshot import read_snapshot
    from reef.control.workers.recipe_commands import RecipeCommandWorker
    from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMANDS
    from reef.samples.service import SamplesWorker

    # Let the command worker reach the restored trainer before the first sample selection.
    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    monkeypatch.setattr(RecipeCommandWorker, "start", lambda self: None)
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    recipe = {
        **MOUNTED,
        "recipes": {
            "study": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.create_scenario("math", recipe=recipe)
        control.commands.give_recipe_command("math", "run", {"name": "study", "request_id": "old"})
        snapshot = read_snapshot(control, "math")
        assert snapshot and snapshot["state"]["procedure"]["request_id"] == "old"

        # A release without the journal still changes the runner's private state on the same mount.
        current.trainer.pipeline.transitions = None
        control.commands.give_recipe_command("math", "stop", {})
        control.commands.give_recipe_command("math", "restart", {})
        control.commands.give_recipe_command("math", "run", {"name": "study", "request_id": "new"})
        control.registry.reload("math")
        assert read_snapshot(control, "math") == snapshot
        submitted = enqueue_command(
            control,
            "math",
            {
                "command": "stop",
                "arguments": {},
                "expected_version": snapshot["version"],
                "expected_recipe_sha256": snapshot["recipe_sha256"],
                "idempotency_key": "stop-old",
            },
        )
        claim = control.queue.take(RECIPE_COMMANDS, "worker", [RECIPE_COMMAND.kind])
        assert claim and claim.id == submitted["command_id"]
        decision = control.commands.apply_recipe_command(claim)
        assert decision.error and decision.version == snapshot["version"] + 1
        restored = read_snapshot(control, "math")
        assert restored and restored["version"] == decision.version
        assert restored["state"]["procedure"]["request_id"] == "new"
        assert restored["state"]["status"] == "waiting"


@pytest.mark.integration
def test_memory_trainer_recovers_a_lost_selection_during_journal_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.control.operations.recipe_snapshot import read_snapshot
    from reef.control.workers.samples import LocalSampleProducers
    from reef.samples.service import SamplesWorker, Selection
    from reef.storage.coordination.work_queue import WorkLeaseLostError
    from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    monkeypatch.setattr(assembly, "SQLiteScenarioStorage", lambda directory, **kwargs: SQLiteScenarioStorage(**kwargs))
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    recipe = {
        **MOUNTED,
        "recipes": {
            "study": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        control.create_scenario("math", recipe=recipe)
        control.commands.give_recipe_command("math", "run", {"name": "study", "request_id": "trial"})
        original = read_snapshot(control, "math")
        current = control.registry.reload("math")
        assert original and not current.store.durable
        pipeline = current.trainer.pipeline

        class LostSelection(Selection):
            def progress(self, records_read: int, samples_created: int) -> None:
                return

            def check_lease(self) -> None:
                if pipeline.decisions.needs_reload:
                    raise WorkLeaseLostError("selection expired")

        producer = LocalSampleProducers(control.registry, control.local_workers)
        with pytest.raises(WorkLeaseLostError, match="selection expired"):
            producer.produce("math", current.trainers[0].component, LostSelection("selection"))
        recovered = control.registry.require("math")
        assert recovered is not current and not recovered.trainer.pipeline.decisions.needs_reload
        recovered.produce_samples()
        assert read_snapshot(control, "math") == original


@pytest.mark.integration
@pytest.mark.parametrize("expire", [False, True])
def test_control_restores_each_concurrent_call_from_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expire: bool
) -> None:
    from tests.support.run_programs import Concurrent

    from reef.control.recipe.interface import CallFinished, TimePassed
    from reef.control.trainers.recipe_calls import RecipeCalls
    from reef.storage.sql.scenario.recipe_journal import read_journal

    if expire:
        monkeypatch.setattr(Concurrent, "deadline", 4070908800.0)
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    recipe = {
        **MOUNTED,
        "recipes": {
            "study": {"protocol": "reef.recipe/v1", "entrypoint": "tests.support.run_programs:Concurrent.run"}
        },
    }
    calls = RecipeCalls()
    options = {"environ": {}, "components": frozenset({"control"})}
    with closing(assembly.build_dispatcher(settings, recipe_calls=calls, **options)) as control:
        control.create_scenario("math", recipe=recipe)
        answer = control.commands.give_recipe_command("math", "run", {"name": "study", "request_id": "trial"})
        state = answer["status"]["procedure"]
        for artifact in ("a0", "a1"):
            args = {
                "kind": "evaluate",
                "request": {"artifact_id": artifact, "harness": {"name": "terminus-2"}},
                "expected_step": state["number"],
                "expected_run_id": state["procedure"]["active_run_id"],
            }
            control.commands.give_recipe_command("math", "step", args)
        first, second = (calls.submitted.get(timeout=5) for _ in range(2))
        assert first.key != second.key
        journal = control.registry.require("math").trainer.pipeline.transitions.journal
        assert len(read_journal(journal.store, "outbox")["calls"]) == 2
        if expire:
            control.registry.require("math").trainer.pipeline.give(TimePassed(4070908800.0))
            assert len(read_journal(journal.store, "outbox")["expired"]) == 2
    resumed = RecipeCalls()
    with closing(assembly.build_dispatcher(settings, recipe_calls=resumed, **options)) as restored:
        # Resolve the same trainer as the background preload before waiting for its calls.
        with restored.registry.lock_for("math"):
            trainer = restored.registry.require("math").trainer
        pipeline = trainer.pipeline
        if expire:
            replayed = [resumed.submitted.get(timeout=5) for _ in range(2)]
            assert [(c.key, c.decision.deadline) for c in replayed] == [(first.key, 0), (second.key, 0)]
            assert pipeline.status()["procedure"]["status"] == "stopped"
            return
        assert [resumed.submitted.get(timeout=5) for _ in range(2)] == [first, second]
        resumed.deliver(second, CallFinished(second.decision.call_id, result={"evaluation_id": "e2"}))
        trainer.data.produce_samples()
        assert list(read_journal(pipeline.transitions.journal.store, "outbox")["calls"]) == [first.decision.call_id]
        resumed.deliver(first, CallFinished(first.decision.call_id, result={"evaluation_id": "e1"}))
        trainer.data.produce_samples()
        assert pipeline.status()["procedure"]["status"] == "waiting"
        assert read_journal(pipeline.transitions.journal.store, "outbox") is None


@pytest.mark.integration
def test_a_stale_selection_after_recipe_reload_cannot_commit_over_the_new_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from reef.control.operations.recipe_snapshot import read_entry, read_snapshot
    from reef.control.workers.samples import LocalSampleProducers
    from reef.core.work.samples import ProducedSamples
    from reef.samples.service import SamplesWorker, Selection

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "研究": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    original = deep_merge(recipe, {"config": {"job_parameters": {"marker": True}}})
    changed = deep_merge(recipe, {"config": {"job_parameters": {"marker": 1}}})
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    before_commit = threading.Event()
    release_commit = threading.Event()
    outcomes: list[ProducedSamples | BaseException] = []

    class DummySelection(Selection):
        def progress(self, records_read: int, samples_created: int) -> None:
            return

    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.create_scenario("math", recipe=original)
        component = current.trainers[0].component
        old_transitions = current.trainer.pipeline.transitions
        assert old_transitions is not None
        original_persist = old_transitions.persist

        def paused_persist(*args: Any, **kwargs: Any) -> Any:
            before_commit.set()
            assert release_commit.wait(10)
            return original_persist(*args, **kwargs)

        old_transitions.persist = paused_persist  # type: ignore[method-assign]
        producer = LocalSampleProducers(control.registry, control.local_workers)
        reloaded_holder: list[Any] = []

        def run_produce() -> None:
            try:
                outcomes.append(producer.produce("math", component, DummySelection("stale-selection")))
            except BaseException as exc:
                outcomes.append(exc)

        def run_reload() -> None:
            try:
                reloaded_holder.append(control.registry.settings.set_recipe("math", changed))
            except BaseException as exc:
                reloaded_holder.append(exc)

        worker = threading.Thread(target=run_produce)
        reload_thread = threading.Thread(target=run_reload)
        worker.start()
        try:
            assert before_commit.wait(10)
            reload_thread.start()
            # Wait until set_recipe swaps the scenario (it then waits for dropped.close() on trainer._lock).
            deadline = time.monotonic() + 10
            while control.registry.get_optional("math") is current:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            release_commit.set()
            worker.join(10)
            if reload_thread.ident is not None:
                reload_thread.join(10)
        assert not worker.is_alive() and not reload_thread.is_alive()
        assert len(reloaded_holder) == 1 and not isinstance(reloaded_holder[0], BaseException)
        reloaded = reloaded_holder[0]
        assert reloaded is not current
        assert outcomes == [ProducedSamples(changed=True, background=False, samples_created=0)]
        expected_digest = reloaded.recipe_sha256
        assert expected_digest is not None
        assert read_entry(control, "math", None, "snapshot") is None
        reply = control.commands.give_recipe_command(
            "math",
            "run",
            {"request_id": "trial", "name": "研究", "expected_recipe_sha256": expected_digest},
        )
        assert reply["status"]["procedure"]["procedure"]["runs"][0]["name"] == "研究"
        snapshot = read_snapshot(control, "math")
        assert snapshot is not None and snapshot["recipe_sha256"] == expected_digest


@pytest.mark.integration
def test_a_reload_waits_for_an_in_flight_procedure_commit_and_reads_its_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from reef.control.operations.recipe_snapshot import read_entry, read_snapshot
    from reef.control.workers.samples import LocalSampleProducers
    from reef.samples.service import SamplesWorker, Selection

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "研究": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    original = deep_merge(recipe, {"config": {"job_parameters": {"marker": True}}})
    changed = deep_merge(recipe, {"config": {"job_parameters": {"marker": 1}}})
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    inside_commit = threading.Event()
    release_commit = threading.Event()
    reload_done = threading.Event()
    reload_result: list[Any] = []
    produce_errors: list[BaseException] = []

    class DummySelection(Selection):
        def progress(self, records_read: int, samples_created: int) -> None:
            return

    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.create_scenario("math", recipe=original)
        component = current.trainers[0].component
        old_transitions = current.trainer.pipeline.transitions
        assert old_transitions is not None
        journal_cls = type(old_transitions.journal)
        original_commit = journal_cls.commit

        def paused_commit(self: Any, **kwargs: Any) -> int:
            if self is old_transitions.journal:
                inside_commit.set()
                assert release_commit.wait(10)
            return original_commit(self, **kwargs)

        monkeypatch.setattr(journal_cls, "commit", paused_commit)
        producer = LocalSampleProducers(control.registry, control.local_workers)

        def run_produce() -> None:
            try:
                producer.produce("math", component, DummySelection("inflight-selection"))
            except BaseException as exc:
                produce_errors.append(exc)

        def run_reload() -> None:
            try:
                reload_result.append(control.registry.settings.set_recipe("math", changed))
            except BaseException as exc:
                reload_result.append(exc)
            finally:
                reload_done.set()

        reload_waiting = threading.Event()
        original_procedure_lock = control.registry.procedure_lock

        def tracked_procedure_lock(scenario: str) -> threading.Lock:
            lock = original_procedure_lock(scenario)
            if scenario == "math" and threading.current_thread() is reload_thread:
                reload_waiting.set()
            return lock

        monkeypatch.setattr(control.registry, "procedure_lock", tracked_procedure_lock)
        producer_thread = threading.Thread(target=run_produce)
        reload_thread = threading.Thread(target=run_reload)
        producer_thread.start()
        try:
            assert inside_commit.wait(10)
            reload_thread.start()
            assert reload_waiting.wait(10)
            assert not reload_done.wait(0.2)
            assert control.registry.get_optional("math") is current
        finally:
            release_commit.set()
            producer_thread.join(10)
            if reload_thread.ident is not None:
                reload_thread.join(10)
        assert not producer_thread.is_alive() and not reload_thread.is_alive()
        assert produce_errors == []
        assert len(reload_result) == 1 and not isinstance(reload_result[0], BaseException)
        reloaded = reload_result[0]
        assert reloaded is not current
        snapshot_before_command = read_entry(control, "math", None, "snapshot")
        assert snapshot_before_command is not None and snapshot_before_command["version"] == 1
        assert reloaded.trainer.pipeline.transitions.version == 1
        reply = control.commands.give_recipe_command(
            "math",
            "run",
            {"request_id": "trial", "name": "研究", "expected_recipe_sha256": reloaded.recipe_sha256},
        )
        assert reply["status"]["procedure"]["procedure"]["runs"][0]["name"] == "研究"
        snapshot_after_command = read_snapshot(control, "math")
        assert snapshot_after_command is not None and snapshot_after_command["version"] == 2


@pytest.mark.integration
def test_a_stale_selection_on_a_deleted_scenario_fails_as_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from reef.control.workers.samples import LocalSampleProducers
    from reef.execution.workers import ItemFailedError
    from reef.samples.service import SamplesWorker, Selection
    from reef.train.service.job_queue import SCENARIO_DELETED_ERROR

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "研究": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    before_commit = threading.Event()
    release_commit = threading.Event()
    outcomes: list[BaseException] = []

    class DummySelection(Selection):
        def progress(self, records_read: int, samples_created: int) -> None:
            return

    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.create_scenario("math", recipe=recipe)
        component = current.trainers[0].component
        old_transitions = current.trainer.pipeline.transitions
        assert old_transitions is not None
        original_persist = old_transitions.persist

        def paused_persist(*args: Any, **kwargs: Any) -> Any:
            before_commit.set()
            assert release_commit.wait(10)
            return original_persist(*args, **kwargs)

        old_transitions.persist = paused_persist  # type: ignore[method-assign]
        producer = LocalSampleProducers(control.registry, control.local_workers)

        def run_produce() -> None:
            try:
                producer.produce("math", component, DummySelection("deleted-selection"))
            except BaseException as exc:
                outcomes.append(exc)

        worker = threading.Thread(target=run_produce)
        dropped = None
        worker.start()
        try:
            assert before_commit.wait(10)
            control.registry.archive_registration("math")
            with control.registry.lock_for("math"):
                dropped = control.registry.remove("math")
        finally:
            release_commit.set()
            worker.join(10)
            if dropped is not None:
                dropped.close()
        assert not worker.is_alive()
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], ItemFailedError) and str(outcomes[0]) == SCENARIO_DELETED_ERROR


@pytest.mark.integration
def test_a_stale_selection_that_stored_samples_wakes_the_replacement_and_reports_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from reef.control.trainers.procedure import StaleProcedureError
    from reef.control.workers.samples import LocalSampleProducers
    from reef.core.work.samples import ProducedSamples
    from reef.samples.service import SamplesWorker, Selection

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "研究": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    original = deep_merge(recipe, {"config": {"job_parameters": {"marker": True}}})
    changed = deep_merge(recipe, {"config": {"job_parameters": {"marker": 1}}})
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    in_produce = threading.Event()
    release_produce = threading.Event()
    outcomes: list[ProducedSamples | BaseException] = []
    reloaded_holder: list[Any] = []
    woken: list[Any] = []

    class DummySelection(Selection):
        def progress(self, records_read: int, samples_created: int) -> None:
            return

    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.create_scenario("math", recipe=original)
        component = current.trainers[0].component
        old_pipeline = current.trainer.pipeline

        def store_then_stale() -> bool:
            old_pipeline.stored_sample_count += 1
            in_produce.set()
            assert release_produce.wait(10)
            raise StaleProcedureError("the scenario instance was replaced before commit")

        monkeypatch.setattr(old_pipeline, "produce", store_then_stale)
        monkeypatch.setattr(control.local_workers, "wake", woken.append)
        producer = LocalSampleProducers(control.registry, control.local_workers)

        def run_produce() -> None:
            try:
                outcomes.append(producer.produce("math", component, DummySelection("stale-with-samples")))
            except BaseException as exc:
                outcomes.append(exc)

        def run_reload() -> None:
            try:
                reloaded_holder.append(control.registry.settings.set_recipe("math", changed))
            except BaseException as exc:
                reloaded_holder.append(exc)

        worker = threading.Thread(target=run_produce)
        reload_thread = threading.Thread(target=run_reload)
        worker.start()
        try:
            assert in_produce.wait(10)
            reload_thread.start()
            deadline = time.monotonic() + 10
            while control.registry.get_optional("math") is current:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            release_produce.set()
            worker.join(10)
            if reload_thread.ident is not None:
                reload_thread.join(10)
        assert not worker.is_alive() and not reload_thread.is_alive()
        assert len(reloaded_holder) == 1 and not isinstance(reloaded_holder[0], BaseException)
        reloaded = reloaded_holder[0]
        assert outcomes == [ProducedSamples(changed=True, background=False, samples_created=1)]
        assert woken == [reloaded]


@pytest.mark.integration
def test_a_stale_selection_counts_samples_stored_in_read_job_end_and_mark_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.control.trainers.procedure import StaleProcedureError
    from reef.samples.service import SamplesWorker

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "研究": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.create_scenario("math", recipe=recipe)
        pipeline = current.trainer.pipeline

        def store_in_job_end(_state: Any) -> None:
            pipeline.stored_sample_count += 1

        def store_then_stale(_served: Any) -> bool:
            pipeline.stored_sample_count += 1
            raise StaleProcedureError("the scenario instance was replaced before commit")

        monkeypatch.setattr(current.trainer.data, "read_job_end", store_in_job_end)
        monkeypatch.setattr(pipeline, "mark_stale", store_then_stale)
        with pytest.raises(StaleProcedureError) as caught:
            current.trainer.data.produce_samples()
        assert caught.value.samples_created == 2
        assert caught.value.judged is False


@pytest.mark.integration
def test_read_job_end_and_commit_replay_samples_are_counted_on_normal_and_stale_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.control.trainers.procedure import StaleProcedureError
    from reef.samples.service import SamplesWorker

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    recipe = {
        **MOUNTED,
        "recipes": {
            "研究": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.directed:Directed.run",
                "config": {"max_steps": 2},
            }
        },
    }
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.create_scenario("math", recipe=recipe)
        pipeline = current.trainer.pipeline

        # Normal path counts samples stored during read_job_end and read_commits.
        def store_in_replay(_new: Any, _jobs: Any) -> None:
            pipeline.stored_sample_count += 1

        def store_in_job_end(_state: Any) -> None:
            pipeline.stored_sample_count += 1

        monkeypatch.setattr(current.trainer.data, "read_commits", store_in_replay)
        monkeypatch.setattr(current.trainer.data, "read_job_end", store_in_job_end)
        produced = current.produce_samples()
        assert produced.changed is True
        assert produced.samples_created == 2

        # A StaleProcedureError during replay preserves samples stored before the error.
        def store_in_replay_then_stale(_new: Any, _jobs: Any) -> None:
            pipeline.stored_sample_count += 1
            raise StaleProcedureError("stale during replay")

        monkeypatch.setattr(current.trainer.data, "read_commits", store_in_replay_then_stale)
        with pytest.raises(StaleProcedureError) as replay_caught:
            current.produce_samples()
        assert replay_caught.value.samples_created == 1
        assert replay_caught.value.judged is False

        # A StaleProcedureError during produce_samples preserves replay samples too.
        def store_then_stale(_served: Any) -> bool:
            pipeline.stored_sample_count += 1
            raise StaleProcedureError("stale after replay")

        monkeypatch.setattr(current.trainer.data, "read_commits", store_in_replay)
        monkeypatch.setattr(pipeline, "mark_stale", store_then_stale)
        with pytest.raises(StaleProcedureError) as after_caught:
            current.produce_samples()
        assert after_caught.value.samples_created == 3
        assert after_caught.value.judged is False
