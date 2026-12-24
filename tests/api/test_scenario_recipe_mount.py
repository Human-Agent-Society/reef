"""A scenario mounts its own recipe over HTTP (RFC #1861): the deployment's assembly loads it, control checks it, and
every service runs it after a reload. A scenario without a mount runs the record-only recipe."""

from __future__ import annotations

import asyncio
import sys
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.activation_rule_plugin import AcceptsOnlyRule
from tests.support.artifact_evaluations import ArtifactRuntime
from tests.support.harness_recipes import evolution_config
from tests.support.polling import async_wait_until
from tests.support.recipe_files import SFT_MOUNT, WEIGHT_TRAINING_RECIPE
from tests.support.recipe_sources import tar_gz
from tests.support.training_deployment import LocalServingFactory

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api.app import get_dispatcher
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.sources import source_digest
from reef.core.http.auth import evaluation_token_for
from reef.core.values import deep_merge
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server import startup as assembly
from reef.evaluation.activation import AlwaysActivate
from reef.harness.adapters import get_adapter
from reef.train.jobs.sft import SFTJobData
from reef.train.tinker_backend.objectives import TinkerAlgorithm

MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"
TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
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
SAO_RECIPE = Path(__file__).parents[1] / "control" / "recipe" / "data" / "sao.recipe.yaml"


class TinkerOnlyAlgorithm(TinkerAlgorithm):
    """An algorithm with a class for Tinker only."""

    name = "tinker-only"
    loss_fn = "importance_sampling"

    def inputs(self, rows: Any, advantages: Any, base_logprobs: Any) -> Any:
        return {}


@dataclass(frozen=True, kw_only=True)
class TinkerOnlyRecipe(WeightTrainingRecipe):
    """A weight recipe on an algorithm that a Slime backend cannot run."""

    algorithm = TinkerOnlyAlgorithm


@dataclass(frozen=True, kw_only=True)
class SilentEvaluationRecipe(WeightTrainingRecipe):
    """A weight recipe whose evaluation is a rule that can never activate a version."""

    evaluation = AcceptsOnlyRule


class ManualOnlyJobData(SFTJobData):
    """SFT job data that implements only the ``manual`` training mode."""

    supported_training_modes = frozenset({"manual"})


#: A recipe whose activation rule can never activate a version.
SILENT = {**MOUNTED, "activation": {"module": "tests.support.activation_rule_plugin:AcceptsOnlyRule"}}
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
            assert stored["implementation"] == WEIGHT_TRAINING_RECIPE and stored["activation"] == {"module": "never"}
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
            # It keeps the rule of the recipe as its own.
            assert settings["activation"] == settings["effective_activation"] == {"module": "never", "config": {}}

            # Only the service token mounts a recipe: an evaluation token does not open the route.
            evaluation = {"Authorization": f"Bearer {evaluation_token_for((TOKEN,))}"}
            response = await client.post("/reef/scenarios/math/update", headers=evaluation, json={"recipe": MOUNTED})
            assert response.status == 401
            assert get_dispatcher(app).storage.read_settings("math").recipe is None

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

            # A recipe that does not implement its own mode does not mount.
            refused = deep_merge(MANUAL_ONLY, {"config": {"training_mode": "auto"}})
            response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": refused})
            assert response.status == 400
            assert "does not implement training_mode='auto'" in await response.text()
            assert (await settings_of(client, "math"))["recipe"] == MANUAL_ONLY

    asyncio.run(run())


#: The recipes that control's checks refuse before it stores anything, each with words of its refusal.
CHECKED_REFUSALS: tuple[tuple[dict[str, Any], str], ...] = (
    # Named recipes and their run policy were removed: a mount that still names them is refused.
    ({"implementation": WEIGHT_TRAINING_RECIPE, "recipes": {}}, "takes the keys"),
    ({"implementation": "no_such_package.recipe:Recipe"}, "cannot import"),
    ({"implementation": WEIGHT_TRAINING_RECIPE, "config": {"no_such_field": 1}}, "no_such_field"),
    (
        {"implementation": HARNESS, "config": evolution_config()},
        "trains the harness component, which the deployment does not declare",
    ),
    ({"implementation": "reef.control.recipe.composite:CompositeRecipe"}, "'components'"),
    (
        {"implementation": f"{__name__}:TinkerOnlyRecipe", "jobs": {"job_samples": 1}},
        "cannot train on the stub training backend",
    ),
    (SILENT, "AcceptsOnlyRule activates no version after its evaluation: it reads scores"),
    (
        {"implementation": f"{__name__}:SilentEvaluationRecipe", "jobs": {"job_samples": 1}},
        "AcceptsOnlyRule activates no version after its evaluation",
    ),
)
#: The trainers check the stages' config when the scenario loads again: the load fails, and the old setting stays.
NO_JOB_SIZE = (dict(SFT_MOUNT), "job_samples")


@pytest.mark.unit
def test_a_refused_recipe_creates_no_scenario_and_changes_no_mount(tmp_path: Path) -> None:
    app = assembly.build_app(deployment(tmp_path), environ={})
    dispatcher = get_dispatcher(app)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            for recipe, message in CHECKED_REFUSALS:
                refused = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": recipe})
                assert (refused.status, message in await refused.text()) == (400, True), recipe
                assert not dispatcher.scenarios.has("math")

            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "math", "recipe": MOUNTED})
            assert created.status == 201, await created.text()
            stored = (await created.json())["recipe"]
            loaded = dispatcher.lifecycle.registry.require("math")
            for recipe, message in (*CHECKED_REFUSALS, NO_JOB_SIZE):
                response = await client.post("/reef/scenarios/math/update", headers=AUTH, json={"recipe": recipe})
                assert (response.status, message in await response.text()) == (400, True), recipe
                assert dispatcher.storage.read_settings("math").recipe == stored
                assert loaded.recipe_setting == stored
                assert dispatcher.lifecycle.registry.require("math") is loaded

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


@pytest.mark.unit
def test_the_reviewed_parts_join_the_rule_of_each_scenario_that_trains_the_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a deployment that trains weights and a harness, a scenario without a recipe trains both on request."""
    settings = replace(
        harness_deployment(tmp_path, monkeypatch, weights=True),
        harness_settings={"adapter": "native", "state_dir": str(tmp_path / "state")},
    )
    always = {"module": "always", "config": {}}
    unknown = {"module": "always", "config": {"review_kinds": ["plugin"]}}

    async def run() -> None:
        async with TestClient(TestServer(assembly.build_app(settings, environ={}))) as client:

            async def create(name: str, **fields: Any) -> tuple[int, str]:
                response = await client.post("/reef/scenarios", headers=AUTH, json={"name": name, **fields})
                return response.status, await response.text()

            assert (await create("plain"))[0] == 201
            assert (await create("weights", recipe={**MOUNTED, "activation": always}))[0] == 201
            reviewed = {"module": "always", "config": {"review_kinds": ["native_loop"]}}
            assert (await settings_of(client, "plain"))["effective_activation"] == reviewed
            assert (await settings_of(client, "weights"))["effective_activation"] == always

            status, answer = await create("other", activation=unknown)
            assert status == 400 and "names plugin, not a part of the native tree: " in answer
            update = await client.post("/reef/scenarios/plain/update", headers=AUTH, json={"activation": unknown})
            answer = await update.text()
            assert update.status == 400 and "names plugin, not a part of the native tree: " in answer
            assert (await settings_of(client, "plain"))["activation"] is None

    asyncio.run(run())


@pytest.mark.unit
def test_a_scenario_without_its_harness_recipe_still_holds_the_parts_that_the_recipe_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A harness recipe adds the reviewed parts of its adapter to ``always``: the stored rule names them."""
    reviewed = [name for name, part in get_adapter("native").layout.parts.items() if part.review]
    settings = replace(
        harness_deployment(tmp_path, monkeypatch),
        harness_settings={"adapter": "native", "state_dir": str(tmp_path / "state")},
    )
    with closing(assembly.build_dispatcher(settings, environ={})) as dispatcher:
        recipe = {"implementation": HARNESS, "config": evolution_config()}
        held = dispatcher.lifecycle.create_scenario("agents", recipe=recipe)[0].activation_rule
        assert isinstance(held, AlwaysActivate) and reviewed and held.review_kinds == frozenset(reviewed)
        dispatcher.settings.set_recipe("agents", None)
        kept = dispatcher.lifecycle.registry.require("agents").activation_rule
        assert isinstance(kept, AlwaysActivate) and kept.review_kinds == held.review_kinds


@pytest.mark.unit
def test_a_recipe_that_sets_the_multimodal_gateway_does_not_mount_and_a_stored_one_still_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gateway is the deployment's (``harness.multimodal``). A scenario whose recipe an earlier Reef stored with
    the key loads and serves its harness. Its training request waits, with the error that names the setting in the
    training status, until a mount without the key."""
    settings = harness_deployment(tmp_path, monkeypatch)
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    method = {"module": "reefine", "config": {"trial_timeout_s": 30}}
    (tmp_path / "seed").mkdir()
    (tmp_path / "seed" / "rules.md").write_text("Answer briefly.\n")
    config = {**evolution_config(method=method, seed=str(tmp_path / "seed")), "training_mode": "manual"}
    current = {"implementation": HARNESS, "config": config}
    former = deep_merge(current, {"config": {"evolution": {"method": {"config": {"multimodal": {"preset": "x"}}}}}})
    message = "set harness.multimodal in the deployment file"
    with closing(assembly.build_dispatcher(settings, environ={})) as dispatcher:
        dispatcher.lifecycle.create_scenario("agents", recipe=current)
        with pytest.raises(ValueError, match=message):
            dispatcher.settings.set_recipe("agents", former)
        assert dispatcher.storage.read_settings("agents").recipe == current
        dispatcher.storage.write_settings("agents", replace(dispatcher.storage.read_settings("agents"), recipe=former))

    app = assembly.build_app(settings, environ={})
    dispatcher = get_dispatcher(app)
    headers = {**AUTH, "x-reef-scenario": "agents"}

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            assert dispatcher.lifecycle.registry.get_or_create("agents") is not None
            assert dispatcher.lifecycle.registry.preload_errors == {}
            pulled = await client.get("/reef/harness?adapter=pi", headers=headers)
            assert pulled.status == 200, await pulled.text()
            body = {"text": "run the tests first", "session": "", "artifact_id": ""}
            asked = await client.post("/reef/train", headers=headers, json=body)
            assert asked.status == 200, await asked.text()
            await async_wait_until(lambda: message in str(dispatcher.training_status.build()["error"]))
            assert dispatcher.lifecycle.registry.require("agents").training_requests.queued()
            # A mount without the key repairs the scenario, and the request runs.
            repaired = await client.post("/reef/scenarios/agents/update", headers=AUTH, json={"recipe": current})
            assert repaired.status == 200, await repaired.text()
            await async_wait_until(
                lambda: not dispatcher.lifecycle.registry.require("agents").training_requests.queued()
            )

    asyncio.run(run())


def composite_section(**evolution: Any) -> dict[str, Any]:
    """The ``config`` of a composite of an SFT recipe of the weights and a harness recipe that runs ``IdleMethod``
    with ``evolution``."""
    return {
        "components": {
            "weights": {
                "implementation": WEIGHT_TRAINING_RECIPE,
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
        assert dispatcher.lifecycle.registry.get_or_create("agents") is not None
        dispatcher.settings.set_recipe("agents", mounted)
        harness = dispatcher.lifecycle.registry.require("agents").trainer_for("harness")
        job_parameters = harness.pipeline.classic_recipe.jobs.context.job_parameters
        assert job_parameters["trajectory"]["harness"]["limits"]["max_steps"] == 5
        # A composite of a component that the deployment does not declare does not mount.
        other = {"implementation": "reef.control.recipe.composite:CompositeRecipe", "config": composite_section()}
        other["config"]["components"]["tools"] = {"implementation": "recipe"}
        with pytest.raises(ValueError, match="'tools', which the deployment does not declare"):
            dispatcher.settings.check_recipe("agents", other)


@pytest.mark.unit
@pytest.mark.parametrize(
    "section",
    [
        pytest.param({**MOUNTED, "report": "reef.plugins.samples:TeacherContextReport"}, id="sft"),
        pytest.param(yaml.safe_load(SAO_RECIPE.read_text())["recipe"], id="sao"),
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
        control.lifecycle.create_scenario("math")
        before = data.settings.scenario_settings("math")
        assert before["recipe"] is None and before["job_parameters"] == {"trajectory": {}, "task": {}}

        control.settings.set_recipe("math", MOUNTED)
        # The data service loads the scenario again when it reads it: control mounted the recipe without a commit.
        after = data.settings.scenario_settings("math")
        assert after["recipe"] == control.storage.read_settings("math").recipe
        assert after["job_parameters"]["trajectory"]["marker"] == "mounted"
        assert after["effective_activation"] == {"module": "never", "config": {}}
        assert after["training_mode"] == "manual"
        with data.lifecycle.access.locked("math") as current:
            assert current.recipe_setting == after["recipe"]
            assert current.trainer.pipeline.context.training_mode == "manual"

        # A mount in another mode reaches the other process at its next read.
        control.settings.set_recipe("math", deep_merge(MOUNTED, {"config": {"training_mode": "auto"}}))
        assert data.settings.scenario_settings("math")["training_mode"] == "auto"
    finally:
        data.close()
        control.close()


@pytest.mark.unit
def test_a_restart_runs_the_recipes_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    dispatcher = assembly.build_dispatcher(settings, environ={})
    try:
        dispatcher.lifecycle.create_scenario("math", recipe=MANUAL_ONLY)
        assert dispatcher.lifecycle.registry.reload("math").trainer.pipeline.context.training_mode == "manual"
        assert dispatcher.settings.scenario_settings("math")["training_mode"] == "manual"
    finally:
        dispatcher.close()
    restarted = assembly.build_dispatcher(settings, environ={})
    try:
        assert restarted.settings.scenario_settings("math")["training_mode"] == "manual"
        with restarted.lifecycle.access.locked("math") as current:
            assert current.trainer.pipeline.context.training_mode == "manual"
    finally:
        restarted.close()


@pytest.mark.unit
def test_a_stored_rule_that_never_activates_loads_and_serves_with_one_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = deployment(tmp_path)
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)
    # An engine that answers each call, in place of the stand-in that has none.
    monkeypatch.setattr(LocalServingFactory, "__call__", lambda *arguments: ArtifactRuntime())
    before = assembly.build_dispatcher(settings, environ={})
    try:
        # A Reef without the check stored this recipe. Below the HTTP route, creation does not check a mount.
        before.lifecycle.create_scenario("math", recipe=SILENT)
        served = before.settings.scenario_settings("math")["served"]
    finally:
        before.close()

    async def run(app: web.Application) -> None:
        async with TestClient(TestServer(app)) as client:
            loaded = await settings_of(client, "math")
            assert loaded["recipe"]["activation"] == SILENT["activation"]
            assert loaded["served"] == served and served["weights"]
            # The serving worker starts the model again after the load.
            for _ in range(200):
                status = await (await client.get("/reef/scenarios/math/inference/status", headers=AUTH)).json()
                if status["state"] == "ready":
                    break
                await asyncio.sleep(0.05)
            else:
                pytest.fail(f"the model did not start: {status}")
            response = await client.post(
                "/v1/chat/completions",
                headers={**AUTH, "x-reef-scenario": "math"},
                json={"model": "active", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status == 200, await response.text()
            # A new activation setting that selects the rule is refused; one that replaces it is stored.
            url = "/reef/scenarios/math/update"
            assert (await client.post(url, headers=AUTH, json={"activation": {"module": "always"}})).status == 200
            refused = await client.post(url, headers=AUTH, json={"activation": None})
            assert refused.status == 400 and "activates no version after its evaluation" in await refused.text()
            assert (await settings_of(client, "math"))["activation"] == {"module": "always", "config": {}}

    caplog.clear()
    # build_app loads the scenarios in a thread of its own, so the capture starts before it.
    with caplog.at_level("WARNING", logger="reef.control.scenario.registry"):
        asyncio.run(run(assembly.build_app(settings, environ={})))
    warnings = [
        record.getMessage() for record in caplog.records if "activation rule is refused" in record.getMessage()
    ]
    assert len(warnings) == 1 and "AcceptsOnlyRule activates no version after its evaluation" in warnings[0]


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
    # One setting names the store: control puts the source there, and the recipe host reads it.
    store = {"module": "directory", "config": {"path": str(tmp_path / "sources")}}
    settings = replace(deployment(tmp_path), recipe_host="subprocess", recipe_sources=store)
    app = assembly.build_app(settings, environ={})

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


@pytest.mark.integration
def test_read_job_end_and_commit_replay_samples_are_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.samples.service.worker import SamplesWorker

    monkeypatch.setattr(SamplesWorker, "start", lambda self: None)
    recipe = dict(MOUNTED)
    settings = deployment(tmp_path, backend="tests.support.training_deployment:FactsDeployment")
    with closing(assembly.build_dispatcher(settings, environ={}, components=frozenset({"control"}))) as control:
        current, _ = control.lifecycle.create_scenario("math", recipe=recipe)
        pipeline = current.trainer.pipeline

        # A step counts the samples stored during read_job_end and read_commits.
        def store_in_replay(_new: Any, _jobs: Any) -> None:
            pipeline.stored_sample_count += 1

        def store_in_job_end(_state: Any) -> None:
            pipeline.stored_sample_count += 1

        monkeypatch.setattr(current.trainer.data, "read_commits", store_in_replay)
        monkeypatch.setattr(current.trainer.data, "read_job_end", store_in_job_end)
        produced = current.produce_samples()
        assert produced.changed is True
        assert produced.samples_created == 2
