"""The dispatcher, the recipe registry and the service close the training component and runtime they own."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp import web
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent

from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects
from reef.deploy.server import startup as assembly
from reef.deploy.server.startup_recipes import deployment_objects
from reef.inference.registry import RuntimeFactory, RuntimeRegistry
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class OwnedComponent(StubTrainingComponent):
    """A component that several training scenarios share, which records its close."""

    def __init__(self, events: list[str]) -> None:
        super().__init__(shares_scenarios=True)
        self.events = events

    def close(self) -> None:
        self.events.append("close component")


class OwnedRuntime(StubInferenceRuntime):
    """A runtime that several training scenarios share, each served its own weights, which records its shutdown."""

    def __init__(self, events: list[str]) -> None:
        super().__init__(shared_by_training_scenarios=True)
        self.events = events

    def shutdown(self) -> None:
        self.events.append("shutdown runtime")


def owned_pair(events: list[str]) -> tuple[OwnedComponent, OwnedRuntime]:
    return OwnedComponent(events), OwnedRuntime(events)


def dispatcher_for(recipe: Recipe, live: LiveObjects, tmp_path) -> Dispatcher:
    """Exercise dispatcher ownership without the inference worker's separate runtime lifecycle."""
    initial = tmp_path / "initial"
    initial.mkdir()
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        components=frozenset({"control", "training"}),
        recipes=FixedRecipe(recipe),
    ).start()


def test_dispatcher_closes_the_component_and_runtime_after_all_scenarios_but_not_on_reload(tmp_path):
    events: list[str] = []
    component, runtime = owned_pair(events)
    dispatcher = dispatcher_for(
        Recipe(),
        LiveObjects(runtime=runtime, training=component),
        tmp_path,
    )
    dispatcher.lifecycle.registry.get_or_create("math")
    dispatcher.lifecycle.registry.get_or_create("code")
    dispatcher.lifecycle.registry.reload("math")
    assert events == []

    def track_close(scenario):
        original = scenario.close

        def close():
            events.append(scenario.name)
            original()

        scenario.close = close

    track_close(dispatcher.lifecycle.registry.get_or_create("math"))
    track_close(dispatcher.lifecycle.registry.get_or_create("code"))
    dispatcher.close()
    dispatcher.close()
    # The training worker owns the component and closes it when the dispatcher stops its workers, before the
    # scenarios close; the scenarios submit jobs only to the jobs queue. The runtime closes after all scenarios.
    assert events == ["close component", "math", "code", "shutdown runtime"]
    assert runtime.inference_admission_status["open"] is False


def test_dispatcher_releases_the_runtime_when_scenario_teardown_fails(tmp_path):
    events: list[str] = []
    component, runtime = owned_pair(events)
    dispatcher = dispatcher_for(
        Recipe(),
        LiveObjects(runtime=runtime, training=component),
        tmp_path,
    )
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    original_close = scenario.close

    def failed_close():
        original_close()
        raise RuntimeError("scenario teardown failed")

    scenario.close = failed_close
    with pytest.raises(RuntimeError, match="scenario teardown failed"):
        dispatcher.close()
    assert events == ["close component", "shutdown runtime"]
    dispatcher.close()
    assert events == ["close component", "shutdown runtime"]


def test_a_deployment_takes_its_configured_runtime_and_refuses_a_training_component(monkeypatch):
    events: list[str] = []
    runtimes: list[OwnedRuntime] = []

    class RuntimeBuilder(RuntimeFactory):
        kind = "injected"

        def __call__(self, config, model_path, recipe_config, environ):
            runtimes.append(OwnedRuntime(events))
            return runtimes[-1]

    class ComponentBuilder(RuntimeFactory):
        kind = "component"

        def __call__(self, config, model_path, recipe_config, environ):
            return OwnedComponent(events)

    from reef.deploy.server import startup_recipes

    registry = RuntimeRegistry({"injected": RuntimeBuilder(), "component": ComponentBuilder()})
    monkeypatch.setattr(startup_recipes, "RuntimeRegistry", lambda: registry)

    def settings(runtime_type):
        return service_config_from_mapping(
            {"reef": {"runtime": {"type": runtime_type}, "upstream_model": "test-model"}}
        )

    live = deployment_objects(settings("injected"), {}, runs_training=False)
    assert live.runtime == runtimes[0]
    assert events == []
    # The deployment's runtime never trains; training.backend selects the training component.
    with pytest.raises(TypeError, match=r"training\.backend selects training"):
        deployment_objects(settings("component"), {}, runs_training=False)
    assert events == []


def test_service_app_cleanup_closes_its_owned_runtime_once(monkeypatch, tmp_path):
    events: list[str] = []
    component, runtime = owned_pair(events)
    monkeypatch.setattr(
        assembly,
        "deployment_objects",
        lambda *args, **kwargs: LiveObjects(runtime=runtime, training=component),
    )
    monkeypatch.setattr(
        GitLFSArtifactBackend, "from_config", lambda *args, **kwargs: InMemoryRepositoryBackend.factory()
    )

    async def run():
        app = assembly.build_app(ServiceSettings(agent_record_dir=str(tmp_path)))
        runner = web.AppRunner(app)
        await runner.setup()
        await runner.cleanup()
        await runner.cleanup()

    asyncio.run(run())
    assert events == ["close component", "shutdown runtime"]


def test_failed_service_assembly_releases_its_runtime(monkeypatch, tmp_path):
    events: list[str] = []
    component, runtime = owned_pair(events)
    monkeypatch.setattr(
        assembly,
        "deployment_objects",
        lambda *args, **kwargs: LiveObjects(runtime=runtime, training=component),
    )
    monkeypatch.setattr(
        GitLFSArtifactBackend, "from_config", lambda *args, **kwargs: InMemoryRepositoryBackend.factory()
    )
    with pytest.raises(ValueError, match="training must be an object"):
        assembly.build_dispatcher(ServiceSettings(agent_record_dir=str(tmp_path), training_settings="invalid"))
    assert events == ["close component", "shutdown runtime"]
