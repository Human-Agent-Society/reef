"""A scenario's serving config (RFC #1097): control checks and stores it, inference applies it without an activation."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.workers.serving import ServingWorker
from reef.core.work.inference import SERVE_KIND_CONTRACT, ServeArtifactRequest
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.types import InferenceArtifact
from reef.protocol.base import JsonValue
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

CHAT = {"model": "reef", "messages": [{"role": "user", "content": "hello"}]}
HEADERS = {"x-reef-scenario": "math"}


class ScalingRuntime(StubInferenceRuntime):
    """An engine with one engine field, ``min_replicas`` (deployment value 0), and the handler's ``temperature``
    (deployment value 1.0). ``applied`` lists each override that inference applied."""

    def __init__(self) -> None:
        super().__init__()
        self.applied: list[tuple[str, dict[str, JsonValue]]] = []

    def serving_config(self, override: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        unknown = sorted(set(override) - {"min_replicas", "temperature"})
        if unknown:
            raise ValueError(f"unknown serving fields {unknown}")
        replicas = override.get("min_replicas", 0)
        if not isinstance(replicas, int) or isinstance(replicas, bool) or replicas < 0:
            raise ValueError("min_replicas must be a non-negative integer")
        return {"min_replicas": replicas, "temperature": override.get("temperature", 1.0)}

    def apply_serving_config(self, scenario: str, override: Mapping[str, JsonValue]) -> None:
        self.applied.append((scenario, dict(override)))

    def served_model_name(self, scenario: str) -> str:
        return "test-model"


class TemperatureHandler(InferenceHandler):
    """An engine that keeps each body it receives; the scenario's temperature applies when a request has none."""

    def __init__(self) -> None:
        self.received: list[dict] = []

    def request_payload(self, payload, *, serving_config):
        if "temperature" in serving_config and "temperature" not in payload:
            return {**payload, "temperature": serving_config["temperature"]}
        return dict(payload)

    async def inference(self, artifact, path, payload):
        self.received.append(payload)
        return {"choices": [{"message": {"content": "ready"}}]}


@pytest.fixture
def serving(tmp_path):
    runtime = ScalingRuntime()
    handler = TemperatureHandler()
    live = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), runtime)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records")

    def control(coordination=coordination, storage=storage) -> Dispatcher:
        return assemble_dispatcher(
            backends,
            live=live,
            scenario_storage=storage,
            coordination=coordination,
            components=frozenset({"control"}),
            local_artifact_dir=tmp_path / "control",
        ).start()

    worker = ServingWorker(
        live, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    inference = build_inference_app(coordination, storage, FixedEngineClients(handler), tokens=None)
    # Each test stops the worker before it closes control, which closes the coordination store.
    return control, worker, runtime, handler, inference


@pytest.mark.integration
@pytest.mark.parametrize("change", ["settings", "delete", "refused"])
def test_serving_artifacts_follow_control_without_a_new_commit(tmp_path, change):
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def service(role: str, runtime: StubInferenceRuntime) -> Dispatcher:
        return assemble_dispatcher(
            backends,
            live=live_objects(StubTrainingComponent(tmp_path / role / "checkpoints"), runtime),
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=open_coordination(
                "sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None
            ),
            components=frozenset({role}),
            local_artifact_dir=tmp_path / role,
        )

    control = service("control", ScalingRuntime())
    reader = service("data", StubInferenceRuntime() if change == "refused" else ScalingRuntime())
    try:
        assert reader.artifacts.serving_artifacts("missing") is None
        control.lifecycle.create_scenario("math")
        if change == "refused":
            control.settings.set_serving_config("math", {"weights": {"temperature": 0.3}})
        before = reader.artifacts.serving_artifacts("math")
        assert before is not None and before[1] == {}
        if change == "settings":
            control.settings.set_serving_config("math", {"weights": {"temperature": 0.3}})
            assert reader.artifacts.serving_artifacts("math") == (before[0], {"temperature": 0.3})
        elif change == "delete":
            control.lifecycle.delete_scenario("math")
            assert reader.artifacts.serving_artifacts("math") is None
    finally:
        reader.close()
        control.close()


@pytest.mark.integration
def test_a_changed_serving_config_reaches_the_engine_and_each_request_without_an_activation(serving, tmp_path):
    control_of, worker, runtime, handler, inference_app = serving
    control = control_of()

    async def run() -> None:
        async with (
            TestClient(TestServer(create_app(control))) as control_client,
            TestClient(TestServer(inference_app)) as inference_client,
        ):
            assert (await control_client.post("/reef/scenarios", json={"name": "math"})).status == 201
            assert await asyncio.to_thread(worker.run_once)
            assert runtime.applied == [("math", {})] and len(runtime.activated) == 1

            update = {"serving_config": {"weights": {"temperature": 0.3, "min_replicas": 1}}}
            response = await control_client.post("/reef/scenarios/math/update", json=update)
            assert response.status == 200, await response.text()
            changed = await response.json()
            assert changed["serving_config"] == {"weights": {"temperature": 0.3, "min_replicas": 1}}
            assert changed["effective_serving_config"] == {"weights": {"temperature": 0.3, "min_replicas": 1}}

            assert await asyncio.to_thread(worker.run_once)
            assert runtime.applied[-1] == ("math", {"temperature": 0.3, "min_replicas": 1})
            assert len(runtime.activated) == 1
            assert (await inference_client.post("/v1/chat/completions", headers=HEADERS, json=CHAT)).status == 200
            own = {**CHAT, "temperature": 0.9}
            assert (await inference_client.post("/v1/chat/completions", headers=HEADERS, json=own)).status == 200
            assert [body["temperature"] for body in handler.received] == [0.3, 0.9]

            # Null removes a field; the other field stays.
            removal = {"serving_config": {"weights": {"temperature": None}}}
            assert (await control_client.post("/reef/scenarios/math/update", json=removal)).status == 200
            settings = await (await control_client.get("/reef/scenarios/math/settings")).json()
            assert settings["serving_config"] == {"weights": {"min_replicas": 1}}
            assert settings["effective_serving_config"] == {"weights": {"temperature": 1.0, "min_replicas": 1}}
            assert await asyncio.to_thread(worker.run_once)
            assert runtime.applied[-1] == ("math", {"min_replicas": 1})
            assert (await inference_client.post("/v1/chat/completions", headers=HEADERS, json=CHAT)).status == 200
            assert "temperature" not in handler.received[-1]

    try:
        asyncio.run(run())
    finally:
        worker.stop()
        control.close()

    # A restart, which keeps only the scenario files, serves with the stored config again.
    restarted = control_of(memory_coordination(), SQLiteScenarioStorage(tmp_path / "records"))
    try:
        restarted.settings.scenario_settings("math")
        payload = restarted.coordination.serving_requests.current_request("math").payload
        assert payload["serving_config"] == {"min_replicas": 1}
    finally:
        restarted.close()


@pytest.mark.integration
def test_a_refused_serving_config_answers_400_and_stores_nothing(serving):
    control_of, worker = serving[0], serving[1]
    control = control_of()

    async def run() -> None:
        async with TestClient(TestServer(create_app(control))) as client:
            assert (await client.post("/reef/scenarios", json={"name": "math"})).status == 201
            for update in (
                {"weights": {"gpu": "B200"}},
                {"weights": {"min_replicas": -1}},
                {"harness": {"temperature": 0.3}},
                {"weights": "fast"},
            ):
                response = await client.post("/reef/scenarios/math/update", json={"serving_config": update})
                assert response.status == 400, (update, await response.text())
                settings = await (await client.get("/reef/scenarios/math/settings")).json()
                assert settings["serving_config"] == {}, update
                assert settings["effective_serving_config"] == {"weights": {"min_replicas": 0, "temperature": 1.0}}

    try:
        asyncio.run(run())
    finally:
        worker.stop()
        control.close()


@pytest.mark.integration
def test_another_service_reads_the_stored_serving_config_that_control_changed(serving, tmp_path):
    control_of, worker = serving[0], serving[1]
    control = control_of()
    # The data service reads settings with its own dispatcher, which loaded the scenario before the change.
    data = control_of(memory_coordination(), SQLiteScenarioStorage(tmp_path / "records"))
    try:
        control.lifecycle.create_scenario("math")
        assert data.settings.scenario_settings("math")["effective_serving_config"] == {
            "weights": {"min_replicas": 0, "temperature": 1.0}
        }
        control.settings.set_serving_config("math", {"weights": {"min_replicas": 2}})
        settings = data.settings.scenario_settings("math")
        assert settings["serving_config"] == {"weights": {"min_replicas": 2}}
        assert settings["effective_serving_config"] == {"weights": {"min_replicas": 2, "temperature": 1.0}}
    finally:
        worker.stop()
        data.close()
        control.close()


@pytest.mark.integration
def test_an_evaluation_serves_an_artifact_with_the_config_of_the_newest_request_before_it_publishes(
    serving, monkeypatch
):
    control_of, worker, runtime = serving[0], serving[1], serving[2]
    runtime.answers_each_artifact = True
    configs = []
    serve = runtime.serve_artifact

    def serve_artifact(artifact, *, scenario, serving_config):
        configs.append(dict(serving_config))
        return serve(artifact, scenario=scenario, serving_config=serving_config)

    monkeypatch.setattr(runtime, "serve_artifact", serve_artifact)
    control = control_of()
    try:
        control.lifecycle.create_scenario("math")
        control.settings.set_serving_config("math", {"weights": {"min_replicas": 2}})
        routes = control.coordination.served_models
        request = SERVE_KIND_CONTRACT.payload_of(control.coordination.serving_requests.current_request("math")).request
        # No request has published routes, so the published config is still empty.
        assert routes.read_serving_config("math") == {}
        worker.serve_artifact("math", ServeArtifactRequest(request.selection, "weights"), runtime)
        assert configs == [{"min_replicas": 2}]
        # The evaluation does not change the config of what serves the scenario.
        assert runtime.applied == []
    finally:
        worker.stop()
        control.close()


@pytest.mark.property
def test_call_temperature_overrides_are_local_to_one_inference_artifact(tmp_path) -> None:
    local = InferenceArtifact.from_artifact(Artifact.local(tmp_path))
    bare = InferenceArtifact("artifact-1")
    handler = TemperatureHandler()
    assert local.serving_config == bare.serving_config == {}
    for n in range(11):
        temperature = n / 10
        override = InferenceArtifact(bare.artifact_id, serving_config={"temperature": temperature})
        for artifact in (local, override, bare):
            for supplied in ({}, {"temperature": 0.25}):
                payload = {**CHAT, **supplied}
                expected = {"temperature": temperature} if artifact is override else {}
                assert handler.request_payload(payload, serving_config=artifact.serving_config) == {
                    **expected,
                    **payload,
                }
                assert payload == {**CHAT, **supplied}
    for value in (None, ["temperature"], {1: 0.6}):
        with pytest.raises(TypeError, match="serving_config"):
            InferenceArtifact("artifact-1", serving_config=value)


@pytest.mark.integration
def test_refused_stored_serving_config_preserves_live_route_and_blocks_default_fallback(tmp_path) -> None:
    """A stored serving config refused after a runtime change must never fall back to {} and overwrite serving."""
    from reef.core.evaluation.requests import ArtifactEvaluationSettings
    from reef.protocol.base import ReefError

    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def open_db():
        return open_coordination("sqlite", agent_record_dir=str(tmp_path / "records"), record_database_url=None)

    coordination = open_db()
    storage = SQLiteScenarioStorage(tmp_path / "records")
    initial_runtime = ScalingRuntime()
    initial_runtime.answers_each_artifact = True
    live_initial = live_objects(StubTrainingComponent(tmp_path / "checkpoints"), initial_runtime)

    control = assemble_dispatcher(
        backends,
        live=live_initial,
        scenario_storage=storage,
        coordination=coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control-1",
    ).start()
    worker = ServingWorker(
        live_initial, backends, coordination, worker_id="inference", local_artifact_dir=tmp_path / "inference"
    )
    try:
        control.lifecycle.create_scenario("math")
        control.settings.set_serving_config("math", {"weights": {"min_replicas": 2, "temperature": 0.3}})
        assert worker.run_once()
        published_request = coordination.serving_requests.current_request("math")
        assert published_request is not None
        assert published_request.payload["serving_config"] == {"min_replicas": 2, "temperature": 0.3}
        published_routes = coordination.served_models.read_scenario("math")
        assert published_routes
    finally:
        worker.stop()
        control.close()

    # Restart control with a stricter runtime that refuses the stored serving_config fields.
    strict_runtime = StubInferenceRuntime()
    strict_runtime.answers_each_artifact = True
    restarted_coordination = open_db()
    restarted = assemble_dispatcher(
        backends,
        live=live_objects(StubTrainingComponent(tmp_path / "checkpoints"), strict_runtime),
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=restarted_coordination,
        components=frozenset({"control"}),
        local_artifact_dir=tmp_path / "control-2",
    ).start()
    try:
        scenario = restarted.artifacts.registry.require("math")
        assert scenario.serving_config_refusal is not None
        assert restarted.lifecycle.publisher is not None
        assert restarted.lifecycle.publisher.desired("math") is None
        restarted.lifecycle.publisher.publish(scenario)
        # The existing serving request and live route stay intact; no {} request was queued.
        current_request = restarted_coordination.serving_requests.current_request("math")
        assert current_request is not None and current_request.id == published_request.id
        assert restarted_coordination.served_models.read_scenario("math") == published_routes

        with pytest.raises(ValueError, match="stored serving config is refused"):
            restarted.serving.redeploy("math")

        active_artifact = scenario.serving_artifact_id()
        with pytest.raises(ValueError, match="stored serving config is refused"):
            restarted.serving.set_served("math", {active_artifact: 100})

        from reef.control.api.app import assemble_evaluations

        eval_settings = ArtifactEvaluationSettings(harness={"name": "claude-code"})
        with pytest.raises(ReefError, match="stored serving config is refused"):
            assemble_evaluations(restarted).admission.checked(scenario, None, eval_settings)

        # Updating to a valid config clears the refusal and publishes the new request.
        restarted.settings.set_serving_config("math", {"weights": {"min_replicas": None, "temperature": None}})
        assert scenario.serving_config_refusal is None
        updated_request = restarted_coordination.serving_requests.current_request("math")
        assert updated_request is not None and updated_request.id != published_request.id
        assert updated_request.payload["serving_config"] == {}
    finally:
        restarted.close()
