from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import ClientPayloadError, web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.inference import wait_for_inference
from tests.support.runtime_stubs import StubInferenceRuntime, live_objects

from reef.artifact.artifact import Artifact, ArtifactError, ArtifactPublicationError
from reef.artifact.backend import DefaultStart
from reef.artifact.components import ComponentSpec, ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.control.api.app import create_app
from reef.control.api.request_handling import RequestHandling
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.live_objects import LiveObjects
from reef.core.http.wire import ROLLOUT_HEADER
from reef.core.work.samples import SAMPLES_QUEUE
from reef.harness.adapters import get_adapter
from reef.harness.sync import HARNESS_COMPONENT, HarnessFiles
from reef.inference.contracts import InferenceHandler
from reef.inference.http import HttpInferenceHandler
from reef.inference.types import InferenceArtifact, InferenceStream, RuntimeLoadMismatchError
from reef.protocol.base import ReefError
from reef.protocol.records import RequestType
from reef.samples.base import NoSamples
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.types.results import TrainingCommit

#: The longest wait for a part of a proxied stream. It only ends a test that would hang: the order in which the
#: upstream writes and the test reads proves when the proxy forwards. On a busy machine one frame can take more
#: than two seconds.
STREAM_WAIT_SECONDS = 10.0


class ContractInferenceHandler(InferenceHandler):
    def __init__(self, handler) -> None:
        self._handler = handler

    async def inference(self, artifact, path, payload):
        return await self._handler(artifact, path, payload)


class WeightRecipe(Recipe):
    """A recipe whose scenarios serve weights (the core ``recipe`` implementation serves none)."""

    def build_components(self, scenario: str) -> ScenarioComponents:
        return ScenarioComponents({"weights": ComponentSpec(kind="model")})

    def default_start(self) -> DefaultStart:
        return DefaultStart(files={"model.txt": "base"})


class ServedRecipeSamples(NoSamples):
    """A samples class that only the recipe of one test names, so the test can tell whose stages a trainer
    runs."""


class RegisterFailingBackend(InMemoryRepositoryBackend):
    """A repository whose scenario registration always fails."""

    def register(self, root, *, metadata):
        raise ArtifactError("cannot register math")


#: The model name under which the stub engine serves every scenario.
SERVED_MODEL = "stub-model"


def serving_runtime(*, inference_timeout_s: float = 300.0) -> StubInferenceRuntime:
    """A stub runtime whose engine has a URL and a model name, so inference can publish a ``served_models`` row for it."""
    return StubInferenceRuntime(model_path=SERVED_MODEL, inference_timeout_s=inference_timeout_s)


def weight_dispatcher(tmp_path, *, training: bool = False):
    """A dispatcher of weight scenarios that a stub runtime serves; ``training`` gives them a training component.
    The commit history is durable, so a commit's activation queues a serving request."""
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(runtime=serving_runtime()) if training else LiveObjects(runtime=serving_runtime()),
        local_artifact_dir=tmp_path / "local",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(WeightRecipe()),
    ).start()


def serving_client(dispatcher, backend=None, **options) -> TestClient:
    """A test client of ``dispatcher``'s app; ``backend`` is an async inference function, when given."""
    if backend is not None:
        options["inference_handler"] = ContractInferenceHandler(backend)
    return TestClient(TestServer(create_app(dispatcher, **options)))


def serving_dispatcher(tmp_path, *, inference_timeout_s: float = 300.0) -> Dispatcher:
    """A dispatcher of the record-only recipe whose runtime serves the created scenario "chat"; a /v1 call answers
    only for a scenario that exists. A commit's activation queues a serving request."""
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(runtime=serving_runtime(inference_timeout_s=inference_timeout_s)),
        local_artifact_dir=tmp_path / "local",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
    ).start()
    dispatcher.lifecycle.registry.get_or_create("chat")
    return dispatcher


@asynccontextmanager
async def proxied_client(tmp_path, path: str, upstream) -> AsyncIterator[tuple[TestClient, Dispatcher]]:
    """A client of a Reef app whose HTTP inference handler forwards to the ``upstream`` route at ``path``; the
    scenario "chat" serves the committed version ``v1``, so its records name that snapshot."""
    upstream_app = web.Application()
    upstream_app.router.add_post(path, upstream)
    async with TestServer(upstream_app) as upstream_server:
        with serving_dispatcher(tmp_path) as dispatcher:
            commit_saved_version(dispatcher, "chat", "v1", tmp_path)
            backend = HttpInferenceHandler(str(upstream_server.make_url("")).rstrip("/"))
            async with serving_client(dispatcher, inference_handler=backend) as client:
                await wait_for_inference(client, "chat")
                yield client, dispatcher


@pytest.mark.unit
def test_service_rejects_missing_scenario_and_inference_accept(dispatcher_stack) -> None:
    service = RequestHandling(
        dispatcher_stack.enter_context(
            assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
        )
    )

    with pytest.raises(ReefError, match="x-reef-scenario"):
        service.accept({}, {"score": 1.0}, request_type=RequestType.REPORT)
    with pytest.raises(ValueError, match=r"inference requests must use infer\(\)"):
        service.accept(
            {"x-reef-scenario": "math"},
            {"model": "reef"},
            request_type=RequestType.INFERENCE,
        )


@pytest.mark.unit
def test_service_has_no_control_route_and_provider_native_generation_stays_behind_inference_backend() -> None:
    with closing(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ) as dispatcher:
        routes = {route.resource.canonical for route in create_app(dispatcher).router.routes()}

    assert {"/v1/chat/completions", "/v1/responses", "/v1/messages"} <= routes
    assert "/generate" not in routes
    assert "/reef/control" not in routes


@pytest.mark.unit
def test_dispatcher_isolates_agent_record_and_trainer_state_by_scenario(dispatcher_stack) -> None:
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    )
    service = RequestHandling(dispatcher)

    math = service.accept(
        {"x-reef-scenario": "math"},
        {"score": 1.0},
        request_type=RequestType.REPORT,
        agent_record_id="math-report",
    )
    code = service.accept(
        {"x-reef-scenario": "code"},
        {"score": 0.5},
        request_type=RequestType.REPORT,
        agent_record_id="code-report",
    )

    assert math.scenario == "math" and math.request_type is RequestType.REPORT
    assert code.scenario == "code" and code.request_type is RequestType.REPORT
    assert [r.agent_record_id for r in dispatcher.lifecycle.registry.get_or_create("math").records.replay("math")] == [
        "math-report"
    ]
    assert [r.agent_record_id for r in dispatcher.lifecycle.registry.get_or_create("code").records.replay("code")] == [
        "code-report"
    ]
    assert dispatcher.lifecycle.registry.get_or_create("math").records.count("code") == 0
    assert dispatcher.lifecycle.registry.get_or_create("code").records.count("math") == 0
    assert (
        dispatcher.lifecycle.registry.get_or_create("math").repository.current_artifact.revision
        != dispatcher.lifecycle.registry.get_or_create("code").repository.current_artifact.revision
    )


@pytest.mark.unit
def test_a_release_header_on_a_report_neither_selects_nor_binds_the_scenarios_start(
    dispatcher_stack, tmp_path
) -> None:
    """A report creates its scenario from the recipe's default start; ``x-reef-release-id`` on a request names no
    snapshot to start from, so any value is accepted."""
    backend = InMemoryRepositoryBackend.factory()
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend, scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
        ).start()
    )
    service = RequestHandling(dispatcher)
    headers = {"x-reef-scenario": "math", "x-reef-release-id": "another-scenarios-release"}

    service.accept(headers, {"score": 1.0}, request_type=RequestType.REPORT)
    service.accept({**headers, "x-reef-release-id": "other"}, {"score": 2.0}, request_type=RequestType.REPORT)

    root = dispatcher.lifecycle.registry.get_or_create("math").repository.start_artifact
    assert root.parent_revision is None and backend("math").current() == root


@pytest.mark.unit
def test_the_dispatcher_builds_a_scenarios_trainers_from_the_served_recipe(tmp_path) -> None:
    stages = PipelineSettings.from_setting(None, spec=PipelineSpec(samples=ServedRecipeSamples), environ={})
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            recipes=FixedRecipe(Recipe(name="tttd", pipeline_stages=stages)),
        ).start()
    ) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("discovery")

        # The scenario's one trainer runs the stages that the served recipe names.
        [component_trainer] = scenario.trainers
        assert type(component_trainer.trainer.pipeline.classic_recipe.samples) is ServedRecipeSamples


@pytest.mark.unit
def test_report_first_request_registers_the_scenarios_root_snapshot(dispatcher_stack, tmp_path) -> None:
    backend = InMemoryRepositoryBackend.factory()
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend, scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
        ).start()
    )

    RequestHandling(dispatcher).accept(
        {"x-reef-scenario": "math"},
        {"score": 1.0},
        request_type=RequestType.REPORT,
    )

    assert backend("math").current() == dispatcher.lifecycle.registry.get_or_create("math").repository.current_artifact


@pytest.mark.unit
def test_new_dispatcher_recovers_scenario_metadata_from_repository(dispatcher_stack, tmp_path) -> None:
    backend = InMemoryRepositoryBackend.factory()

    first = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend, scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
        ).start()
    )
    created = first.lifecycle.registry.get_or_create("math")
    second = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend, scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
        ).start()
    )

    recovered = second.lifecycle.registry.get_or_create("math")

    assert recovered.repository.start_artifact == created.repository.start_artifact
    assert recovered.repository.current_artifact == created.repository.checkpoint_artifact
    assert recovered.commit_number == 0


@pytest.mark.unit
def test_failed_registration_returns_service_unavailable_and_does_not_leave_runtime(
    dispatcher_stack, tmp_path
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=RegisterFailingBackend.factory(directory=tmp_path / "repository"),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    )

    async def run() -> None:
        async with serving_client(dispatcher) as client:
            response = await client.post("/reef/report", headers={"x-reef-scenario": "math"}, json={"score": 1.0})
            assert response.status == 503
            assert (await response.json())["error"]["message"] == "cannot register math"

    asyncio.run(run())
    with pytest.raises(ArtifactError, match="cannot register math"):
        dispatcher.lifecycle.registry.get_or_create("math")
    assert dispatcher.lifecycle.registry.get_optional("math") is None


@pytest.mark.unit
def test_recipe_pipeline_has_no_update_algorithm(dispatcher_stack) -> None:
    runtime = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ).lifecycle.registry.get_or_create("math")

    assert not runtime.trainer.trains


@pytest.mark.unit
def test_inference_payload_is_recorded_without_reef_body_fields(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(serving_dispatcher(tmp_path))
    commit_saved_version(dispatcher, "chat", "v1", tmp_path)
    payload = {"model": "reef", "messages": [{"role": "user", "content": "hi"}]}

    async def backend(artifact: InferenceArtifact, path: str, request_payload: dict) -> dict:
        # The engine gets the payload under the served model name.
        assert request_payload == {**payload, "model": SERVED_MODEL}
        return {"provider": "ok"}

    async def run() -> None:
        async with serving_client(dispatcher, backend) as client:
            await wait_for_inference(client, "chat")
            response = await client.post("/v1/chat/completions", headers={"x-reef-scenario": "chat"}, json=payload)
            assert response.status == 200

    asyncio.run(run())

    scenario = dispatcher.lifecycle.registry.get_or_create("chat")
    record = scenario.records.replay("chat")[0]
    # The record names the artifact that answered.
    assert record.payload == {**payload, "artifact_id": scenario.serving_artifact_id(), "response": {"provider": "ok"}}
    assert record.artifact_id == scenario.serving_artifact_id()
    assert "scenario" not in record.payload
    assert "type" not in record.payload


@pytest.mark.unit
def test_http_app_records_inference_and_returns_backend_response(dispatcher_stack, tmp_path) -> None:
    used_artifact = None

    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        nonlocal used_artifact
        used_artifact = artifact
        assert isinstance(artifact, InferenceArtifact)
        assert path == "/v1/chat/completions"
        return {"choices": [{"message": {"content": payload["messages"][0]["content"]}}]}

    dispatcher = dispatcher_stack.enter_context(serving_dispatcher(tmp_path))
    commit_saved_version(dispatcher, "chat", "v1", tmp_path)

    async def run() -> None:
        async with serving_client(dispatcher, backend) as client:
            await wait_for_inference(client, "chat")
            response = await client.post(
                "/v1/chat/completions",
                headers={"x-reef-scenario": "chat"},
                json={"model": "reef", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status == 200
            assert response.headers["x-reef-agent-record-id"]
            assert (await response.json())["choices"][0]["message"]["content"] == "hi"

    asyncio.run(run())
    records = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
    assert [record.request_type for record in records] == [RequestType.INFERENCE]
    assert records[0].payload["response"]["choices"][0]["message"]["content"] == "hi"
    assert records[0].artifact_id == used_artifact.artifact_id
    assert "artifact" not in records[0].payload


@pytest.mark.unit
def test_a_rollout_call_keeps_no_record_and_returns_no_training_block(dispatcher_stack, tmp_path) -> None:
    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        # An engine handler may still return a training block; serving never passes it on.
        training = {"tokens": [1, 2, 3], "loss_mask": [1], "rollout_log_probs": [-0.5]}
        return {"choices": [{"message": {"content": "hi"}}], "training": training}

    dispatcher = dispatcher_stack.enter_context(serving_dispatcher(tmp_path))
    served_artifact_id = dispatcher.lifecycle.registry.get_or_create("chat").serving_artifact_id()

    async def run() -> None:
        async with serving_client(dispatcher, backend) as client:
            await wait_for_inference(client, "chat")
            rollout = {"x-reef-scenario": "chat", ROLLOUT_HEADER: "1"}
            body = {"model": "reef", "messages": [{"role": "user", "content": "hi"}]}
            response = await client.post("/v1/chat/completions", headers=rollout, json=body)
            assert response.status == 200 and "x-reef-agent-record-id" not in response.headers
            assert await response.json() == {"choices": [{"message": {"content": "hi"}}]}
            streamed = await client.post("/v1/chat/completions", headers=rollout, json={**body, "stream": True})
            assert streamed.status == 400
            served = await client.post("/v1/chat/completions", headers={"x-reef-scenario": "chat"}, json=body)
            assert "training" not in await served.json(), "a served call never shows a training block"

    asyncio.run(run())
    records = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
    assert len(records) == 1, "only the served call is a record"
    assert records[0].payload["artifact_id"] == served_artifact_id
    assert "training" not in records[0].payload["response"]


@pytest.mark.unit
def test_artifact_proxy_backend_forwards_native_payload_unchanged(tmp_path) -> None:
    received = {}

    async def upstream(request):
        received["path"] = request.path
        received["payload"] = await request.json()
        received["artifact_id"] = request.headers["x-reef-artifact-id"]
        received["artifact_path"] = request.headers["x-reef-artifact-path"]
        return web.json_response({"provider": "ok"})

    repository_backend = InMemoryRepositoryBackend("chat", directory=tmp_path / "repository")
    (tmp_path / "root").mkdir()
    artifact = repository_backend.materialize(
        repository_backend.register(Artifact.local(tmp_path / "root"), metadata={})
    )
    payload = {"model": "reef", "messages": [{"role": "user", "content": "hi"}]}

    async def run() -> None:
        upstream_app = web.Application()
        upstream_app.router.add_post("/v1/chat/completions", upstream)
        async with TestServer(upstream_app) as server:
            inference_handler = HttpInferenceHandler(str(server.make_url("")).rstrip("/"))
            response = await inference_handler.inference(
                InferenceArtifact.from_artifact(artifact), "/v1/chat/completions", payload
            )
            assert response == {"provider": "ok"}

    asyncio.run(run())
    assert received == {
        "path": "/v1/chat/completions",
        "payload": payload,
        "artifact_id": artifact.artifact_id,
        "artifact_path": str(artifact.local_path),
    }


@pytest.mark.unit
def test_http_app_forwards_inference_stream_before_upstream_finishes(tmp_path) -> None:
    first_chunk = b'data: {"choices":[{"delta":{"content":"hello"}}]}\r\n\n'
    final_chunk = b"data: [DONE]\n\r"
    received = {}

    async def run() -> None:
        finish_upstream = asyncio.Event()

        async def upstream(request):
            received["path"] = request.path
            received["payload"] = await request.json()
            received["artifact_id"] = request.headers["x-reef-artifact-id"]
            response = web.StreamResponse(
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "X-Upstream-Response": "preserved",
                }
            )
            await response.prepare(request)
            await response.write(first_chunk)
            await finish_upstream.wait()
            await response.write(final_chunk)
            return response

        async with proxied_client(tmp_path, "/v1/chat/completions", upstream) as (client, dispatcher):
            try:
                payload = {
                    "model": "reef",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"x-reef-scenario": "chat"},
                    json=payload,
                )

                assert response.status == 200
                assert response.headers["Content-Type"].startswith("text/event-stream")
                assert response.headers["Cache-Control"] == "no-cache"
                assert response.headers["X-Upstream-Response"] == "preserved"
                assert "x-reef-agent-record-id" not in response.headers

                first = await asyncio.wait_for(
                    response.content.readexactly(len(first_chunk)), timeout=STREAM_WAIT_SECONDS
                )
                assert first == first_chunk
                assert dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat") == ()

                finish_upstream.set()
                metadata_frame = await asyncio.wait_for(
                    response.content.readuntil(b"\n\n"), timeout=STREAM_WAIT_SECONDS
                )
                metadata = json.loads(metadata_frame.removeprefix(b"data: "))
                agent_record_id = metadata["reef"]["agent_record_id"]

                records = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
                assert len(records) == 1
                assert records[0].agent_record_id == agent_record_id
                assert await asyncio.wait_for(response.read(), timeout=STREAM_WAIT_SECONDS) == final_chunk
                assert records[0].payload["response"]["stream"] is True
                assert records[0].payload["response"]["complete"] is True
                assert records[0].payload["response"]["status"] == 200
                assert records[0].payload["response"]["body"] == (first_chunk + final_chunk).decode()
                assert records[0].artifact_id is not None
                assert received == {
                    "path": "/v1/chat/completions",
                    "payload": {**payload, "model": SERVED_MODEL},
                    "artifact_id": records[0].artifact_id,
                }
            finally:
                finish_upstream.set()

    asyncio.run(run())


@pytest.mark.unit
def test_anthropic_stream_attaches_receipt_only_after_record_is_stored(tmp_path) -> None:
    content = b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n'
    stop = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    async def run() -> None:
        release_stop = asyncio.Event()

        async def upstream(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(content)
            await release_stop.wait()
            await response.write(stop)
            return response

        async with proxied_client(tmp_path, "/v1/messages", upstream) as (client, dispatcher):
            try:
                response = await client.post(
                    "/v1/messages",
                    headers={"x-reef-scenario": "chat"},
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert "x-reef-agent-record-id" not in response.headers
                assert await response.content.readexactly(len(content)) == content
                assert dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat") == ()

                release_stop.set()
                terminal = await response.read()
                metadata = json.loads(terminal.decode().split("data: ", 1)[1])
                [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
                assert record.agent_record_id == metadata["reef"]["agent_record_id"]
                assert record.payload["response"]["body"] == (content + stop).decode()
                assert record.payload["response"]["complete"] is True
            finally:
                release_stop.set()

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("tail", ["closed", "done", "open"])
def test_responses_stream_is_forwarded_and_attaches_its_receipt_to_response_completed(tmp_path, tail) -> None:
    delta = b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
    completed = b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1"}}\n\n'
    received = {}
    release = asyncio.Event()

    async def upstream(request):
        received["payload"] = await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(delta)
        await response.write(completed + (b"data: [DONE]\n\n" if tail == "done" else b""))
        if tail == "open":
            # The upstream keeps the stream open until the test has read the body: the proxy must end it at
            # response.completed.
            await release.wait()
        return response

    async def run() -> None:
        async with proxied_client(tmp_path, "/v1/responses", upstream) as (client, dispatcher):
            payload = {"model": "gpt-4o", "input": [{"role": "user", "content": "hi"}], "stream": True}
            response = await client.post("/v1/responses", headers={"x-reef-scenario": "chat"}, json=payload)
            assert response.status == 200
            try:
                body = await asyncio.wait_for(response.read(), STREAM_WAIT_SECONDS)
            finally:
                release.set()
            assert body.startswith(delta)
            terminal = body[len(delta) :].decode()
            assert terminal.startswith("event: response.completed\n")
            metadata = json.loads(terminal.split("data: ", 1)[1])
            assert metadata["response"] == {"id": "resp_1"}
            [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
            assert metadata["reef"]["agent_record_id"] == record.agent_record_id
            assert record.payload["response"]["complete"] is True
            assert record.payload["response"]["message"] == {"role": "assistant", "content": "hi"}
            assert received["payload"] == {**payload, "model": SERVED_MODEL}

    asyncio.run(run())


@pytest.mark.unit
def test_sse_without_terminal_event_has_no_receipt_and_is_recorded_incomplete(tmp_path) -> None:
    content = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'

    async def upstream(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(content)
        return response

    async def run() -> None:
        async with proxied_client(tmp_path, "/v1/chat/completions", upstream) as (client, dispatcher):
            response = await client.post(
                "/v1/chat/completions",
                headers={"x-reef-scenario": "chat"},
                json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert "x-reef-agent-record-id" not in response.headers
            with pytest.raises(ClientPayloadError):
                await response.read()
            [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
            assert record.payload["response"]["complete"] is False
            assert record.payload["response"]["error"] == "the engine's SSE stream ended without a terminal event"

    asyncio.run(run())


@pytest.mark.unit
def test_published_candidate_is_used_after_inference_startup(tmp_path) -> None:
    used_versions = []

    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        used_versions.append(artifact.artifact_id)
        return {"version": artifact.artifact_id}

    repository_backend = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    with closing(
        assemble_dispatcher(
            repository_backend,
            live=LiveObjects(runtime=serving_runtime()),
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        old_ref = dispatcher.lifecycle.registry.get_or_create("chat").repository.current_artifact

        candidate_path = tmp_path / "candidate"
        candidate_path.mkdir()
        (candidate_path / "model.txt").write_text("trained")
        committed = dispatcher.lifecycle.registry.get("chat")
        committed.training_commits.commit(TrainingCommit(state=None, artifact=Artifact.local(candidate_path)))
        dispatcher.lifecycle.scenario_committed(committed)
        new_ref = dispatcher.lifecycle.registry.get_or_create("chat").repository.current_artifact

        async def run() -> None:
            async with serving_client(dispatcher, backend) as client:
                await wait_for_inference(client, "chat")
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"x-reef-scenario": "chat"},
                    json={"model": "reef", "messages": []},
                )
                assert response.status == 200

        asyncio.run(run())
        assert old_ref.revision != new_ref.revision
        assert used_versions == [dispatcher.lifecycle.registry.get("chat").serving_artifact_id()]


def commit_saved_version(dispatcher, scenario: str, version: str, root: Path) -> None:
    """Commit a training step whose weights the trainer saved, so the scenario serves them as ``version``; control
    writes the scenario's ``served_models`` rows in the step of the commit, as a local worker's commit does."""
    checkpoint = root / f"checkpoint-{version}"
    checkpoint.mkdir()
    (checkpoint / "model.txt").write_text(version)
    current = dispatcher.lifecycle.registry.get(scenario)
    current.training_commits.commit(TrainingCommit(state=None, artifact=Artifact.local(checkpoint)))
    dispatcher.lifecycle.scenario_committed(current)


@pytest.mark.unit
def test_a_commit_asks_the_samples_service_for_a_selection_of_each_trainer_that_trains(
    dispatcher_stack, tmp_path
) -> None:
    # A commit can end a job, and the job's end can make background work due, such as the next round of generated
    # tasks. No record arrives to ask the samples service for it.
    dispatcher = dispatcher_stack.enter_context(weight_dispatcher(tmp_path))
    trains = SimpleNamespace(component="weights", trainer=SimpleNamespace(trains=True))
    idle = SimpleNamespace(component="harness", trainer=SimpleNamespace(trains=False))
    dispatcher.lifecycle.scenario_committed(SimpleNamespace(name="chat", trainers=(trains, idle)))
    [selection] = dispatcher.coordination.work_queue.items(SAMPLES_QUEUE, scenario="chat")
    assert selection.payload == {"scenario": "chat", "component": "weights"}


def serving_weight_dispatcher(tmp_path, *, training: bool = False) -> Dispatcher:
    """A weight dispatcher whose scenario "chat" selects the saved version ``sglang-v1``."""
    dispatcher = weight_dispatcher(tmp_path, training=training)
    dispatcher.lifecycle.registry.get_or_create("chat")
    commit_saved_version(dispatcher, "chat", "sglang-v1", tmp_path)
    return dispatcher


@pytest.mark.unit
def test_aborted_inference_restarts_before_recording(dispatcher_stack, tmp_path) -> None:
    """A backend ``abort`` finish reason retries; only the completed response is recorded."""
    calls = []

    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        calls.append(artifact.artifact_id)
        if len(calls) == 1:
            return {"choices": [{"finish_reason": "abort"}]}
        return {"choices": [{"message": {"content": "hi"}, "meta_info": {"runtime_load_id": "sglang-v1"}}]}

    dispatcher = dispatcher_stack.enter_context(serving_weight_dispatcher(tmp_path))
    head = dispatcher.lifecycle.registry.get_or_create("chat").serving_artifact_id()

    async def run() -> None:
        async with serving_client(dispatcher, backend) as client:
            await wait_for_inference(client, "chat")
            response = await client.post(
                "/v1/chat/completions", headers={"x-reef-scenario": "chat"}, json={"messages": []}
            )
            assert response.status == 200
            assert await response.json() == {
                "choices": [{"message": {"content": "hi"}, "meta_info": {"runtime_load_id": "sglang-v1"}}]
            }

    asyncio.run(run())
    assert calls == [head, head]
    recorded = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
    assert len(recorded) == 1
    assert recorded[0].artifact_id == calls[-1]


class StreamRecordHandler(InferenceHandler):
    """Streams fixed frames and the record response of one turn.

    ``frames`` is a nonempty tuple of byte frames, sent in order; the constructor rejects an
    empty tuple. With ``record_before_terminal`` the record response is set after every frame
    but the last is sent, as SGLang's token-by-token stream does. Otherwise it is set when the
    stream is created, as a stream served from a buffered result (vLLM) is.
    """

    def __init__(
        self,
        record_response: dict,
        frames: tuple[bytes, ...],
        *,
        record_before_terminal: bool,
        content_type: str = "text/event-stream",
    ) -> None:
        if not frames:
            raise ValueError("StreamRecordHandler needs at least one frame")
        self.record_response = record_response
        self.frames = frames
        self.record_before_terminal = record_before_terminal
        self.content_type = content_type
        self.calls = 0

    async def inference(self, artifact, path, payload):
        raise AssertionError("a streamed request must not call the buffered route")

    async def inference_stream(self, artifact, path, payload):
        self.calls += 1

        async def chunks():
            for frame in self.frames[:-1]:
                yield frame
            if self.record_before_terminal:
                stream.record_response = self.record_response
            yield self.frames[-1]

        stream = InferenceStream(
            status=200,
            headers={"Content-Type": self.content_type},
            chunks=chunks(),
            record_response=None if self.record_before_terminal else self.record_response,
            record_response_pending=self.record_before_terminal,
        )
        return stream


class FinalizingStreamHandler(InferenceHandler):
    """An engine that finalizes its capture after emitting its configured frames.

    ``capture`` may be absent or aborted; ``failure`` simulates a transport error during finalization.
    ``frames`` defaults to a successful chat stream; ``stall`` waits until the request deadline cancels it.
    ``calls`` counts stream starts, and ``exhausted`` marks finalization after the last frame.
    A terminal frame alone must not make any of these cases successful.
    """

    def __init__(
        self,
        capture: dict | None,
        *,
        failure: Exception | None = None,
        frames: tuple[bytes, ...] | None = None,
        stall: bool = False,
    ) -> None:
        self.capture = capture
        self.failure = failure
        self.frames = CHAT_STREAM_FRAMES if frames is None else frames
        self.stall = stall
        self.exhausted = False
        self.calls = 0

    async def inference(self, artifact, path, payload):
        raise AssertionError("a streamed request must not call the buffered route")

    async def inference_stream(self, artifact, path, payload):
        self.calls += 1

        async def chunks():
            yield b"".join(self.frames)
            if self.stall:
                await asyncio.Event().wait()
            stream.record_response = self.capture
            self.exhausted = True
            if self.failure is not None:
                raise self.failure

        stream = InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            chunks=chunks(),
            record_response_pending=True,
        )
        return stream


STREAM_TRAINING = {"tokens": [10, 11, 20, 21], "loss_mask": [1, 1], "rollout_log_probs": [-0.5, -0.5]}
CHAT_STREAM_FRAMES = (b'data: {"choices":[{"delta":{"content":"a b"}}]}\n\n', b"data: [DONE]\n\n")
MESSAGES_STREAM_FRAMES = (
    (
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"a b"}}\n\n'
    ),
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
)


def chat_stream_record(finish_reason: str) -> dict:
    """A chat record as an engine handler returns it; the training block must not reach the stored record."""
    return {
        "choices": [{"index": 0, "message": {"content": "a b"}, "finish_reason": finish_reason}],
        "training": STREAM_TRAINING,
    }


#: An Anthropic record shows an abort only in its ``meta_info``: stop_reason maps abort to end_turn.
ABORTED_MESSAGES_RECORD = {
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "a b"}],
    "stop_reason": "end_turn",
    "meta_info": {"finish_reason": "abort"},
}


def post_stream(dispatcher, handler, path: str, *, expect_failure: bool = False):
    """Read one streamed turn, checking whether its HTTP body completes or fails."""

    async def run():
        async with serving_client(dispatcher, inference_handler=handler) as client:
            await wait_for_inference(client, "chat")
            response = await client.post(
                path,
                headers={"x-reef-scenario": "chat"},
                json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            body = bytearray()
            try:
                async for chunk in response.content.iter_any():
                    body.extend(chunk)
            except ClientPayloadError:
                if not expect_failure:
                    raise
            else:
                assert not expect_failure, "the failed generation ended with a clean HTTP EOF"
            return response.status, dict(response.headers), bytes(body)

    return asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("record_before_terminal", [True, False], ids=["record-before-terminal", "record-with-stream"])
@pytest.mark.parametrize(
    ("path", "record_response", "frames"),
    [
        ("/v1/chat/completions", chat_stream_record("abort"), CHAT_STREAM_FRAMES),
        ("/v1/messages", ABORTED_MESSAGES_RECORD, MESSAGES_STREAM_FRAMES),
    ],
    ids=["chat", "messages"],
)
@pytest.mark.parametrize("serves_weights", [False, True], ids=["default", "weights"])
def test_aborted_stream_has_no_receipt_and_is_recorded_incomplete(
    dispatcher_stack, tmp_path, path, record_response, frames, record_before_terminal, serves_weights
) -> None:
    """A stream cannot restart after it sent frames, so an aborted stream ends like an incomplete one. On a
    scenario that serves weights, an engine abort before the first sampled token reports no runtime-load ID; it
    is not a 409."""
    handler = StreamRecordHandler(record_response, frames, record_before_terminal=record_before_terminal)
    with closing(
        dispatcher_stack.enter_context(serving_weight_dispatcher(tmp_path))
        if serves_weights
        else dispatcher_stack.enter_context(serving_dispatcher(tmp_path))
    ) as dispatcher:
        status, _, body = post_stream(dispatcher, handler, path)
        assert status == 200
        assert body == b"".join(frames)
        assert handler.calls == 1
        [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        recorded = record.payload["response"]
        assert "training" not in recorded
        assert recorded["stream_delivery"]["complete"] is False
        assert recorded["stream_delivery"]["error"] == "upstream engine aborted the generation"


@pytest.mark.unit
def test_stream_record_handler_needs_a_frame() -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        StreamRecordHandler(chat_stream_record("stop"), (), record_before_terminal=False)


@pytest.mark.unit
def test_aborted_non_sse_stream_has_no_receipt_header(tmp_path) -> None:
    body = json.dumps(chat_stream_record("abort")).encode()
    handler = StreamRecordHandler(
        chat_stream_record("abort"), (body,), record_before_terminal=False, content_type="application/json"
    )
    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        status, headers, received = post_stream(dispatcher, handler, "/v1/chat/completions")
        assert status == 200
        assert received == body
        assert "x-reef-agent-record-id" not in headers
        [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        recorded = record.payload["response"]
        assert "training" not in recorded
        assert recorded["stream_delivery"]["complete"] is False
        assert recorded["stream_delivery"]["error"] == "upstream engine aborted the generation"


@pytest.mark.unit
@pytest.mark.parametrize("record_before_terminal", [True, False], ids=["record-before-terminal", "record-with-stream"])
def test_finished_stream_keeps_its_receipt_and_drops_the_training_block(tmp_path, record_before_terminal) -> None:
    handler = StreamRecordHandler(
        chat_stream_record("stop"), CHAT_STREAM_FRAMES, record_before_terminal=record_before_terminal
    )
    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        status, _, body = post_stream(dispatcher, handler, "/v1/chat/completions")
        assert status == 200
        [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        assert record.agent_record_id.encode() in body
        recorded = record.payload["response"]
        assert "training" not in recorded
        assert recorded["stream_delivery"]["complete"] is True
        assert "error" not in recorded["stream_delivery"]


@pytest.mark.unit
@pytest.mark.parametrize("finish_reason", ["stop", "abort", None])
def test_stream_receipt_waits_for_capture_finalization(tmp_path, finish_reason) -> None:
    handler = FinalizingStreamHandler(None if finish_reason is None else chat_stream_record(finish_reason))
    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        answer = post_stream(dispatcher, handler, "/v1/chat/completions", expect_failure=finish_reason is None)
        status, body = answer[0], answer[2]
        assert status == 200
        assert handler.exhausted
        [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        captured = record.payload["response"]
        delivery = captured.get("stream_delivery", captured)
        assert delivery["complete"] is (finish_reason == "stop")
        assert (record.agent_record_id.encode() in body) is (finish_reason == "stop")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("frames", "capture", "failure", "stall", "error"),
    [
        (CHAT_STREAM_FRAMES[:1], chat_stream_record("stop"), ClientPayloadError("truncated body"), False, "truncated"),
        (CHAT_STREAM_FRAMES, chat_stream_record("stop"), ClientPayloadError("truncated body"), False, "truncated"),
        (
            CHAT_STREAM_FRAMES[:1],
            chat_stream_record("stop"),
            RuntimeLoadMismatchError("wrong load"),
            False,
            "wrong load",
        ),
        (CHAT_STREAM_FRAMES[:1], chat_stream_record("stop"), None, True, "timed out"),
        (CHAT_STREAM_FRAMES, None, None, False, "promised capture"),
        (CHAT_STREAM_FRAMES[:1], chat_stream_record("stop"), None, False, "terminal event"),
    ],
    ids=["before-terminal", "after-terminal", "wrong-load", "deadline", "missing-capture", "missing-terminal"],
)
def test_failed_stream_breaks_the_client_response_without_retrying(
    tmp_path, frames, capture, failure, stall, error
) -> None:
    handler = FinalizingStreamHandler(capture, failure=failure, frames=frames, stall=stall)
    # Only the stalled stream waits for its deadline; the other failures end at once.
    with closing(serving_dispatcher(tmp_path, inference_timeout_s=0.25 if stall else 300.0)) as dispatcher:
        answer = post_stream(dispatcher, handler, "/v1/chat/completions", expect_failure=True)
        status, body = answer[0], answer[2]
        assert status == 200  # Headers were already sent; the body must fail instead.
        assert b"[DONE]" not in body
        assert handler.calls == 1
        [saved] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        assert saved.agent_record_id.encode() not in body
        captured = saved.payload["response"]
        delivery = captured.get("stream_delivery", captured)
        assert delivery["complete"] is False
        assert error in delivery["error"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure", [b'data: {"choices":[{"finish_reason":"abort"}]}\n\n', b"event: error\ndata: {}\n\n"]
)
def test_an_opaque_stream_failure_has_no_receipt_even_with_a_terminal_frame(tmp_path, failure) -> None:
    handler = StreamRecordHandler(None, (failure, b"data: [DONE]\n\n"), record_before_terminal=False)
    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        body = post_stream(
            dispatcher, handler, "/v1/chat/completions", expect_failure=failure.startswith(b"event: error")
        )[2]
        [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        assert record.agent_record_id.encode() not in body
        assert record.payload["response"]["complete"] is False


@pytest.mark.unit
@pytest.mark.parametrize("same_chunk", [True, False])
def test_data_after_a_terminal_frame_does_not_receive_a_success_receipt(tmp_path, same_chunk) -> None:
    frames = (*CHAT_STREAM_FRAMES, b'event: error\ndata: {"error":"capture failed"}\n\n')
    handler = StreamRecordHandler(
        chat_stream_record("stop"),
        (b"".join(frames),) if same_chunk else frames,
        record_before_terminal=False,
    )
    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        body = post_stream(dispatcher, handler, "/v1/chat/completions", expect_failure=True)[2]
        [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        assert record.agent_record_id.encode() not in body
        assert record.payload["response"]["stream_delivery"]["complete"] is False


@pytest.mark.unit
@pytest.mark.parametrize("same_chunk", [True, False])
@pytest.mark.parametrize("tail", [b"data: [DO", b'event: error\ndata: {"error":"ignored tail"}\n\n'])
def test_opaque_proxy_completion_is_independent_of_trailing_chunk_boundaries(tmp_path, same_chunk, tail) -> None:
    terminal = b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1"}}\n\n'
    frames = (terminal + tail, b"NE]\n\n") if same_chunk else (terminal, tail, b"NE]\n\n")
    handler = StreamRecordHandler(None, frames, record_before_terminal=False)
    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        body = post_stream(dispatcher, handler, "/v1/responses")[2]
        [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
        assert record.agent_record_id.encode() in body
        assert record.payload["response"]["complete"] is True


@pytest.mark.unit
def test_an_engine_that_aborts_twice_is_a_conflict_and_nothing_is_recorded(tmp_path) -> None:
    calls = []

    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        calls.append(path)
        return {"choices": [{"finish_reason": "abort"}]}

    async def run() -> None:
        async with serving_client(dispatcher, backend) as client:
            await wait_for_inference(client, "chat")
            response = await client.post(
                "/v1/chat/completions", headers={"x-reef-scenario": "chat"}, json={"messages": []}
            )
            assert response.status == 409
            assert "upstream engine aborted the generation" in await response.text()

    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        asyncio.run(run())
        assert len(calls) == 2
        assert not dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")


@pytest.mark.unit
def test_default_local_artifact_root_is_cleaned_up_with_repository(tmp_path) -> None:
    import gc

    backend = InMemoryRepositoryBackend("chat", directory=tmp_path / "repository")
    (tmp_path / "root").mkdir()
    repository = Repository(backend, backend.register(Artifact.local(tmp_path / "root"), metadata={}))
    local_root = repository.local_root
    assert local_root.is_dir()

    del repository
    gc.collect()

    assert not local_root.exists()


@pytest.mark.unit
def test_artifact_ids_are_independent_and_ignore_results_without_candidates(tmp_path) -> None:
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            local_artifact_dir=tmp_path / "local",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        dispatcher.lifecycle.registry.get_or_create("math")
        dispatcher.lifecycle.registry.get_or_create("code")
        math_head = dispatcher.lifecycle.registry.get_or_create("math").repository.require_current_artifact()
        dispatcher.lifecycle.registry.get("math").training_commits.commit(
            TrainingCommit(state={"label": "no artifact"})
        )
        # A no-artifact commit advances the step (the trainer consumed records and
        # state) but does not move the serving head: there is no candidate to publish.
        assert dispatcher.lifecycle.registry.get_or_create("math").commit_number == 1
        assert dispatcher.lifecycle.registry.get_or_create("math").repository.require_current_artifact() == math_head

        for scenario in ("math", "code", "math", "code"):
            version = dispatcher.lifecycle.registry.get_or_create(scenario).commit_number + 1
            candidate = tmp_path / f"{scenario}-{version}"
            candidate.mkdir()
            dispatcher.lifecycle.registry.get(scenario).training_commits.commit(
                TrainingCommit(state={"version": version}, artifact=Artifact.local(candidate))
            )

        assert dispatcher.lifecycle.registry.get_or_create("math").commit_number == 3
        assert dispatcher.lifecycle.registry.get_or_create("code").commit_number == 2


@pytest.mark.unit
def test_artifact_publication_failure_leaves_runtime_unchanged(tmp_path) -> None:
    class FailingBackend(InMemoryRepositoryBackend):
        def publish(self, candidate, *, expected_parent, advance_head=True):
            raise ArtifactPublicationError("repository failed")

    with closing(
        assemble_dispatcher(
            FailingBackend.factory(directory=tmp_path / "repository"),
            local_artifact_dir=tmp_path / "local",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        runtime = dispatcher.lifecycle.registry.get_or_create("chat")
        previous = (runtime.repository.current_artifact, runtime.repository.checkpoint_artifact, runtime.commit_number)
        candidate = tmp_path / "candidate"
        candidate.mkdir()

        with pytest.raises(ArtifactPublicationError, match="repository failed"):
            dispatcher.lifecycle.registry.get("chat").training_commits.commit(
                TrainingCommit(state={"label": "new"}, artifact=Artifact.local(candidate))
            )

        assert (
            runtime.repository.current_artifact,
            runtime.repository.checkpoint_artifact,
            runtime.commit_number,
        ) == previous
        assert list((tmp_path / "local").rglob("*")) == []


def test_healthz_answers_without_token_while_other_routes_require_it(dispatcher_stack, tmp_path) -> None:
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    )

    async def run() -> None:
        async with serving_client(dispatcher, tokens="secret") as client:
            health = await client.get("/healthz")
            assert health.status == 200

            unauthenticated = await client.post(
                "/reef/report",
                headers={"x-reef-scenario": "math"},
                json={"score": 1.0},
            )
            assert unauthenticated.status == 401

            authenticated = await client.post(
                "/reef/report",
                headers={"x-reef-scenario": "math", "Authorization": "Bearer secret"},
                json={"score": 1.0},
            )
            assert authenticated.status != 401

    asyncio.run(run())


def test_any_accepted_token_authenticates_and_rotation_keeps_scenarios_reachable(dispatcher_stack, tmp_path) -> None:
    """The token is the service boundary, not a per-user identity: every
    accepted token is equivalent, so a caller can rotate from one to another
    without losing access to the scenarios it created."""
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    )
    current = {"Authorization": "Bearer current"}
    rotated = {"Authorization": "Bearer next"}
    retired = {"Authorization": "Bearer retired"}

    async def run() -> None:
        async with serving_client(dispatcher, tokens=["current", "next"]) as client:
            created = await client.post(
                "/reef/scenarios",
                headers=current,
                json={"name": "shared"},
            )
            assert created.status == 201
            created_body = await created.json()
            assert created_body["scenario"] == "shared"
            assert "recipe" not in created_body

            after_rotation = await client.post(
                "/reef/report",
                headers={**rotated, "x-reef-scenario": "shared"},
                json={"score": 1.0},
            )
            assert after_rotation.status == 200

            listed = await client.get("/reef/scenarios", headers=rotated)
            listed_rows = (await listed.json())["scenarios"]
            assert [row["scenario"] for row in listed_rows] == ["shared"]
            assert all("recipe" not in row for row in listed_rows)

            outsider = await client.post(
                "/reef/report",
                headers={**retired, "x-reef-scenario": "shared"},
                json={"score": 1.0},
            )
            assert outsider.status == 401

            anonymous = await client.post(
                "/reef/report",
                headers={"x-reef-scenario": "shared"},
                json={"score": 1.0},
            )
            assert anonymous.status == 401

    asyncio.run(run())


@pytest.mark.unit
def test_tag_headers_ride_the_inference_record_and_nothing_else() -> None:
    """``x-reef-tag-*`` reaches a processor; the service reads no value but ``artifact`` (see the record test).

    The streaming path builds its own record and carries the tags as well: a streaming agent-loop call is exactly
    the one a correlating processor needs.
    """
    from reef.core.http.wire import parse_request_headers, with_request_tags

    headers = {
        "x-reef-scenario": "math",
        "X-Reef-Tag-Session": "hw-3",
        "x-reef-tag-blank": "   ",
    }
    parsed = parse_request_headers(headers, RequestType.INFERENCE)
    assert dict(parsed.tags) == {"session": "hw-3"}  # blank values are not tags
    assert with_request_tags({"messages": []}, parsed) == {"messages": [], "metadata": {"tags": {"session": "hw-3"}}}
    assert with_request_tags({"messages": [], "stream": True}, parsed)["metadata"]["tags"] == {"session": "hw-3"}

    # A report is a judgment about turns, not a served exchange: no tags.
    reported = parse_request_headers(headers, RequestType.REPORT)
    assert with_request_tags({"score": 1.0}, reported) == {"score": 1.0}


class HarnessRecipe(Recipe):
    """A recipe whose clients pull a file tree: the served exchange is the same on every snapshot. A stub runtime
    answers its model calls."""

    def build_components(self, scenario: str) -> ScenarioComponents:
        return ScenarioComponents(
            {HARNESS_COMPONENT: ComponentSpec(files=HarnessFiles(get_adapter("pi")), kind="harness")}
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "recipe",
    [HarnessRecipe(), WeightRecipe()],
    ids=["harness", "weights"],
)
def test_a_record_names_the_served_artifact_and_keeps_the_artifact_the_client_runs_as_a_tag(tmp_path, recipe) -> None:
    """The inference service records every call against the snapshot that served it: it reads served_models only,
    never the catalog. The snapshot that a session says it runs stays in the record's tags."""

    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        return {"ok": True}

    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=LiveObjects(runtime=serving_runtime()),
            local_artifact_dir=tmp_path / "local",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
            coordination=memory_coordination(),
            recipes=FixedRecipe(recipe),
        ).start()
    ) as dispatcher:
        artifacts = [dispatcher.lifecycle.registry.get_or_create("chat").serving_artifact_id()]
        for version in (1, 2):
            if isinstance(recipe, WeightRecipe):
                commit_saved_version(dispatcher, "chat", f"sglang-v{version}", tmp_path)
            else:
                candidate = tmp_path / f"candidate-{version}"
                candidate.mkdir()
                (candidate / "rules.md").write_text(f"v{version}")
                current = dispatcher.lifecycle.registry.get("chat")
                current.training_commits.commit(TrainingCommit(state=None, artifact=Artifact.local(candidate)))
                dispatcher.lifecycle.scenario_committed(current)
            artifacts.append(dispatcher.lifecycle.registry.get_or_create("chat").serving_artifact_id())
        assert len(set(artifacts)) == 3

        async def run() -> list[str]:
            async with serving_client(dispatcher, backend) as client:
                await wait_for_inference(client, "chat")
                for tag in (artifacts[1], artifacts[0], "no-such-artifact", None):
                    headers = {"x-reef-scenario": "chat", **({"x-reef-tag-artifact": tag} if tag else {})}
                    response = await client.post("/v1/chat/completions", headers=headers, json={"messages": []})
                    assert response.status == 200
            store = dispatcher.storage.open("chat")
            try:
                rows = [item for item in store.records.replay("chat") if item.request_type is RequestType.INFERENCE]
            finally:
                store.close()
            return [
                (item.artifact_id, item.payload.get("metadata", {}).get("tags", {}).get("artifact")) for item in rows
            ]

        recorded = asyncio.run(run())
        first, middle, served = artifacts
        assert recorded == [(served, middle), (served, first), (served, "no-such-artifact"), (served, None)]


@pytest.mark.parametrize("close_dispatcher", [False, True])
def test_http_app_closes_dispatcher_only_when_requested(monkeypatch, close_dispatcher) -> None:
    with closing(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ) as dispatcher:
        close = dispatcher.close
        calls = []

        def close_dispatcher_once():
            calls.append("close")
            close()

        monkeypatch.setattr(dispatcher, "close", close_dispatcher_once)

        async def run():
            runner = web.AppRunner(create_app(dispatcher, close_dispatcher=close_dispatcher))
            await runner.setup()
            await runner.cleanup()

        asyncio.run(run())
        assert calls == (["close"] if close_dispatcher else [])


def test_a_report_references_only_the_last_call_of_each_trajectory() -> None:
    from tests.support.conversations import conversation

    from reef.protocol.records import AgentRecord
    from reef.protocol.reports import ReportValidationError

    with closing(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ) as dispatcher:
        for turns in (1, 2, 3):
            dispatcher.records.accept_record(conversation(f"call-{turns}", turns))
        dispatcher.records.accept_record(conversation("other", 1, tools=("bash",)))

        def scored(record_id: str, *references: str) -> AgentRecord:
            return AgentRecord.create(
                agent_record_id=record_id,
                scenario="math",
                request_type=RequestType.REPORT,
                payload={"score": 1.0},
                references=references,
            )

        with pytest.raises(ReportValidationError, match="inside the trajectory"):
            dispatcher.records.accept_record(scored("all-calls", "call-1", "call-2", "call-3"))
        # The ends of two trajectories are both last calls.
        dispatcher.records.accept_record(scored("two-ends", "call-3", "other"))
        dispatcher.records.accept_record(scored("one-end", "call-2"))


def test_ingest_metrics_distinguish_new_records_retries_rejections_and_write_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from reef.protocol.records import AgentRecord
    from reef.protocol.reports import ReportValidationError
    from reef.storage.scenario.records import RecordConflictError

    with closing(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    ) as dispatcher:
        item = AgentRecord.create(scenario="math", request_type=RequestType.INFERENCE, payload={})
        dispatcher.records.accept_record(item)
        dispatcher.records.accept_record(item)
        with pytest.raises(RecordConflictError):
            dispatcher.records.accept_record(replace(item, payload={"different": True}))
        with pytest.raises(ReportValidationError):
            dispatcher.records.accept_record(
                AgentRecord.create(
                    scenario="math",
                    request_type=RequestType.REPORT,
                    payload={"score": 1},
                    references=("missing",),
                )
            )
        # A refused request: the scenario has no trainer that trains.
        with pytest.raises(ValueError, match="require a training backend"):
            dispatcher.records.accept_request("math", {"text": "train"})
        scenario = dispatcher.lifecycle.registry.get_or_create("math")

        def fail_write(item: AgentRecord) -> None:
            raise OSError("storage unavailable")

        monkeypatch.setattr(scenario.records, "append_result", fail_write)
        with pytest.raises(OSError):
            dispatcher.records.accept_record(replace(item, agent_record_id="another"))
        metrics = scenario.operations.snapshot()
        assert metrics["ingest/accepted_total"] == 1
        assert metrics["ingest/duplicates_total"] == 1
        assert metrics["ingest/rejected_conflict_total"] == 1
        assert metrics["ingest/rejected_report_total"] == 1
        assert metrics["ingest/rejected_request_total"] == 1
        assert metrics["ingest/write/failed_total"] == 2
        assert metrics["ingest/write/completed_total"] == 2
        assert metrics["ingest/write/active"] == 0
        assert metrics["ingest/write/duration_seconds_total"] > 0
        assert dispatcher.lifecycle.registry.get_or_create("code").operations.snapshot()["ingest/accepted_total"] == 0
