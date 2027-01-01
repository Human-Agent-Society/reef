from __future__ import annotations

import asyncio
import gc
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp import ClientPayloadError, web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactError, ArtifactPublicationError
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import Repository
from reef.control.api.app import create_app
from reef.control.api.request_handling import RequestHandling
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.core.http.wire import ROLLOUT_HEADER
from reef.harness.adapters import get_adapter
from reef.inference.contracts import InferenceHandler
from reef.inference.http import HttpInferenceHandler
from reef.inference.types import InferenceArtifact, InferenceStream, RuntimeLoadMismatchError
from reef.protocol.base import ReefError
from reef.protocol.records import RequestType
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.facts import HarnessFacts
from reef.train.types.results import TrainingCommit
from tests.support.coordination import memory_coordination
from tests.support.inference import wait_for_inference
from tests.support.runtime_stubs import StubInferenceRuntime, live_objects, served_weights_live

#: The longest wait for a part of a proxied stream. It only ends a test that would hang: the order in which the
#: upstream writes and the test reads proves when the proxy forwards. On a busy machine one frame can take more
#: than two seconds.
STREAM_WAIT_SECONDS = 10.0


class ContractInferenceHandler(InferenceHandler):
    def __init__(self, handler) -> None:
        self._handler = handler

    async def inference(self, artifact, path, payload):
        return await self._handler(artifact, path, payload)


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


@pytest.mark.integration
def test_rejections_create_no_scenario_and_repeated_first_reports_share_one_root(dispatcher_stack) -> None:
    backend = InMemoryRepositoryBackend.factory()
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=backend, scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()
        ).start()
    )

    service = RequestHandling(dispatcher)
    with pytest.raises(ReefError, match="x-reef-scenario"):
        service.accept({}, {"score": 1.0}, request_type=RequestType.REPORT)
    with pytest.raises(ValueError, match=r"inference requests must use infer\(\)"):
        service.accept(
            {"x-reef-scenario": "math"},
            {"model": "reef"},
            request_type=RequestType.INFERENCE,
        )
    registry = dispatcher.lifecycle.registry
    assert registry.get_optional("math") is None
    first = None
    for scenario in ("math", "other", "math"):
        service.accept({"x-reef-scenario": scenario}, {"score": 1.0}, request_type=RequestType.REPORT)
        runtime = registry.get(scenario)
        assert backend(scenario).current() == runtime.repository.current_artifact
        if scenario == "math":
            if first is not None:
                assert runtime is first
            first = runtime


@pytest.mark.integration
def test_repeated_registration_failures_release_the_scenario_and_allow_a_clean_retry(
    dispatcher_stack, tmp_path, monkeypatch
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

    monkeypatch.setattr(RegisterFailingBackend, "register", InMemoryRepositoryBackend.register)
    runtime = dispatcher.lifecycle.registry.get_or_create("math")
    assert dispatcher.lifecycle.registry.get("math") is runtime


@pytest.mark.integration
def test_interleaved_rollout_and_served_calls_keep_receipts_payloads_and_training_separate(
    dispatcher_stack, tmp_path
) -> None:
    dispatcher = dispatcher_stack.enter_context(serving_dispatcher(tmp_path))
    commit_saved_version(dispatcher, "chat", "v1", tmp_path)
    scenario = dispatcher.lifecycle.registry.get_or_create("chat")
    payload = {"model": "reef", "messages": [{"role": "user", "content": "hi"}]}
    receipts = []

    async def backend(artifact: InferenceArtifact, path: str, request_payload: dict) -> dict:
        assert (artifact.artifact_id, path) == (scenario.serving_artifact_id(), "/v1/chat/completions")
        # The engine gets the payload under the served model name.
        assert request_payload == {**payload, "model": SERVED_MODEL}

        return {"choices": [{"message": {"content": "hi"}}], "training": STREAM_TRAINING}

    expected = {"choices": [{"message": {"content": "hi"}}]}

    async def run() -> None:
        async with serving_client(dispatcher, backend) as client:
            await wait_for_inference(client, "chat")
            for rollout in (True, False, True, False, False, True):
                headers = {"x-reef-scenario": "chat"}
                if rollout:
                    headers[ROLLOUT_HEADER] = "1"
                    refused = await client.post(
                        "/v1/chat/completions", headers=headers, json={**payload, "stream": True}
                    )
                    assert refused.status == 400
                    await refused.read()
                response = await client.post("/v1/chat/completions", headers=headers, json=payload)
                assert response.status == 200
                assert await response.json() == expected
                if rollout:
                    assert "x-reef-agent-record-id" not in response.headers
                else:
                    receipts.append(response.headers["x-reef-agent-record-id"])
                records = scenario.records.replay("chat")
                assert [r.agent_record_id for r in records] == receipts
                for record in records:
                    assert record.artifact_id == scenario.serving_artifact_id()
                    assert record.request_type is RequestType.INFERENCE
                    assert record.payload == {**payload, "artifact_id": record.artifact_id, "response": expected}

    asyncio.run(run())
    assert len(set(receipts)) == 3


@pytest.mark.integration
def test_truncated_chat_then_a_live_stream_preserves_delivery_order_and_only_receipts_the_second_call(
    tmp_path,
) -> None:
    first_chunk = b'data: {"choices":[{"delta":{"content":"hello"}}]}\r\n\n'
    final_chunk = b"data: [DONE]\n\r"
    received = {}

    async def run() -> None:
        finish_upstream = asyncio.Event()
        finish_upstream_allowed = asyncio.Event()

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
            if not finish_upstream_allowed.is_set():
                return response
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
                interrupted = await client.post(
                    "/v1/chat/completions", headers={"x-reef-scenario": "chat"}, json=payload
                )
                assert "x-reef-agent-record-id" not in interrupted.headers
                with pytest.raises(ClientPayloadError):
                    await interrupted.read()
                history = dispatcher.lifecycle.registry.get("chat").records
                [partial] = history.replay("chat")
                assert partial.payload["response"]["complete"] is False
                assert partial.payload["response"]["error"] == "the engine's SSE stream ended without a terminal event"
                finish_upstream_allowed.set()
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
                assert history.replay("chat") == (partial,)

                finish_upstream.set()
                metadata_frame = await asyncio.wait_for(
                    response.content.readuntil(b"\n\n"), timeout=STREAM_WAIT_SECONDS
                )
                metadata = json.loads(metadata_frame.removeprefix(b"data: "))
                agent_record_id = metadata["reef"]["agent_record_id"]

                previous, *records = history.replay("chat")
                assert previous == partial and previous.agent_record_id != agent_record_id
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


@pytest.mark.integration
def test_fragmented_messages_preserve_session_and_stop_payload_across_transport_writes(tmp_path) -> None:
    content = b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n'
    stop = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    async def run() -> None:
        release_stop = asyncio.Event()

        async def upstream(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for byte in content:
                await response.write(bytes([byte]))
            await release_stop.wait()
            for byte in stop:
                await response.write(bytes([byte]))
            return response

        async with proxied_client(tmp_path, "/v1/messages", upstream) as (client, dispatcher):
            try:
                response = await client.post(
                    "/v1/messages",
                    headers={"x-reef-scenario": "chat", "X-Reef-Tag-Session": "hw-3", "x-reef-tag-blank": "   "},
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert "x-reef-agent-record-id" not in response.headers
                assert await response.content.readexactly(len(content)) == content
                assert dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat") == ()

                release_stop.set()
                terminal = await response.read()
                metadata = json.loads(terminal.decode().split("data: ", 1)[1])
                assert terminal.startswith(b"event: message_stop")
                assert metadata["type"] == "message_stop"
                assert terminal.count(b"agent_record_id") == 1
                [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
                assert record.agent_record_id == metadata["reef"]["agent_record_id"]
                assert record.payload["response"]["body"] == (content + stop).decode()
                assert record.payload["metadata"]["tags"] == {"session": "hw-3"}  # a blank value is no tag
                assert record.payload["response"]["complete"] is True
            finally:
                release_stop.set()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("tail", ["closed", "done", "open"])
def test_all_responses_tails_end_once_at_completed_and_preserve_every_delta(tmp_path, tail) -> None:
    delta = b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
    completed = b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1"}}\n\n'
    received = {}
    release = asyncio.Event()

    async def upstream(request):
        received["payload"] = await request.json()
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for part in (delta[:7], delta[7:] + delta[:1], delta[1:]):
            await response.write(part)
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
            assert body.startswith(delta * 2)
            assert body.count(b"agent_record_id") == 1
            assert b"[DONE]" not in body
            terminal = body[2 * len(delta) :].decode()
            assert terminal.startswith("event: response.completed\n")
            metadata = json.loads(terminal.split("data: ", 1)[1])
            assert metadata["response"] == {"id": "resp_1"}
            [record] = dispatcher.lifecycle.registry.get_or_create("chat").records.replay("chat")
            assert metadata["reef"]["agent_record_id"] == record.agent_record_id
            assert record.payload["response"]["complete"] is True
            assert record.payload["response"]["message"] == {"role": "assistant", "content": "hihi"}
            assert received["payload"] == {**payload, "model": SERVED_MODEL}

    asyncio.run(run())


def commit_saved_version(dispatcher, scenario: str, version: str, root: Path) -> None:
    """Commit a training step whose weights the trainer saved, so the scenario serves them as ``version``; control
    writes the scenario's ``served_models`` rows in the step of the commit, as a local worker's commit does."""
    checkpoint = root / f"checkpoint-{version}"
    checkpoint.mkdir()
    (checkpoint / "model.txt").write_text(version)
    current = dispatcher.lifecycle.registry.get(scenario)
    current.training_commits.commit(TrainingCommit(state=None, artifact=Artifact.local(checkpoint)))
    dispatcher.lifecycle.scenario_committed(current)


def serving_weight_dispatcher(tmp_path, *, training: bool = False) -> Dispatcher:
    """A weight dispatcher whose scenario "chat" selects the saved version ``sglang-v1``."""
    dispatcher = weight_dispatcher(tmp_path, training=training)
    dispatcher.lifecycle.registry.get_or_create("chat")
    commit_saved_version(dispatcher, "chat", "sglang-v1", tmp_path)
    return dispatcher


@pytest.mark.integration
def test_a_conflict_exhausts_one_retry_and_a_later_recovery_records_only_the_success(
    dispatcher_stack, tmp_path
) -> None:
    """A backend ``abort`` finish reason retries; only the completed response is recorded."""
    calls = []

    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        calls.append(artifact.artifact_id)
        if len(calls) <= 3:
            return {"choices": [{"finish_reason": "abort"}]}
        return {"choices": [{"message": {"content": "hi"}, "meta_info": {"runtime_load_id": "sglang-v1"}}]}

    dispatcher = dispatcher_stack.enter_context(serving_weight_dispatcher(tmp_path))
    head = dispatcher.lifecycle.registry.get_or_create("chat").serving_artifact_id()

    async def run() -> None:
        async with serving_client(dispatcher, backend) as client:
            await wait_for_inference(client, "chat")
            conflict = await client.post(
                "/v1/chat/completions", headers={"x-reef-scenario": "chat"}, json={"messages": []}
            )
            assert conflict.status == 409
            assert "upstream engine aborted the generation" in await conflict.text()
            assert calls == [head, head]
            assert not dispatcher.lifecycle.registry.get("chat").records.replay("chat")
            response = await client.post(
                "/v1/chat/completions", headers={"x-reef-scenario": "chat"}, json={"messages": []}
            )
            assert response.status == 200
            assert await response.json() == {
                "choices": [{"message": {"content": "hi"}, "meta_info": {"runtime_load_id": "sglang-v1"}}]
            }

    asyncio.run(run())
    assert calls == [head] * 4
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
        record_response: dict | None,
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


@pytest.mark.integration
@pytest.mark.parametrize("weights", [False, True])
def test_abort_delivery_never_leaks_a_receipt_across_capture_timing_or_media_type(tmp_path, weights) -> None:
    with closing(serving_weight_dispatcher(tmp_path) if weights else serving_dispatcher(tmp_path)) as dispatcher:
        history = dispatcher.lifecycle.registry.get("chat").records
        ids = []
        for path, record, frames, mime in (
            ("/v1/chat/completions", chat_stream_record("abort"), CHAT_STREAM_FRAMES, "text/event-stream"),
            ("/v1/messages", ABORTED_MESSAGES_RECORD, MESSAGES_STREAM_FRAMES, "text/event-stream"),
            (
                "/v1/chat/completions",
                chat_stream_record("abort"),
                (json.dumps(chat_stream_record("abort")).encode(),),
                "application/json",
            ),
        ):
            for late in (False, True):
                handler = StreamRecordHandler(record, frames, record_before_terminal=late, content_type=mime)
                status, headers, body = post_stream(dispatcher, handler, path)
                assert status == 200 and handler.calls == 1
                assert body == b"".join(frames)
                assert "x-reef-agent-record-id" not in headers
                saved = history.replay("chat")
                last = saved[-1]
                assert last.agent_record_id not in ids
                ids.append(last.agent_record_id)
                assert [r.agent_record_id for r in saved] == ids
                captured = last.payload["response"]
                assert "training" not in captured
                assert captured["stream_delivery"]["complete"] is False
                assert captured["stream_delivery"]["error"] == "upstream engine aborted the generation"


@pytest.mark.integration
def test_only_completed_captures_issue_a_single_matching_receipt_across_turns(tmp_path) -> None:
    with closing(serving_dispatcher(tmp_path)) as dispatcher:
        ids = []
        for reason, handler in (
            ("stop", StreamRecordHandler(chat_stream_record("stop"), CHAT_STREAM_FRAMES, record_before_terminal=True)),
            ("abort", FinalizingStreamHandler(chat_stream_record("abort"))),
            (
                "stop",
                StreamRecordHandler(chat_stream_record("stop"), CHAT_STREAM_FRAMES, record_before_terminal=False),
            ),
            ("stop", FinalizingStreamHandler(chat_stream_record("stop"))),
        ):
            status, headers, body = post_stream(dispatcher, handler, "/v1/chat/completions")
            assert status == 200 and handler.calls == 1
            if isinstance(handler, FinalizingStreamHandler):
                assert handler.exhausted
            history = dispatcher.lifecycle.registry.get("chat").records.replay("chat")
            saved = history[-1]
            assert saved.agent_record_id not in ids
            ids.append(saved.agent_record_id)
            assert [r.agent_record_id for r in history] == ids
            complete = reason == "stop"
            assert body.count(b"agent_record_id") == body.count(saved.agent_record_id.encode()) == int(complete)
            assert "x-reef-agent-record-id" not in headers
            assert body.startswith(CHAT_STREAM_FRAMES[0]) and body.endswith(CHAT_STREAM_FRAMES[-1])
            recorded = saved.payload["response"]
            assert "training" not in recorded
            delivery = recorded["stream_delivery"]
            assert delivery["complete"] is complete
            assert ("error" in delivery) is not complete


@pytest.mark.integration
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
def test_an_interrupted_body_fails_once_and_a_clean_followup_preserves_the_incomplete_record(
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

        assert "x-reef-agent-record-id" not in answer[1]
        healthy = FinalizingStreamHandler(chat_stream_record("stop"))
        status, _, wire = post_stream(dispatcher, healthy, "/v1/chat/completions")
        original, new = dispatcher.lifecycle.registry.get("chat").records.replay("chat")
        assert status == 200 and healthy.calls == 1 and healthy.exhausted
        assert original == saved
        assert saved.agent_record_id.encode() not in wire
        assert wire.count(new.agent_record_id.encode()) == 1
        assert new.payload["response"]["stream_delivery"]["complete"] is True


def fragments(parts: tuple[bytes, ...], width: int) -> tuple[bytes, ...]:
    """A width of zero preserves the original frame boundaries."""
    if width == 0:
        return parts
    wire = b"".join(parts)
    return tuple(wire[i : i + width] for i in range(0, len(wire), width))


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(width=st.integers(1, 143))
@example(width=0)
@example(width=1)
@example(width=1024)
def test_receipts_follow_terminal_semantics_across_arbitrary_transport_boundaries(width: int) -> None:
    abort = b'data: {"choices":[{"finish_reason":"abort"}]}\n\n'
    error = b"event: error\ndata: {}\n\n"
    terminal = b'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1"}}\n\n'
    ignored = b'event: error\ndata: {"error":"ignored tail"}\n\n'
    failure = b'event: error\ndata: {"error":"capture failed"}\n\n'
    chat = "/v1/chat/completions"
    with TemporaryDirectory() as root, closing(serving_dispatcher(Path(root))) as dispatcher:
        ids = []
        for path, parts, capture, broken, ok in (
            (chat, (abort, CHAT_STREAM_FRAMES[-1]), None, False, False),
            (chat, (error, CHAT_STREAM_FRAMES[-1]), None, True, False),
            (chat, (*CHAT_STREAM_FRAMES, failure), chat_stream_record("stop"), True, False),
            ("/v1/responses", (terminal, b"data: [DO", b"NE]\n\n"), None, False, True),
            ("/v1/responses", (terminal, ignored, b"NE]\n\n"), None, False, True),
        ):
            handler = StreamRecordHandler(capture, fragments(parts, width), record_before_terminal=False)
            status, headers, body = post_stream(dispatcher, handler, path, expect_failure=broken)
            history = dispatcher.lifecycle.registry.get("chat").records.replay("chat")
            current = history[-1]
            assert status == 200 and handler.calls == 1
            assert "x-reef-agent-record-id" not in headers
            assert current.agent_record_id not in ids
            ids.append(current.agent_record_id)
            assert [r.agent_record_id for r in history] == ids
            assert body.count(b"agent_record_id") == body.count(current.agent_record_id.encode()) == int(ok)
            recorded = current.payload["response"]
            delivery = recorded["stream_delivery"] if capture else recorded
            assert delivery["complete"] is ok
            if ok:
                assert b"ignored tail" not in body and b"[DONE]" not in body
                assert json.loads(body.split(b"data: ", 1)[1])["response"] == {"id": "r1"}


@pytest.mark.property
@given(order=st.permutations((0, 1, 2)))
@settings(deadline=None, max_examples=6)
def test_each_repository_releases_only_its_own_root_in_any_destruction_order(order) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "root").mkdir()
        backend = InMemoryRepositoryBackend("chat", directory=root / "repository")
        artifact = backend.register(Artifact.local(root / "root"), metadata={})
        repositories = {i: Repository(backend, artifact) for i in range(3)}
        paths = {i: repo.local_root for i, repo in repositories.items()}
        assert len({path for path in paths.values() if path.is_dir()}) == 3
        for index in order:
            repositories.pop(index)
            if paths[index].exists():
                gc.collect()
            assert {i for i, path in paths.items() if path.exists()} == set(repositories)
            assert (root / "root").is_dir()


@pytest.mark.integration
def test_failed_publications_rollback_before_a_successful_commit_on_the_same_runtime(tmp_path) -> None:
    failing = True

    class FailingBackend(InMemoryRepositoryBackend):
        def publish(self, candidate, *, expected_parent, advance_head=True):
            if failing:
                raise ArtifactPublicationError("repository failed")
            return super().publish(candidate, expected_parent=expected_parent, advance_head=advance_head)

    with closing(
        assemble_dispatcher(
            FailingBackend.factory(directory=tmp_path / "repository"),
            local_artifact_dir=tmp_path / "local",
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        runtime = dispatcher.lifecycle.registry.get_or_create("chat")
        assert runtime is not None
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

        failing = False
        runtime.training_commits.commit(TrainingCommit(state={"label": "new"}, artifact=Artifact.local(candidate)))
        assert runtime.commit_number == previous[-1] + 1
        assert runtime.repository.current_artifact != previous[0]
        assert dispatcher.lifecycle.registry.get("chat") is runtime


@pytest.mark.integration
@pytest.mark.parametrize("component", ["harness", "weights"])
def test_the_saved_tag_and_served_snapshot_agree_with_the_actual_engine_call_and_wire_receipt(
    tmp_path, component
) -> None:
    """The inference service records every call against the snapshot that served it: it reads served_models only,
    never the catalog. The snapshot that a session says it runs stays in the record's tags."""

    calls = []
    receipts = []

    async def backend(artifact: InferenceArtifact, path: str, payload: dict) -> dict:
        calls.append(artifact.artifact_id)
        return {"ok": True}

    # A deployment that serves weights, or one whose clients pull a harness while a stub runtime answers their calls.
    live = (
        served_weights_live(serving_runtime())
        if component == "weights"
        else LiveObjects(runtime=serving_runtime(), harness=HarnessFacts(get_adapter("pi")))
    )
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=live,
            local_artifact_dir=tmp_path / "local",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        artifacts = [dispatcher.lifecycle.registry.get_or_create("chat").serving_artifact_id()]
        for version in (1, 2):
            if component == "weights":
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

        async def run():
            async with serving_client(dispatcher, backend) as client:
                await wait_for_inference(client, "chat")
                for tag in (artifacts[1], artifacts[0], "no-such-artifact", None):
                    headers = {"x-reef-scenario": "chat", **({"x-reef-tag-artifact": tag} if tag else {})}
                    response = await client.post("/v1/chat/completions", headers=headers, json={"messages": []})
                    assert response.status == 200
                    assert await response.json() == {"ok": True}
                    receipts.append(response.headers["x-reef-agent-record-id"])
            store = dispatcher.storage.open("chat")
            try:
                rows = [item for item in store.records.replay("chat") if item.request_type is RequestType.INFERENCE]
            finally:
                store.close()
            assert len(set(receipts)) == 4
            assert [r.agent_record_id for r in rows] == receipts
            assert [r.artifact_id for r in rows] == calls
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
    from reef.protocol.records import AgentRecord
    from reef.protocol.reports import ReportValidationError
    from tests.support.conversations import conversation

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
