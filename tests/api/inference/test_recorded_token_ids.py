"""The record of a call holds the tokens that the model read and sampled, and the client gets them only on request."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import stream_events

from reef.core.serving import ServedArtifact
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.source_calls import sampled_tokens
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.types import InferenceArtifact
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.inference_app import build_inference_app
from tests.support.sglang_chat_capture import FakeTokenizer, generate_server

PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/responses")
CAPTURE_FIELDS = ("tokens", "prompt_length")
TOKEN_FIELDS = ("token_ids", "prompt_token_ids", "training")


def request_body(path: str, *, stream: bool, asks: bool) -> dict[str, Any]:
    body: dict[str, Any] = {"model": "active", "stream": stream}
    if path == "/v1/responses":
        body["input"] = "hello"
    else:
        body |= {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64}
    return {**body, "return_token_ids": True} if asks else body


def holds(value: object, names: tuple[str, ...]) -> bool:
    """Whether an object anywhere in the JSON ``value`` has one of ``names``."""
    if isinstance(value, Mapping):
        return any(name in value or any(holds(child, names) for child in value.values()) for name in names)
    return isinstance(value, list) and any(holds(child, names) for child in value)


async def call_replica(
    handler: InferenceHandler, path: str, body: Mapping[str, Any], *, record_token_ids: bool
) -> tuple[list[Any], AgentRecord]:
    """The JSON objects that the client of one call gets, and the record of the call."""
    with (
        tempfile.TemporaryDirectory() as directory,
        closing(memory_coordination()) as coordination,
        closing(SQLiteScenarioStorage(Path(directory))) as storage,
    ):
        lease = coordination.control_lease.acquire("control-1")
        assert lease is not None
        coordination.served_models.write(
            ScenarioModel("s", ACTIVE),
            ServedArtifact("artifact-1", "http://engine.invalid", "model"),
            control_lease_number=lease.number,
        )
        app = build_inference_app(
            coordination, storage, FixedEngineClients(handler), tokens=None, record_token_ids=record_token_ids
        )
        async with TestClient(TestServer(app)) as client:
            response = await client.post(path, json=body, headers={"x-reef-scenario": "s"})
            wire = await response.read()
            assert response.status == 200, wire
        answer = list(stream_events([wire])) if body["stream"] else [json.loads(wire)]
        with closing(storage.open("s")) as store:
            (record,) = (item for item in store.records.replay("s") if item.request_type is RequestType.INFERENCE)
    return answer, record


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(
    path=st.sampled_from(PATHS),
    stream=st.booleans(),
    asks=st.booleans(),
    record_token_ids=st.booleans(),
    ids=st.lists(st.integers(1, 2**31), min_size=1, max_size=6),
    finish=st.sampled_from(["stop", "length"]),
)
@example(PATHS[0], True, False, True, [20, 21], "stop")
@example(PATHS[1], True, False, True, [20, 21], "stop")
@example(PATHS[2], True, False, True, [20, 21], "stop")
@example(PATHS[2], False, False, True, [20, 21], "stop")
@example(PATHS[0], True, False, False, [20, 21], "stop")
def test_a_record_holds_the_sampled_tokens_and_the_client_only_what_it_asked_for(
    path, stream, asks, record_token_ids, ids, finish
):
    async def generate(request: web.Request) -> web.StreamResponse:
        events = [
            {
                "text": f"t{index}",
                "output_ids": [token],
                "meta_info": {
                    "finish_reason": {"type": finish} if index == len(ids) - 1 else None,
                    "completion_tokens": index + 1,
                    "output_token_logprobs": [[-0.5, token]],
                },
            }
            for index, token in enumerate(ids)
        ]
        if (await request.json()).get("stream"):
            wire = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            return web.Response(text=wire + "data: [DONE]\n\n", content_type="text/event-stream")
        whole = {"output_token_logprobs": [[-0.5, token] for token in ids]}
        return web.json_response(
            {"text": "answer", "output_ids": ids, "meta_info": {**events[-1]["meta_info"], **whole}}
        )

    async def run() -> tuple[list[Any], AgentRecord]:
        async with generate_server(generate) as server:
            handler = SGLangInferenceHandler(
                str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=FakeTokenizer()
            )
            body = request_body(path, stream=stream, asks=asks)
            return await call_replica(handler, path, body, record_token_ids=record_token_ids)

    answer, record = asyncio.run(run())
    assert not holds(answer, ("training",)) and not holds(record.payload, ("training",))
    # The Responses API has no field for token IDs, so its client never gets them.
    gets_ids = asks and path != "/v1/responses"
    assert holds(answer, TOKEN_FIELDS) is gets_ids
    (call,) = [
        found for found in sampled_tokens(make_trajectory([record]).trajectory["steps"]) if found is not None
    ] or [None]
    if record_token_ids or gets_ids:
        assert call is not None
        assert (call.tokens(), call.prompt_length) == ([10, 11, *ids], 2)
    else:
        assert call is None
        assert not holds(record.payload["response"], TOKEN_FIELDS)


class PlainHandler(InferenceHandler):
    """A handler of a backend that gives no token IDs, as a provider's. ``capture`` is the ``training`` field of its
    answer, which a backend can fill with anything."""

    def __init__(self, capture: object) -> None:
        self.capture = capture

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        message = {"role": "assistant", "content": "answer"}
        choices = [{"index": 0, "message": message, "finish_reason": "stop"}]
        extra = {} if self.capture is None else {"training": self.capture}
        return {"object": "chat.completion", "choices": choices, **extra}


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    st.none()
    | st.integers()
    | st.lists(st.integers(), max_size=3)
    | st.fixed_dictionaries(
        {},
        optional={
            "tokens": st.none() | st.text(max_size=3) | st.lists(st.integers(-5, 5), max_size=4),
            "prompt_length": st.none() | st.booleans() | st.integers(-2, 6),
        },
    )
)
@example({"tokens": [1, 2], "prompt_length": 2})
@example({"tokens": [1, 2], "prompt_length": True})
def test_a_call_without_usable_token_ids_keeps_its_text(capture):
    body = request_body(PATHS[0], stream=False, asks=False)
    (answer,), record = asyncio.run(call_replica(PlainHandler(capture), PATHS[0], body, record_token_ids=True))
    assert "training" not in answer
    kept = record.payload["response"]
    assert kept["choices"][0]["message"] == answer["choices"][0]["message"]
    tokens, prompt_length = (capture.get(name) if isinstance(capture, dict) else None for name in CAPTURE_FIELDS)
    usable = isinstance(tokens, list) and type(prompt_length) is int and 0 < prompt_length < len(tokens)
    recorded = {"prompt_token_ids": tokens[:prompt_length], "token_ids": tokens[prompt_length:]} if usable else {}
    found = {**kept, **kept["choices"][0]}
    assert {name: found[name] for name in TOKEN_FIELDS if name in found} == recorded
