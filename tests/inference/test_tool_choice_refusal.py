"""A request whose ``tool_choice`` forces a tool is refused, not served without that rule (reef#3317).

SGLang's and vLLM's token-native generate routes take no tool choice, so nothing holds a reply to the tool that
``tool_choice`` requires: the engine got the same body as for ``auto`` and the client got text with a 200. The shared
chat handler refuses the field instead, naming it, for either engine and either chat protocol.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.core.http.errors import translate_errors
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.app import add_inference_routes
from reef.inference.api.row_selection import RowSelection
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.api.startup_status import StartupStatus
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMGenerateClient, VLLMInferenceHandler
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.tokenizers import FakeTokenizer

SCENARIO = "reef-tool-choice"
CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
USER = [{"role": "user", "content": "Record the result."}]


class NoCalls:
    """In place of the engine's own tool parser, for a text that holds no call."""

    def has_tool_call(self, text: str) -> bool:
        del text
        return False

    def parse_non_stream(self, text: str) -> tuple[str, list[Any]]:
        return text, []


class SGLangStubClient(SGLangGenerateClient):
    """SGLang's request and response shapes, with a parser that finds no call."""

    def tool_parser(self, tools, parser_name, tokenizer) -> NoCalls:
        del tools, parser_name, tokenizer
        return NoCalls()


class VLLMStubClient(VLLMGenerateClient):
    """vLLM's request and response shapes, with a parser that finds no call."""

    def tool_parser(self, tools, parser_name, tokenizer) -> NoCalls:
        del tools, parser_name, tokenizer
        return NoCalls()


def chat_body(tool_choice: Any) -> tuple[str, dict[str, Any]]:
    tool = {"type": "function", "function": {"name": "record", "parameters": SCHEMA}}
    return CHAT, {"messages": USER, "max_tokens": 50, "tools": [tool], "tool_choice": tool_choice}


def messages_body(tool_choice: Any) -> tuple[str, dict[str, Any]]:
    tool = {"name": "record", "input_schema": SCHEMA}
    return MESSAGES, {"messages": USER, "max_tokens": 50, "tools": [tool], "tool_choice": tool_choice}


def engine_answer(engine: str) -> web.Response:
    """An engine's buffered answer in text: a model is free to answer in text when nothing holds it."""
    if engine == "sglang":
        meta = {"id": "r", "finish_reason": {"type": "stop"}, "completion_tokens": 2}
        return web.json_response({"text": "Done, it works.", "output_ids": [20, 21], "meta_info": meta})
    entries = [{"token": "", "logprob": -0.1}] * 2
    choice = {"index": 0, "token_ids": [20, 21], "logprobs": {"content": entries}, "finish_reason": "stop"}
    return web.json_response({"request_id": "r", "choices": [choice]})


def handler_for(engine: str, upstream_url: str):
    if engine == "sglang":
        return SGLangInferenceHandler(
            upstream_url, model_path="m", tokenizer=FakeTokenizer(), tool_call_parser="p", client=SGLangStubClient()
        )
    return VLLMInferenceHandler(
        upstream_url, model_path="m", tokenizer=FakeTokenizer(), tool_call_parser="p", client=VLLMStubClient()
    )


def replica_client(tmp_path, handler) -> TestClient:
    """The inference service over ``handler``: the records and the scenario of one served model."""
    storage = SQLiteScenarioStorage(tmp_path / "records")
    coordination = memory_coordination()
    lease = coordination.control_lease.acquire("control-1")
    coordination.served_models.write(
        ScenarioModel(SCENARIO, ACTIVE),
        ServedArtifact("artifact-1", "http://engine.invalid", "engine-model"),
        control_lease_number=lease.number,
    )
    cache, engines = ServedModelsCache(coordination.served_models), FixedEngineClients(handler)
    rows = RowSelection(cache, StartupStatus(cache, coordination.serving_requests, engines))
    replica = InferenceReplica(rows, storage, engines)
    app = web.Application(middlewares=[translate_errors])
    add_inference_routes(app, replica)
    return TestClient(TestServer(app))


@pytest.mark.integration
@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize(
    ("request_body", "forced", "relaxed"),
    [
        (chat_body, "required", "auto"),
        (chat_body, {"type": "function", "function": {"name": "record"}}, "none"),
        (chat_body, "required", None),
        (messages_body, {"type": "any"}, {"type": "auto"}),
        (messages_body, {"type": "tool", "name": "record"}, {"type": "none"}),
    ],
    ids=["chat-auto", "chat-none", "chat-absent", "messages-auto", "messages-none"],
)
def test_a_refused_tool_choice_can_be_relaxed_on_the_same_route(
    tmp_path, engine: str, request_body, forced, relaxed
) -> None:
    async def run() -> None:
        received: list[dict[str, Any]] = []

        async def generate(request: web.Request) -> web.Response:
            received.append(await request.json())
            return engine_answer(engine)

        app = web.Application()
        native = "/generate" if engine == "sglang" else "/inference/v1/generate"
        app.router.add_post(native, generate)
        async with TestServer(app) as server:
            handler = handler_for(engine, str(server.make_url("")).rstrip("/"))
            async with replica_client(tmp_path, handler) as client:
                path, body = request_body(forced)
                body["model"] = "active"
                headers = {"x-reef-scenario": SCENARIO}
                refused = await client.post(path, json=body, headers=headers)
                assert refused.status == 400 and "tool_choice" in await refused.text()
                assert not received

                if relaxed is None:
                    del body["tool_choice"]
                else:
                    body["tool_choice"] = relaxed
                answer = await client.post(path, json=body, headers=headers)
                assert answer.status == 200, await answer.text()
                assert "x-reef-agent-record-id" in answer.headers
                (sent,) = received
                assert "tool_choice" not in sent

    asyncio.run(run())
