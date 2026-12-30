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
from tests.support.coordination import memory_coordination
from tests.support.tokenizers import FakeTokenizer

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


#: One forced choice per chat protocol, its shape in each protocol's own words, and a choice that forces nothing.
FORCING = {
    "chat-completions-required": chat_body("required"),
    "chat-completions-named": chat_body({"type": "function", "function": {"name": "record"}}),
    "messages-any": messages_body({"type": "any"}),
    "messages-tool": messages_body({"type": "tool", "name": "record"}),
}
FREE = {
    "chat-completions-absent": lambda: (
        CHAT,
        {key: value for key, value in chat_body("auto")[1].items() if key != "tool_choice"},
    ),
    "chat-completions-auto": lambda: chat_body("auto"),
    "chat-completions-none": lambda: chat_body("none"),
    "messages-auto": lambda: messages_body({"type": "auto"}),
    "messages-none": lambda: messages_body({"type": "none"}),
}


def engine_answer(engine: str, path: str) -> web.Response:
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


@pytest.mark.unit
@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize("case", sorted(FORCING) + sorted(FREE))
def test_a_forced_tool_choice_is_refused_and_never_reaches_the_engine(tmp_path, engine: str, case: str) -> None:
    """A choice that requires a tool is answered with a 400 that names ``tool_choice``; the engine gets nothing."""

    async def run() -> None:
        received: list[dict[str, Any]] = []

        async def generate(request: web.Request) -> web.Response:
            received.append(await request.json())
            return engine_answer(engine, request.path)

        app = web.Application()
        app.router.add_post("/generate", generate)
        app.router.add_post("/inference/v1/generate", generate)
        async with TestServer(app) as server:
            handler = handler_for(engine, str(server.make_url("")).rstrip("/"))
            client = replica_client(tmp_path, handler)
            async with client:
                path, body = FORCING[case] if case in FORCING else FREE[case]()
                answer = await client.post(
                    path, json={"model": "active", **body}, headers={"x-reef-scenario": SCENARIO}
                )
                text = await answer.text()
        if case in FORCING:
            assert answer.status == 400, text
            assert "tool_choice" in text, text
            assert received == []
        else:
            assert answer.status == 200, text
            assert received

    asyncio.run(run())
