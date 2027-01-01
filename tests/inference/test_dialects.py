"""Calls in the Messages API and the Responses API on a backend that serves Chat Completions."""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any, cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import given
from hypothesis import strategies as st
from reef_client.provider_protocol import SSEFrameDecoder, frame_data
from tests.support.chat_backend import BODIES, PATCH, RESPONSES_BODY, USAGE, ChatBackend, answer_chunks, chunk

from reef.core.chat_requests import BILLING_HEADER, strip_billing_header_blocks
from reef.core.errors import UpstreamStatusError, inference_aborted
from reef.inference import dialects
from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE, anthropic_request
from reef.inference.chat import response_json_schema
from reef.inference.contracts import InferenceHandler
from reef.inference.dialects import (
    BATCH_SECONDS,
    MESSAGES_PATH,
    RESPONSES_PATH,
    DeltaBatch,
    MessagesCall,
    NativeCall,
    event_bytes,
    model_call,
)
from reef.inference.engines.sglang.chat import SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMGenerateClient, VLLMInferenceHandler
from reef.inference.http import InferenceProxyRuntime, UpstreamRequestHeaders
from reef.inference.local_engine import LocalEngineRuntime
from reef.inference.types import InferenceArtifact, converted_apis

BOTH = pytest.mark.parametrize("path", [MESSAGES_PATH, RESPONSES_PATH])


def prepared(backend: InferenceHandler, path: str, **fields: Any):
    return model_call(
        backend, path, {**BODIES[path], **fields}, model_name="engine-name", serving_config={"top_p": 0.9}
    )


def artifact() -> InferenceArtifact:
    return InferenceArtifact("r1", serving_config={"top_p": 0.9})


def send(backend: InferenceHandler, path: str, **fields: Any) -> dict[str, Any]:
    return asyncio.run(prepared(backend, path, **fields).send(artifact()))


def stream(backend: InferenceHandler, path: str, **fields: Any) -> list[dict[str, Any]]:
    """The JSON events of a streamed call, which is read to its end and closed."""

    async def read() -> bytes:
        opened = await prepared(backend, path, stream=True, **fields).open_stream(artifact())
        try:
            return b"".join([part async for part in opened.chunks])
        finally:
            await opened.close()

    return [json.loads(frame_data(frame)) for frame in SSEFrameDecoder().feed(asyncio.run(read()))]


def test_a_backend_with_chat_completions_is_callable_in_every_dialect():
    assert converted_apis(("openai",)) == ("openai", "responses", "anthropic")
    assert converted_apis(("anthropic", "openai")) == ("anthropic", "openai", "responses")
    assert converted_apis(("anthropic",)) == ("anthropic",)


def test_the_built_in_engines_accept_every_dialect():
    engine = LocalEngineRuntime(
        command=["serve", "{model_path}", "{served_model_name}"],
        base_url="http://127.0.0.1:1",
        health_path="/health",
        ready_timeout_seconds=1,
    )
    assert engine.inference_handler.native_apis == ("openai",)
    # Only a call through Reef is converted: the engine's own endpoint serves one dialect.
    assert (engine.apis, engine.client_apis) == (("openai",), ("openai", "responses", "anthropic"))
    # A provider whose dialects are not configured keeps its calls as they are, and claims one dialect.
    assert InferenceProxyRuntime(base_url="http://provider").client_apis == ("openai",)


def test_a_call_that_the_backend_serves_itself_is_not_converted():
    undeclared = InferenceProxyRuntime(base_url="http://provider").inference_handler
    declared = InferenceProxyRuntime(base_url="http://provider", apis=("openai", "anthropic")).inference_handler
    chat_free = InferenceProxyRuntime(base_url="http://provider", apis=("anthropic",)).inference_handler
    for handler, path in (
        (undeclared, MESSAGES_PATH),
        (undeclared, RESPONSES_PATH),
        (declared, MESSAGES_PATH),
        (chat_free, RESPONSES_PATH),
        (ChatBackend(), "/v1/chat/completions"),
        (ChatBackend(), "/v1/messages/count_tokens"),
    ):
        assert isinstance(model_call(handler, path, {}, model_name=None, serving_config={}), NativeCall)
    assert not isinstance(
        model_call(declared, RESPONSES_PATH, RESPONSES_BODY, model_name=None, serving_config={}), NativeCall
    )


def test_a_buffered_message_keeps_reasoning_tools_and_cached_tokens():
    reply = send(ChatBackend(), MESSAGES_PATH)
    assert reply["content"] == [
        {"type": "thinking", "thinking": "let me think", "signature": LOCAL_THINKING_SIGNATURE},
        {"type": "text", "text": "Hello"},
        {"type": "tool_use", "id": "call_a", "name": "shell", "input": {"cmd": "ls"}},
        {"type": "tool_use", "id": "call_b", "name": "apply_patch", "input": {"content": PATCH}},
    ]
    assert reply["stop_reason"] == "tool_use"
    usage = reply["usage"]
    assert (usage["input_tokens"], usage["cache_read_input_tokens"], usage["output_tokens"]) == (36, 64, 20)


def test_a_streamed_message_builds_the_same_reply():
    events = stream(ChatBackend(), MESSAGES_PATH)
    assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop"
    blocks = [event["content_block"]["type"] for event in events if event["type"] == "content_block_start"]
    assert blocks == ["thinking", "text", "tool_use", "tool_use"]
    thinking_events = [event for event in events if event.get("index") == 0]
    thinking_types = [
        event["delta"]["type"] if event["type"] == "content_block_delta" else event["type"]
        for event in thinking_events
    ]
    assert thinking_types[-2:] == ["signature_delta", "content_block_stop"]
    assert thinking_events[-2]["delta"]["signature"] == LOCAL_THINKING_SIGNATURE
    arguments: dict[int, str] = {}
    for event in events:
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "input_json_delta":
            arguments[event["index"]] = arguments.get(event["index"], "") + event["delta"]["partial_json"]
    assert [json.loads(value) for value in arguments.values()] == [{"cmd": "ls"}, {"content": PATCH}]
    final = next(event for event in events if event["type"] == "message_delta")
    assert final["delta"]["stop_reason"] == "tool_use" and final["usage"]["output_tokens"] == 20


def test_a_buffered_response_returns_a_custom_tool_call_as_text():
    reply = send(ChatBackend(), RESPONSES_PATH)
    reasoning, message, shell, patch = reply["output"]
    assert reasoning["summary"] == [{"type": "summary_text", "text": "let me think"}]
    assert message["content"][0]["text"] == "Hello"
    assert (shell["type"], shell["call_id"], json.loads(shell["arguments"])) == (
        "function_call",
        "call_a",
        {"cmd": "ls"},
    )
    assert (patch["type"], patch["call_id"], patch["input"]) == ("custom_tool_call", "call_b", PATCH)
    assert reply["status"] == "completed" and reply["usage"]["input_tokens_details"]["cached_tokens"] == 64


def test_the_items_of_a_streamed_response_go_back_as_the_next_turn():
    """Codex builds its history from the finished items of the stream. The next call must carry the reasoning, the
    text and both tool calls in one assistant message, each tool result after it."""
    backend = ChatBackend()
    events = stream(backend, RESPONSES_PATH, reasoning={"effort": "low"})
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    assert events[0]["type"] == "response.created" and events[-1]["type"] == "response.completed"
    started = next(event["item"] for event in events if event["type"] == "response.output_item.added")
    assert (started["type"], started["summary"]) == ("reasoning", [])
    items = [event["item"] for event in events if event["type"] == "response.output_item.done"]
    assert [item["type"] for item in items] == ["reasoning", "message", "function_call", "custom_tool_call"]
    assert [event["output_index"] for event in events if event["type"] == "response.output_item.done"] == list(
        range(4)
    )
    assert [item["type"] for item in items] == [item["type"] for item in events[-1]["response"]["output"]]
    reasoning = events[-1]["response"]["output"][0]
    assert reasoning["type"] == "reasoning" and reasoning["summary"][0]["text"] == "let me think"

    send(
        backend,
        RESPONSES_PATH,
        input=[
            *RESPONSES_BODY["input"],
            *items,
            {"type": "function_call_output", "call_id": "call_a", "output": "files"},
            {"type": "custom_tool_call_output", "call_id": "call_b", "output": "done"},
        ],
    )
    user, assistant, files, done = backend.bodies[-1]["messages"]
    assert user == {"role": "user", "content": "hi"}
    assert (assistant["content"], assistant["reasoning_content"]) == ("Hello", "let me think")
    calls = [(call["id"], json.loads(call["function"]["arguments"])) for call in assistant["tool_calls"]]
    assert calls == [("call_a", {"cmd": "ls"}), ("call_b", {"content": PATCH})]
    assert (files["tool_call_id"], files["content"]) == ("call_a", "files")
    assert (done["tool_call_id"], done["content"]) == ("call_b", "done")


def test_the_history_of_a_message_call_reaches_the_backend():
    backend = ChatBackend()
    send(
        backend,
        MESSAGES_PATH,
        system=[
            {"type": "text", "text": "x-anthropic-billing-header: cch=1a2b;"},
            {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}},
        ],
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": ""},
                    {"type": "tool_use", "id": "t1", "name": "shell", "input": {"cmd": "ls"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "files"}]},
                    {"type": "text", "text": "go on"},
                ],
            },
        ],
    )
    system, look, assistant, result, go_on = backend.bodies[0]["messages"]
    assert system == {"role": "system", "content": "Be brief."}
    assert look["content"][1]["image_url"]["url"] == "data:image/png;base64,AAAA"
    assert assistant["reasoning_content"] == "hmm" and "thinking_blocks" not in assistant
    assert (result["role"], result["tool_call_id"], result["content"]) == ("tool", "t1", "files")
    assert go_on == {"role": "user", "content": "go on"}


@BOTH
def test_the_backend_gets_its_own_values_and_the_record_keeps_the_dialect(path):
    backend = ChatBackend()
    call = prepared(backend, path, temperature=1.0, min_p=0.1)
    asyncio.run(call.send(artifact()))
    body = backend.bodies[0]
    assert (body["model"], body["temperature"], body["top_p"], body["min_p"]) == ("engine-name", 0.2, 0.9, 0.1)
    assert call.recorded == {**BODIES[path], "temperature": 0.2, "top_p": 0.9, "min_p": 0.1}


@BOTH
def test_a_field_that_litellm_reads_as_its_own_setting_goes_to_the_backend(path):
    """A client must not steer LiteLLM: these fields would send the call elsewhere or answer it without a model."""
    backend = ChatBackend()
    reply = send(backend, path, api_base="http://elsewhere", mock_response="mocked", num_retries=3)
    assert "mocked" not in json.dumps(reply)
    assert len(backend.bodies) == 1 and backend.bodies[0]["api_base"] == "http://elsewhere"


def test_only_the_client_sets_a_reasoning_effort():
    backend = ChatBackend()
    send(backend, MESSAGES_PATH, thinking={"type": "enabled", "budget_tokens": 1024})
    send(backend, MESSAGES_PATH, output_config={"effort": "low"})
    send(backend, RESPONSES_PATH, reasoning={"summary": "auto"})
    send(backend, RESPONSES_PATH, reasoning={"effort": "low"})
    # Claude Code and Codex send an effort by default. One that the backend does not know must not fail the call.
    send(backend, MESSAGES_PATH, output_config={"effort": "max"})
    send(backend, RESPONSES_PATH, reasoning={"effort": "max"})
    assert [body.get("reasoning_effort") for body in backend.bodies] == [None, "low", None, "low", None, None]


@pytest.mark.parametrize("kind", ["disabled", "between_tools"])
def test_a_message_call_can_turn_thinking_off(kind):
    """Claude Code checks each command with 64 tokens and no thinking. With thinking, the check got no answer."""
    backend = ChatBackend()
    send(backend, MESSAGES_PATH, thinking={"type": kind}, output_config={"effort": "low"})
    assert backend.bodies[0]["reasoning_effort"] == "none"


class StrictModel(ChatBackend):
    """A backend whose model refuses the reasoning effort ``high`` and a system message after the first message, as the
    chat template of Qwen3.8 does."""

    def take(self, path: str, payload: dict[str, Any]) -> None:
        super().take(path, payload)
        if payload.get("reasoning_effort") == "high":
            raise UpstreamStatusError("Unexpected reasoning effort high.", status=400)
        if any(message["role"] == "system" for message in payload["messages"][1:]):
            raise UpstreamStatusError("System message must be at the beginning.", status=400)


@BOTH
@pytest.mark.parametrize("streams", [False, True])
def test_an_effort_that_the_model_refuses_is_left_out(path, streams):
    model = StrictModel()
    effort = {"output_config": {"effort": "high"}} if path == MESSAGES_PATH else {"reasoning": {"effort": "high"}}
    (stream if streams else send)(model, path, **effort)
    assert [body.get("reasoning_effort") for body in model.bodies] == ["high", None]
    # Another refusal is not a reason to send the call again.
    model = ChatBackend(refusal=UpstreamStatusError("the context is too long", status=400))
    with pytest.raises(UpstreamStatusError, match="too long"):
        send(model, path, **effort)
    assert len(model.bodies) == 1


def test_system_messages_are_one_at_the_start():
    model = StrictModel()
    developer = {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Use skills."}]}
    later = {**developer, "content": [{"type": "input_text", "text": "Network is off."}]}
    send(model, RESPONSES_PATH, instructions="Be brief.", input=[developer, *RESPONSES_BODY["input"], later])
    assert model.bodies[0]["messages"] == [
        {"role": "system", "content": "Be brief.\n\nUse skills."},
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "[System message, not from the user]\nNetwork is off."},
    ]


@BOTH
def test_a_body_that_the_handler_refuses_is_a_400(path):
    backend = ChatBackend()
    with pytest.raises(UpstreamStatusError, match="seed is fixed") as refused:
        send(backend, path, seed=1)
    assert refused.value.status == 400 and backend.bodies == []


def test_a_tool_of_a_namespace_keeps_its_namespace():
    """Codex groups its sub-agent tools in a namespace."""
    backend = ChatBackend()
    backend.choice = {
        "index": 0,
        "finish_reason": "tool_calls",
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "agents__spawn", "arguments": "{}"}}
            ],
        },
    }
    spawn = {"type": "function", "name": "spawn", "parameters": {"type": "object", "properties": {}}}
    tools = [{"type": "namespace", "name": "agents", "description": "Sub-agents.", "tools": [spawn]}]
    (item,) = send(backend, RESPONSES_PATH, tools=tools)["output"]
    assert (item["type"], item["namespace"], item["name"]) == ("function_call", "agents", "spawn")
    output = {"type": "function_call_output", "call_id": "call_a", "output": "started"}
    send(backend, RESPONSES_PATH, tools=tools, input=[*RESPONSES_BODY["input"], item, output])
    assert backend.bodies[0]["tools"][0]["function"]["name"] == "agents__spawn"
    assert backend.bodies[1]["messages"][1]["tool_calls"][0]["function"]["name"] == "agents__spawn"


def test_a_responses_call_can_ask_for_text_or_any_json_object():
    backend = ChatBackend()
    send(backend, RESPONSES_PATH, text={"format": {"type": "text"}})
    send(backend, RESPONSES_PATH, text={"format": {"type": "json_object"}})
    assert [body.get("response_format") for body in backend.bodies] == [None, {"type": "json_object"}]


def test_a_json_schema_reaches_the_backend_from_both_dialects():
    backend = ChatBackend()
    schema = {"type": "object", "properties": {}}
    send(backend, MESSAGES_PATH, output_config={"format": {"type": "json_schema", "schema": schema}})
    send(backend, RESPONSES_PATH, text={"format": {"type": "json_schema", "name": "out", "schema": schema}})
    assert [body["response_format"]["json_schema"]["schema"] for body in backend.bodies] == [schema, schema]


@pytest.mark.parametrize(
    ("path", "fields", "named"),
    [
        (MESSAGES_PATH, {"mcp_servers": []}, "mcp_servers"),
        (MESSAGES_PATH, {"max_tokens": None}, "max_tokens"),
        (MESSAGES_PATH, {"messages": []}, "messages"),
        (MESSAGES_PATH, {"messages": "hi"}, "messages"),
        (MESSAGES_PATH, {"messages": [{"role": "tool", "content": "x"}]}, "role 'tool'"),
        (MESSAGES_PATH, {"messages": [{"role": "user", "content": [{"type": "document"}]}]}, "'document'"),
        (MESSAGES_PATH, {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}, "web_search_20250305"),
        (MESSAGES_PATH, {"output_config": {"format": {"type": "xml"}}}, "output_config.format"),
        (RESPONSES_PATH, {"previous_response_id": "resp_1"}, "previous_response_id"),
        (RESPONSES_PATH, {"text": "json"}, "text"),
        (RESPONSES_PATH, {"text": {"format": "json_schema"}}, "text.format"),
        (RESPONSES_PATH, {"text": {"format": {"type": "xml"}}}, "text.format"),
        (RESPONSES_PATH, {"text": {"format": {"type": "json_schema", "name": "out"}}}, "schema object"),
        (RESPONSES_PATH, {"input": []}, "input"),
        (RESPONSES_PATH, {"input": [{"type": "item_reference", "id": "x"}]}, "'item_reference'"),
        (RESPONSES_PATH, {"tools": [{"type": "web_search"}]}, "'web_search'"),
        (RESPONSES_PATH, {"tools": [{"type": "namespace", "tools": [{"type": "mcp"}]}]}, "'mcp'"),
    ],
)
def test_a_request_that_chat_completions_cannot_express_is_a_400_that_names_it(path, fields, named):
    backend = ChatBackend()
    with pytest.raises(UpstreamStatusError) as refused:
        send(backend, path, **fields)
    assert refused.value.status == 400 and named in str(refused.value)
    assert backend.bodies == []


@BOTH
@pytest.mark.parametrize("streams", [False, True])
def test_a_refusal_of_the_backend_is_raised_unchanged_after_one_call(path, streams):
    refusal = UpstreamStatusError("the context is too long", status=429, retry_after_seconds=7.0)
    backend = ChatBackend(refusal=refusal)
    with pytest.raises(UpstreamStatusError) as raised:
        (stream if streams else send)(backend, path)
    assert raised.value is refusal and len(backend.bodies) == 1


@BOTH
@pytest.mark.parametrize(
    "ending",
    [
        ConnectionResetError("reset"),
        # The read of a stream that went silent for longer than ``stream_idle_timeout_s``.
        TimeoutError("the provider's stream sent nothing for 0.3 seconds"),
        b'data: {"error": {"message": "engine died"}}\n\n',
        None,
    ],
    ids=["transport", "silent", "error-frame", "no-done"],
)
def test_a_stream_that_fails_ends_with_an_error_and_without_a_terminal_event(path, ending):
    backend = ChatBackend(frames=[*answer_chunks()[:5], *([] if ending is None else [ending])])
    events = stream(backend, path)
    assert events[-1]["type"] == "error"
    assert not {"message_stop", "response.completed", "response.incomplete"} & {event["type"] for event in events}
    assert backend.closed == 1


@BOTH
# A silent read before the first frame raises TimeoutError, which the model routes answer with 504.
@pytest.mark.parametrize("lost", [ConnectionResetError("reset"), TimeoutError("silent")], ids=["reset", "silent"])
def test_a_stream_that_fails_before_its_first_frame_raises_the_backends_error(path, lost):
    backend = ChatBackend(frames=[lost])
    with pytest.raises(type(lost)) as raised:
        stream(backend, path)
    assert raised.value is lost and backend.closed == 1


@BOTH
def test_a_client_that_leaves_closes_the_backends_stream(path):
    backend = ChatBackend()

    async def leave() -> None:
        opened = await prepared(backend, path, stream=True).open_stream(artifact())
        await anext(aiter(opened.chunks))
        await opened.close()

    asyncio.run(leave())
    assert backend.closed == 1 and backend.sent_frames < len(backend.frames)


@BOTH
def test_a_model_may_repeat_a_token(path, monkeypatch):
    monkeypatch.setattr(dialects, "BATCH_SECONDS", 0.0)
    frames = [*[chunk({"content": "ha"}) for _ in range(300)], chunk({}, "stop"), b"data: [DONE]\n\n"]
    events = stream(ChatBackend(frames=frames), path)
    assert events[-1]["type"] in ("message_stop", "response.completed")


@BOTH
def test_a_model_may_write_the_end_marker_of_a_stream(path, monkeypatch):
    monkeypatch.setattr(dialects, "BATCH_SECONDS", 0.0)
    parts = ['print("', "[DONE]", '") data: ', "[DONE]", " end"]
    frames = [*[chunk({"content": part}) for part in parts], chunk({}, "stop"), b"data: [DONE]\n\n"]
    events = stream(ChatBackend(frames=frames), path)
    if path == MESSAGES_PATH:
        texts = [event["delta"]["text"] for event in events if event["type"] == "content_block_delta"]
    else:
        texts = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
    assert "".join(texts) == "".join(parts)
    assert events[-1]["type"] in ("message_stop", "response.completed")


def test_a_reply_cut_by_the_token_limit_says_so():
    frames = answer_chunks("length")
    messages, responses = (stream(ChatBackend(frames=frames), path) for path in (MESSAGES_PATH, RESPONSES_PATH))
    assert messages[-2]["delta"]["stop_reason"] == "max_tokens"
    assert responses[-1]["type"] == "response.incomplete"


@BOTH
def test_an_engine_abort_keeps_its_name(path):
    backend = ChatBackend()
    backend.choice = {"index": 0, "finish_reason": "abort", "message": {"role": "assistant", "content": "par"}}
    assert inference_aborted(send(backend, path))


def test_a_streamed_abort_after_extra_whitespace_is_still_an_abort():
    async def chunks():
        yield b'data:  {"choices": [{"index": 0, "delta": {}, "finish_reason": "abort"}]}\n\n'

    async def read() -> None:
        exchange = dialects.ChatExchange(cast(Any, None), InferenceArtifact("a1"))
        async for _ in exchange.frames(chunks()):
            pass

    with pytest.raises(UpstreamStatusError) as raised:
        asyncio.run(read())
    assert raised.value.status == 409


def test_the_requested_log_probabilities_come_back():
    backend = ChatBackend()
    entries = [{"token": "Hello", "logprob": -0.5, "bytes": None, "top_logprobs": []}]
    backend.choice = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Hello"},
        "logprobs": {"content": entries},
        "token_ids": [7],
    }
    message = send(backend, MESSAGES_PATH, logprobs=True, return_token_ids=True)
    response = send(backend, RESPONSES_PATH, include=["message.output_text.logprobs"])
    assert (message["logprobs"], message["token_ids"]) == ({"content": entries}, [7])
    assert response["output"][0]["content"][0]["logprobs"] == entries
    assert [body["logprobs"] for body in backend.bodies] == [True, True]


def test_the_requested_log_probabilities_come_back_at_the_end_of_a_stream():
    entries = [{"token": token, "logprob": -0.5, "bytes": None, "top_logprobs": []} for token in ("Hel", "lo")]
    choices = [
        [{"index": 0, "delta": {"content": entry["token"]}, "logprobs": {"content": [entry]}, "token_ids": [7 + n]}]
        for n, entry in enumerate(entries)
    ]
    frames = [
        chunk({"role": "assistant"}, prompt_token_ids=[1, 2]),
        *(chunk(choices=choice) for choice in choices),
        chunk({}, "stop"),
        chunk(usage=USAGE),
        b"data: [DONE]\n\n",
    ]
    message = stream(ChatBackend(frames=frames), MESSAGES_PATH, logprobs=True, return_token_ids=True)[-2]
    assert message["type"] == "message_delta" and message["logprobs"] == {"content": entries}
    assert (message["prompt_token_ids"], message["token_ids"]) == ([1, 2], [7, 8])
    include = ["message.output_text.logprobs"]
    response = stream(ChatBackend(frames=frames), RESPONSES_PATH, include=include)[-1]["response"]
    assert response["output"][0]["content"][0]["logprobs"] == entries


@BOTH
def test_text_that_arrives_together_is_converted_together(path):
    """Each event costs the event loop the same, so a stream of single tokens must not become as many events."""
    texts = [f"t{index} " for index in range(200)]
    thoughts = [chunk({"reasoning_content": text}) for text in texts]
    words = [chunk({"content": text}) for text in texts]
    frames = [chunk({"role": "assistant"}), *thoughts, *words, chunk({}, "stop"), chunk(usage=USAGE)]
    events = stream(ChatBackend(frames=[*frames, b"data: [DONE]\n\n"]), path)
    assert len(events) < 100
    deltas = [event["delta"] for event in events if "delta" in event and event["type"] != "message_delta"]
    if path == MESSAGES_PATH:
        thinking = "".join(delta.get("thinking", "") for delta in deltas)
        text = "".join(delta.get("text", "") for delta in deltas)
    else:
        kinds = {"response.reasoning_summary_text.delta": "", "response.output_text.delta": ""}
        for event in events:
            if event["type"] in kinds:
                kinds[event["type"]] += event["delta"]
        thinking, text = kinds.values()
    assert (thinking, text) == ("".join(texts), "".join(texts))


def test_a_batch_sends_the_first_text_at_once_and_later_text_after_the_wait():
    def text(frame: bytes | None) -> str | None:
        return None if frame is None else json.loads(frame_data(frame))["choices"][0]["delta"]["content"]

    batch, key = DeltaBatch(), ("content", 0)
    assert text(batch.add({}, key, "a", 10.0)) == "a"
    assert batch.add({}, key, "b", 10.01) is None
    assert batch.add({}, key, "c", 10.05) is None
    assert text(batch.add({}, key, "d", 10.01 + BATCH_SECONDS)) == "bcd"
    assert batch.add({}, key, "e", 10.02 + BATCH_SECONDS) is None
    # Another text goes on in its own event, after the one that waits.
    assert text(batch.add({}, ("reasoning_content", 0), "f", 10.03 + BATCH_SECONDS)) == "e"
    assert json.loads(frame_data(batch.take()))["choices"][0]["delta"] == {"reasoning_content": "f"}
    assert batch.take() is None


@BOTH
def test_a_call_can_be_sent_again(path):
    backend = ChatBackend(refusal=UpstreamStatusError("busy", status=503))
    call = prepared(backend, path)

    async def twice() -> dict[str, Any]:
        with pytest.raises(UpstreamStatusError):
            await call.send(artifact())
        backend.refusal = None
        return await call.send(artifact())

    assert asyncio.run(twice())["model"]
    assert backend.bodies[0] == backend.bodies[1]


@given(st.lists(st.from_regex("[A-Za-z0-9_-]{1,24}", fullmatch=True), min_size=2, max_size=5), st.booleans())
def test_session_keys_route_native_calls_without_overwriting_configured_headers(keys, custom):
    from reef.inference.chat import TokenNativeChatHandler
    from reef.inference.types import REQUEST_SESSION_KEY, InferenceArtifact

    class DummyClient:
        generate_path = "/generate"
        error_label = "dummy"

    class ConfiguredHeaders(UpstreamRequestHeaders):
        def headers(self, artifact, path):
            return {"X-SMG-Routing-Key": "configured"} if custom else {}

    handler = TokenNativeChatHandler(
        "http://engine", client=DummyClient(), model_path="m", request_headers=ConfiguredHeaders()
    )

    def headers():
        return handler.post_arguments(InferenceArtifact("a1"), "/generate", {"input_ids": [1]})["headers"]

    original = headers()
    assert "x-session-id" not in original and "x-reef-session-key" not in original
    assert "x-smg-routing-key" not in original
    for key in keys:
        token = REQUEST_SESSION_KEY.set(key)
        try:
            for _ in range(2):
                sent = headers()
                assert sent["x-session-id"] == sent["x-reef-session-key"] == key
                sticky = [value for name, value in sent.items() if name.lower() == "x-smg-routing-key"]
                assert sticky == ["configured" if custom else key]
        finally:
            REQUEST_SESSION_KEY.reset(token)
        assert headers() == original


class MessageTokenTokenizer:
    """Tokenizer that encodes the JSON-serialized chat messages so prompt IDs change with every rendered character."""

    def __init__(self) -> None:
        self.rendered_messages: list[list[dict[str, Any]]] = []
        self.rendered_kwargs: list[dict[str, Any]] = []

    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, tokenize: bool, add_generation_prompt: bool, **kwargs: Any
    ) -> list[int]:
        assert tokenize is True and add_generation_prompt is True
        self.rendered_messages.append(messages)
        self.rendered_kwargs.append(kwargs)
        return [ord(char) for char in json.dumps(messages, ensure_ascii=False)]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return "".join(chr(token) for token in token_ids)


def billing_message_body(system: Any) -> dict[str, Any]:
    return {
        "model": "served-model",
        "max_tokens": 2,
        "system": system,
        "messages": [{"role": "user", "content": "hi"}],
    }


def test_anthropic_request_strips_billing_header_blocks_matching_dialects() -> None:
    first_payload = billing_message_body(
        [
            {"type": "text", "text": f"{BILLING_HEADER} cc_version=1.0; cch=abcd1234;"},
            {"type": "text", "text": "You are concise."},
        ]
    )
    second_payload = billing_message_body(
        [
            {"type": "text", "text": f"{BILLING_HEADER} cc_version=1.0; cch=ef567890;"},
            {"type": "text", "text": "You are concise."},
        ]
    )
    original_first = copy.deepcopy(first_payload)
    first_request = anthropic_request(first_payload)
    second_request = anthropic_request(second_payload)
    assert first_request == second_request
    assert first_request["messages"] == [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "hi"},
    ]
    assert first_payload == original_first

    only_header = billing_message_body([{"type": "text", "text": f"{BILLING_HEADER} cc_version=1.0; cch=only;"}])
    assert anthropic_request(only_header)["messages"] == [{"role": "user", "content": "hi"}]

    # Match dialects.py: validate block type first, match exact case and no leading whitespace, leave strings intact.
    with pytest.raises(ValueError, match="supports only text blocks"):
        anthropic_request(billing_message_body([{"type": "image", "text": f"{BILLING_HEADER} cch=1;"}]))
    for kept in (
        [{"type": "text", "text": f" {BILLING_HEADER} cch=1;"}],
        [{"type": "text", "text": f"{BILLING_HEADER.upper()} cch=1;"}],
        f"{BILLING_HEADER} cch=1;",
    ):
        expected = kept[0]["text"] if isinstance(kept, list) else kept
        assert anthropic_request(billing_message_body(kept))["messages"][0] == {"role": "system", "content": expected}

    # The shared helper must not mutate the input sequence.
    blocks = [{"type": "text", "text": f"{BILLING_HEADER} cch=1;"}, {"type": "text", "text": "Keep me."}]
    assert strip_billing_header_blocks(blocks) == [{"type": "text", "text": "Keep me."}]
    assert len(blocks) == 2


@pytest.mark.parametrize(
    ("handler_type", "generate_path"),
    [
        (SGLangInferenceHandler, "/generate"),
        (VLLMInferenceHandler, "/inference/v1/generate"),
    ],
)
def test_native_anthropic_handlers_strip_billing_header_and_keep_recorded_body(
    handler_type: type[SGLangInferenceHandler] | type[VLLMInferenceHandler],
    generate_path: str,
) -> None:
    async def run() -> None:
        received_prompt_ids: list[list[int]] = []

        async def generate(request: web.Request) -> web.Response:
            body = await request.json()
            if handler_type is SGLangInferenceHandler:
                received_prompt_ids.append(body["input_ids"])
                return web.json_response(
                    {
                        "text": "ok",
                        "meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[-0.1, 65]]},
                    }
                )
            prompt_ids = body["token_ids"]
            received_prompt_ids.append(prompt_ids)
            return web.json_response(
                {
                    "request_id": "req-1",
                    "model": "served-model",
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": [65],
                            "logprobs": {"content": [{"token": "A", "logprob": -0.1, "bytes": None}]},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": 1, "total_tokens": 1},
                }
            )

        app = web.Application()
        app.router.add_post(generate_path, generate)
        async with TestServer(app) as server:
            tokenizer = MessageTokenTokenizer()
            handler = handler_type(str(server.make_url("")).rstrip("/"), model_path="model", tokenizer=tokenizer)
            first_body = billing_message_body(
                [
                    {"type": "text", "text": f"{BILLING_HEADER} cc_version=1.0; cch=aaaa1111;"},
                    {"type": "text", "text": "You are helpful."},
                ]
            )
            second_body = billing_message_body(
                [
                    {"type": "text", "text": f"{BILLING_HEADER} cc_version=1.0; cch=bbbb2222;"},
                    {"type": "text", "text": "You are helpful."},
                ]
            )
            only_header_body = billing_message_body(
                [{"type": "text", "text": f"{BILLING_HEADER} cc_version=1.0; cch=cccc3333;"}]
            )
            expected_first = copy.deepcopy(first_body)
            expected_second = copy.deepcopy(second_body)

            first_call = model_call(handler, MESSAGES_PATH, first_body, model_name=None, serving_config={})
            second_call = model_call(handler, MESSAGES_PATH, second_body, model_name=None, serving_config={})
            assert isinstance(first_call, NativeCall) and isinstance(second_call, NativeCall)
            await first_call.send(artifact())
            await second_call.send(artifact())

            assert first_call.recorded == expected_first
            assert second_call.recorded == expected_second
            assert received_prompt_ids[0] == received_prompt_ids[1]

            first_count = await handler.inference(artifact(), "/v1/messages/count_tokens", first_body)
            second_count = await handler.inference(artifact(), "/v1/messages/count_tokens", second_body)
            assert first_count == second_count == {"input_tokens": len(received_prompt_ids[0])}

            await handler.inference(artifact(), MESSAGES_PATH, only_header_body)
            assert tokenizer.rendered_messages[-1] == [{"role": "user", "content": "hi"}]
            only_header_count = await handler.inference(artifact(), "/v1/messages/count_tokens", only_header_body)
            assert only_header_count == {"input_tokens": len(received_prompt_ids[-1])}

    asyncio.run(run())


def test_anthropic_request_names_thinking_off_as_reasoning_effort_none() -> None:
    body = {"model": "m", "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]}
    for kind in ("disabled", "between_tools"):
        assert anthropic_request({**body, "thinking": {"type": kind}})["reasoning_effort"] == "none"
    assert "reasoning_effort" not in anthropic_request({**body, "thinking": {"type": "enabled"}})


@pytest.mark.parametrize(
    "handler_type",
    [SGLangInferenceHandler, VLLMInferenceHandler],
)
@pytest.mark.parametrize(
    ("path", "payload"),
    [
        (
            MESSAGES_PATH,
            {
                "model": "m",
                "max_tokens": 2,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
            },
        ),
        (
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"},
        ),
    ],
)
def test_native_chat_handlers_render_a_prompt_with_thinking_off(
    handler_type: type[SGLangInferenceHandler] | type[VLLMInferenceHandler],
    path: str,
    payload: dict[str, Any],
) -> None:
    """The engine takes the call itself, so its prompt renderer must apply the request's thinking-off field."""
    tokenizer = MessageTokenTokenizer()
    handler = handler_type("http://engine", model_path="model", tokenizer=tokenizer)
    handler._chat_call(path, payload)
    assert tokenizer.rendered_kwargs[-1].get("enable_thinking") is False


def test_chat_exchange_reads_an_error_object_after_a_second_space() -> None:
    exchange = dialects.ChatExchange(prepared(ChatBackend(), MESSAGES_PATH), artifact())  # type: ignore[arg-type]

    async def chunks():
        yield b'data:  {"error":{"message":"boom"}}\n\n'
        yield b"data: [DONE]\n\n"

    async def run() -> None:
        async for _ in exchange.frames(chunks()):
            pass

    with pytest.raises(UpstreamStatusError, match="stream error"):
        asyncio.run(run())
    assert isinstance(exchange.failure, UpstreamStatusError)


@BOTH
def test_a_buffered_converted_call_closes_its_http_client(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    exchanges: list[dialects.ChatExchange] = []
    clients: list[Any] = []
    exchange_type, settings_of = dialects.ChatExchange, dialects.litellm_settings

    def noted_exchange(*args: Any) -> dialects.ChatExchange:
        exchange = exchange_type(*args)
        exchanges.append(exchange)
        return exchange

    def noted_settings(body: Any, exchange: dialects.ChatExchange) -> dict[str, Any]:
        settings = settings_of(body, exchange)
        clients.append(exchange.http_client)
        return settings

    monkeypatch.setattr(dialects, "ChatExchange", noted_exchange)
    monkeypatch.setattr(dialects, "litellm_settings", noted_settings)
    send(ChatBackend(), path)
    (exchange,), (client,) = exchanges, clients
    assert client.is_closed and exchange.http_client is None


def test_messages_provider_call_closes_http_client_and_skips_to_thread_after_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from reef.inference import chat_conversion

    dialects.load_litellm()
    created_clients: list[Any] = []
    real_async_client = chat_conversion.httpx.AsyncClient

    def tracked_client(*args: Any, **kwargs: Any) -> Any:
        client = real_async_client(*args, **kwargs)
        created_clients.append(client)
        return client

    def fail_to_thread(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("send() must not call asyncio.to_thread after LiteLLM is loaded")

    class MessagesHandler(InferenceHandler):
        native_apis = frozenset({"anthropic"})

        async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": payload["model"],
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 2, "output_tokens": 1},
            }

        async def inference_stream(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> Any:
            raise AssertionError("unexpected stream")

    monkeypatch.setattr(chat_conversion.httpx, "AsyncClient", tracked_client)
    monkeypatch.setattr(chat_conversion.asyncio, "to_thread", fail_to_thread)
    call = chat_conversion.MessagesProviderCall(
        MessagesHandler(),
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        model_name="m",
        serving_config={},
    )
    reply = asyncio.run(call.send(artifact()))
    assert reply["choices"][0]["message"]["content"] == "ok"
    assert len(created_clients) == 1
    assert created_clients[0].is_closed


def test_response_json_schema_extracts_schema_and_refuses_unsupported_formats() -> None:
    schema = {"type": "object", "properties": {"capital": {"type": "string"}}, "required": ["capital"]}
    assert response_json_schema({}) is None
    assert response_json_schema({"response_format": {"type": "text"}}) is None
    assert (
        response_json_schema(
            {"response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}
        )
        == schema
    )
    assert response_json_schema({"response_format": {"type": "json_object"}}) == {"type": "object"}
    for bad in (
        "json_object",
        {"type": "grammar"},
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"name": "answer"}},
    ):
        with pytest.raises(ValueError, match="response_format"):
            response_json_schema({"response_format": bad})


def test_anthropic_request_forwards_json_schema_output_config() -> None:
    schema = {"type": "object", "properties": {"capital": {"type": "string"}}}
    req = anthropic_request(
        {
            "model": "m",
            "max_tokens": 9,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
    )
    assert req["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": schema, "strict": True},
    }
    with pytest.raises(ValueError, match="output_config"):
        anthropic_request(
            {
                "model": "m",
                "max_tokens": 9,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"format": {"type": "json_object"}},
            }
        )


def test_native_engine_clients_forward_json_schema_in_sampling_params() -> None:
    schema = {"type": "object", "properties": {"capital": {"type": "string"}}, "required": ["capital"]}
    request = {
        "max_tokens": 16,
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
    }
    sglang_params = SGLangGenerateClient().sampling_params(request, {})
    assert json.loads(sglang_params["json_schema"]) == schema
    vllm_params = VLLMGenerateClient().sampling_params(request, {})
    assert vllm_params["structured_outputs"] == {"json": schema}


def test_thinking_signatures_are_filled_when_blank_and_preserved_when_present() -> None:
    call = MessagesCall(ChatBackend(), BODIES[MESSAGES_PATH], model_name="engine-name")
    buffered = call.reply(
        {
            "content": [
                {"type": "thinking", "thinking": "a"},
                {"type": "thinking", "thinking": "b", "signature": ""},
                {"type": "thinking", "thinking": "c", "signature": "   "},
                {"type": "thinking", "thinking": "d", "signature": "upstream-sig"},
                {"type": "text", "text": "ok"},
            ]
        },
        {},
    )
    assert [block.get("signature") for block in buffered["content"]] == [
        LOCAL_THINKING_SIGNATURE,
        LOCAL_THINKING_SIGNATURE,
        LOCAL_THINKING_SIGNATURE,
        "upstream-sig",
        None,
    ]

    def run_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        stream_call = MessagesCall(ChatBackend(), BODIES[MESSAGES_PATH], model_name="engine-name")
        frames = [frame for event in events for frame in stream_call.event_frames(event_bytes(event), {})]
        return [json.loads(frame_data(frame)) for frame in frames]

    stop = {"type": "content_block_stop", "index": 0}
    empty_start = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    }
    signed_start = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": "upstream-sig"},
    }
    thinking_delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}}

    def sig_delta(signature: str) -> dict[str, Any]:
        return {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": signature},
        }

    # Blank signature_delta is rewritten in place without adding a duplicate.
    rewritten = run_events([empty_start, thinking_delta, sig_delta("   "), stop])
    assert [
        event["delta"]["signature"] for event in rewritten if event.get("delta", {}).get("type") == "signature_delta"
    ] == [LOCAL_THINKING_SIGNATURE]
    # Missing signature_delta is inserted right before content_block_stop.
    inserted = run_events([empty_start, thinking_delta, stop])
    assert [
        event["delta"]["type"] if event["type"] == "content_block_delta" else event["type"] for event in inserted
    ] == [
        "content_block_start",
        "thinking_delta",
        "signature_delta",
        "content_block_stop",
    ]
    assert inserted[2]["delta"]["signature"] == LOCAL_THINKING_SIGNATURE
    # Upstream non-blank signatures are preserved in both signature_delta and content_block_start.
    preserved_delta = run_events([empty_start, thinking_delta, sig_delta("upstream-sig"), stop])
    assert [
        event["delta"]["signature"]
        for event in preserved_delta
        if event.get("delta", {}).get("type") == "signature_delta"
    ] == ["upstream-sig"]
    preserved_start = run_events([signed_start, thinking_delta, stop])
    assert [event["type"] for event in preserved_start] == [
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
    ]
    assert preserved_start[0]["content_block"]["signature"] == "upstream-sig"
    dropped_blank = run_events([signed_start, sig_delta(""), stop])
    assert [event["type"] for event in dropped_blank] == ["content_block_start", "content_block_stop"]


@given(st.permutations(range(4)))
def test_output_completions_form_an_ordered_prefix_even_when_tools_finish_first(order):
    call = dialects.ResponsesCall(ChatBackend(), RESPONSES_BODY, model_name=None)
    done = []
    for index in order:

        class Finished:
            def model_dump(self, index=index, **kwargs):
                return {"type": "response.output_item.done", "item": {"type": "message"}, "output_index": index}

        done.extend(json.loads(frame_data(frame)) for frame in call.event_frames(Finished(), {}))
        assert [event["output_index"] for event in done] == list(range(len(done)))
        assert [event["sequence_number"] for event in done] == list(range(len(done)))
    assert len(done) == len(order)
