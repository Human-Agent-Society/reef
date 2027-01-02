"""The calls to the models of ``inference.models``: ``POST /reef/scenarios/{scenario}/models/{name}/v1/{route}``.

Each test runs the app of the inference service or of the one-process layout, built from the deployment's settings,
against a stand-in for the provider. ``tests/api/test_round_model_calls.py`` has the calls of a round's script."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, unused_port

from reef.config.settings import ServiceSettings
from reef.control.api.app import get_dispatcher
from reef.deploy.server.services import build_service_app
from reef.deploy.server.startup import build_app
from reef.inference.connections import ProviderConnections

TOKEN = "service-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
KEY = "sk-provider-key"
BASE = "/reef/scenarios/any/models"
QUESTION = [{"role": "user", "content": "Is it good?"}]
CHAT = {"model": "whatever", "messages": QUESTION, "temperature": 0.5}
COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-judge",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Yes."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}
STREAM = [
    {"id": "c", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "Yes."}}]},
    {
        "id": "c",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
]


class Provider:
    """The stand-in for a provider on a local port. ``requests`` has each request as (path, headers, body)."""

    def __init__(self, app: web.Application) -> None:
        self.server = TestServer(app)
        self.requests: list[tuple[str, dict[str, str], dict]] = []

    @property
    def url(self) -> str:
        return str(self.server.make_url("")).rstrip("/")


def provider_of(answer: Callable[[web.Request], Awaitable[web.StreamResponse]]) -> Provider:
    """A provider that answers each request with ``answer``."""
    app = web.Application()
    provider = Provider(app)

    async def handle(request: web.Request) -> web.StreamResponse:
        headers = {name.lower(): value for name, value in request.headers.items()}
        provider.requests.append((request.path, headers, await request.json()))
        return await answer(request)

    app.router.add_post("/{path:.*}", handle)
    return provider


async def complete(request: web.Request) -> web.StreamResponse:
    return web.json_response(COMPLETION, headers={"Set-Cookie": "session=1", "X-Account": "acme"})


async def stream(request: web.Request) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "X-Account": "acme"})
    await response.prepare(request)
    for event in STREAM:
        await response.write(b"data: " + json.dumps(event).encode() + b"\n\n")
    await response.write(b"data: [DONE]\n\n")
    return response


def service(tmp_path: Path, layout: str, models: dict[str, dict], **values: object) -> web.Application:
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "memory"},
        },
        tokens=(TOKEN,),
        inference_models=models,
        **values,
    )
    environ = {"JUDGE_KEY": KEY}
    if layout == "inference service":
        return build_service_app("inference", settings, environ=environ)
    return build_app(settings, environ=environ)


def run_calls(
    tmp_path: Path,
    provider: Provider,
    calls: Callable[[TestClient, Provider], Awaitable[None]],
    *,
    layout: str = "inference service",
    **entry: object,
) -> None:
    """Run ``calls`` against a service with the model ``judge``, which ``provider`` answers. ``entry`` has further
    keys of the model's entry."""

    async def run() -> None:
        async with provider.server:
            models = {"judge": {"url": provider.url, "model": "gpt-judge", "api-key-env": "JUDGE_KEY", **entry}}
            async with TestClient(TestServer(service(tmp_path, layout, models))) as client:
                await calls(client, provider)

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("layout", ["inference service", "one process"])
def test_reef_adds_the_address_the_model_and_the_key_and_keeps_no_record(tmp_path: Path, layout: str, caplog) -> None:
    caplog.set_level(logging.DEBUG)

    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=CHAT)
        assert (answer.status, await answer.json()) == (200, COMPLETION)
        # The headers of the provider's account and the receipt of a record stay out.
        assert not {"Set-Cookie", "X-Account", "x-reef-agent-record-id", "x-reef-artifact-id"} & set(answer.headers)
        ((path, headers, body),) = provider.requests
        assert path == "/v1/chat/completions" and body == {**CHAT, "model": "gpt-judge"}
        assert headers["authorization"] == f"Bearer {KEY}"
        # The provider learns nothing about Reef and gets no token of it.
        assert not [name for name in headers if name.startswith("x-reef")] and TOKEN not in str(headers)

        unknown = await client.post(f"{BASE}/other/v1/chat/completions", headers=AUTH, json=CHAT)
        assert unknown.status == 404 and "has no model 'other'; it has: judge" in await unknown.text()
        assert (await client.post(f"{BASE}/judge/v1/embeddings", headers=AUTH, json=CHAT)).status == 404
        assert (await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, data=b"[]")).status == 400
        assert (await client.post(f"{BASE}/judge/v1/chat/completions", json=CHAT)).status == 401
        assert len(provider.requests) == 1
        if layout == "one process":
            # The call made no scenario, so it made no record either.
            assert get_dispatcher(client.app).scenarios.names() == ()

    run_calls(tmp_path, provider_of(complete), calls, layout=layout)
    assert KEY not in caplog.text


@pytest.mark.integration
def test_a_stream_reaches_the_client_as_the_provider_sends_it(tmp_path: Path) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json={**CHAT, "stream": True})
        assert answer.status == 200 and answer.content_type == "text/event-stream"
        assert "X-Account" not in answer.headers
        frames = (await answer.text()).strip().split("\n\n")
        assert [json.loads(frame.removeprefix("data: ")) for frame in frames[:-1]] == STREAM
        assert frames[-1] == "data: [DONE]"
        assert provider.requests[0][1]["authorization"] == f"Bearer {KEY}"

    run_calls(tmp_path, provider_of(stream), calls)


@pytest.mark.integration
def test_a_stream_that_the_provider_does_not_end_is_a_transport_error(tmp_path: Path) -> None:
    async def cut(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b"data: " + json.dumps(STREAM[0]).encode() + b"\n\n")
        error = {"error": {"message": f"bad key {KEY}"}}
        await response.write(b"data: " + json.dumps(error).encode() + b"\n\n")
        return response

    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json={**CHAT, "stream": True})
        received = b""
        with pytest.raises(aiohttp.ClientError):
            async for chunk in answer.content.iter_any():
                received += chunk
        assert KEY.encode() not in received and b"bad key ***" in received and b"[DONE]" not in received
        body = {"max_tokens": 8, "messages": QUESTION, "stream": True}
        converted = await client.post(f"{BASE}/judge/v1/messages", headers=AUTH, json=body)
        with pytest.raises(aiohttp.ClientError):
            await converted.read()

    run_calls(tmp_path, provider_of(cut), calls)


@pytest.mark.integration
def test_a_streamed_call_without_a_stream_in_the_answer_is_a_bad_gateway(tmp_path: Path) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json={**CHAT, "stream": True})
        assert answer.status == 502 and "event stream" in await answer.text()

    run_calls(tmp_path, provider_of(complete), calls)


@pytest.mark.integration
def test_the_other_apis_reach_a_chat_completions_provider_converted(tmp_path: Path) -> None:
    async def answer(request: web.Request) -> web.StreamResponse:
        return await (stream(request) if (await request.json()).get("stream") else complete(request))

    async def calls(client: TestClient, provider: Provider) -> None:
        body = {"model": "x", "max_tokens": 8, "messages": QUESTION}
        message = await client.post(f"{BASE}/judge/v1/messages", headers=AUTH, json=body)
        assert message.status == 200, await message.text()
        assert (await message.json())["content"] == [{"type": "text", "text": "Yes."}]
        response = await client.post(f"{BASE}/judge/v1/responses", headers=AUTH, json={"input": "Is it good?"})
        assert response.status == 200, await response.text()
        assert (await response.json())["output"][-1]["content"][0]["text"] == "Yes."
        streamed = await client.post(f"{BASE}/judge/v1/messages", headers=AUTH, json={**body, "stream": True})
        text = await streamed.text()
        assert streamed.status == 200 and '"text": "Yes."' in text and "message_stop" in text
        for path, headers, sent in provider.requests:
            assert (path, sent["model"]) == ("/v1/chat/completions", "gpt-judge")
            assert headers["authorization"] == f"Bearer {KEY}"
        count = await client.post(f"{BASE}/judge/v1/messages/count_tokens", headers=AUTH, json=body)
        assert count.status == 400 and "speaks the openai API" in await count.text()

    run_calls(tmp_path, provider_of(answer), calls)


@pytest.mark.integration
def test_an_anthropic_provider_answers_messages_and_no_call_of_the_responses_api(tmp_path: Path) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        for route in ("messages", "messages/count_tokens"):
            answer = await client.post(f"{BASE}/judge/v1/{route}", headers=AUTH, json=CHAT)
            assert answer.status == 200
        for path, headers, body in provider.requests:
            assert path.startswith("/v1/messages") and body["model"] == "gpt-judge"
            assert headers["x-api-key"] == KEY and "authorization" not in headers
        answer = await client.post(f"{BASE}/judge/v1/responses", headers=AUTH, json=CHAT)
        assert answer.status == 400 and "speaks the anthropic API" in await answer.text()
        assert len(provider.requests) == 2

    run_calls(tmp_path, provider_of(complete), calls, api="anthropic")


#: A Chat Completions call with each kind of message that a script sends.
TOOL_CHAT = {
    "model": "whatever",
    "messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Add 2."}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "add", "arguments": '{"a": 2}'}}],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "3"},
        {"role": "user", "content": "And 1?"},
    ],
    "tools": [
        {
            "type": "function",
            "function": {"name": "add", "description": "Adds.", "parameters": {"type": "object", "properties": {}}},
        }
    ],
    "tool_choice": "required",
    "temperature": 0.5,
    "reasoning_effort": "low",
    # Names of LiteLLM's own settings. They are fields of the provider here, and change nothing in Reef.
    "api_base": "http://elsewhere.test",
    "mock_response": "Not from the provider.",
}
MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "gpt-judge",
    "content": [
        {"type": "text", "text": "Yes."},
        {"type": "tool_use", "id": "call_1", "name": "add", "input": {"a": 1}},
    ],
    "stop_reason": "tool_use",
    "usage": {"input_tokens": 3, "output_tokens": 5},
}
RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-judge",
    "output": [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Hm."}]},
        {
            "type": "message",
            "id": "m_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Yes.", "annotations": []}],
        },
        {"type": "function_call", "id": "call_1", "call_id": "call_1", "name": "add", "arguments": '{"a": 1}'},
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
}


async def answer_in_its_api(request: web.Request) -> web.StreamResponse:
    return web.json_response({"/v1/messages": MESSAGE, "/v1/responses": RESPONSE}[request.path])


@pytest.mark.integration
@pytest.mark.parametrize("api", ["anthropic", "responses"])
def test_chat_completions_reach_a_provider_of_another_api(tmp_path: Path, api: str) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=TOOL_CHAT)
        text = await answer.text()
        assert answer.status == 200 and KEY not in text, text
        completion = json.loads(text)
        assert (completion["object"], completion["model"]) == ("chat.completion", "gpt-judge")
        (choice,) = completion["choices"]
        assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] == "Yes."
        (call,) = choice["message"]["tool_calls"]
        assert (call["id"], call["type"], call["function"]["name"]) == ("call_1", "function", "add")
        assert json.loads(call["function"]["arguments"]) == {"a": 1}
        usage = {name: completion["usage"][name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
        assert usage == {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}

        ((path, headers, body),) = provider.requests
        assert (body["model"], body["temperature"]) == ("gpt-judge", 0.5)
        # The names of LiteLLM's settings are fields of the provider, which can refuse them.
        assert body["api_base"] == "http://elsewhere.test" and body["mock_response"] == "Not from the provider."
        if api == "anthropic":
            assert path == "/v1/messages" and headers["x-api-key"] == KEY and "authorization" not in headers
            assert body["max_tokens"] == 32_000 and body["output_config"] == {"effort": "low"}
            assert body["system"] == [{"type": "text", "text": "Be brief."}]
            asked, called, returned = body["messages"]
            assert asked == {"role": "user", "content": [{"type": "text", "text": "Add 2."}]}
            assert called["content"] == [{"type": "tool_use", "id": "c0", "name": "add", "input": {"a": 2}}]
            assert returned["content"][0] == {"type": "tool_result", "tool_use_id": "c0", "content": "3"}
            assert returned["content"][1] == {"type": "text", "text": "And 1?"}
            assert body["tools"][0]["name"] == "add" and body["tool_choice"] == {"type": "any"}
        else:
            assert path == "/v1/responses" and headers["authorization"] == f"Bearer {KEY}"
            assert "x-api-key" not in headers and "max_output_tokens" not in body
            assert body["reasoning"] == {"effort": "low"} and body["tool_choice"] == "required"
            system, asked, called, returned, last = body["input"]
            assert (system["role"], system["content"][0]["text"]) == ("system", "Be brief.")
            assert asked["content"] == [{"type": "input_text", "text": "Add 2."}]
            assert (called["type"], called["call_id"], called["arguments"]) == ("function_call", "c0", '{"a": 2}')
            assert (returned["type"], returned["call_id"], returned["output"]) == ("function_call_output", "c0", "3")
            assert last["content"][0]["text"] == "And 1?"
            assert (body["tools"][0]["name"], body["tools"][0]["strict"]) == ("add", False)
            # The body has nothing that only LiteLLM reads.
            assert not {"custom_llm_provider", "client", "litellm_logging_obj", "messages"} & set(body)

    run_calls(tmp_path, provider_of(answer_in_its_api), calls, api=api)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("api", "field", "stopped"),
    [
        ("anthropic", "max_tokens", {**MESSAGE, "content": MESSAGE["content"][:1], "stop_reason": "max_tokens"}),
        (
            "responses",
            "max_output_tokens",
            {
                **RESPONSE,
                "output": RESPONSE["output"][:2],
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        ),
    ],
)
def test_the_limit_of_a_converted_call_is_the_callers(tmp_path: Path, api: str, field: str, stopped: dict) -> None:
    async def cut(request: web.Request) -> web.StreamResponse:
        return web.json_response(stopped)

    async def calls(client: TestClient, provider: Provider) -> None:
        for name in ("max_tokens", "max_completion_tokens"):
            body = {"messages": QUESTION, name: 7, "n": 1, "user": "u"}
            answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=body)
            assert answer.status == 200, await answer.text()
            (choice,) = (await answer.json())["choices"]
            assert (choice["finish_reason"], choice["message"]["content"]) == ("length", "Yes.")
            assert not {"n", "user"} & set(provider.requests[-1][2])
        assert [body[field] for _, _, body in provider.requests] == [7, 7]

    run_calls(tmp_path, provider_of(cut), calls, api=api)


@pytest.mark.integration
@pytest.mark.parametrize("api", ["anthropic", "responses"])
def test_a_chat_call_without_a_conversion_is_refused_before_the_provider(tmp_path: Path, api: str) -> None:
    def image(url: str) -> dict:
        return {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}

    async def calls(client: TestClient, provider: Provider) -> None:
        for body, message in (
            ({**CHAT, "stream": True}, "cannot stream"),
            ({"messages": []}, "messages must be a list"),
            ({"messages": [{"role": ["user"], "content": "x"}]}, "a role of"),
            ({"messages": [{"role": {"name": "user"}, "content": "x"}]}, "a role of"),
            ({"messages": [{"role": "critic", "content": "x"}]}, "a role of"),
            ({"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]}, "'input_audio'"),
            ({**CHAT, "tools": [{"type": "web_search"}]}, "only tools of the type 'function'"),
            # LiteLLM would download it from Reef's own network.
            (image(f"{provider.url}/a.png"), "a data or an https URL"),
        ):
            answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=body)
            assert answer.status == 400 and message in await answer.text(), await answer.text()
        assert provider.requests == []
        # The provider reads an https image itself.
        body = image("https://images.test/a.png")
        assert (await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=body)).status == 200
        assert "https://images.test/a.png" in json.dumps(provider.requests[0][2])

    run_calls(tmp_path, provider_of(answer_in_its_api), calls, api=api)


@pytest.mark.integration
@pytest.mark.parametrize("api", ["anthropic", "responses"])
def test_an_answer_without_a_conversion_is_a_bad_gateway(tmp_path: Path, api: str) -> None:
    async def other(request: web.Request) -> web.StreamResponse:
        return web.json_response({"error": {"message": f"no credits for {KEY}"}})

    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=CHAT)
        text = await answer.text()
        assert answer.status == 502 and "could not be converted" in text and KEY not in text
        assert len(provider.requests) == 1

    run_calls(tmp_path, provider_of(other), calls, api=api)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("status", "expected"),
    [(400, 400), (401, 401), (404, 404), (422, 422), (425, 425), (429, 429), (500, 502), (503, 502)],
)
@pytest.mark.parametrize(
    ("api", "streamed"), [("openai", False), ("openai", True), ("anthropic", False), ("responses", False)]
)
def test_an_error_of_the_provider_keeps_its_message_without_the_key(
    tmp_path: Path, status: int, expected: int, api: str, streamed: bool, caplog
) -> None:
    async def refuse(request: web.Request) -> web.StreamResponse:
        # The key crosses the length at which Reef cuts the message.
        text = f"Incorrect key Bearer {KEY}. " + "." * 355 + KEY
        return web.json_response({"error": {"message": text}}, status=status, headers={"Retry-After": "7"})

    async def calls(client: TestClient, provider: Provider) -> None:
        body = {**CHAT, "stream": streamed}
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=body)
        text = await answer.text()
        assert answer.status == expected, text
        assert f"model 'judge' returned {status}" in text and "Incorrect key Bearer ***." in text
        assert "sk-" not in text
        assert answer.headers.get("Retry-After") == ("7" if status < 500 else None)
        assert len(provider.requests) == 1

    run_calls(tmp_path, provider_of(refuse), calls, api=api)
    # The log says which model failed and how, not what the provider wrote.
    assert "sk-" not in caplog.text and "Incorrect key" not in caplog.text
    assert f"model judge failed (HTTP {expected})" in caplog.text


@pytest.mark.integration
def test_an_error_body_with_status_200_does_not_hold_the_key(tmp_path: Path) -> None:
    async def refuse(request: web.Request) -> web.StreamResponse:
        return web.json_response({"error": {"message": f"no credits for {KEY}"}})

    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=CHAT)
        assert await answer.json() == {"error": {"message": "no credits for ***"}}

    run_calls(tmp_path, provider_of(refuse), calls)


#: The key as a JSON text can write it: ``json.loads`` gives the key back.
ESCAPED_KEY = KEY.replace("-", "\\u002d")


@pytest.mark.integration
@pytest.mark.parametrize("api", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize(
    ("body", "message"),
    [
        (f'{{"error": {{"message": "bad key {ESCAPED_KEY}"}}}}', "bad key ***"),
        # A JSON text inside the message, whose escapes a reader can decode once more.
        (json.dumps({"error": {"message": f'{{"key": "{ESCAPED_KEY}"}}'}}), "[Reef left out the provider's text]"),
        (json.dumps({"error": {"message": KEY.replace("-", "%2D")}}), "[Reef left out the provider's text]"),
        (f'{{"error": {{"code": 7, "in": ["{ESCAPED_KEY}", {{"{KEY}": "x"}}]}}}}', '"in": ["***", {"***": "x"}]'),
        (f'{{"detail": "bad key {KEY}"}}', "bad key ***"),
        (f"<p>bad key {ESCAPED_KEY}</p>", "[Reef left out the provider's text]"),
        (f'["{KEY}"]', "[Reef left out the provider's text]"),
    ],
)
def test_an_error_has_the_decoded_message_without_the_key(tmp_path: Path, api: str, body: str, message: str) -> None:
    async def refuse(request: web.Request) -> web.StreamResponse:
        return web.Response(status=400, text=body, content_type="application/json")

    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=CHAT)
        text = await answer.text()
        assert (answer.status, message in text) == (400, True), text
        assert "provider-key" not in text and "u002d" not in text and "%2D" not in text

    run_calls(tmp_path, provider_of(refuse), calls, api=api)


@pytest.mark.integration
def test_an_error_body_with_status_200_is_built_from_its_decoded_values(tmp_path: Path) -> None:
    body = f'{{"error": {{"message": "no credits", "sent": [{{"key": "{ESCAPED_KEY}", "{ESCAPED_KEY}": 1}}]}}}}'

    async def refuse(request: web.Request) -> web.StreamResponse:
        return web.Response(text=body, content_type="application/json")

    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=CHAT)
        assert await answer.json() == {"error": {"message": "no credits", "sent": [{"key": "***", "***": 1}]}}

    run_calls(tmp_path, provider_of(refuse), calls)


@pytest.mark.integration
@pytest.mark.parametrize("route", ["chat/completions", "messages"])
@pytest.mark.parametrize(
    "failure", [f'{{"error": {{"message": "bad", "sent": {{"key": "{ESCAPED_KEY}"}}}}}}', f"bad key {KEY}"]
)
def test_a_failed_event_of_a_stream_is_built_from_its_decoded_values(tmp_path: Path, route: str, failure: str) -> None:
    async def fail(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        # An event that reports no failure stays as it is, also with the text of the key.
        chunk = {**STREAM[0], "choices": [{"index": 0, "delta": {"content": KEY}}]}
        await response.write(f"data: {json.dumps(chunk)}\n\nevent: error\ndata: {failure}\n\n".encode())
        return response

    async def calls(client: TestClient, provider: Provider) -> None:
        body = {"max_tokens": 8, "messages": QUESTION, "stream": True}
        answer = await client.post(f"{BASE}/judge/v1/{route}", headers=AUTH, json=body)
        received = b""
        with pytest.raises(aiohttp.ClientError):
            async for chunk in answer.content.iter_any():
                received += chunk
        assert received.count(KEY.encode()) == 1 and b"u002d" not in received, received
        if route == "chat/completions":
            assert b'"key": "***"' in received or b"Reef left out" in received

    run_calls(tmp_path, provider_of(fail), calls)


@pytest.mark.integration
@pytest.mark.parametrize("route", ["responses", "chat/completions"])
@pytest.mark.parametrize(
    "state",
    [
        {"previous_response_id": "resp_1"},
        {"conversation": "conv_1"},
        {"prompt": {"id": "pmpt_1"}},
        {"background": True},
        {"input": [{"type": "item_reference", "id": "m_1"}]},
        {"input": [{"role": "user", "content": "Hi"}, {"id": "m_1"}]},
        {"input": [{"type": "reasoning", "id": "rs_1", "summary": []}]},
    ],
)
def test_a_call_cannot_use_what_a_responses_provider_stored(tmp_path: Path, route: str, state: dict) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        body = {"input": "Hi", "messages": QUESTION, **state}
        answer = await client.post(f"{BASE}/judge/v1/{route}", headers=AUTH, json=body)
        assert answer.status == 400 and "cannot use what the provider stored" in await answer.text()
        assert provider.requests == []

    run_calls(tmp_path, provider_of(answer_in_its_api), calls, api="responses")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("api", "field"), [("responses", "input"), ("responses", "instructions"), ("anthropic", "system")]
)
def test_a_field_that_the_conversion_makes_is_refused(tmp_path: Path, api: str, field: str) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json={**CHAT, field: "Hi"})
        assert answer.status == 400 and f"makes the field '{field}' from the messages" in await answer.text()
        assert provider.requests == []

    run_calls(tmp_path, provider_of(answer_in_its_api), calls, api=api)


@pytest.mark.integration
def test_a_responses_provider_gets_the_whole_input_with_its_reasoning(tmp_path: Path) -> None:
    items = [
        {"role": "user", "content": "Hi"},
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "x"},
        {"type": "message", "id": "m_1", "role": "assistant", "content": [{"type": "output_text", "text": "Yes."}]},
        {"type": "message", "role": "user", "content": "Sure?"},
    ]

    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/responses", headers=AUTH, json={"input": items})
        assert (answer.status, await answer.json()) == (200, RESPONSE)
        assert provider.requests[0][2]["input"] == items

    run_calls(tmp_path, provider_of(answer_in_its_api), calls, api="responses")


@pytest.mark.integration
@pytest.mark.parametrize(("api", "sent"), [("responses", {"store": False}), ("anthropic", {})])
def test_store_reaches_a_responses_provider(tmp_path: Path, api: str, sent: dict) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        body = {**CHAT, "store": False}
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=body)
        assert answer.status == 200, await answer.text()
        assert {name: value for name, value in provider.requests[0][2].items() if name == "store"} == sent

    run_calls(tmp_path, provider_of(answer_in_its_api), calls, api=api)


@pytest.mark.integration
@pytest.mark.parametrize("layout", ["inference service", "one process"])
def test_named_models_have_connections_of_their_own_until_the_app_stops(
    tmp_path: Path, layout: str, monkeypatch
) -> None:
    closed: list[int | None] = []
    close = ProviderConnections.close

    async def recorded_close(connections: ProviderConnections) -> None:
        if connections.session is not None:
            closed.append(connections.connection_limit)
        await close(connections)

    monkeypatch.setattr(ProviderConnections, "close", recorded_close)

    async def run() -> None:
        both_arrived = asyncio.Barrier(2)

        async def answer_together(request: web.Request) -> web.StreamResponse:
            await both_arrived.wait()
            return web.json_response(COMPLETION)

        provider = provider_of(answer_together)
        async with provider.server:
            entry = {"url": provider.url, "model": "m", "api-key-env": "JUDGE_KEY", "timeout-s": 10}
            # The limit is that of the served model. With it, the second call would wait for the first.
            app = service(tmp_path, layout, {"judge": entry}, inference_connection_limit=1)
            async with TestClient(TestServer(app)) as client:
                url = f"{BASE}/judge/v1/chat/completions"
                answers = await asyncio.gather(*(client.post(url, headers=AUTH, json=CHAT) for _ in range(2)))
                assert [answer.status for answer in answers] == [200, 200] and closed == []

    asyncio.run(run())
    assert sorted(closed, key=str) == [1, None]


@pytest.mark.integration
@pytest.mark.parametrize("api, route", [("openai", "chat/completions"), ("anthropic", "messages")])
@pytest.mark.parametrize("streamed", [False, True])
def test_a_redirect_sends_the_key_to_no_other_address(tmp_path: Path, api: str, route: str, streamed: bool) -> None:
    async def run() -> None:
        other = provider_of(complete)

        async def redirect(request: web.Request) -> web.StreamResponse:
            return web.Response(status=307, headers={"Location": f"{other.url}/v1/{route}"})

        async def calls() -> None:
            provider = provider_of(redirect)
            async with provider.server:
                entry = {"url": provider.url, "model": "m", "api": api, "api-key-env": "JUDGE_KEY"}
                app = service(tmp_path, "inference service", {"judge": entry})
                async with TestClient(TestServer(app)) as client:
                    body = {**CHAT, "stream": streamed}
                    answer = await client.post(f"{BASE}/judge/v1/{route}", headers=AUTH, json=body)
                    assert answer.status == 502 and "a redirect, which Reef does not follow" in await answer.text()

        async with other.server:
            await calls()
            assert other.requests == []

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("streamed", [False, True])
def test_a_provider_that_does_not_answer_in_time_is_a_timeout(tmp_path: Path, streamed: bool) -> None:
    async def wait(request: web.Request) -> web.StreamResponse:
        await asyncio.sleep(30)
        raise RuntimeError("the call did not end")

    async def calls(client: TestClient, provider: Provider) -> None:
        started = time.monotonic()
        body = {**CHAT, "stream": streamed}
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=body)
        assert (answer.status, await answer.text()) == (504, "model 'judge' did not answer in time")
        assert time.monotonic() - started < 20

    run_calls(tmp_path, provider_of(wait), calls, **{"timeout-s": 0.3})


@pytest.mark.integration
def test_a_client_that_does_not_read_the_last_event_is_cut_at_the_limit(tmp_path: Path, monkeypatch) -> None:
    write = web.StreamResponse.write

    async def held(response: web.StreamResponse, data: bytes) -> None:
        # The answer of the service, not the one of the provider's stand-in: a full connection holds its write.
        if b"[DONE]" in data and "X-Account" not in response.headers:
            await asyncio.sleep(30)
        await write(response, data)

    monkeypatch.setattr(web.StreamResponse, "write", held)

    async def calls(client: TestClient, provider: Provider) -> None:
        started = time.monotonic()
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json={**CHAT, "stream": True})
        with pytest.raises(aiohttp.ClientError):
            await answer.read()
        assert time.monotonic() - started < 10

    # The limit also covers the time until the stream opens, which took over a second on a busy CI runner.
    run_calls(tmp_path, provider_of(stream), calls, **{"timeout-s": 4})


@pytest.mark.integration
def test_a_provider_that_no_one_answers_at_is_a_bad_gateway(tmp_path: Path) -> None:
    async def calls(client: TestClient, provider: Provider) -> None:
        answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=CHAT)
        assert answer.status == 502 and "model 'judge' cannot be reached" in await answer.text()

    run_calls(tmp_path, provider_of(complete), calls, url=f"http://127.0.0.1:{unused_port()}")


@pytest.mark.integration
@pytest.mark.parametrize("layout", ["inference service", "one process"])
def test_a_key_variable_without_a_value_stops_the_process_that_serves_inference(tmp_path: Path, layout: str) -> None:
    entry = {"url": "https://provider.test", "model": "m", "api-key-env": "OTHER_KEY"}
    with pytest.raises(ValueError, match=r"inference\.models\.judge\.api-key-env names OTHER_KEY, which has no value"):
        service(tmp_path, layout, {"judge": entry})


@pytest.mark.integration
def test_a_process_without_inference_needs_no_key(tmp_path: Path) -> None:
    entry = {"url": "https://provider.test", "model": "m", "api-key-env": "OTHER_KEY"}
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        tokens=(TOKEN,),
        inference_models={"judge": entry},
    )
    app = build_app(settings, environ={}, components=frozenset({"control"}))

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            answer = await client.post(f"{BASE}/judge/v1/chat/completions", headers=AUTH, json=CHAT)
            assert answer.status == 404

    asyncio.run(run())
