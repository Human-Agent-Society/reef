"""LiteLLM's conversion of a client call, the reference for the one of ``reef.inference.dialects``."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from reef_client.provider_protocol import SSEFrameDecoder, frame_data

from reef.core.chat_requests import LATER_SYSTEM_MESSAGE, prompt_text_parts, strip_billing_header_blocks
from reef.inference.chat_conversion import load_litellm
from reef.inference.dialects import MESSAGES_CONVERTED, RESPONSES_CONVERTED, ChatExchange, ConvertedCall, MessagesCall
from reef.inference.types import InferenceArtifact


def chat_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` of LiteLLM as Reef sends them: text parts as one string, one system message at the start, and no
    fields that only LiteLLM reads."""
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        kept = {key: value for key, value in message.items() if key != "thinking_blocks"}
        text = prompt_text_parts(kept.get("content"))
        if text is not None:
            kept["content"] = text
        if kept.get("tool_calls"):
            kept["tool_calls"] = [
                {key: value for key, value in call.items() if key != "index"} for call in kept["tool_calls"]
            ]
        if kept["role"] == "system" and cleaned:
            if len(cleaned) == 1 and cleaned[0]["role"] == "system":
                cleaned[0]["content"] = f"{cleaned[0]['content']}\n\n{kept['content']}"
                continue
            kept = {"role": "user", "content": f"{LATER_SYSTEM_MESSAGE}\n{kept['content']}"}
        cleaned.append(kept)
    return cleaned


class BackendTransport(httpx.AsyncBaseTransport):
    """The backend's handler in place of a network, for one call."""

    def __init__(self, call: ConvertedCall, artifact: InferenceArtifact) -> None:
        self.exchange = ChatExchange(call, artifact)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(await request.aread())
        # LiteLLM derives these two from other fields. The client's own effort is an extension.
        for name in ("reasoning_effort", "web_search_options"):
            body.pop(name, None)
        if not body.get("tools", True):
            del body["tools"]
        await self.exchange.open({**body, "messages": chat_messages(body["messages"])})
        if self.exchange.stream is None:
            return httpx.Response(200, json=self.exchange.completion, request=request)
        wire = b"".join([part async for part in self.exchange.stream.chunks])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire, request=request)


async def litellm_answer(call: ConvertedCall, artifact: InferenceArtifact, *, streams: bool) -> Any:
    """LiteLLM's whole reply to ``call``, or the list of its events when the call ``streams``."""
    litellm, is_internal_call = load_litellm()
    transport, payload = BackendTransport(call, artifact), call.payload
    is_messages = isinstance(call, MessagesCall)
    known = MESSAGES_CONVERTED if is_messages else RESPONSES_CONVERTED - {"include", "reasoning"}
    fields = {key: value for key, value in payload.items() if key in known and value is not None}
    token = is_internal_call.set(True)
    try:
        async with httpx.AsyncClient(transport=transport) as client:
            settings = {
                "model": f"hosted_vllm/{payload.get('model') or 'active'}",
                "client": AsyncHTTPHandler(transport=transport, client=client),
                "api_base": "http://reef.invalid/v1",
                "api_key": "unused",
                "num_retries": 0,
                "max_retries": 0,
                "stream": streams,
            }
            if is_messages:
                if isinstance(fields.get("system"), list):
                    fields["system"] = strip_billing_header_blocks(fields["system"])
                # Any router keeps LiteLLM from importing its proxy server.
                answer = await litellm.anthropic.messages.acreate(**fields, **settings, litellm_router=object())
                if not streams:
                    return answer
                wire = b"".join([part async for part in answer])
                return [json.loads(frame_data(frame)) for frame in SSEFrameDecoder().feed(wire)]
            answer = await litellm.aresponses(**fields, **settings, use_chat_completions_api=True)
            if not streams:
                return answer.model_dump(mode="json", exclude_none=True)
            return [event.model_dump(mode="json", exclude_none=True) async for event in answer]
    finally:
        is_internal_call.reset(token)
