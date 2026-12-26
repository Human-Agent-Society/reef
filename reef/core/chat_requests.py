"""Shared conversion of Anthropic Messages and OpenAI Responses calls to Chat Completions.

Both serving (``reef.inference.dialects``) and training (``reef.core.trajectory.atif``) import this module so a
recorded call is converted once, with the same rules. ``reef.core`` must not import ``reef.inference``.

LiteLLM takes seconds to import, so it is loaded lazily on the first call to ``load_litellm``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import importlib
import json
import threading
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from types import ModuleType
from typing import Any

import httpx

#: Claude Code starts its system prompt with a block of this prefix. Its value changes with each request, so it would
#: end the shared prefix of a conversation's turns, and with it the engine's prefix cache.
BILLING_HEADER = "x-anthropic-billing-header:"

#: The first line of a user message that was a system message in the middle of the conversation.
LATER_SYSTEM_MESSAGE = "[System message, not from the user]"

#: The request fields of the Messages API that LiteLLM converts.
MESSAGES_CONVERTED = frozenset(
    {
        "max_tokens",
        "messages",
        "stop_sequences",
        "system",
        "temperature",
        "tool_choice",
        "tools",
        "top_k",
        "top_p",
    }
)
#: The request fields of the Responses API that LiteLLM converts.
RESPONSES_CONVERTED = frozenset(
    {
        "input",
        "instructions",
        "max_output_tokens",
        "parallel_tool_calls",
        "temperature",
        "text",
        "tool_choice",
        "tools",
        "top_p",
    }
)

#: More equal stream chunks in a row than a reply can have. LiteLLM ends a stream with an error after 100 of them, but
#: a model may repeat a token.
UNLIMITED_REPEATED_CHUNKS = 2**62

#: In place of a LiteLLM router, which only ``context_management`` uses, a field that Reef does not pass on. Without a
#: value, LiteLLM tries to import its proxy server for one in each Messages call, which holds the event loop for 80 ms.
NO_ROUTER = object()

LOADED_LITELLM: list[tuple[ModuleType, ContextVar[bool]]] = []
LITELLM_LOAD_LOCK = threading.Lock()


def strip_billing_header_blocks[BlockT](blocks: Sequence[BlockT]) -> list[BlockT]:
    """Return ``blocks`` without mapping entries whose ``text`` starts with ``BILLING_HEADER``.

    Input: ``blocks`` is any sequence of block values; it is not mutated. Output: a new list containing the kept
    elements in their original order. Matching checks ``str(block.get("text")).startswith(BILLING_HEADER)`` with exact
    case and no whitespace trimming.
    """
    return [
        block
        for block in blocks
        if not (isinstance(block, Mapping) and str(block.get("text")).startswith(BILLING_HEADER))
    ]


def load_litellm() -> tuple[ModuleType, ContextVar[bool]]:
    """LiteLLM, set up to convert calls: quiet, without telemetry, and without its limit on equal stream chunks. The
    second value is its mark of a call that it makes itself. Cached once loaded."""
    if LOADED_LITELLM:
        return LOADED_LITELLM[0]
    with LITELLM_LOAD_LOCK:
        if LOADED_LITELLM:
            return LOADED_LITELLM[0]
        import litellm
        from litellm._internal_context import is_internal_call

        litellm.telemetry = False
        litellm.suppress_debug_info = True
        # LiteLLM reads the limit at each chunk. Its environment variable works only before the first import.
        litellm.REPEATED_STREAMING_CHUNK_LIMIT = UNLIMITED_REPEATED_CHUNKS  # type: ignore[misc]
        # Pre-import Anthropic modules off the event loop so the first /v1/messages call does not stall.
        for module_name in (
            "litellm.llms.anthropic.messages.deferred_tool_emulation",
            "litellm.llms.anthropic.messages.native.streaming_iterator",
        ):
            with contextlib.suppress(ImportError):
                importlib.import_module(module_name)
        LOADED_LITELLM.append((litellm, is_internal_call))
        return LOADED_LITELLM[0]


def chat_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` of LiteLLM as every chat template takes them, without the fields that only LiteLLM reads.

    Content of text parts alone becomes one string. Some templates, such as Qwen's, refuse a system message that is
    not the first message. Codex sends two of them, its instructions and a developer message. So the system messages at
    the start become one, and a later one becomes a user message that says where it comes from."""
    cleaned: list[dict[str, Any]] = []
    for message in messages:
        kept = {key: value for key, value in message.items() if key != "thinking_blocks"}
        content = kept.get("content")
        if isinstance(content, list) and content and all(part.get("type") == "text" for part in content):
            kept["content"] = "\n".join(part["text"] for part in content)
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


def _dummy_completion(model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-reef-convert",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def _capture_litellm_chat_body(dialect: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run ``payload`` through LiteLLM's local converter and return the normalized Chat Completions body."""
    litellm, is_internal_call = LOADED_LITELLM[0] if LOADED_LITELLM else await asyncio.to_thread(load_litellm)
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    captured: dict[str, Any] = {}
    model = str(payload.get("model") or "active")

    class _CaptureTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(await request.aread())
            return httpx.Response(200, json=_dummy_completion(model), request=request)

    transport = _CaptureTransport()
    http_client = httpx.AsyncClient(transport=transport, follow_redirects=True)
    settings: dict[str, Any] = {
        "model": f"hosted_vllm/{model}",
        "client": AsyncHTTPHandler(transport=transport, client=http_client),
        "api_base": "http://reef.invalid/v1",
        "api_key": "unused",
        "num_retries": 0,
        "max_retries": 0,
    }
    token = is_internal_call.set(True)
    try:
        if dialect == "anthropic":
            fields = {key: value for key, value in payload.items() if key in MESSAGES_CONVERTED and value is not None}
            system = fields.get("system")
            if isinstance(system, list):
                fields["system"] = strip_billing_header_blocks(system)
            fields.setdefault("max_tokens", 1)
            await litellm.anthropic.messages.acreate(**fields, stream=False, litellm_router=NO_ROUTER, **settings)
        elif dialect == "openai-responses":
            fields = {key: value for key, value in payload.items() if key in RESPONSES_CONVERTED and value is not None}
            await litellm.aresponses(**fields, stream=False, use_chat_completions_api=True, **settings)
        else:
            raise ValueError(f"unsupported dialect for LiteLLM conversion: {dialect!r}")
    finally:
        is_internal_call.reset(token)
        await http_client.aclose()

    body = captured["body"]
    return {**body, "messages": chat_messages(body["messages"])}


def _run_coro_sync(coro: Any) -> Any:
    """Run ``coro`` synchronously whether or not an event loop is already active on this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def convert_call_to_chat(
    dialect: str,
    payload: Mapping[str, Any],
    *,
    reply_items: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    """Convert a stored Anthropic Messages or OpenAI Responses call using serving's LiteLLM converter.

    Returns ``(request_messages, reply_messages, tools)`` in Chat Completions shape. ``tools`` is ``None`` when the
    request carries no tools or LiteLLM emits none.
    """
    if dialect not in ("anthropic", "openai-responses"):
        raise ValueError(f"unsupported dialect for LiteLLM conversion: {dialect!r}")
    req_body = _run_coro_sync(_capture_litellm_chat_body(dialect, payload))
    req_messages: list[dict[str, Any]] = req_body["messages"]
    tools = req_body.get("tools")

    reply_messages: list[dict[str, Any]] = []
    if reply_items:
        # Convert the reply after a sentinel user message so it cannot merge with a trailing assistant prefill
        # in the request, and include tools so tool-call schemas match.
        sentinel: dict[str, Any] = (
            {"role": "user", "content": [{"type": "input_text", "text": "."}]}
            if dialect == "openai-responses"
            else {"role": "user", "content": "."}
        )
        reply_payload: dict[str, Any] = {
            "model": payload.get("model") or "active",
            ("input" if dialect == "openai-responses" else "messages"): [sentinel, *reply_items],
        }
        if dialect == "anthropic":
            reply_payload["max_tokens"] = 1
        if "tools" in payload and payload["tools"] is not None:
            reply_payload["tools"] = payload["tools"]
        reply_body = _run_coro_sync(_capture_litellm_chat_body(dialect, reply_payload))
        converted_reply = reply_body["messages"]
        # Drop the sentinel user message (index 0) so only the converted assistant turn remains.
        reply_messages = converted_reply[1:]

    return req_messages, reply_messages, tools


__all__ = [
    "BILLING_HEADER",
    "LATER_SYSTEM_MESSAGE",
    "LITELLM_LOAD_LOCK",
    "LOADED_LITELLM",
    "MESSAGES_CONVERTED",
    "NO_ROUTER",
    "RESPONSES_CONVERTED",
    "UNLIMITED_REPEATED_CHUNKS",
    "chat_messages",
    "convert_call_to_chat",
    "load_litellm",
    "strip_billing_header_blocks",
]
