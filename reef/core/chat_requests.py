"""Prompt conversion shared by serving and recorded training calls."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any, cast

#: Claude Code starts its system prompt with a block of this prefix. Its value changes with each request, so it would
#: end the shared prefix of a conversation's turns, and with it the engine's prefix cache.
BILLING_HEADER = "x-anthropic-billing-header:"


def is_billing_header(block: object) -> bool:
    """Whether the system ``block`` is a billing header: an object whose ``text`` starts with ``BILLING_HEADER``."""
    return isinstance(block, Mapping) and str(block.get("text")).startswith(BILLING_HEADER)


def strip_billing_header_blocks[BlockT](blocks: Sequence[BlockT]) -> list[BlockT]:
    """Return ``blocks`` without mapping entries whose ``text`` starts with ``BILLING_HEADER``.

    Input: ``blocks`` is any sequence of block values; it is not mutated. Output: a new list containing the kept
    elements in their original order. Matching checks ``str(block.get("text")).startswith(BILLING_HEADER)`` with exact
    case and no whitespace trimming.
    """
    return [block for block in blocks if not is_billing_header(block)]


#: The first line of a user message that was a system message in the middle of the conversation.
LATER_SYSTEM_MESSAGE = "[System message, not from the user]"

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


def prompt_text_parts(content: object) -> str | None:
    """Join the parts of a prompt with line breaks, or return None unless all parts are text.

    A message in a request can include a previous assistant turn. Its parts have the same boundaries as a
    user's. Generated reply fragments can split a word and are joined before normalization.
    """
    if not isinstance(content, list) or not content:
        return None
    texts: list[str] = []
    for part in content:
        if not isinstance(part, Mapping) or part.get("type") != "text" or not isinstance(part.get("text"), str):
            return None
        texts.append(part["text"])
    return "\n".join(texts)


def chat_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` of LiteLLM as every chat template takes them, without the fields that only LiteLLM reads.

    Content of text parts alone becomes one string. Some templates, such as Qwen's, refuse a system message that is
    not the first message. Codex sends two of them, its instructions and a developer message. So the system messages at
    the start become one, and a later one becomes a user message that says where it comes from."""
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


def anthropic_prompt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The messages and tools of a text Messages call, shared by both serving routes and training.

    A record does not distinguish a native route from a conversion through LiteLLM. Both therefore render
    the same text prompt. A non-text content block raises ValueError for a native text engine.
    """
    messages: list[dict[str, Any]] = []
    system = anthropic_text_content(
        payload.get("system"),
        "system",
        allow_missing=True,
        strip_billing_header=True,
    )
    if system:
        messages.append({"role": "system", "content": system})

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("Anthropic messages requires a non-empty messages list")
    for index, raw_message in enumerate(raw_messages):
        if not isinstance(raw_message, Mapping):
            raise ValueError(f"Anthropic message at index {index} must be an object")
        role = raw_message.get("role")
        if role == "user":
            messages.extend(anthropic_user_messages(raw_message.get("content"), index))
        elif role == "assistant":
            messages.append(anthropic_assistant_message(raw_message.get("content"), index))
        elif role == "system":
            text = anthropic_text_content(raw_message.get("content"), f"message {index} system")
            messages.append({"role": "system", "content": text})
        else:
            raise ValueError(f"Anthropic message at index {index} has unsupported role {role!r}")

    result: dict[str, Any] = {"messages": chat_messages(messages)}
    tools = anthropic_tools(payload.get("tools"))
    if tools is not None:
        result["tools"] = tools
    return result


def anthropic_user_messages(content: object, message_index: int) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not isinstance(content, list):
        raise ValueError(f"Anthropic user message {message_index} content must be text or content blocks")

    normalized: list[dict[str, Any]] = []
    text_parts: list[str] = []

    def flush_text() -> None:
        if text_parts:
            normalized.append({"role": "user", "content": "\n".join(text_parts)})
            text_parts.clear()

    for block_index, block in enumerate(content):
        if not isinstance(block, Mapping):
            raise ValueError(f"Anthropic user message {message_index} content block {block_index} must be an object")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise ValueError("Anthropic text blocks require string text")
            text_parts.append(text)
            continue
        if kind != "tool_result":
            raise ValueError(f"Anthropic content block type {kind!r} is not supported by exact text-token training")
        flush_text()
        tool_call_id = block.get("tool_use_id", block.get("id"))
        if not isinstance(tool_call_id, str) or not tool_call_id:
            raise ValueError("Anthropic tool_result requires tool_use_id")
        tool_content = anthropic_text_content(
            block.get("content"),
            f"tool_result {tool_call_id}",
            allow_missing=True,
        )
        normalized.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": tool_content or "",
            }
        )
    flush_text()
    if not normalized:
        normalized.append({"role": "user", "content": ""})
    return normalized


def anthropic_assistant_message(content: object, message_index: int, *, separator: str = "\n") -> dict[str, Any]:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    if not isinstance(content, list):
        raise ValueError(f"Anthropic assistant message {message_index} content must be text or content blocks")
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block_index, block in enumerate(content):
        if not isinstance(block, Mapping):
            raise ValueError(
                f"Anthropic assistant message {message_index} content block {block_index} must be an object"
            )
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise ValueError("Anthropic text blocks require string text")
            text_parts.append(text)
        elif kind == "thinking":
            thinking = block.get("thinking")
            if not isinstance(thinking, str):
                raise ValueError("Anthropic thinking blocks require string thinking")
            reasoning_parts.append(thinking)
        elif kind == "redacted_thinking":
            raise ValueError("Anthropic redacted_thinking history is not supported")
        elif kind == "tool_use":
            tool_id = block.get("id")
            name = block.get("name")
            arguments = block.get("input", {})
            if not isinstance(tool_id, str) or not tool_id or not isinstance(name, str) or not name:
                raise ValueError("Anthropic tool_use requires non-empty id and name")
            if not isinstance(arguments, Mapping):
                raise ValueError("Anthropic tool_use input must be an object")
            tool_calls.append(
                {
                    "id": tool_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(dict(arguments), ensure_ascii=False),
                    },
                }
            )
        else:
            raise ValueError(f"Anthropic assistant content block type {kind!r} is not supported by exact training")
    message: dict[str, Any] = {
        "role": "assistant",
        "content": separator.join(text_parts) if text_parts else None,
    }
    if reasoning_parts:
        message["reasoning_content"] = separator.join(reasoning_parts)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def anthropic_text_content(
    content: object,
    label: str,
    *,
    allow_missing: bool = False,
    strip_billing_header: bool = False,
) -> str:
    if content is None and allow_missing:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"Anthropic {label} content must be text or text blocks")
    for block in content:
        if not isinstance(block, Mapping) or block.get("type") != "text" or not isinstance(block.get("text"), str):
            raise ValueError(f"Anthropic {label} supports only text blocks")
    blocks = strip_billing_header_blocks(content) if strip_billing_header else content
    return "\n".join(block["text"] for block in blocks)


def anthropic_tools(value: object) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("Anthropic tools must be a non-empty list of objects")
    tools: list[dict[str, Any]] = []
    for index, tool in enumerate(value):
        if not isinstance(tool, Mapping):
            raise ValueError(f"Anthropic tool at index {index} must be an object")
        name = tool.get("name")
        schema = tool.get("input_schema")
        if not isinstance(name, str) or not name or not isinstance(schema, Mapping):
            raise ValueError("Anthropic custom tools require non-empty name and input_schema")
        function: dict[str, Any] = {"name": name, "parameters": dict(schema)}
        description = tool.get("description")
        if description is not None:
            if not isinstance(description, str):
                raise ValueError("Anthropic tool description must be a string")
            function["description"] = description
        tools.append({"type": "function", "function": function})
    return tools


def responses_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The fields LiteLLM converts, with no provider credentials or routing settings from the caller."""
    return {key: value for key, value in payload.items() if key in RESPONSES_CONVERTED and value is not None}


def responses_prompt(payload: Mapping[str, Any], converted: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The Chat Completions prompt and tools. Serving receives the converted request from its transport.
    Training replays the same SDK transformations, locally, on the recorded Responses fields.
    """
    if converted is None:
        converted = responses_chat_request(payload)
    prompt: dict[str, Any] = {"messages": chat_messages(converted["messages"])}
    if converted.get("tools"):
        prompt["tools"] = converted["tools"]
    return prompt


def responses_chat_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run the same synchronous request transformations as LiteLLM's aresponses to hosted_vllm.

    The serving process already has their result at its transport boundary. A trajectory needs only
    messages and tools, so replay just these transformations, without an HTTP client or event loop.
    """
    from litellm.exceptions import BadRequestError
    from litellm.llms.hosted_vllm.chat.transformation import HostedVLLMChatConfig
    from litellm.responses.additional_tools import hoist_additional_tools
    from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
    from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

    fields = responses_fields(payload)
    model = str(payload.get("model") or "active")
    try:
        hoisted = hoist_additional_tools(fields["input"], fields.get("tools"), drop_params=False)
        if hoisted.tools:
            fields["tools"] = list(hoisted.tools)
        converted = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
            model=model,
            input=hoisted.input,
            responses_api_request=cast(ResponsesAPIOptionalRequestParams, fields),
            custom_llm_provider="hosted_vllm",
        )
        # The hosted provider removes unsupported schema fields such as strict, even when the Responses
        # adapter has filled them by default.
        tools = HostedVLLMChatConfig().map_openai_params({"tools": converted.get("tools")}, {}, model, False)
    except (BadRequestError, AttributeError) as error:
        # Imported JSONL bypasses serving validation. LiteLLM calls .get on input and
        # tool items before validating that they are objects. Let ATIF use the native form.
        logging.getLogger(__name__).warning("Could not convert the recorded Responses request to chat messages")
        raise ValueError("unsupported Responses request") from error
    return {"messages": converted["messages"], **tools}


def responses_reply(output: list[dict[str, Any]]) -> dict[str, Any]:
    """Read every item of one reply as one assistant turn, including custom and namespaced tool calls.

    Use the SDK's history conversion for the names and arguments a resend will produce. Keep text
    fragments separate here so that ATIF can join them without the line breaks of prompt blocks.
    """
    from litellm.exceptions import BadRequestError
    from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
    from openai.types.responses.response_create_params import ResponseInputParam

    try:
        messages = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
            input=cast(ResponseInputParam, output), responses_api_request={}, replay_reasoning=True
        )
    except (BadRequestError, AttributeError) as error:
        # The same SDK reader handles output items when they are replayed as history.
        logging.getLogger(__name__).warning("Could not convert the recorded Responses reply to chat messages")
        raise ValueError("unsupported Responses reply") from error
    content: list[dict[str, Any]] = []
    reasoning: list[str] = []
    calls: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "assistant":
            raise ValueError("expected assistant output")
        parts = message.get("content")
        if isinstance(parts, str):
            content.append({"type": "text", "text": parts})
        elif isinstance(parts, list):
            content.extend(parts)
        text = message.get("reasoning_content")
        if isinstance(text, str):
            reasoning.append(text)
        tools = message.get("tool_calls")
        if isinstance(tools, list):
            calls.extend(tools)
    reply: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        reply["reasoning_content"] = "".join(reasoning)
    if calls:
        reply["tool_calls"] = calls
    return reply
