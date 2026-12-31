"""Convert Anthropic Messages payloads to and from Reef's internal chat shape.

These functions validate provider fields and translate text, reasoning, tools,
and usage. They do not render prompts or manage inference and stream state.
"""

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from reef_client.provider_protocol import usage_of

from reef.inference.types import EngineAnswerError

#: Provider fields forwarded unchanged to native engines.
NATIVE_REQUEST_KEYS = ("lora_path", "rid", "sglang_sampling_params", "vllm_sampling_params")
#: Reef's extension of Anthropic Messages: the request fields that ask for the sampled tokens' log probabilities and
#: token IDs, as Chat Completions names them. A buffered response then carries them at its top level.
TOKEN_REQUEST_KEYS = ("logprobs", "return_token_ids")
#: Claude Code starts its system prompt with a block of this prefix. Its value changes with each request, so it would
#: end the shared prefix of a conversation's turns, and with it the engine's prefix cache.
BILLING_HEADER = "x-anthropic-billing-header:"
#: Placeholder signature for thinking blocks from local models, which do not emit Anthropic's cryptographic
#: signature. Clients such as pi treat a missing or blank signature as an aborted block and resend the thinking text
#: as visible assistant content, so Reef sends this non-empty value and ignores it on return.
LOCAL_THINKING_SIGNATURE = "reef-unsigned"


def thinking_signature(value: object) -> str:
    """Return ``value`` when it is a non-blank string, else ``LOCAL_THINKING_SIGNATURE``."""
    return value if isinstance(value, str) and value.strip() else LOCAL_THINKING_SIGNATURE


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


def anthropic_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize an Anthropic Messages request to the internal chat shape.

    The normalized request is what the tokenizer sees. Keeping this
    boundary provider-independent lets one chat template render OpenAI
    and Anthropic traffic alike.
    """

    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("Anthropic messages requires a non-empty model")
    max_tokens = payload.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("Anthropic messages max_tokens must be a positive integer")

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

    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }
    for key in (
        "temperature",
        "top_p",
        "top_k",
        "stream",
        "chat_template_kwargs",
        *NATIVE_REQUEST_KEYS,
        *TOKEN_REQUEST_KEYS,
    ):
        if key in payload and payload[key] is not None:
            request[key] = payload[key]
    stop_sequences = payload.get("stop_sequences")
    if stop_sequences is not None:
        if not isinstance(stop_sequences, list) or any(
            not isinstance(value, str) or not value for value in stop_sequences
        ):
            raise ValueError("Anthropic stop_sequences must be a list of non-empty strings")
        request["stop"] = list(stop_sequences)

    output_config = payload.get("output_config")
    if output_config is not None:
        if not isinstance(output_config, Mapping):
            raise ValueError("Anthropic output_config must be an object")
        shape = output_config.get("format")
        if shape is not None:
            if (
                not isinstance(shape, Mapping)
                or shape.get("type") != "json_schema"
                or not isinstance(shape.get("schema"), Mapping)
            ):
                raise ValueError("output_config.format must be a json_schema with an object schema")
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": shape["schema"], "strict": True},
            }

    tools = anthropic_tools(payload.get("tools"))
    if tools is not None:
        request["tools"] = tools
        request["tool_choice"] = anthropic_tool_choice(payload.get("tool_choice"))
    elif payload.get("tool_choice") is not None:
        raise ValueError("Anthropic tool_choice requires tools")
    thinking = payload.get("thinking")
    if isinstance(thinking, Mapping) and thinking.get("type") in ("disabled", "between_tools"):
        # An engine that takes the Messages call itself never converts through a provider, so name the
        # Chat Completions form of thinking off, which its prompt renderer turns into a template argument.
        request["reasoning_effort"] = "none"
    return request


def anthropic_user_messages(content: Any, message_index: int) -> list[dict[str, Any]]:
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


def anthropic_assistant_message(content: Any, message_index: int) -> dict[str, Any]:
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
        "content": "\n".join(text_parts) if text_parts else None,
    }
    if reasoning_parts:
        message["reasoning_content"] = "\n".join(reasoning_parts)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def anthropic_text_content(
    content: Any,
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


def anthropic_tools(value: Any) -> list[dict[str, Any]] | None:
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


def anthropic_tool_choice(value: Any) -> Any:
    if value is None:
        return "auto"
    if not isinstance(value, Mapping):
        raise ValueError("Anthropic tool_choice must be an object")
    kind = value.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool":
        name = value.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Anthropic tool_choice type 'tool' requires name")
        return {"type": "function", "function": {"name": name}}
    raise ValueError(f"unsupported Anthropic tool_choice type {kind!r}")


def anthropic_response(original_request: Mapping[str, Any], response: Mapping[str, Any]) -> dict[str, Any]:
    choice = response["choices"][0]
    message = choice["message"]
    content: list[dict[str, Any]] = []
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        content.append(
            {
                "type": "thinking",
                "thinking": reasoning,
                # Local reasoning parsers do not produce Anthropic's cryptographic signature;
                # clients treat a blank signature as aborted thinking and resend it as text.
                "signature": LOCAL_THINKING_SIGNATURE,
            }
        )
    text = message.get("content")
    if isinstance(text, str) and text:
        content.append({"type": "text", "text": text})
    for call in message.get("tool_calls") or []:
        if not isinstance(call, Mapping) or not isinstance(call.get("function"), Mapping):
            raise EngineAnswerError("internal assistant tool call is malformed")
        function = call["function"]
        arguments = function.get("arguments", "{}")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise EngineAnswerError("sampled tool-call arguments are not valid JSON") from exc
        if not isinstance(arguments, Mapping):
            raise EngineAnswerError("sampled tool-call arguments must decode to an object")
        content.append(
            {
                "type": "tool_use",
                "id": str(call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"),
                "name": str(function.get("name", "")),
                "input": dict(arguments),
            }
        )

    # Anthropic has no stop reason for an engine abort: the response names it in its meta_info, which the
    # service reads (inference_aborted). A buffered aborted response never reaches the client; a stream sends the
    # meta_info in its message_delta, so the client's fold names the abort too.
    aborted = {"meta_info": {"finish_reason": "abort"}} if choice.get("finish_reason") == "abort" else {}
    # Reef's extension (TOKEN_REQUEST_KEYS): the chat response's log probabilities and token IDs, when it has them.
    tokens = {
        key: value
        for key, value in (
            ("logprobs", choice.get("logprobs")),
            ("token_ids", choice.get("token_ids")),
            ("prompt_token_ids", response.get("prompt_token_ids")),
        )
        if value is not None
    }
    stop_sequence = matched_stop_sequence(original_request, choice)
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": str(original_request.get("model", response.get("model", ""))),
        "content": content,
        "stop_reason": anthropic_stop_reason(choice.get("finish_reason"), stop_sequence=stop_sequence),
        "stop_sequence": stop_sequence,
        "usage": usage_of(response) or {"input_tokens": 0, "output_tokens": 0},
        **aborted,
        **tokens,
    }


def matched_stop_sequence(original_request: Mapping[str, Any], choice: Mapping[str, Any]) -> str | None:
    """Return the requested stop sequence that ended ``choice``, or None.

    Reads SGLang's ``meta_info.finish_reason.matched`` and vLLM's ``meta_info.stop_reason`` only when ``choice``
    stopped normally (``finish_reason`` is ``"stop"``, or ``"tool_calls"`` for a reply whose tool call was parsed),
    and keeps the match only when it is one of ``original_request["stop_sequences"]``. A tool-call reply keeps
    ``stop_reason: "tool_use"`` and still names the matched sequence, so its record shows that the model never
    sampled the end-of-turn token.
    """
    if choice.get("finish_reason") not in ("stop", "tool_calls"):
        return None
    stop_sequences = original_request.get("stop_sequences")
    if not isinstance(stop_sequences, Sequence) or isinstance(stop_sequences, (str, bytes)):
        return None
    meta = choice.get("meta_info")
    if not isinstance(meta, Mapping):
        return None
    engine_finish = meta.get("finish_reason")
    if isinstance(engine_finish, Mapping):
        matched: object = engine_finish.get("matched") if engine_finish.get("type") == "stop" else None
    elif engine_finish in (None, "stop"):
        matched = meta.get("stop_reason")
    else:
        return None
    if isinstance(matched, str) and matched and matched in stop_sequences:
        return matched
    return None


def anthropic_stop_reason(value: object, *, stop_sequence: str | None = None) -> str:
    if value == "tool_calls":
        return "tool_use"
    if value == "length":
        return "max_tokens"
    if value == "stop" and stop_sequence is not None:
        return "stop_sequence"
    return "end_turn"
