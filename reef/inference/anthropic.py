"""Convert Anthropic Messages payloads to and from Reef's internal chat shape.

These functions validate provider fields and translate text, reasoning, tools,
and usage. They do not render prompts or manage inference and stream state.
"""

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from reef_client.provider_protocol import usage_of

from reef.core.chat_requests import anthropic_prompt
from reef.inference.types import EngineAnswerError

#: Provider fields forwarded unchanged to native engines.
NATIVE_REQUEST_KEYS = ("lora_path", "rid", "sglang_sampling_params", "vllm_sampling_params")
#: Reef's extension of Anthropic Messages: the request fields that ask for the sampled tokens' log probabilities and
#: token IDs, as Chat Completions names them. A buffered response then carries them at its top level.
TOKEN_REQUEST_KEYS = ("logprobs", "return_token_ids")
#: Placeholder signature for thinking blocks from local models, which do not emit Anthropic's cryptographic
#: signature. Clients such as pi treat a missing or blank signature as an aborted block and resend the thinking text
#: as visible assistant content, so Reef sends this non-empty value and ignores it on return.
LOCAL_THINKING_SIGNATURE = "reef-unsigned"


def thinking_signature(value: object) -> str:
    """Return ``value`` when it is a non-blank string, else ``LOCAL_THINKING_SIGNATURE``."""
    return value if isinstance(value, str) and value.strip() else LOCAL_THINKING_SIGNATURE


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

    request: dict[str, Any] = {
        "model": model,
        **anthropic_prompt(payload),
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

    if "tools" in request:
        request["tool_choice"] = anthropic_tool_choice(payload.get("tool_choice"))
    elif payload.get("tool_choice") is not None:
        raise ValueError("Anthropic tool_choice requires tools")
    thinking = payload.get("thinking")
    if isinstance(thinking, Mapping) and thinking.get("type") in ("disabled", "between_tools"):
        # An engine that takes the Messages call itself never converts through a provider, so name the
        # Chat Completions form of thinking off, which its prompt renderer turns into a template argument.
        request["reasoning_effort"] = "none"
    return request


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


def message_blocks(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The content blocks of the chat ``message`` of a reply: its thinking, its text and its tool calls, each only when it
    is there. ``EngineAnswerError`` for a tool call whose arguments are not the JSON text of an object."""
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
    return content


def anthropic_response(original_request: Mapping[str, Any], response: Mapping[str, Any]) -> dict[str, Any]:
    choice = response["choices"][0]
    content = message_blocks(choice["message"])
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
