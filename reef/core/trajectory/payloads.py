"""Provider payloads as ATIF, in both directions and without loss (RFC #1054).

A payload is the body of one model call with its ``response``: an OpenAI chat completion (``messages``), an
Anthropic message (``messages`` with ``system``), or an OpenAI response (``input`` with ``instructions``). This
module turns such a payload into ATIF objects and back:

* Each request message, and a top-level ``system`` or ``instructions`` before them, becomes an entry: a list of ATIF
  elements. An element is an ATIF step without ``step_id`` (it has ``source``), or an ATIF observation result (a
  tool result; it has ``source_call_id``). A trajectory numbers its steps and attaches each result to the step that
  made its tool call (``folded_steps``).
* ``tools`` becomes an ATIF agent fragment: function tools in ``tool_definitions``, other tools in
  ``extra.reef.other_tools``.
* The reply in ``response`` becomes agent steps; the other request fields and the rest of the response stay with
  the call.

The ATIF fields cannot hold every provider field: ``cache_control``, a tool call's ``arguments`` string, an
Anthropic thinking ``signature``, and the like. Each conversion therefore renders its ATIF objects back to the
provider form and keeps the difference to the original as a patch (``patch_of``) in ``extra.reef.patch`` of the
entry's first element, of the agent fragment, or of the call. Rendering and then applying the patch gives the
original value exactly, so ``provider_payload(atif_call(P))`` equals ``P``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from reef.protocol.base import canonical_json
from reef.protocol.training.images import image_path

#: The providers whose payload shapes this module knows.
OPENAI_CHAT = "openai-chat"
ANTHROPIC = "anthropic"
OPENAI_RESPONSES = "openai-responses"


def patch_of(original: Any, rendered: Any) -> dict[str, Any] | None:
    """The patch that turns the JSON value ``rendered`` into ``original``, or ``None`` when they are equal.

    A patch is ``{"=": v}`` (the value is ``v``), ``{"~": {key: patch}}`` (patch these keys of an object; a key's
    patch ``{"-": true}`` removes it), or ``{"[]": {index: patch}}`` (patch these items of a list of the same
    length). Values are compared by their canonical JSON, so ``1`` and ``True`` differ.
    """
    if canonical_json(original) == canonical_json(rendered):
        return None
    if isinstance(original, Mapping) and isinstance(rendered, Mapping):
        changes: dict[str, Any] = {}
        for key, value in original.items():
            if key not in rendered:
                changes[key] = {"=": value}
            else:
                change = patch_of(value, rendered[key])
                if change is not None:
                    changes[key] = change
        for key in rendered:
            if key not in original:
                changes[key] = {"-": True}
        return {"~": changes}
    if isinstance(original, list) and isinstance(rendered, list) and len(original) == len(rendered):
        items = {}
        for index, (value, rendered_value) in enumerate(zip(original, rendered, strict=True)):
            change = patch_of(value, rendered_value)
            if change is not None:
                items[str(index)] = change
        return {"[]": items}
    return {"=": original}


def patched(rendered: Any, patch: Mapping[str, Any] | None) -> Any:
    """``rendered`` with ``patch`` applied (``patch_of``); ``rendered`` itself when ``patch`` is ``None``.

    Raise ``ValueError`` when the patch does not fit the value.
    """
    if patch is None:
        return rendered
    if "=" in patch:
        return patch["="]
    if "~" in patch:
        if not isinstance(rendered, Mapping):
            raise ValueError("an object patch applies to an object")
        result = dict(rendered)
        for key, change in patch["~"].items():
            if "-" in change:
                result.pop(key, None)
            else:
                result[key] = patched(result.get(key), change)
        return result
    if "[]" in patch:
        if not isinstance(rendered, list):
            raise ValueError("a list patch applies to a list")
        items = list(rendered)
        for index, change in patch["[]"].items():
            items[int(index)] = patched(items[int(index)], change)
        return items
    raise ValueError(f"unknown patch {patch!r}")


def element_patch(element: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The patch that an element, an agent fragment or a call keeps in ``extra.reef.patch``, if any."""
    extra = element.get("extra")
    reef = extra.get("reef") if isinstance(extra, Mapping) else None
    return reef.get("patch") if isinstance(reef, Mapping) else None


def with_patch(element: dict[str, Any], patch: Mapping[str, Any] | None) -> dict[str, Any]:
    """``element`` with ``patch`` in ``extra.reef.patch``; ``element`` itself when there is no patch."""
    if patch is None:
        return element
    return {**element, "extra": {"reef": {"patch": dict(patch)}}}


def without_patch(element: Mapping[str, Any]) -> dict[str, Any]:
    """``element`` without the patch that ``with_patch`` added."""
    return {key: value for key, value in element.items() if key != "extra"}


# --- Content ---------------------------------------------------------------------------------------------------


def atif_message(content: Any) -> str | list[dict[str, Any]]:
    """The ATIF message of a provider message's content: a string, or a list of ATIF content parts.

    A text part keeps its text, an image part its media type and path, and any other part becomes a text part of
    its JSON. ``None`` becomes ``""``.
    """
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        return canonical_json(content)
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, Mapping) and part.get("type") in ("text", "input_text", "output_text"):
            parts.append({"type": "text", "text": str(part.get("text", ""))})
            continue
        image = image_path(part) if isinstance(part, Mapping) else None
        if image is not None:
            parts.append({"type": "image", "source": {"media_type": image[0], "path": image[1]}})
        else:
            parts.append({"type": "text", "text": canonical_json(part)})
    return parts


def provider_content(message: Any, provider: str, *, assistant: bool = False) -> Any:
    """The provider content of an ATIF message: a string stays a string, and each part takes the provider's form."""
    if not isinstance(message, list):
        return message
    content: list[dict[str, Any]] = []
    for part in message:
        if part.get("type") == "image":
            path = part["source"]["path"]
            if provider == ANTHROPIC:
                if path.startswith("data:") and ";base64," in path:
                    content.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": part["source"]["media_type"],
                                "data": path.split(";base64,", 1)[1],
                            },
                        }
                    )
                else:
                    content.append({"type": "image", "source": {"type": "url", "url": path}})
            elif provider == OPENAI_RESPONSES:
                content.append({"type": "input_image", "image_url": path})
            else:
                content.append({"type": "image_url", "image_url": {"url": path}})
        else:
            kind = "text"
            if provider == OPENAI_RESPONSES:
                kind = "output_text" if assistant else "input_text"
            content.append({"type": kind, "text": part.get("text", "")})
    return content


# --- Tool calls --------------------------------------------------------------------------------------------------


def atif_tool_call(call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
    """The ATIF tool call of a provider call; a JSON-string ``arguments`` is parsed into an object."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"raw_arguments": arguments}
    if not isinstance(arguments, Mapping):
        arguments = {"raw_arguments": arguments}
    return {"tool_call_id": str(call_id), "function_name": str(name), "arguments": dict(arguments)}


def arguments_json(arguments: Mapping[str, Any]) -> str:
    """The JSON string of a tool call's arguments, as a provider sends it."""
    return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))


# --- Messages ----------------------------------------------------------------------------------------------------


def step(source: str, message: Any, *, copied: bool = False, **fields: Any) -> dict[str, Any]:
    """An ATIF step without ``step_id``; ``copied`` marks an agent step that a request resent."""
    result: dict[str, Any] = {"source": source, "message": message}
    result.update({key: value for key, value in fields.items() if value})
    if copied and source == "agent":
        result["is_copied_context"] = True
    return result


def source_of(role: Any) -> str:
    """The ATIF source of a provider role."""
    if role == "assistant":
        return "agent"
    return "system" if role in ("system", "developer") else "user"


#: The fields of a Chat Completions assistant message that can hold its reasoning text, the preferred one first.
#: Most engines write ``reasoning_content``; vLLM writes ``reasoning``.
CHAT_REASONING_FIELDS = ("reasoning_content", "reasoning")


def chat_reasoning(message: Mapping[str, Any]) -> str | None:
    """The reasoning text of a Chat Completions assistant message: the first non-empty string among its
    ``CHAT_REASONING_FIELDS``, or ``None`` when it has none.

    An agent resends a reply's reasoning as ``reasoning_content`` whichever field the engine wrote. Reading both
    fields gives the reply and the resent turn one ATIF form, so a trajectory holds the turn once
    (``TrajectoryBuilder.add``). The element's patch restores the message's own field.
    """
    for name in CHAT_REASONING_FIELDS:
        value = message.get(name)
        if isinstance(value, str) and value:
            return value
    return None


def openai_chat_elements(message: Mapping[str, Any], *, copied: bool) -> list[dict[str, Any]]:
    role = message.get("role")
    if role == "tool":
        return [{"source_call_id": str(message.get("tool_call_id")), "content": atif_message(message.get("content"))}]
    calls = [
        atif_tool_call(
            call.get("id"), (call.get("function") or {}).get("name"), (call.get("function") or {}).get("arguments")
        )
        for call in message.get("tool_calls") or []
        if isinstance(call, Mapping)
    ]
    source = source_of(role)
    return [
        step(
            source,
            atif_message(message.get("content")),
            copied=copied,
            reasoning_content=chat_reasoning(message) if source == "agent" else None,
            tool_calls=calls if source == "agent" else None,
        )
    ]


def openai_chat_message(elements: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    element = elements[0]
    if "source_call_id" in element:
        return {
            "role": "tool",
            "tool_call_id": element["source_call_id"],
            "content": provider_content(element.get("content"), OPENAI_CHAT),
        }
    role = {"agent": "assistant", "system": "system"}.get(element["source"], "user")
    # An assistant message that only calls tools has no content.
    content = None if element["message"] == "" and element.get("tool_calls") else element["message"]
    message: dict[str, Any] = {"role": role, "content": provider_content(content, OPENAI_CHAT)}
    if element.get("tool_calls"):
        message["tool_calls"] = [
            {
                "id": call["tool_call_id"],
                "type": "function",
                "function": {"name": call["function_name"], "arguments": arguments_json(call["arguments"])},
            }
            for call in element["tool_calls"]
        ]
    if element.get("reasoning_content"):
        message["reasoning_content"] = element["reasoning_content"]
    return message


def anthropic_elements(message: Mapping[str, Any], *, copied: bool) -> list[dict[str, Any]]:
    role = message.get("role")
    content = message.get("content")
    if not isinstance(content, list):
        return [step(source_of(role), atif_message(content), copied=copied)]
    blocks = [block for block in content if isinstance(block, Mapping)]
    results = [
        {"source_call_id": str(block.get("tool_use_id")), "content": atif_message(block.get("content"))}
        for block in blocks
        if block.get("type") == "tool_result"
    ]
    calls = [
        atif_tool_call(block.get("id"), block.get("name"), block.get("input", {}))
        for block in blocks
        if block.get("type") == "tool_use"
    ]
    reasoning = "".join(str(block.get("thinking", "")) for block in blocks if block.get("type") == "thinking")
    parts = [
        block
        for block in content
        if not isinstance(block, Mapping)
        or block.get("type") not in ("tool_result", "tool_use", "thinking", "redacted_thinking")
    ]
    source = source_of(role)
    if results and not parts and source == "user":
        return list(results)
    elements: list[dict[str, Any]] = list(results)
    elements.append(
        step(
            source,
            atif_message(parts) if parts else "",
            copied=copied,
            reasoning_content=reasoning if source == "agent" else None,
            tool_calls=calls if source == "agent" else None,
        )
    )
    return elements


def anthropic_message(elements: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    content: list[Any] = []
    role = "user"
    for element in elements:
        if "source_call_id" in element:
            content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": element["source_call_id"],
                    "content": provider_content(element.get("content"), ANTHROPIC),
                }
            )
            continue
        role = "assistant" if element["source"] == "agent" else "user"
        if element.get("reasoning_content"):
            content.append({"type": "thinking", "thinking": element["reasoning_content"]})
        message = element["message"]
        if isinstance(message, str):
            if len(elements) == 1 and not element.get("tool_calls") and not element.get("reasoning_content"):
                return {"role": role, "content": message}
            if message:
                content.append({"type": "text", "text": message})
        else:
            content.extend(provider_content(message, ANTHROPIC))
        content.extend(
            {"type": "tool_use", "id": call["tool_call_id"], "name": call["function_name"], "input": call["arguments"]}
            for call in element.get("tool_calls") or []
        )
    return {"role": role, "content": content}


#: The Responses item types that make a tool call, and those that give its result.
RESPONSES_CALL_ITEMS = frozenset({"function_call", "custom_tool_call"})
RESPONSES_RESULT_ITEMS = frozenset({"function_call_output", "custom_tool_call_output"})


def responses_tool_call(item: Mapping[str, Any]) -> dict[str, Any]:
    """The Chat Completions tool call of a Responses ``function_call`` or ``custom_tool_call`` item.

    A custom tool call's ``input`` is the free-form text that the serving conversion gives as the ``content``
    argument of the call (``litellm``).
    """
    if item.get("type") == "custom_tool_call":
        raw = item.get("input")
        arguments: Any = {"content": raw} if raw else {}
    else:
        arguments = item.get("arguments")
    name = str(item.get("name") or "")
    if item.get("namespace"):
        name = f"{item['namespace']}__{name}"
    return {
        "id": str(item.get("call_id") or item.get("id") or ""),
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else arguments_json(arguments or {}),
        },
    }


def openai_responses_elements(item: Mapping[str, Any], *, copied: bool) -> list[dict[str, Any]]:
    kind = item.get("type")
    if kind in RESPONSES_CALL_ITEMS:
        call = responses_tool_call(item)
        return [
            step(
                "agent",
                "",
                copied=copied,
                tool_calls=[atif_tool_call(call["id"], call["function"]["name"], call["function"]["arguments"])],
            )
        ]
    if kind in RESPONSES_RESULT_ITEMS:
        return [{"source_call_id": str(item.get("call_id")), "content": atif_message(item.get("output"))}]
    if kind == "reasoning":
        summary = item["summary"] if isinstance(item.get("summary"), list) else []
        reasoning = "\n".join(str(part.get("text", "")) for part in summary if isinstance(part, Mapping))
        return [step("agent", "", copied=copied, reasoning_content=reasoning or None)]
    if "role" in item:
        return [step(source_of(item.get("role")), atif_message(item.get("content")), copied=copied)]
    return [step("user", "")]


def responses_content(content: Any) -> Any:
    """The Chat Completions content of a Responses content value.

    Text parts become one string when the content has only text, as ``chat_messages`` gives the engine.
    """
    if isinstance(content, str) or content is None:
        return content
    if not isinstance(content, list):
        return content
    parts: list[Any] = []
    for part in content:
        if not isinstance(part, Mapping):
            parts.append(part)
            continue
        kind = part.get("type")
        if kind == "input_text" or kind == "output_text" or kind == "text":
            parts.append({"type": "text", "text": str(part.get("text", ""))})
        elif kind == "input_image" or kind == "image_url":
            parts.append({"type": "image_url", "image_url": part.get("image_url")})
        else:
            parts.append(dict(part))
    if parts and all(isinstance(part, Mapping) and part.get("type") == "text" for part in parts):
        return "\n".join(str(part["text"]) for part in parts)
    return parts


def responses_reasoning_text(item: Mapping[str, Any]) -> str:
    """The reasoning text of a Responses ``reasoning`` item, as the serving conversion replays it."""
    content = item.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        text = "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, Mapping) and part.get("type") not in ("encrypted_content", "redacted_thinking")
        )
        if text.strip():
            return text
    summary = item["summary"] if isinstance(item.get("summary"), list) else []
    return "\n".join(str(part.get("text", "")) for part in summary if isinstance(part, Mapping))


#: The first line that serving gives a system message in the middle of the conversation.
LATER_SYSTEM_MESSAGE = "[System message, not from the user]"


def normalize_chat_system_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """``messages`` with system messages as ``chat_messages`` gives them to the engine.

    Consecutive system messages at the start become one, and a later system message becomes a user message that
    says where it comes from, as some chat templates refuse a system message that is not first.
    """
    normalized: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "system" and normalized:
            if len(normalized) == 1 and normalized[0].get("role") == "system":
                normalized[0] = {
                    **normalized[0],
                    "content": f"{normalized[0].get('content')}\n\n{message.get('content')}",
                }
                continue
            message = {"role": "user", "content": f"{LATER_SYSTEM_MESSAGE}\n{message.get('content')}"}
        normalized.append(message)
    return normalized


def responses_chat_messages(items: Sequence[Any]) -> list[dict[str, Any]]:
    """The Chat Completions messages that the serving conversion makes of Responses ``items``.

    The items of one reply become one assistant message: its reasoning, its text and all its calls. A custom tool
    call becomes a function call, and a tool output becomes a tool message for its call. The system messages at
    the start become one, as ``chat_messages`` gives the engine. Training builds its steps from these messages, so
    a reply trains as the one turn that the engine read and wrote.
    """
    messages: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        kind = item.get("type")
        if kind in RESPONSES_CALL_ITEMS:
            call = responses_tool_call(item)
            if messages and messages[-1].get("role") == "assistant":
                messages[-1].setdefault("tool_calls", []).append(call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            continue
        if kind in RESPONSES_RESULT_ITEMS:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id")),
                    "content": responses_content(item.get("output")),
                }
            )
            continue
        if kind == "reasoning":
            reasoning = responses_reasoning_text(item)
            if messages and messages[-1].get("role") == "assistant":
                if reasoning:
                    existing = messages[-1].get("reasoning_content")
                    combined = f"{existing}\n{reasoning}" if existing else reasoning
                    messages[-1] = {**messages[-1], "reasoning_content": combined}
            else:
                messages.append({"role": "assistant", "content": None, "reasoning_content": reasoning})
            continue
        if kind == "additional_tools":
            continue
        role = str(item.get("role") or "user")
        role = "system" if role == "developer" else role
        content = responses_content(item.get("content"))
        if role == "assistant" and messages and messages[-1].get("role") == "assistant":
            last = messages[-1]
            if not last.get("content"):
                messages[-1] = {**last, "content": content}
                continue
        messages.append({"role": role, "content": content})
    return normalize_chat_system_messages(messages)


def openai_responses_item(elements: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    element = elements[0]
    if "source_call_id" in element:
        return {
            "type": "function_call_output",
            "call_id": element["source_call_id"],
            "output": provider_content(element.get("content"), OPENAI_RESPONSES),
        }
    calls = element.get("tool_calls") or []
    if element["source"] == "agent" and calls:
        call = calls[0]
        return {
            "type": "function_call",
            "call_id": call["tool_call_id"],
            "name": call["function_name"],
            "arguments": arguments_json(call["arguments"]),
        }
    if element["source"] == "agent" and element.get("reasoning_content") and element["message"] == "":
        return {"type": "reasoning", "summary": [{"type": "summary_text", "text": element["reasoning_content"]}]}
    role = {"agent": "assistant", "system": "system"}.get(element["source"], "user")
    return {
        "role": role,
        "content": provider_content(element["message"], OPENAI_RESPONSES, assistant=role == "assistant"),
    }


ELEMENTS = {
    OPENAI_CHAT: openai_chat_elements,
    ANTHROPIC: anthropic_elements,
    OPENAI_RESPONSES: openai_responses_elements,
}
RENDER = {OPENAI_CHAT: openai_chat_message, ANTHROPIC: anthropic_message, OPENAI_RESPONSES: openai_responses_item}


def message_entry(message: Any, provider: str, *, copied: bool) -> list[dict[str, Any]]:
    """The ATIF elements of one provider message, with the patch that restores the message exactly."""
    elements = ELEMENTS[provider](message, copied=copied) if isinstance(message, Mapping) else [step("user", "")]
    return [with_patch(elements[0], patch_of(message, RENDER[provider](elements))), *elements[1:]]


def provider_message(entry: Sequence[Mapping[str, Any]], provider: str) -> Any:
    """The provider message of an entry (``message_entry``)."""
    elements = [without_patch(element) for element in entry]
    return patched(RENDER[provider](elements), element_patch(entry[0]))


def system_entry(value: Any) -> list[dict[str, Any]]:
    """The ATIF elements of a top-level ``system`` or ``instructions`` value: one system step."""
    element = step("system", atif_message(value))
    return [with_patch(element, patch_of(value, system_value(element)))]


def system_value(element: Mapping[str, Any]) -> Any:
    """The provider value of a top-level system step, before its patch."""
    message = element["message"]
    return message if isinstance(message, str) else provider_content(message, ANTHROPIC)


# --- Tools -------------------------------------------------------------------------------------------------------


def atif_agent(tools: Any, provider: str) -> dict[str, Any]:
    """The ATIF agent fragment of a payload's ``tools``, with the patch that restores them exactly.

    Function tools take OpenAI's function schema in ``tool_definitions``; other tools, such as server tools, stay
    in ``extra.reef.other_tools`` with their positions.
    """
    definitions: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for index, tool in enumerate(tools if isinstance(tools, list) else []):
        function = tool_function(tool, provider) if isinstance(tool, Mapping) else None
        if function is None:
            others.append({"index": index, "tool": tool})
        else:
            definitions.append({"type": "function", "function": function})
    agent: dict[str, Any] = {"tool_definitions": definitions}
    reef: dict[str, Any] = {"other_tools": others} if others else {}
    patch = patch_of(tools, provider_tools({**agent, "extra": {"reef": reef}}, provider))
    if patch is not None:
        reef["patch"] = patch
    return {**agent, "extra": {"reef": reef}} if reef else agent


def tool_function(tool: Mapping[str, Any], provider: str) -> dict[str, Any] | None:
    """The OpenAI function schema of a provider tool, or ``None`` for a tool that is not a function."""
    if provider == ANTHROPIC:
        if "input_schema" not in tool:
            return None
        function = {"name": tool.get("name"), "parameters": tool.get("input_schema")}
    elif tool.get("type") != "function":
        return None
    elif provider == OPENAI_RESPONSES:
        function = {"name": tool.get("name"), "parameters": tool.get("parameters")}
    else:
        inner = tool.get("function")
        if not isinstance(inner, Mapping):
            return None
        function = {"name": inner.get("name"), "parameters": inner.get("parameters")}
        tool = inner
    if function["parameters"] is None:
        # A tool without parameters has none in its schema either, as a chat template expects.
        function.pop("parameters")
    if isinstance(tool.get("description"), str):
        function["description"] = tool["description"]
    return function


def provider_tools(agent: Mapping[str, Any], provider: str) -> Any:
    """The provider ``tools`` of an ATIF agent fragment (``atif_agent``)."""
    tools: list[Any] = []
    for definition in agent.get("tool_definitions") or []:
        function = definition["function"]
        if provider == ANTHROPIC:
            tool = {"name": function.get("name"), "input_schema": function.get("parameters")}
        elif provider == OPENAI_RESPONSES:
            tool = {"type": "function", "name": function.get("name"), "parameters": function.get("parameters")}
        else:
            tool = {"type": "function", "function": dict(function)}
        if provider != OPENAI_CHAT and "description" in function:
            tool["description"] = function["description"]
        tools.append(tool)
    extra = agent.get("extra")
    reef = extra.get("reef", {}) if isinstance(extra, Mapping) else {}
    for other in reef.get("other_tools", []):
        tools.insert(other["index"], other["tool"])
    return patched(tools, reef.get("patch"))


# --- Replies -----------------------------------------------------------------------------------------------------


def reply_messages(response: Any) -> list[Any] | None:
    """The messages of a response that a client appends to its next request, or ``None``.

    A chat completion gives the message of its first choice, a response its ``output`` items, and an Anthropic
    message its role and content. A response without one of these shapes has no reply messages.
    """
    if not isinstance(response, Mapping):
        return None
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message")
        return [message] if isinstance(message, Mapping) else None
    output = response.get("output")
    if isinstance(output, list):
        return output
    if response.get("type") == "message" and isinstance(response.get("content"), list):
        return [{"role": response.get("role", "assistant"), "content": response["content"]}]
    return None


def reply_skeleton(messages: list[Any], provider: str) -> dict[str, Any]:
    """The response of the reply messages ``messages``, before the call's patch."""
    if provider == OPENAI_RESPONSES:
        return {"output": messages}
    if provider == ANTHROPIC:
        message = messages[0] if messages else {"role": "assistant", "content": []}
        return {"type": "message", "role": message.get("role"), "content": message.get("content")}
    return {"choices": [{"message": message} for message in messages]}


__all__ = [
    "ANTHROPIC",
    "OPENAI_CHAT",
    "OPENAI_RESPONSES",
    "atif_agent",
    "atif_message",
    "message_entry",
    "patch_of",
    "patched",
    "provider_message",
    "provider_tools",
    "reply_messages",
    "responses_chat_messages",
]
