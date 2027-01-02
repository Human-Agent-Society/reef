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

import itertools
import json
from collections.abc import Mapping, Sequence
from typing import Any

from reef.protocol.base import JsonValue, canonical_json
from reef.protocol.training.images import image_path

#: The types of a content part that is text.
TEXT_TYPES = ("text", "input_text", "output_text")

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
    if isinstance(original, Mapping) and isinstance(rendered, Mapping):
        # A value that only one of them has is not encoded: the token IDs of a call can be a megabyte of JSON.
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
        return {"~": changes} if changes else None
    if canonical_json(original) == canonical_json(rendered):
        return None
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


def reef_extension(element: Mapping[str, Any]) -> Mapping[str, Any]:
    """The object ``extra.reef`` of an ATIF document, step or agent fragment, or ``{}`` when it has none."""
    extra = element.get("extra")
    reef = extra.get("reef") if isinstance(extra, Mapping) else None
    return reef if isinstance(reef, Mapping) else {}


def element_patch(element: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The patch that an element, an agent fragment or a call keeps in ``extra.reef.patch``, if any."""
    return reef_extension(element).get("patch")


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
        if isinstance(part, Mapping) and part.get("type") in TEXT_TYPES:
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
    original = arguments
    if isinstance(arguments, str):
        try:
            arguments = arguments_value(arguments)
        except ValueError:
            arguments = None
    call = {"tool_call_id": str(call_id), "function_name": str(name)}
    if isinstance(arguments, Mapping):
        return {**call, "arguments": dict(arguments)}
    # ATIF requires an object. Mark our wrapper so a real parameter named raw_arguments is never mistaken for it.
    return {**call, "arguments": {"raw_arguments": original}, "extra": {"reef": {"wrapped_arguments": True}}}


def wrapped_arguments(call: Mapping[str, Any]) -> bool:
    """Whether the call's arguments are Reef's lossless wrapper, rather than the model's own object."""
    extra = call.get("extra")
    reef = extra.get("reef") if isinstance(extra, Mapping) else None
    return isinstance(reef, Mapping) and reef.get("wrapped_arguments") is True


def chat_arguments(call: Mapping[str, Any]) -> str:
    """The argument string for a projected Chat tool call, including non-object provider values."""
    if not wrapped_arguments(call):
        return json.dumps(call["arguments"])
    raw = call["arguments"].get("raw_arguments")
    if raw is None or raw == "":
        return "{}"
    return raw if isinstance(raw, str) else json.dumps(raw)


def arguments_value(text: str) -> JsonValue:
    """The JSON value of a tool call's ``arguments`` string. ``ValueError`` for text that is not JSON, that has a
    number too long or brackets too deep for Python to read, or whose value has no UTF-8 form, such as half of an
    escaped emoji."""
    try:
        value: JsonValue = json.loads(text)
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    except RecursionError as error:
        raise ValueError("the tool arguments are nested too deep") from error
    return value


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
    raw_calls = message.get("tool_calls")
    calls: list[dict[str, Any]] = []
    for call in raw_calls if isinstance(raw_calls, list) else ():
        if isinstance(call, Mapping):
            raw_function = call.get("function")
            function = raw_function if isinstance(raw_function, Mapping) else {}
            calls.append(atif_tool_call(call.get("id"), function.get("name"), function.get("arguments")))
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


def openai_responses_elements(item: Mapping[str, Any], *, copied: bool) -> list[dict[str, Any]]:
    kind = item.get("type")
    if kind == "function_call":
        return [
            step(
                "agent",
                "",
                copied=copied,
                tool_calls=[atif_tool_call(item.get("call_id"), item.get("name"), item.get("arguments"))],
            )
        ]
    if kind == "function_call_output":
        return [{"source_call_id": str(item.get("call_id")), "content": atif_message(item.get("output"))}]
    if kind == "reasoning":
        summary = item["summary"] if isinstance(item.get("summary"), list) else []
        reasoning = "\n".join(str(part.get("text", "")) for part in summary if isinstance(part, Mapping))
        return [step("agent", "", copied=copied, reasoning_content=reasoning or None)]
    if "role" in item:
        return [step(source_of(item.get("role")), atif_message(item.get("content")), copied=copied)]
    return [step("user", "")]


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


# --- What an ATIF form leaves out ----------------------------------------------------------------------------------

#: The Responses items that ``openai_responses_elements`` reads. An item without a type is a message.
READ_ITEMS = (None, "message", "function_call", "function_call_output", "reasoning")


def chat_content_left_out(message: Mapping[str, Any], separator: str) -> dict[str, JsonValue]:
    left: dict[str, JsonValue] = {}
    role = message.get("role")
    if role not in ("user", "assistant", "system", "developer", "tool"):
        left["role"] = role
    # Engines read the name of a speaker. Some clients name the tool of a result, which its call ID already says.
    names = ("function_call", "refusal") if role == "tool" else ("name", "function_call", "refusal")
    left.update({name: message[name] for name in names if message.get(name)})
    calls = message.get("tool_calls")
    custom = [
        call.get("custom")
        for call in (calls if isinstance(calls, list) else ())
        if isinstance(call, Mapping) and call.get("custom")
    ]
    if custom:
        left["custom_calls"] = custom
    return left


#: The order of the blocks of a Messages message as ``anthropic_elements`` gives them. Any other block comes third.
BLOCK_ORDER = {"tool_result": 0, "thinking": 1, "redacted_thinking": 1, "tool_use": 3}


def anthropic_content_left_out(message: Mapping[str, Any], separator: str) -> dict[str, JsonValue]:
    content = message.get("content")
    if not isinstance(content, list):
        return {}
    blocks = [block if isinstance(block, Mapping) else {} for block in content]
    left: dict[str, JsonValue] = {}
    failed = [str(b.get("tool_use_id")) for b in blocks if b.get("type") == "tool_result" and b.get("is_error")]
    if failed:
        left["failed"] = list(failed)
    redacted = [b.get("data") for b in blocks if b.get("type") == "redacted_thinking"]
    if redacted:
        left["redacted_thinking"] = redacted
    # A client can drop an empty text block, or split a text, when it resends a message. So texts beside each other count
    # as one, and its length tells where the other blocks stand between the texts.
    ranks: list[int] = []
    order: list[JsonValue] = []
    shown = [block for block in blocks if block.get("type") != "text" or block.get("text")]
    for is_text, run in itertools.groupby(shown, lambda block: block.get("type") == "text"):
        kinds = [BLOCK_ORDER.get(str(block.get("type")), 2) for block in ([{}] if is_text else run)]
        ranks += kinds
        order += [{"text": len(separator.join(str(block["text"]) for block in run))}] if is_text else kinds
    if ranks != sorted(ranks):
        left["order"] = order
    return left


def joined_text(output: JsonValue, separator: str) -> JsonValue:
    """The output of a tool as one string, when its parts hold text alone."""
    texts = [
        part["text"]
        for part in (output if isinstance(output, list) else ())
        if isinstance(part, Mapping)
        and part.keys() == {"type", "text"}
        and part["type"] in TEXT_TYPES
        and isinstance(part["text"], str)
    ]
    if isinstance(output, list) and len(texts) == len(output):
        return separator.join(texts)
    return output


def openai_responses_content_left_out(item: Mapping[str, Any], separator: str) -> dict[str, JsonValue]:
    kind = item.get("type")
    if kind == "reasoning":
        # The ATIF form holds the summary, or nothing of a reasoning item without one.
        hidden = ("content", "encrypted_content")
        return {} if item.get("summary") else {name: item[name] for name in hidden if item.get(name)}
    if kind in READ_ITEMS and (kind is not None or "role" in item):
        return {}
    # A client can leave out the ID and the status that the provider gave an item. A reference is its ID alone.
    names = ("status",) if kind in (None, "item_reference") else ("id", "status")
    left = {name: value for name, value in item.items() if name not in names and value is not None}
    if "output" in left:
        left["output"] = joined_text(left["output"], separator)
    return left


LEFT_OUT = {
    OPENAI_CHAT: chat_content_left_out,
    ANTHROPIC: anthropic_content_left_out,
    OPENAI_RESPONSES: openai_responses_content_left_out,
}


def content_left_out(message: Mapping[str, Any], provider: str, separator: str = "") -> dict[str, JsonValue]:
    """What a model can read in ``message`` but its ATIF elements (``ELEMENTS``) do not hold, such as the input of a
    custom tool call, the error mark of a tool result or the order of mixed blocks. Empty when they hold everything.

    Another spelling of one message, such as ``cache_control``, an item's ``id`` or a null field, is not part of it. Nor
    is the place where a text is split into parts, which ``separator`` joins."""
    return LEFT_OUT[provider](message, separator)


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
        elif provider == OPENAI_CHAT:
            definitions.append(dict(tool))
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
        return dict(inner)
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
            tool = dict(definition)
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
    "arguments_value",
    "atif_agent",
    "atif_message",
    "content_left_out",
    "message_entry",
    "patch_of",
    "patched",
    "provider_message",
    "provider_tools",
    "reef_extension",
    "reply_messages",
]
