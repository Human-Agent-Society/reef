"""Calls of the OpenAI Responses API as Chat Completions prompts, for serving and for recorded training calls.

``ResponsesPrompt`` reads a request: its messages, its tools, and the tool that each name of the chat form stands for.
``responses_reply`` reads the items of one reply. Both raise ``ValueError`` for what Chat Completions cannot express.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.chat_requests import chat_messages, with_media_after_tool_results

#: The content parts that hold text.
TEXT_PARTS = frozenset({"input_text", "output_text", "text"})
#: The content parts that have one form in both APIs.
CHAT_PARTS = frozenset({"audio_url", "image_url", "input_audio", "video_url"})
#: The items that Chat Completions can express. The others are the work of a provider, such as its web searches.
RESPONSES_ITEMS = frozenset(
    {
        "additional_tools",
        "custom_tool_call",
        "custom_tool_call_output",
        "function_call",
        "function_call_output",
        "message",
        "reasoning",
    }
)
ROLES = {"assistant": "assistant", "developer": "system", "system": "system", "user": "user"}
#: The longest tool name that hosted providers of Chat Completions take.
LONGEST_TOOL_NAME = 64


def objects(value: object, label: str) -> list[Mapping[str, Any]]:
    """``value``, a JSON list of objects; None gives no object, and another value a ``ValueError`` that names
    ``label``."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(entry, Mapping) for entry in value):
        raise ValueError(f"{label} must be a list of objects")
    return value


def text_field(item: Mapping[str, Any], name: str, label: str) -> str:
    """The text ``name`` of ``item``, "" when it is missing or null. ``ValueError`` names ``label`` for another
    value."""
    value = item.get(name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"the {name} of {label} must be text")
    return value


# -- Tools --------------------------------------------------------------------


def chat_tool_name(namespace: str, name: str) -> str:
    """The name of a tool in Chat Completions, which has no namespaces. A name that is too long for a hosted provider
    ends in a digest of the whole one."""
    joined = f"{namespace}__{name}" if namespace else name
    if len(joined) <= LONGEST_TOOL_NAME:
        return joined
    digest = hashlib.sha256(joined.encode()).hexdigest()[:8]
    return f"{joined[: LONGEST_TOOL_NAME - 9]}_{digest}"


@dataclass(frozen=True)
class ResponsesTool:
    """One tool as the client knows it. ``namespace`` is empty for a tool outside a namespace. ``is_custom`` is true
    for a tool that takes free text, which the model gives as the argument ``content``."""

    name: str
    namespace: str = ""
    is_custom: bool = False


def without_closed_objects(schema: object) -> object:
    """``schema`` without ``"additionalProperties": false``, at any depth. The recorded Responses calls were served
    without it, and training has to render what the model read."""
    if isinstance(schema, list):
        return [without_closed_objects(entry) for entry in schema]
    if not isinstance(schema, Mapping):
        return schema
    return {
        key: without_closed_objects(value)
        for key, value in schema.items()
        if not (key == "additionalProperties" and value is False)
    }


def chat_tool(tool: Mapping[str, Any], *, name: str, prefix: str) -> dict[str, Any]:
    """``tool`` of type ``function`` or ``custom`` as Chat Completions takes it, called ``name``. ``prefix`` is the
    description of its namespace."""
    description = text_field(tool, "description", "a tool")
    description = "\n\n".join(part for part in (prefix, description) if part)
    if tool.get("type") == "custom":
        shape = tool.get("format")
        grammar = text_field(shape, "definition", "a tool's format") if isinstance(shape, Mapping) else ""
        if grammar and isinstance(shape, Mapping):
            description += f"\n\nFormat:\n```{text_field(shape, 'syntax', 'a tool')}\n{grammar}\n```"
        about = f"The {tool['name']} content following the specified format"
        parameters: dict[str, Any] = {
            "type": "object",
            "properties": {"content": {"type": "string", "description": about}},
            "required": ["content"],
        }
    else:
        given = without_closed_objects(tool.get("parameters") or {})
        if not isinstance(given, Mapping):
            raise ValueError("the parameters of a tool must be an object")
        parameters = {**given, "type": given.get("type", "object")}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


class ResponsesTools:
    """The tools of a request, by the names that the model reads.

    Codex sends tools again in ``additional_tools`` items, so a tool can be listed many times. It keeps its first place
    and has its newest definition. ``ValueError`` when one name of the chat form stands for two different tools.

    Values: ``listed`` maps each name to its tool, and ``chat`` maps it to the tool's chat form, in order. ``earlier``
    maps the name of each call in the request's history to its tool, which a resumed turn can have without its list.
    """

    def __init__(self, tools: object, items: Iterable[Mapping[str, Any]]) -> None:
        items = list(items)
        self.listed: dict[str, ResponsesTool] = {}
        self.chat: dict[str, dict[str, Any]] = {}
        for group in (tools, *(item.get("tools") for item in items if item.get("type") == "additional_tools")):
            for tool in objects(group, "tools"):
                if tool.get("type") == "namespace":
                    prefix = text_field(tool, "description", "a namespace")
                    for member in objects(tool.get("tools"), "a namespace's tools"):
                        self.add(member, text_field(tool, "name", "a namespace"), prefix)
                else:
                    self.add(tool, "", "")
        self.earlier = {
            self.name_of(item): ResponsesTool(
                str(item.get("name")), str(item.get("namespace") or ""), item["type"] == "custom_tool_call"
            )
            for item in items
            if item.get("type") in ("custom_tool_call", "function_call")
        }
        self.places = Counter(tool.name for tool in self.listed.values())

    def add(self, tool: Mapping[str, Any], namespace: str, prefix: str) -> None:
        if tool.get("type") not in ("custom", "function"):
            raise ValueError(f"it cannot run the provider's tool {tool.get('type')!r}")
        name = text_field(tool, "name", "a tool")
        if not name:
            raise ValueError("a tool needs a name")
        entry = ResponsesTool(name, namespace, tool["type"] == "custom")
        called = chat_tool_name(namespace, name)
        if self.listed.setdefault(called, entry) != entry:
            raise ValueError(f"two different tools have the name {called!r}")
        self.chat[called] = chat_tool(tool, name=called, prefix=prefix)

    def name_of(self, item: Mapping[str, Any]) -> str:
        """The chat name of the tool that ``item`` names: a call, or a tool choice."""
        name, namespace = text_field(item, "name", "a tool call"), text_field(item, "namespace", "a tool call")
        joined = chat_tool_name(namespace, name)
        # The OpenAI Agents SDK repeats the name of a tool outside a namespace as its namespace.
        return name if namespace == name and joined not in self.listed else joined

    def called(self, name: str) -> ResponsesTool:
        """The tool that the model called ``name``. A model can leave out the namespace, which is clear while one tool
        has the name. A name that no tool has stands for itself."""
        found = self.listed.get(name) or self.earlier.get(name)
        if found is None and self.places[name] == 1:
            found = next(tool for tool in self.listed.values() if tool.name == name)
        return found or ResponsesTool(name)

    def choice(self, value: object) -> object:
        """``value``, a ``tool_choice`` of the Responses API, as Chat Completions takes it."""
        if isinstance(value, Mapping) and value.get("type") in ("custom", "function") and value.get("name"):
            return {"type": "function", "function": {"name": self.name_of(value)}}
        if value in ("auto", "none", "required"):
            return value
        raise ValueError("tool_choice must be auto, none, required, or one function or custom tool")


# -- Messages -----------------------------------------------------------------


def chat_part(part: Mapping[str, Any]) -> dict[str, Any]:
    """One content part of a message or of a tool's output as Chat Completions takes it."""
    kind = part.get("type")
    if kind in TEXT_PARTS and isinstance(part.get("text"), str):
        return {"type": "text", "text": part["text"]}
    if kind == "refusal" and isinstance(part.get("refusal"), str):
        return {"type": "text", "text": part["refusal"]}
    if kind == "input_image" and isinstance(part.get("image_url"), str):
        return {"type": "image_url", "image_url": {"url": part["image_url"], "detail": part.get("detail") or "auto"}}
    if kind == "input_file" and part.get("file_data"):
        return {"type": "file", "file": {name: part[name] for name in ("file_data", "filename") if part.get(name)}}
    if kind in CHAT_PARTS:
        return dict(part)
    raise ValueError(f"it cannot take a content part of type {kind!r} with the fields {sorted(part)}")


def chat_content(content: object) -> str | list[dict[str, Any]]:
    """The content of a message: text, or its parts when it has any."""
    if isinstance(content, str):
        return content
    return [chat_part(part) for part in objects(content, "a message's content")] or ""


def output_content(output: object) -> str | list[dict[str, Any]]:
    """The output of a tool. Parts of text alone are one text. A value that is neither text nor known parts reaches the
    model as JSON."""
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    try:
        parts = [chat_part(part) for part in objects(output, "a tool's output")]
    except ValueError:
        return json.dumps(output)
    if all(part["type"] == "text" for part in parts):
        return "".join(part["text"] for part in parts)
    return [part for part in parts if part != {"type": "text", "text": ""}]


def reasoning_text(item: Mapping[str, Any]) -> str:
    """The text of a reasoning item: its own, or else its summary. "" for one that holds only encrypted reasoning."""
    for value in (item.get("content"), item.get("summary")):
        parts = [{"text": value}] if isinstance(value, str) else objects(value, "reasoning")
        texts = [part["text"].strip() for part in parts if isinstance(part.get("text"), str)]
        if joined := "\n".join(text for text in texts if text):
            return joined
    return ""


def call_arguments(item: Mapping[str, Any]) -> str:
    """The arguments of the call ``item`` as JSON text. Free text for a custom tool is the argument ``content``."""
    if item["type"] == "custom_tool_call":
        return json.dumps({"content": text_field(item, "input", "a tool call")})
    arguments = item.get("arguments")
    return arguments if isinstance(arguments, str) and arguments else json.dumps(arguments or {})


def parts_of(content: str | list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": content}] if content else []


class ResponsesConversation:
    """Chat messages, built from the items of a conversation in order.

    The Responses API gives each text, reasoning and call of one reply as its own item, and Chat Completions gives them
    as one assistant message. So reasoning begins a message, and a call belongs to the assistant message before it. A
    text belongs to that message too unless it is a text without a call: two texts in a row are two replies. Items that
    are not of ``RESPONSES_ITEMS`` add nothing: a recorded call to a provider can hold them, and a served one cannot.

    Values: ``messages`` are the messages so far. ``answerable`` holds the IDs of the calls in the newest run of
    assistant messages. An output for another call goes to the model as a user message: a template can refuse a tool
    message without its call, and without the output the conversation could end with the assistant.
    """

    def __init__(self, tools: ResponsesTools) -> None:
        self.tools = tools
        self.messages: list[dict[str, Any]] = []
        self.answerable: set[str] = set()

    def add(self, item: Mapping[str, Any]) -> None:
        kind = item.get("type") or "message"
        if kind == "message":
            self.add_message(item)
        elif kind == "reasoning":
            self.add_reasoning(reasoning_text(item))
        elif kind in ("custom_tool_call", "function_call"):
            self.add_call(item)
        elif kind in ("custom_tool_call_output", "function_call_output"):
            content, call_id = output_content(item.get("output")), text_field(item, "call_id", "a tool's output")
            if call_id in self.answerable:
                self.messages.append({"role": "tool", "content": content, "tool_call_id": call_id})
            else:
                self.messages.append({"role": "user", "content": content})

    def reply(self) -> dict[str, Any] | None:
        """The last message, when it is the assistant's."""
        return self.messages[-1] if self.messages and self.messages[-1]["role"] == "assistant" else None

    def begin_reply(self, **fields: object) -> None:
        if self.reply() is None:
            self.answerable.clear()
        self.messages.append({"role": "assistant", **fields})

    def add_message(self, item: Mapping[str, Any]) -> None:
        role = ROLES.get(str(item.get("role")))
        if role is None:
            raise ValueError(f"it has no message role {item.get('role')!r}")
        if item.get("content") is None:
            return
        content = chat_content(item["content"])
        if role == "system" and any(part["type"] != "text" for part in parts_of(content)):
            raise ValueError("a system message takes only text")
        reply = self.reply()
        if role != "assistant":
            self.messages.append({"role": role, "content": content})
        elif reply is None or not (reply.get("tool_calls") or "content" not in reply):
            self.begin_reply(content=content)
        elif earlier := reply.get("content"):
            reply["content"] = [*parts_of(earlier), *parts_of(content)]
        else:
            reply["content"] = content

    def add_reasoning(self, text: str) -> None:
        if not text:
            return
        reply = self.reply()
        if reply is not None and "content" not in reply and not reply.get("tool_calls"):
            reply["reasoning_content"] += f"\n{text}"
        else:
            self.begin_reply(reasoning_content=text)

    def add_call(self, item: Mapping[str, Any]) -> None:
        if self.reply() is None:
            self.begin_reply()
        call_id = text_field(item, "call_id", "a tool call") or text_field(item, "id", "a tool call")
        function = {"name": self.tools.name_of(item), "arguments": call_arguments(item)}
        self.messages[-1].setdefault("tool_calls", []).append(
            {"id": call_id, "type": "function", "function": function}
        )
        self.answerable.add(call_id)


class ResponsesPrompt:
    """The Chat Completions prompt of one Responses request.

    Values: ``tools`` are its tools, and ``messages`` its conversation as every chat template takes it. ``ValueError``
    at construction for a request that Chat Completions cannot express. Serving and training both use it, so a record is
    rendered as the text that the model read.
    """

    def __init__(self, payload: Mapping[str, Any]) -> None:
        given = payload.get("input")
        items = [{"role": "user", "content": given}] if isinstance(given, str) else objects(given, "input")
        if not items:
            raise ValueError("input must not be empty")
        self.tools = ResponsesTools(payload.get("tools"), items)
        conversation = ResponsesConversation(self.tools)
        if instructions := text_field(payload, "instructions", "the request"):
            conversation.messages.append({"role": "system", "content": instructions})
        for item in items:
            conversation.add(item)
        for message in conversation.messages:
            if message["role"] == "assistant" and not message.get("tool_calls"):
                message.setdefault("content", "")
        self.messages = chat_messages(with_media_after_tool_results(conversation.messages))

    def body(self) -> dict[str, Any]:
        """The ``messages`` and the ``tools`` of the request; no ``tools`` when it has none."""
        prompt: dict[str, Any] = {"messages": self.messages}
        if self.tools.chat:
            prompt["tools"] = list(self.tools.chat.values())
        return prompt


def responses_reply(output: object) -> dict[str, Any]:
    """Every item of one reply as one assistant message, with the names and arguments that a resend of it gets. The
    texts stay separate parts, so that a reader can join them without the line breaks between the parts of a prompt.
    ``ValueError`` when ``output`` is not a list of objects."""
    conversation = ResponsesConversation(ResponsesTools(None, ()))
    for item in objects(output, "output"):
        conversation.add(item)
    content: list[dict[str, Any]] = []
    reasoning: list[str] = []
    calls: list[dict[str, Any]] = []
    for message in conversation.messages:
        if message["role"] != "assistant":
            raise ValueError("expected assistant output")
        content += parts_of(message.get("content"))
        reasoning += [message["reasoning_content"]] if "reasoning_content" in message else []
        calls += message.get("tool_calls", [])
    reply: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        reply["reasoning_content"] = "".join(reasoning)
    if calls:
        reply["tool_calls"] = calls
    return reply
