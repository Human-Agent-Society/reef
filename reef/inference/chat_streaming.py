"""SSE JSON event decoding, streaming tool-call tracking, and OpenAI/Anthropic stream writers."""

from __future__ import annotations

import json
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import orjson
from reef_client.provider_protocol import SSE_DONE, SSEFrameDecoder, frame_data
from reef_client.sse import synthesize_sse_events

from reef.core.errors import INFERENCE_ABORT_ERROR, inference_aborted
from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE
from reef.inference.types import InferenceStream
from reef.protocol.base import JsonValue, require_integer

#: Finish reasons of an engine reply that stopped inside its output: the token limit, or an abort. A tool
#: parser announces a call once it reads the name, so a reply cut this way can have a streamed tool call that
#: the parse of the whole text keeps no closed call for.
UNFINISHED_FINISH_REASONS = frozenset({"length", "abort"})

#: Responses events that end a stream the model finished; ``incomplete`` is a normal stop at a token limit.
RESPONSES_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete"})

UNSET_SSE_PAYLOAD = object()

#: What ``json.loads`` raises for SSE data that it cannot read: ``ValueError`` for text that is not JSON and for an
#: integer with more digits than Python converts, and ``RecursionError`` for arrays or objects nested too deep.
JSON_READ_ERRORS = (ValueError, RecursionError)


def sse_failure(frame: bytes, *, payload: Mapping[str, Any] | object | None = UNSET_SSE_PAYLOAD) -> str | None:
    """The failure that one SSE ``frame`` of a provider reports, or None when it reports none.

    A failure is an ``error`` event, a JSON object that carries an error or a failed response, or an engine abort,
    which gives ``INFERENCE_ABORT_ERROR``. A frame without a JSON object reports none. The check needs no native
    capture, and a missing finish reason is not a failure.
    """
    if is_error_event(frame):
        return "the provider reported a stream error"
    if payload is UNSET_SSE_PAYLOAD:
        try:
            parsed: object = json.loads(frame_data(frame))
        except JSON_READ_ERRORS:
            return None
    else:
        parsed = payload
    return payload_failure(parsed)


#: The bytes that a frame holds when ``SSERelay`` or ``frame_ends_stream`` must read its JSON: a failure or an abort
#: (``is_error_event``, ``payload_failure``), the terminal event of a dialect (``is_terminal_sse_payload``), or the
#: item that ``frame_for_codex_from_payload`` rewrites. Each of those checks compares a key or a string value that has
#: one of these ASCII texts. JSON can also write a character of such a text as an escape, ``\u0020`` to ``\u007f``,
#: and a custom handler can use one, so such an escape is a match. A frame without a match passes every check. A match
#: can be text of the model: the relay then reads the frame, and the checks decide.
CHECKED_FRAME_BYTES = re.compile(
    rb"error|failed|abort|\[DONE\]|message_stop|response\.completed|response\.incomplete|openrouter:web_search"
    rb"|\\u00[2-7]"
)


def is_error_event(frame: bytes) -> bool:
    """Whether the SSE ``frame`` names the ``error`` event in its ``event:`` line."""
    return any(line.startswith(b"event:") and line[6:].strip() == b"error" for line in frame.splitlines())


def payload_failure(parsed: object) -> str | None:
    """The failure that one parsed SSE payload reports, as ``sse_failure`` reads it, without the frame's event line."""
    if not isinstance(parsed, Mapping):
        return None
    if inference_aborted(parsed):
        return INFERENCE_ABORT_ERROR
    nested = parsed.get("response")
    if (
        parsed.get("error") is not None
        or parsed.get("type") in ("error", "response.failed")
        or (isinstance(nested, dict) and (nested.get("error") is not None or nested.get("status") == "failed"))
    ):
        return "the provider reported a stream error"
    return None


def parse_sse_payload(data: str) -> dict[str, Any] | None:
    """Parse SSE ``data`` as a JSON object once; None for empty data, ``[DONE]``, unreadable data, or non-objects."""
    if not data or data == SSE_DONE:
        return None
    try:
        payload = json.loads(data)
    except JSON_READ_ERRORS:
        return None
    return payload if isinstance(payload, dict) else None


def is_terminal_sse_payload(path: str, data: str, payload: Mapping[str, Any] | None) -> bool:
    """Whether an SSE frame with ``data`` and parsed ``payload`` ends the stream for ``path``."""
    if path == "/v1/chat/completions":
        return data == SSE_DONE
    if payload is None:
        return False
    if path == "/v1/messages":
        return payload.get("type") == "message_stop"
    if path == "/v1/responses":
        event_type = payload.get("type")
        # A provider can send any JSON value here, and a list or an object cannot be looked up in a set.
        return isinstance(event_type, str) and event_type in RESPONSES_TERMINAL_EVENTS
    return False


def sse_payloads(frame: bytes) -> list[str]:
    """The payloads of one SSE ``frame``: its data, or each line of its data when the data is not one JSON value.

    Data of one line is one payload. Data of several lines is read with each integer kept as text, so that the digits
    of an integer do not count. Data that is one JSON value is one payload, also when ``json.loads`` refuses an
    integer in it: that payload parses to None, so a line inside it is never an event of its own. Other data is read
    line by line. Data nested too deep to read is one payload, because where its values end is not known.

    ``frame_payloads`` of the client reads other data the same way. But it reads, line by line, all data that json
    cannot read, whatever the reason, so this function does not call it.
    """
    data = frame_data(frame)
    if "\n" not in data:
        return [data]
    try:
        json.loads(data, parse_int=str)
    except json.JSONDecodeError:
        return data.split("\n")
    except RecursionError:
        return [data]
    return [data]


def stored_stream_events(body: bytes) -> Iterator[dict[str, Any]]:
    """The JSON objects that the payloads (``sse_payloads``) of one stored SSE ``body`` hold, in order, up to
    ``[DONE]``.

    A stored body is read as ``SSERelay`` and ``frame_ends_stream`` read a frame. ``stream_events`` of the client
    reads the data of a frame line by line whenever ``json.loads`` raises, also when the data is one JSON value, so a
    line inside such a value would be an event of its own here. A payload that is not JSON, and a value that is not an
    object, is skipped: a faulty frame costs its own content, never the body.
    """
    decoder = SSEFrameDecoder()
    for frame in (*decoder.feed(body), decoder.finish()):
        for data in sse_payloads(frame):
            if data == SSE_DONE:
                return
            payload = parse_sse_payload(data)
            if payload is not None:
                yield payload


def frame_ends_stream(path: str, frame: bytes) -> bool:
    """Whether the SSE ``frame`` tells a client of the route ``path`` that its stream is over.

    True when the frame names the ``error`` event, or when one of its payloads (``sse_payloads``) reports a failure
    (``payload_failure``) or is the terminal event of ``path`` (``is_terminal_sse_payload``). A stream that ends with
    no such frame was cut.
    """
    if CHECKED_FRAME_BYTES.search(frame) is None:
        return False
    if is_error_event(frame):
        return True
    for data in sse_payloads(frame):
        payload = parse_sse_payload(data)
        if payload_failure(payload) is not None or is_terminal_sse_payload(path, data, payload):
            return True
    return False


def read_event(data: str) -> object:
    """The JSON value of the ``data`` of one event. ``ValueError`` when it is none."""
    try:
        return orjson.loads(data)
    except orjson.JSONDecodeError:
        # ``json`` also reads an infinite log-prob, and its error names what is wrong.
        return json.loads(data)


async def sse_json_event_batches(chunks: AsyncIterator[bytes]) -> AsyncIterator[list[dict[str, Any]]]:
    """Decode SSE JSON events and consume the transport through EOF, including after ``[DONE]``. Each item is the
    non-empty list of the events that one chunk completes, in order.

    An engine that sends faster than its reader reads gives several events in a chunk. A reader that answers a list
    at once then does its work for each chunk, not for each token.

    An event without data is skipped. An event whose data is not a JSON object,
    or that reports an ``error``, raises :class:`ValueError`, after the events before it in its chunk were given.
    Data after ``[DONE]`` is invalid.
    Exhaustion means the transport completed, so a trailing transport error cannot be hidden by the marker.
    """

    def decode_event(payload: str) -> dict[str, Any]:
        value = read_event(payload)
        if not isinstance(value, dict):
            raise ValueError("native stream event must be a JSON object")
        if isinstance(value.get("error"), Mapping):
            raise ValueError(f"native stream failed: {value['error'].get('message', value['error'])}")
        return value

    decoder = SSEFrameDecoder()
    done = False
    async for chunk in chunks:
        events: list[dict[str, Any]] = []
        try:
            for frame in decoder.feed(chunk):
                payload = frame_data(frame)
                if done and payload:
                    raise ValueError("native stream sent data after [DONE]")
                if payload == SSE_DONE:
                    done = True
                elif payload:
                    events.append(decode_event(payload))
        except Exception:
            if events:
                yield events
            raise
        if events:
            yield events

    payload = frame_data(decoder.finish())
    if done and payload:
        raise ValueError("native stream sent data after [DONE]")
    if payload and payload != SSE_DONE:
        yield [decode_event(payload)]


def sse_frame(data: object, *, event: str | None = None, compact: bool = False) -> bytes:
    """One Server-Sent Events frame: an ``event:`` line when ``event`` is given, one ``data:`` line with ``data`` as
    JSON, and the empty line that ends the frame.

    ``compact`` writes the JSON without a space after each separator. A caller keeps the form that its frames had:
    clients and records hold these bytes.
    """
    name = "" if event is None else f"event: {event}\n"
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":") if compact else None)
    return f"{name}data: {encoded}\n\n".encode()


def _sse_event(event: Mapping[str, Any]) -> bytes:
    """One Anthropic-style SSE frame: the event type names the payload's ``type``."""
    return sse_frame(event, event=str(event["type"]))


def stream_error_frame(path: str, message: str) -> bytes:
    """Encode one SSE error frame for ``path``.

    For ``/v1/messages``, return an Anthropic ``event: error`` frame with ``error.type`` set to ``"api_error"``.
    For any other path, return an OpenAI-style ``data:`` frame with ``error.type`` set to ``"server_error"``.
    """
    if path == "/v1/messages":
        return _sse_event({"type": "error", "error": {"type": "api_error", "message": message}})
    return sse_frame({"error": {"type": "server_error", "message": message}})


def chat_stream(response: dict[str, Any], payload: dict[str, Any]) -> InferenceStream:
    """Emit a completed response as buffered OpenAI SSE, keeping it as the record. The stream carries every field
    that a client of the whole response gets: all of it but the private ``training`` block, which the service keeps
    from clients (``provider_response``)."""
    include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
    sent = {field: value for field, value in response.items() if field != "training"}

    async def chunks() -> AsyncIterator[bytes]:
        for event in synthesize_sse_events(sent, include_usage=include_usage):
            yield event.encode()

    return InferenceStream(
        status=200, headers={"Content-Type": "text/event-stream"}, chunks=chunks(), record_response=response
    )


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


@dataclass(frozen=True)
class StreamedToolCall:
    """One tool argument delta supplied by a native parser adapter to the chat relay.

    ``index`` is the parser's nonnegative integer call position. ``name`` is a nonempty tool name or None when omitted.
    ``arguments`` is the argument fragment, which may be empty. The relay checks the position and name across deltas.
    """

    index: int
    name: str | None
    arguments: str

    def __post_init__(self) -> None:
        require_integer(self.index, "the streamed tool-call index")
        if not isinstance(self.arguments, str):
            raise ValueError("a streamed tool-call argument fragment must be a string")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError("a streamed tool-call name must be a nonempty string or None")


class StreamingToolParser(ABC):
    """Read one tool parser's incremental text and emit typed tool call deltas.

    ``parse_stream_chunk`` returns the visible text and tool call deltas in the order read from that chunk.
    An adapter that has only a buffered parser returns no visible text or tool deltas.
    """

    @abstractmethod
    def parse_stream_chunk(self, text: str) -> tuple[str, list[StreamedToolCall]]:
        """Parse the next text fragment of this reply."""


class _StreamedToolCalls:
    """Keep the tool calls that ``ChatStreamRelay`` announced in one stream.

    ``ids`` and ``names`` have the same nonnegative integer indices. Each index is a tool's position in the
    completed reply. Its ID and name are nonempty strings and remain fixed after announcement. Each key of
    ``arguments`` has an announced call. Its value is a nonempty list of strings in send order, including empty
    fragments. An absent key means no fragments have been sent for that call.
    """

    def __init__(self) -> None:
        self.ids: dict[int, str] = {}
        self.names: dict[int, str] = {}
        self.arguments: dict[int, list[str]] = {}

    def announce(self, index: int, name: str | None) -> bool:
        """Return true and assign an ID when a named call first appears.

        Return false when an existing call has the same name or the fragment omits its name. Raise
        ``ValueError`` for a negative index, a changed name, or a new call without a name.
        """
        if index < 0:
            raise ValueError("a streamed tool-call index must be nonnegative")
        if index in self.ids:
            if name and self.names[index] != name:
                raise ValueError("the streamed tool-call name changed")
            return False
        if not name:
            raise ValueError("tool stream emitted arguments before the tool name")
        self.ids[index] = new_call_id()
        self.names[index] = name
        return True

    def add_arguments(self, index: int, arguments: str) -> None:
        """Append the argument fragment for already announced ``index``."""
        self.arguments.setdefault(index, []).append(arguments)


class _StreamWriter(ABC):
    """Encode one protocol's streamed events; the relay decides what to send and when.

    ``accepts_raw_arguments`` is false for protocols that require the final tool arguments to be a JSON object.
    """

    accepts_raw_arguments: bool = False

    @abstractmethod
    def start(self) -> list[bytes]: ...

    @abstractmethod
    def thinking(self, value: str) -> list[bytes]: ...

    @abstractmethod
    def text(self, value: str) -> list[bytes]: ...

    @abstractmethod
    def tool_call(self, index: int, call_id: str, name: str, arguments: str, *, announced: bool) -> list[bytes]:
        """Send tool-call progress; ``announced`` marks the chunk that first named the call."""

    def logprobs(self, content: list[dict[str, Any]]) -> list[bytes]:
        return []

    @abstractmethod
    def finish(self, response: Mapping[str, Any], *, output_tokens: int) -> list[bytes]:
        """Close the stream with the protocol's own view of the completed response."""


class _OpenAIChunkWriter(_StreamWriter):
    """Encode one OpenAI Chat Completions stream for ``ChatStreamRelay``.

    The response ID and model are strings. The creation timestamp is a nonnegative integer in seconds.
    The writer sets the object value to ``chat.completion.chunk``. The boolean ``include_usage`` adds null
    usage to each choice chunk. It also adds
    the response totals in one empty-choice chunk after the final choice.

    ``start`` emits the assistant role. ``thinking``, ``text``, and ``logprobs`` put their inputs in the
    corresponding choice fields. ``tool_call`` emits the argument fragment at its index. Its first fragment also
    names the call and includes its ID. ``finish`` emits the final choice, optional usage chunk, and ``[DONE]``.
    """

    accepts_raw_arguments = True

    def __init__(self, response_id: str, *, model: str, created: int, include_usage: bool) -> None:
        if not isinstance(response_id, str) or not isinstance(model, str):
            raise ValueError("The response ID and model must be strings.")
        require_integer(created, "the creation timestamp")
        if not isinstance(include_usage, bool):
            raise ValueError("The include_usage flag must be a boolean.")
        self._common: dict[str, JsonValue] = {
            "id": response_id,
            "model": model,
            "created": created,
            "object": "chat.completion.chunk",
        }
        self.include_usage = include_usage
        if include_usage:
            self._common["usage"] = None
        # A stream is one delta chunk for each token, and only the delta differs between them.
        mark = uuid.uuid4().hex
        self.delta_start, _, self.delta_end = self._chunk(mark).partition(json.dumps(mark).encode())

    def text_chunk(self, name: str, text: str) -> bytes:
        """``_chunk({name: text})``, byte for byte, with only ``text`` encoded anew."""
        try:
            return b'%b{"%b": %b}%b' % (self.delta_start, name.encode(), orjson.dumps(text), self.delta_end)
        except orjson.JSONEncodeError:
            # Text with a lone surrogate has no UTF-8 form. ``_chunk`` raises the error of the whole frame, whose
            # message names the position in the frame: the client and the record get that message.
            return self._chunk({name: text})

    def _chunk(self, delta: Mapping[str, Any] | str, **choice_fields: Any) -> bytes:
        finish_reason = choice_fields.pop("finish_reason", None)
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason, **choice_fields}
        return sse_frame({**self._common, "choices": [choice]})

    def start(self) -> list[bytes]:
        return [self._chunk({"role": "assistant"})]

    def thinking(self, value: str) -> list[bytes]:
        return [self.text_chunk("reasoning_content", value)]

    def text(self, value: str) -> list[bytes]:
        return [self.text_chunk("content", value)]

    def tool_call(self, index: int, call_id: str, name: str, arguments: str, *, announced: bool) -> list[bytes]:
        tool_delta: dict[str, Any] = {"index": index, "function": {"arguments": arguments}}
        if announced:
            tool_delta.update(id=call_id, type="function")
            tool_delta["function"]["name"] = name
        return [self._chunk({"tool_calls": [tool_delta]})]

    def logprobs(self, content: list[dict[str, Any]]) -> list[bytes]:
        return [self._chunk({}, logprobs={"content": content})]

    def finish(self, response: Mapping[str, Any], *, output_tokens: int) -> list[bytes]:
        """Use the completed first choice's finish reason and metadata in the final choice chunk.

        If the response has token IDs, put the output IDs in the choice and the prompt IDs beside ``choices``.
        """
        choice = response["choices"][0]
        closing = {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"], "meta_info": choice["meta_info"]}
        if "token_ids" in choice:
            closing["token_ids"] = choice["token_ids"]
        prompt = {"prompt_token_ids": response["prompt_token_ids"]} if "prompt_token_ids" in response else {}
        frames = [sse_frame({**self._common, **prompt, "choices": [closing]})]
        if self.include_usage:
            frames.append(sse_frame({**self._common, "choices": [], "usage": response["usage"]}))
        frames.append(b"data: [DONE]\n\n")
        return frames


#: The fields of a Messages answer that Reef adds when a call asks for them (``anthropic.TOKEN_REQUEST_KEYS``).
ANTHROPIC_TOKEN_FIELDS = ("logprobs", "token_ids", "prompt_token_ids")


class _AnthropicEventWriter(_StreamWriter):
    """Encode one Anthropic Messages stream for ``ChatStreamRelay``.

    The message ID and model are strings. Input tokens are a nonnegative count. The block index counts closed
    blocks, starting at zero. The open block is absent, or a pair of a block kind and a call index. The kind is
    ``text``, ``thinking``, or ``tool``. Only a tool has a call index, its nonnegative position among the reply's calls.

    ``start`` emits the header. ``thinking`` and ``text`` use the current block when its kind matches. Otherwise
    they close it and open a block for the new kind. Closing a thinking block emits a ``signature_delta`` with
    ``LOCAL_THINKING_SIGNATURE`` before ``content_block_stop``. ``tool_call`` opens a block for a new call. An argument
    fragment for an announced call requires its block to remain open. ``finish`` closes the block and emits the
    stop reason, stop sequence, output token count, and the ``meta_info`` of an aborted message before
    ``message_stop``.
    """

    def __init__(self, message_id: str, *, model: str, input_tokens: int) -> None:
        require_integer(input_tokens, "the input token count")
        self._message_id = message_id
        self._model = model
        self._input_tokens = input_tokens
        self._block_index = 0
        self._open_block: tuple[str, int | None] | None = None

    def start(self) -> list[bytes]:
        return [
            _sse_event(
                {
                    "type": "message_start",
                    "message": {
                        "id": self._message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self._model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": self._input_tokens, "output_tokens": 0},
                    },
                }
            )
        ]

    def _open(self, key: tuple[str, int | None], content_block: Mapping[str, Any]) -> list[bytes]:
        if self._open_block == key:
            return []
        output = self._close()
        output.append(
            _sse_event({"type": "content_block_start", "index": self._block_index, "content_block": content_block})
        )
        self._open_block = key
        return output

    def _close(self) -> list[bytes]:
        if self._open_block is None:
            return []
        output: list[bytes] = []
        if self._open_block[0] == "thinking":
            output.append(self._delta({"type": "signature_delta", "signature": LOCAL_THINKING_SIGNATURE}))
        output.append(_sse_event({"type": "content_block_stop", "index": self._block_index}))
        self._block_index += 1
        self._open_block = None
        return output

    def _delta(self, delta: Mapping[str, Any]) -> bytes:
        return _sse_event({"type": "content_block_delta", "index": self._block_index, "delta": delta})

    def thinking(self, value: str) -> list[bytes]:
        output = self._open(("thinking", None), {"type": "thinking", "thinking": "", "signature": ""})
        output.append(self._delta({"type": "thinking_delta", "thinking": value}))
        return output

    def text(self, value: str) -> list[bytes]:
        output = self._open(("text", None), {"type": "text", "text": ""})
        output.append(self._delta({"type": "text_delta", "text": value}))
        return output

    def tool_call(self, index: int, call_id: str, name: str, arguments: str, *, announced: bool) -> list[bytes]:
        key = ("tool", index)
        if not announced and self._open_block != key:
            raise ValueError("streamed tool-call arguments arrived after the content block closed")
        output = self._open(key, {"type": "tool_use", "id": call_id, "name": name, "input": {}})
        if arguments:
            output.append(self._delta({"type": "input_json_delta", "partial_json": arguments}))
        return output

    def finish(self, response: Mapping[str, Any], *, output_tokens: int) -> list[bytes]:
        return self.end(response, usage={"output_tokens": output_tokens})

    def end(self, response: Mapping[str, Any], *, usage: Mapping[str, int]) -> list[bytes]:
        """The end of a message with this ``usage``; ``response`` holds its stop reason, stop sequence and tokens."""
        return [
            *self._close(),
            _sse_event(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": response["stop_reason"], "stop_sequence": response["stop_sequence"]},
                    "usage": dict(usage),
                    **{field: response[field] for field in ANTHROPIC_TOKEN_FIELDS if field in response},
                    # Anthropic has no stop reason for an engine abort: the message names it in meta_info, which
                    # a client's fold keeps, so a capture sees the abort (inference_aborted).
                    **({"meta_info": response["meta_info"]} if "meta_info" in response else {}),
                }
            ),
            _sse_event({"type": "message_stop"}),
        ]


class ChatStreamRelay:
    """Translate one model reply into protocol frames and check the completed parse.

    The writer encodes one protocol. The parser is absent or a ``StreamingToolParser``. The tool calls hold the
    indices, names, IDs, and argument fragments already sent. Text and reasoning fragments are nonempty strings
    in send order. Pending reasoning whitespace holds only whitespace after the last emitted reasoning character.

    ``piece`` takes one text or thinking delta. It emits no frame for empty input and holds trailing thinking
    whitespace until more reasoning arrives. For text with a parser, it emits the text and tool calls that the parser returns. A parser without an incremental method defers text and tool output to ``reconcile``.

    ``reconcile`` takes the completed assistant message. It emits missing suffixes and assigns the streamed IDs
    to matching completed calls. It raises ``ValueError`` if any emitted field and its completed value disagree
    or the protocol cannot append to an earlier block. When the completed message has tool calls, streamed and
    completed text may differ in leading and trailing whitespace: a tool parser can strip the text before a call,
    and a stream can emit whitespace between calls. The caller sends a terminal event only on success.
    """

    def __init__(self, writer: _StreamWriter, stream_tool_parser: StreamingToolParser | None) -> None:
        self.writer = writer
        self._parser = stream_tool_parser
        self._tools = _StreamedToolCalls()
        self.reasoning_fragments: list[str] = []
        self.reasoning_whitespace: list[str] = []
        self.text_fragments: list[str] = []

    def piece(self, kind: str, value: str) -> list[bytes]:
        if not value:
            return []
        if kind == "thinking":
            # The complete parse trims reasoning. Keep whitespace until another reasoning fragment follows it.
            if not self.reasoning_fragments:
                value = value.lstrip()
            trimmed = value.rstrip()
            if trimmed:
                delta = "".join(self.reasoning_whitespace) + trimmed
                self.reasoning_whitespace.clear()
                self.reasoning_fragments.append(delta)
                frames = self.writer.thinking(delta)
            else:
                frames = []
            if len(trimmed) < len(value):
                self.reasoning_whitespace.append(value[len(trimmed) :])
            return frames
        calls: list[StreamedToolCall]
        if self._parser is None:
            normal_text, calls = value, []
        else:
            normal_text, calls = self._parser.parse_stream_chunk(value)
        output: list[bytes] = []
        if normal_text:
            self.text_fragments.append(normal_text)
            output.extend(self.writer.text(normal_text))
        for call in calls:
            index = call.index
            announced = self._tools.announce(index, call.name)
            self._tools.add_arguments(index, call.arguments)
            output.extend(
                self.writer.tool_call(
                    index, self._tools.ids[index], self._tools.names[index], call.arguments, announced=announced
                )
            )
        return output

    def reconcile(self, message: dict[str, Any], *, finish_reason: str = "stop") -> list[bytes]:
        """Send what the canonical parse of the full sample holds beyond what streamed.

        The message's tool calls are also given the ids the stream already
        announced, so the recorded response and the streamed one agree.

        ``finish_reason`` is the engine's own reason. A streamed call can be absent from the completed message in two
        cases, and then stays as sent: the engine ended the reply inside the call (``UNFINISHED_FINISH_REASONS``), or
        the arguments are no JSON object, which the parse of the whole text skips.
        """
        output: list[bytes] = []
        tool_calls = message.get("tool_calls") or []
        for name, field, fragments, write in (
            ("reasoning", "reasoning_content", self.reasoning_fragments, self.writer.thinking),
            ("text", "content", self.text_fragments, self.writer.text),
        ):
            final = message.get(field) or ""
            emitted = "".join(fragments)
            if field == "content" and tool_calls and not final.startswith(emitted):
                # A tool parser can strip the text before a call in the completed parse, after the stream sent that
                # text's whitespace. A stream can also emit whitespace between calls that the completed parse drops.
                # Only that outer whitespace may differ; compare both texts without it.
                emitted = emitted.lstrip()
                if emitted.rstrip() == final.strip():
                    emitted = final
            if not final.startswith(emitted):
                raise ValueError(f"streamed {name} differs from the completed response")
            if len(final) > len(emitted):
                output.extend(write(final[len(emitted) :]))
        # Both lists are in the order of the text, so a completed call belongs to a streamed one after the last match.
        streamed = sorted(self._tools.ids)
        next_index = max(streamed, default=-1) + 1
        if finish_reason not in UNFINISHED_FINISH_REASONS:
            streamed = self.ordered_announcements(streamed, tool_calls)
        for call in tool_calls:
            name, arguments = call["function"]["name"], argument_text(call["function"]["arguments"])
            match = self.match_streamed_call(streamed, name, arguments)
            if match is None:
                # A new index is after every announced one. Reusing any of them later would reverse call order.
                self.check_absent(streamed, finish_reason)
                streamed.clear()
                index, announced = next_index, True
                next_index += 1
                missing = remaining_tool_arguments("", arguments, allow_raw_prefix=self.writer.accepts_raw_arguments)
            else:
                skipped, missing = match
                self.check_absent(streamed[:skipped], finish_reason)
                index, announced = streamed[skipped], False
                streamed = streamed[skipped + 1 :]
                call["id"] = self._tools.ids[index]
            if missing or announced:
                output.extend(self.writer.tool_call(index, call["id"], name, missing, announced=announced))
        self.check_absent(streamed, finish_reason)
        return output

    def ordered_announcements(self, indexes: list[int], calls: Sequence[Mapping[str, Any]]) -> list[int]:
        """Keep every whole announcement and complete as many compatible fragments as possible.

        A fragment before a whole call may match the same final object. Committing to it immediately
        can strand the whole call. Each prefix length has the same remaining choices regardless of
        how it was reached, so keep only the earliest sequence of indices for that length.
        """
        whole = {index for index in indexes if self.has_whole_arguments(index)}
        if not whole or len(whole) == len(indexes):
            return indexes
        final = [(call["function"]["name"], argument_text(call["function"]["arguments"])) for call in calls]
        if not all(is_json_object(arguments) for _, arguments in final):
            # A raw, unfinished value must match the literal prefix already sent.
            return indexes
        prefixes: dict[int, tuple[int, ...]] = {0: ()}
        for index in indexes:
            # Dropping an incomplete announcement leaves every previous prefix available.
            extended: dict[int, tuple[int, ...]] = {} if index in whole else prefixes.copy()
            emitted = "".join(self._tools.arguments.get(index, ()))
            for position, path in prefixes.items():
                if position == len(final):
                    continue
                name, arguments = final[position]
                if self._tools.names[index] != name:
                    continue
                try:
                    remaining_tool_arguments(emitted, arguments)
                except ValueError:
                    continue
                candidate = (*path, index)
                previous = extended.get(position + 1)
                if previous is None or candidate < previous:
                    extended[position + 1] = candidate
            if not extended:
                raise ValueError(
                    "a streamed tool call is missing from the completed response or its tool-call arguments differ"
                )
            prefixes = extended
        return list(prefixes[max(prefixes)])

    def match_streamed_call(self, indexes: Sequence[int], name: str, arguments: str) -> tuple[int, str] | None:
        """Return the number of skipped calls and the suffix of the first compatible announcement.

        Counts cannot establish identity. The whole-text parser can drop a malformed call and add an unsent
        call of the same name. Give a new ID to a complete object when only incompatible fragments remain.
        A conflicting streamed object or a divergent raw completion is still an error.
        """
        mismatch = None
        for skipped, index in enumerate(indexes):
            if self._tools.names[index] != name:
                continue
            emitted = "".join(self._tools.arguments.get(index, ()))
            try:
                suffix = remaining_tool_arguments(
                    emitted, arguments, allow_raw_prefix=self.writer.accepts_raw_arguments
                )
            except ValueError as exc:
                if is_json_object(emitted) or not is_json_object(arguments):
                    mismatch = exc
            else:
                return skipped, suffix
        if mismatch is not None:
            raise mismatch
        return None

    def has_whole_arguments(self, index: int) -> bool:
        """Whether the stream already sent a JSON object for this call."""
        return is_json_object("".join(self._tools.arguments.get(index, ())))

    def check_absent(self, indexes: Sequence[int], finish_reason: str) -> None:
        """Raise ``ValueError`` when the completed message must hold a streamed call of ``indexes``."""
        if finish_reason in UNFINISHED_FINISH_REASONS:
            return
        if any(self.has_whole_arguments(index) for index in indexes):
            raise ValueError("a streamed tool call is missing from the completed response")


def argument_text(arguments: Any) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)


def is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except JSON_READ_ERRORS:
        return False


def without_json_whitespace(value: str) -> str:
    """Remove JSON whitespace outside strings, including in a partial object."""
    inside_string = False
    escaped = False
    characters: list[str] = []
    for character in value:
        if not inside_string and character in " \t\r\n":
            continue
        characters.append(character)
        if escaped:
            escaped = False
        elif inside_string and character == "\\":
            escaped = True
        elif character == '"':
            inside_string = not inside_string
    return "".join(characters)


def remaining_tool_arguments(emitted: str, arguments: str, *, allow_raw_prefix: bool = False) -> str:
    """Return the suffix that completes emitted arguments, or raise ValueError on a mismatch.

    When allow_raw_prefix is true, a literal prefix match suffices even for invalid JSON.
    Other matches must complete a JSON object equal to the final object.
    """
    has_prefix = arguments.startswith(emitted)
    if allow_raw_prefix and has_prefix:
        return arguments[len(emitted) :]
    try:
        expected = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise ValueError("completed tool-call arguments are not valid JSON") from exc
    if not isinstance(expected, dict):
        raise ValueError("completed tool-call arguments must be a JSON object")
    if has_prefix:
        return arguments[len(emitted) :]

    compact = without_json_whitespace(arguments)
    prefix = without_json_whitespace(emitted)
    suffix = compact[len(prefix) :] if compact.startswith(prefix) else ""
    try:
        actual = json.loads(emitted + suffix)
    except json.JSONDecodeError as exc:
        raise ValueError("streamed tool-call arguments cannot be completed") from exc
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("streamed tool-call arguments differ from the completed response")
    return suffix


__all__ = [
    "ANTHROPIC_TOKEN_FIELDS",
    "UNFINISHED_FINISH_REASONS",
    "ChatStreamRelay",
    "StreamedToolCall",
    "StreamingToolParser",
    "_AnthropicEventWriter",
    "_OpenAIChunkWriter",
    "_StreamWriter",
    "argument_text",
    "frame_ends_stream",
    "is_terminal_sse_payload",
    "parse_sse_payload",
    "remaining_tool_arguments",
    "sse_frame",
    "sse_json_event_batches",
    "sse_payloads",
    "stored_stream_events",
    "stream_error_frame",
    "without_json_whitespace",
]
