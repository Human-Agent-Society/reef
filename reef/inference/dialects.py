"""Model calls in the API dialects that clients speak, on backends that serve Chat Completions.

A client calls Chat Completions, the OpenAI Responses API or the Anthropic Messages API. A handler names the dialects
that its backend serves (``InferenceHandler.native_apis``). ``model_call`` prepares one call: a dialect that the backend
serves goes to it unchanged, and any other becomes a Chat Completions call, whose answer is converted back.

A Messages call whose prompt is text alone needs no library: ``reef.core.chat_requests`` converts its request and
``reef.inference.messages_replies`` its answer. LiteLLM converts every other call, such as one with an image and every
Responses call. It runs in this process and sends nothing itself: its HTTP
transport is ``ChatExchange``, which calls the backend's handler. This module decides which request fields LiteLLM sees.
It never gives LiteLLM a field that LiteLLM would read as a setting of its own, such as ``api_base``. LiteLLM takes
seconds to import. The inference service loads it when it starts, and any other process at its first converted call, off
the event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping, Sequence
from contextvars import ContextVar
from types import ModuleType
from typing import Any

import httpx
from reef_client.provider_protocol import SSE_DONE, SSEFrameDecoder, frame_data

from reef.core.chat_requests import (
    RESPONSES_CONVERTED,
    anthropic_prompt,
    chat_messages,
    responses_fields,
    responses_prompt,
    strip_billing_header_blocks,
)
from reef.core.errors import INFERENCE_ABORT_ERROR, UpstreamStatusError, inference_aborted
from reef.core.trajectory.streams import without_partial_tool_calls
from reef.inference.anthropic import LOCAL_THINKING_SIGNATURE, anthropic_tool_choice, thinking_signature
from reef.inference.chat_streaming import chat_stream, sse_failure, sse_frame
from reef.inference.contracts import InferenceHandler
from reef.inference.messages_replies import MessagesEvents, messages_reply
from reef.inference.types import InferenceArtifact, InferenceStream
from reef.protocol.base import JsonValue

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
RESPONSES_PATH = "/v1/responses"
MESSAGES_PATH = "/v1/messages"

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
#: The fields of the Messages API that ask a provider for a service, such as caching or billing, and do not change
#: what the model reads.
MESSAGES_SERVICE_FIELDS = frozenset({"betas", "cache_control", "context_management", "metadata", "service_tier"})
#: The fields of the Messages API that need the provider's own service.
MESSAGES_REFUSED = frozenset({"container", "mcp_servers"})
MESSAGES_BLOCKS = {
    "user": frozenset({"image", "text", "tool_result"}),
    "assistant": frozenset({"text", "thinking", "tool_use"}),
    "system": frozenset({"text"}),
}

#: The fields of the Responses API that ask a provider for a service, as ``MESSAGES_SERVICE_FIELDS``.
RESPONSES_SERVICE_FIELDS = frozenset(
    {
        "client_metadata",
        "metadata",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "service_tier",
        "store",
        "stream_options",
        "truncation",
        "user",
    }
)
#: The fields of the Responses API that need state or work of the provider.
RESPONSES_REFUSED = frozenset({"background", "conversation", "previous_response_id", "prompt"})
#: The types of ``text.format`` that LiteLLM gives to Chat Completions, or that ask for plain text.
RESPONSES_TEXT_FORMATS = ("text", "json_object", "json_schema")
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
#: ``namespace`` groups tools of the other two types. LiteLLM gives the model ``<namespace>__<name>`` for each.
RESPONSES_TOOLS = frozenset({"custom", "function", "namespace"})
RESPONSES_LOG_PROBS = "message.output_text.logprobs"

#: More equal stream chunks in a row than a reply can have. LiteLLM ends a stream with an error after 100 of them, but
#: a model may repeat a token.
UNLIMITED_REPEATED_CHUNKS = 2**62


#: How long later text of a stream that LiteLLM converts waits for more, in seconds (``DeltaBatch``). LiteLLM spends
#: milliseconds on each event.
LITELLM_BATCH_SECONDS = 0.2
#: The same wait for a stream that Reef converts itself, where an event costs microseconds.
DIRECT_BATCH_SECONDS = 0.05
#: In place of a LiteLLM router, which only ``context_management`` uses, a field that Reef does not pass on. Without a
#: value, LiteLLM tries to import its proxy server for one in each Messages call, which holds the event loop for 80 ms.
NO_ROUTER = object()


LOADED_LITELLM: list[tuple[ModuleType, ContextVar[bool]]] = []
LITELLM_LOAD_LOCK = threading.Lock()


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


def refused(message: str) -> UpstreamStatusError:
    """The 400 that a client gets for a request that Chat Completions cannot express."""
    return UpstreamStatusError(f"this model is served through Chat Completions: {message}", status=400)


def unusable(cause: object) -> UpstreamStatusError:
    """The 502 for an answer of the backend that the client's dialect cannot express."""
    return UpstreamStatusError(
        f"the backend's answer could not be converted: {cause}", status=502, is_unusable_answer=True
    )


def with_abort(reply: dict[str, Any], completion: Mapping[str, Any]) -> dict[str, Any]:
    """``reply`` with the engine abort of ``completion``, if any. Neither dialect has a stop reason for it, so the reply
    names it as ``chat`` does."""
    return {**reply, "meta_info": {"finish_reason": "abort"}} if inference_aborted(completion) else reply


def objects(value: object, label: str) -> list[Mapping[str, Any]]:
    """``value``, a JSON list of objects; None gives no object, and another value a 400 that names ``label``."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(entry, Mapping) for entry in value):
        raise refused(f"{label} must be a list of objects")
    return value


# -- Calls --------------------------------------------------------------------


class ModelCall(ABC):
    """One client call, prepared for the handler of the backend that answers it.

    Values: ``handler`` is the backend's handler and ``payload`` the client's JSON body. ``model_name`` is the
    non-empty name under which the backend serves the selected model, or None to keep the model that the body names.
    ``recorded`` is the body that a record of the call keeps, in the client's dialect. It holds the values that the
    handler set for the call, such as fixed sampling values. A converted call learns them when it is sent, so read
    ``recorded`` after ``send`` or ``open_stream`` returned. ``asks_whole`` is False at first. While it is True, a
    stream of Chat Completions asks the backend for its whole answer and is made from that, for a backend that refuses to stream
    what the call asks for.

    Purpose: ``model_call`` makes one for each call to a model endpoint. The endpoint sends it, and can send it again
    after a failure: each send is a new request.
    """

    def __init__(self, handler: InferenceHandler, payload: Mapping[str, Any], *, model_name: str | None) -> None:
        self.handler = handler
        self.payload = dict(payload)
        self.model_name = model_name
        self.recorded: dict[str, Any] = dict(payload)
        self.asks_whole = False

    def addressed(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """``body`` as the backend receives it, under ``model_name``."""
        return dict(body) if self.model_name is None else self.handler.address_model(body, self.model_name)

    async def backend_stream(self, artifact: InferenceArtifact, path: str, body: dict[str, Any]) -> InferenceStream:
        """The handler's stream for ``body``, which asks for one, at ``path``; with ``asks_whole``, a stream of its
        whole chat completion. Raise what the handler raises."""
        if not self.asks_whole or path != CHAT_COMPLETIONS_PATH:
            return await self.handler.inference_stream(artifact, path, body)
        # An engine refuses stream options in a call that asks for no stream.
        whole = {key: value for key, value in body.items() if key != "stream_options"}
        return chat_stream(await self.handler.inference(artifact, path, {**whole, "stream": False}), body)

    @abstractmethod
    async def send(self, artifact: InferenceArtifact) -> dict[str, Any]:
        """The backend's answer in the client's dialect. Raise what the handler raises."""

    @abstractmethod
    async def open_stream(self, artifact: InferenceArtifact) -> InferenceStream:
        """The backend's answer as a stream in the client's dialect. Raise what the handler raises before the
        stream opened."""


class NativeCall(ModelCall):
    """A call in a dialect that the backend serves, or to a path without a conversion. ``path`` is the client's path.
    ``ValueError`` at construction for a body that the handler refuses."""

    def __init__(
        self,
        handler: InferenceHandler,
        path: str,
        payload: Mapping[str, Any],
        *,
        model_name: str | None,
        serving_config: Mapping[str, JsonValue],
    ) -> None:
        super().__init__(handler, payload, model_name=model_name)
        self.path = path
        self.recorded = handler.request_payload(payload, serving_config=serving_config)

    async def send(self, artifact: InferenceArtifact) -> dict[str, Any]:
        return await self.handler.inference(artifact, self.path, self.addressed(self.recorded))

    async def open_stream(self, artifact: InferenceArtifact) -> InferenceStream:
        return await self.backend_stream(artifact, self.path, self.addressed(self.recorded))


class ConvertedCall(ModelCall):
    """A call that reaches the backend as Chat Completions and is answered in the client's dialect.

    A subclass is one dialect. It checks the body at construction and raises ``UpstreamStatusError`` with status 400
    for a field, a content block or a tool that Chat Completions cannot express, and names it. A field that Reef does
    not know goes to the backend unchanged, as in a call without a conversion.
    """

    @abstractmethod
    def chat_prompt(self, converted: Mapping[str, Any]) -> dict[str, Any]:
        """The ``messages`` and ``tools`` that the backend receives for ``converted``, a Chat Completions body."""

    @abstractmethod
    def extensions(self) -> dict[str, Any]:
        """The fields of the Chat Completions body that Reef sets, not LiteLLM: the client's reasoning effort, the
        requested log probabilities, and each field that is not of the dialect."""

    @abstractmethod
    async def convert(self, litellm: ModuleType, exchange: ChatExchange, *, stream: bool) -> Any:
        """LiteLLM's answer to the client's body, through ``exchange``."""

    @abstractmethod
    def reply(self, converted: Any, chat: Mapping[str, Any]) -> dict[str, Any]:
        """The JSON answer in the client's dialect: ``converted`` with what LiteLLM leaves out of ``chat``, the
        backend's chat completion."""

    @abstractmethod
    def event_frames(self, event: Any, chat: Mapping[str, Any]) -> tuple[bytes, ...]:
        """One event of LiteLLM's stream as Server-Sent Events frames of the client's dialect. The event that ends the
        reply also gets what LiteLLM leaves out of ``chat``, as in ``reply``."""

    @abstractmethod
    def error_frame(self, message: str) -> bytes:
        """The event that ends a failed stream in the client's dialect."""

    def chat_body(
        self, converted: Mapping[str, Any], serving_config: Mapping[str, JsonValue], *, with_effort: bool = True
    ) -> dict[str, Any]:
        """The body that the backend's handler receives for ``converted``, a Chat Completions body, without the
        client's reasoning effort when ``with_effort`` is false. ``recorded`` gets each value that the handler set or
        changed."""
        # LiteLLM derives these two from other fields. The client's own effort is in ``extensions``.
        body = {
            key: value for key, value in converted.items() if key not in ("reasoning_effort", "web_search_options")
        }
        body.update(self.chat_prompt(converted))
        body.update(self.extensions())
        if not with_effort:
            body = {key: value for key, value in body.items() if key != "reasoning_effort"}
        try:
            sent = self.with_handler_values(body, serving_config)
        except ValueError as exc:
            raise UpstreamStatusError(str(exc), status=400) from exc
        self.recorded = {
            **self.payload,
            **{key: value for key, value in sent.items() if key not in body or body[key] != value},
        }
        return self.addressed(sent)

    def with_handler_values(self, body: Mapping[str, Any], serving_config: Mapping[str, JsonValue]) -> dict[str, Any]:
        """``body`` as the handler's ``request_payload`` gives it. Claude Code and Codex name a reasoning effort of
        their provider's models in each call, so a handler that refuses the body with it gets the body without it, and
        the deployment's own default applies. ``ValueError`` for a body that the handler refuses in any case."""
        try:
            return self.handler.request_payload(body, serving_config=serving_config)
        except ValueError:
            if "reasoning_effort" not in body:
                raise
        rest = {key: value for key, value in body.items() if key != "reasoning_effort"}
        return self.handler.request_payload(rest, serving_config=serving_config)

    async def exchanged(self, artifact: InferenceArtifact, *, stream: bool) -> tuple[Any, ChatExchange]:
        """LiteLLM's answer and the exchange with the backend behind it. The backend's own failure is raised, not
        LiteLLM's description of it."""
        exchange = ChatExchange(self, artifact)
        try:
            if LOADED_LITELLM:
                litellm, is_internal_call = LOADED_LITELLM[0]
            else:
                litellm, is_internal_call = await asyncio.to_thread(load_litellm)
            # LiteLLM logs each call on one worker of the process, which breaks when calls run on several event loops,
            # as the rollouts of an evaluation do. It does not log a call that it takes for one of its own.
            token = is_internal_call.set(True)
            try:
                converted = await self.convert(litellm, exchange, stream=stream)
            finally:
                is_internal_call.reset(token)
        except BaseException as exc:
            await exchange.close()
            if not isinstance(exc, Exception):
                raise
            if exchange.failure is not None:
                raise exchange.failure from exc
            if exchange.answered:
                raise unusable(exc) from exc
            raise refused(f"the request could not be converted: {exc}") from exc
        return converted, exchange

    async def send(self, artifact: InferenceArtifact) -> dict[str, Any]:
        converted, exchange = await self.exchanged(artifact, stream=False)
        try:
            reply = self.reply(converted, exchange.completion)
        finally:
            # The whole answer is read, so the exchange and the HTTP client that it owns close here.
            await exchange.close()
        return with_abort(reply, exchange.completion)

    async def open_stream(self, artifact: InferenceArtifact) -> InferenceStream:
        events, exchange = await self.exchanged(artifact, stream=True)

        async def frames() -> AsyncIterator[bytes]:
            async for event in events:
                if exchange.failure is not None:
                    break
                for frame in self.event_frames(event, exchange.completion):
                    yield frame

        return self.client_stream(frames(), exchange)

    def client_stream(self, frames: AsyncIterator[bytes], exchange: ChatExchange) -> InferenceStream:
        """The client's stream of ``frames``, converted from ``exchange``, which closes with it. A failure of the
        backend or of the conversion ends the stream with an error event."""

        async def chunks() -> AsyncIterator[bytes]:
            failure: str | None = None
            try:
                async for frame in frames:
                    yield frame
            except Exception as exc:
                failure = f"the backend's stream could not be converted: {exc}"
            if exchange.failure is not None:
                failure = str(exchange.failure)
            if failure is not None:
                yield self.error_frame(failure)

        return InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream"},
            chunks=chunks(),
            close=exchange.close,
        )


# -- The backend behind LiteLLM ------------------------------------------------


class ChatExchange(httpx.AsyncBaseTransport):
    """One call of the backend's handler, and the HTTP transport in place of a network when LiteLLM makes the call.

    Values: ``call`` is the converted call and ``artifact`` what it samples. ``completion`` is the backend's chat
    completion of a buffered call, empty before the answer. For a stream it holds one choice with the ``logprobs`` and
    ``token_ids`` that arrived so far, and the ``prompt_token_ids``. ``answered`` is true once the backend answered.
    ``failure`` is the first error of the handler or of its stream, or None. ``stream`` is the handler's open stream,
    or None.

    Purpose: ``ConvertedCall`` makes one for each send. LiteLLM, or the call itself through ``open``, reads the
    answer from it, and the call reads ``failure`` to raise the backend's own error. ``close`` closes the handler's stream; a second call does nothing.
    """

    def __init__(self, call: ConvertedCall, artifact: InferenceArtifact) -> None:
        self.call = call
        self.artifact = artifact
        self.completion: dict[str, Any] = {}
        self.answered = False
        self.failure: Exception | None = None
        self.stream: InferenceStream | None = None
        self.http_client: httpx.AsyncClient | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            await self.open(json.loads(await request.aread()))
            if self.stream is None:
                return httpx.Response(200, json=for_conversion(self.completion), request=request)
            frames = self.frames(self.stream.chunks)
            # The first frame is read here, so a backend that ends at once fails the call before the client's stream
            # starts, and the caller can send the call again.
            first = await anext(frames)
        except Exception as exc:
            self.failure = exc
            raise
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=ChatFrames(first, frames), request=request
        )

    async def open(self, converted: Mapping[str, Any]) -> None:
        """Call the backend with ``converted`` and keep its answer: the whole one in ``completion``, or ``stream`` when
        the body asks for one. Raise what the handler raises."""
        try:
            answer = await self.ask(converted)
        except UpstreamStatusError as exc:
            # A model can know other efforts than the provider's models, for which Claude Code and Codex name one
            # in each call. The model's chat template then refuses the call before it generates anything.
            named = "reasoning_effort" in self.call.extensions() and "effort" in str(exc).lower()
            if exc.status != 400 or not named:
                raise
            answer = await self.ask(converted, with_effort=False)
        self.answered = True
        if not isinstance(answer, InferenceStream):
            self.completion = answer
            return
        self.stream = answer
        headers = {name.lower(): value.lower() for name, value in self.stream.headers.items()}
        if "text/event-stream" not in headers.get("content-type", "") or "content-encoding" in headers:
            raise UpstreamStatusError(
                "the backend did not answer a streamed call with a plain event stream",
                status=502,
                is_unusable_answer=True,
            )

    async def ask(self, converted: Mapping[str, Any], *, with_effort: bool = True) -> dict[str, Any] | InferenceStream:
        """The handler's answer to ``converted``, a Chat Completions body: a stream when the body asks for one."""
        body = self.call.chat_body(converted, self.artifact.serving_config, with_effort=with_effort)
        if converted.get("stream") is True:
            return await self.call.backend_stream(self.artifact, CHAT_COMPLETIONS_PATH, body)
        return await self.call.handler.inference(self.artifact, CHAT_COMPLETIONS_PATH, body)

    async def frames(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        """``events`` as the frames that LiteLLM reads."""
        async for event in self.events(chunks, LITELLM_BATCH_SECONDS):
            yield b": \n\n" if event is None else sse_frame(event)
        yield f"data: {SSE_DONE}\n\n".encode()

    async def events(
        self, chunks: AsyncIterator[bytes], batch_seconds: float
    ) -> AsyncIterator[Mapping[str, Any] | None]:
        """The events of the backend's Chat Completions stream, up to its ``[DONE]``; None for a frame without one,
        such as a comment that keeps the connection open. Set ``failure`` and raise it for a frame that reports an
        error or an abort, for an error of the transport, and for a stream that ends without ``[DONE]``, which would
        pass for a complete answer. Text waits up to ``batch_seconds`` for more (``DeltaBatch``)."""
        decoder = SSEFrameDecoder()
        batch = DeltaBatch(batch_seconds)
        try:
            async for chunk in chunks:
                for frame in decoder.feed(chunk):
                    data = frame_data(frame).strip()
                    event = json.loads(data) if data.startswith("{") else None
                    if event is not None:
                        self.keep_tokens(event)
                        if (delta := text_delta(event)) is not None:
                            if (ready := batch.add(event, *delta, time.monotonic())) is not None:
                                yield ready
                            continue
                    if (held := batch.take()) is not None:
                        yield held
                    if data == SSE_DONE:
                        return
                    problem = sse_failure(frame, payload=event)
                    if problem is not None:
                        status = 409 if problem == INFERENCE_ABORT_ERROR else 502
                        raise UpstreamStatusError(problem, status=status)
                    yield event
            raise UpstreamStatusError("the backend ended its stream before [DONE]", status=502)
        except Exception as exc:
            self.failure = exc
            raise

    def keep_tokens(self, chunk: Mapping[str, Any]) -> None:
        """Add the sampled tokens of ``chunk``, one event of the stream, to ``completion``."""
        choices = chunk.get("choices") or ()
        if chunk.get("prompt_token_ids") is None and not any(
            choice.get("logprobs") or choice.get("token_ids") for choice in choices
        ):
            return
        if not self.completion:
            self.completion = {"choices": [{}]}
        if chunk.get("prompt_token_ids") is not None:
            self.completion["prompt_token_ids"] = chunk["prompt_token_ids"]
        kept = self.completion["choices"][0]
        for choice in choices:
            entries = (choice.get("logprobs") or {}).get("content")
            if entries is not None:
                kept.setdefault("logprobs", {"content": []})["content"].extend(entries)
            if choice.get("token_ids") is not None:
                kept.setdefault("token_ids", []).extend(choice["token_ids"])

    async def close(self) -> None:
        try:
            if self.stream is not None:
                await self.stream.close()
        finally:
            if self.http_client is not None:
                await self.http_client.aclose()
                self.http_client = None


def text_delta(chunk: Mapping[str, Any]) -> tuple[tuple[str, int], str] | None:
    """What the event ``chunk`` of a Chat Completions stream adds to one text of the reply, when it does nothing else:
    the text's name with the index of its tool call (0 for another text), and the added part. None for any other event,
    such as one that starts a tool call, ends the reply or reports an error."""
    choices = chunk.get("choices")
    if chunk.get("error") is not None or chunk.get("usage") is not None or not choices or len(choices) != 1:
        return None
    choice = choices[0]
    if choice.get("finish_reason") is not None or choice.get("index", 0) != 0 or choice.get("meta_info") is not None:
        return None
    added = {name: value for name, value in (choice.get("delta") or {}).items() if value}
    if len(added) != 1:
        return None
    ((name, value),) = added.items()
    if name in ("content", "reasoning_content"):
        return (name, 0), value
    if name != "tool_calls" or len(value) != 1 or value[0].get("id") is not None:
        return None
    function = value[0].get("function") or {}
    if function.get("name") is not None or not function.get("arguments"):
        return None
    return (name, value[0].get("index", 0)), function["arguments"]


class DeltaBatch:
    """The text of a stream that waits to go on as one event.

    A conversion spends about the same time on each event, whatever its length, and an engine sends one for each token.
    So the first part of a stream goes on at once, and later parts of the same text wait until ``seconds`` passed
    since the last event went on. No timer sends them: the next event of the engine does, and any event that is not
    more of the same text.

    Values: ``seconds`` is that wait. ``key`` names the text (``text_delta``), ``event`` is the event that began the batch and ``parts`` the
    texts since. ``key`` is None and ``parts`` empty while nothing waits. ``sent_at`` is the ``time.monotonic()`` time
    at which the last event went on. Purpose: ``ChatExchange.events`` holds one for each stream.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.key: tuple[str, int] | None = None
        self.event: Mapping[str, Any] = {}
        self.parts: list[str] = []
        self.sent_at = float("-inf")

    def add(self, event: Mapping[str, Any], key: tuple[str, int], part: str, now: float) -> Mapping[str, Any] | None:
        """Take ``part`` of the text ``key``. Return the event that is ready to go on, or None."""
        ready = self.take() if key != self.key else None
        if self.key is None:
            self.key, self.event = key, event
        self.parts.append(part)
        if ready is not None or now - self.sent_at < self.seconds:
            return ready
        self.sent_at = now
        return self.take()

    def take(self) -> Mapping[str, Any] | None:
        """The event of what waits, which then waits no more; None when nothing does."""
        if self.key is None:
            return None
        (name, index), text = self.key, "".join(self.parts)
        delta = {name: text if name != "tool_calls" else [{"index": index, "function": {"arguments": text}}]}
        event = {**self.event, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        self.key, self.parts = None, []
        return event


class ChatFrames(httpx.AsyncByteStream):
    """The body of a streamed chat completion: the frame ``first``, then ``rest``. ``ChatExchange`` makes it for
    LiteLLM, which reads it once."""

    def __init__(self, first: bytes, rest: AsyncIterator[bytes]) -> None:
        self.first = first
        self.rest = rest

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.first
        async for frame in self.rest:
            yield frame


def stopped(completion: Mapping[str, Any]) -> dict[str, Any]:
    """``completion`` for a conversion: no other dialect knows the finish reason of an engine abort."""
    choices = completion.get("choices")
    if not isinstance(choices, list) or not all(isinstance(choice, Mapping) for choice in choices):
        raise UpstreamStatusError("the backend's answer holds no choices", status=502, is_unusable_answer=True)
    return {
        **completion,
        "choices": [
            {**choice, "finish_reason": "stop"} if choice.get("finish_reason") == "abort" else choice
            for choice in choices
        ],
    }


def for_conversion(completion: Mapping[str, Any]) -> dict[str, Any]:
    """The backend's buffered ``completion`` as a conversion reads it: an engine abort renamed to ``stop``, and a reply that
    the token limit cut without the tool calls whose arguments did not arrive in full.

    A conversion parses the arguments of each tool call of a buffered reply and raises for text that is not JSON. A reply
    that the token limit cut has such a call, and the raise would hide the reply's text, its usage and its
    ``max_tokens`` stop reason behind a 502. A reply that ended normally keeps its calls, so that arguments that are
    not JSON there stay the unusable answer that the call reports. ``completion`` itself keeps the whole reply."""
    reply = stopped(completion)
    return {**reply, "choices": [whole_choice(choice) for choice in reply["choices"]]}


def whole_choice(choice: Mapping[str, Any]) -> Mapping[str, Any]:
    """``choice`` with only the tool calls that arrived in full when the token limit cut it."""
    if choice.get("finish_reason") != "length":
        return choice
    return without_partial_tool_calls({"choices": [choice]})["choices"][0]


def requested_tokens(chat: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of Reef's extension of the Messages API (``reef.inference.anthropic``) that ``chat`` holds: the log
    probabilities and the token IDs that the client asked for."""
    choice = (chat.get("choices") or [{}])[0]
    tokens = {
        "logprobs": choice.get("logprobs"),
        "token_ids": choice.get("token_ids"),
        "prompt_token_ids": chat.get("prompt_token_ids"),
    }
    return {key: value for key, value in tokens.items() if value is not None}


def event_bytes(event: Mapping[str, Any]) -> bytes:
    """The Server-Sent Events frame of ``event``, whose ``type`` names it."""
    return sse_frame(event, event=str(event["type"]), compact=True)


# -- Dialects -----------------------------------------------------------------


class MessagesCall(ConvertedCall):
    """A call to the Anthropic Messages API.

    ``signed_thinking`` maps each open thinking block's index to whether it has already carried a non-blank signature
    (in ``content_block_start`` or a ``signature_delta``), so a blank signature is replaced with
    ``LOCAL_THINKING_SIGNATURE`` and an unsigned block receives one before ``content_block_stop``.
    """

    def __init__(self, handler: InferenceHandler, payload: Mapping[str, Any], *, model_name: str | None) -> None:
        super().__init__(handler, payload, model_name=model_name)
        self.signed_thinking: dict[int, bool] = {}
        self.text_prompt: dict[str, Any] | None = None
        if named := sorted(MESSAGES_REFUSED & payload.keys()):
            raise refused(f"it cannot take the field {named[0]!r}")
        max_tokens = payload.get("max_tokens")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise refused("max_tokens must be a positive integer")
        messages = objects(payload.get("messages"), "messages")
        if not messages:
            raise refused("messages must not be empty")
        for message in messages:
            role = message.get("role")
            if role not in MESSAGES_BLOCKS:
                raise refused(f"it has no message role {role!r}")
            if isinstance(message.get("content"), str):
                continue
            for block in objects(message.get("content"), "a message's content"):
                if block.get("type") not in MESSAGES_BLOCKS[role]:
                    raise refused(f"it cannot take a content block of type {block.get('type')!r} from {role}")
        for tool in objects(payload.get("tools"), "tools"):
            if tool.get("type") not in (None, "custom"):
                raise refused(f"it cannot run the provider's tool {tool['type']!r}")
        # Only LiteLLM converts rich content such as images.
        with contextlib.suppress(ValueError):
            self.text_prompt = anthropic_prompt(self.payload)

    def chat_prompt(self, converted: Mapping[str, Any]) -> dict[str, Any]:
        return {"messages": chat_messages(converted["messages"])} if self.text_prompt is None else self.text_prompt

    def text_request(self, prompt: Mapping[str, Any], *, stream: bool) -> dict[str, Any]:
        """The Chat Completions body of this call for ``prompt``, its ``text_prompt``, without ``extensions``."""
        payload = self.payload
        body = {"model": payload.get("model") or "active", **prompt, "max_tokens": payload["max_tokens"]}
        body.update({key: payload[key] for key in ("temperature", "top_p", "top_k") if payload.get(key) is not None})
        if payload.get("stop_sequences"):
            body["stop"] = payload["stop_sequences"]
        if "tools" in prompt and payload.get("tool_choice") is not None:
            try:
                body["tool_choice"] = anthropic_tool_choice(payload["tool_choice"])
            except ValueError as exc:
                raise refused(str(exc)) from exc
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
        return body

    async def send(self, artifact: InferenceArtifact) -> dict[str, Any]:
        if self.text_prompt is None:
            return await super().send(artifact)
        exchange = ChatExchange(self, artifact)
        await exchange.open(self.text_request(self.text_prompt, stream=False))
        try:
            reply = messages_reply(for_conversion(exchange.completion))
        except (ValueError, RecursionError) as exc:  # Python also refuses a number with too many digits.
            raise unusable(exc) from exc
        return with_abort({**reply, **requested_tokens(exchange.completion)}, exchange.completion)

    async def open_stream(self, artifact: InferenceArtifact) -> InferenceStream:
        if self.text_prompt is None:
            return await super().open_stream(artifact)
        exchange = ChatExchange(self, artifact)
        try:
            await exchange.open(self.text_request(self.text_prompt, stream=True))
            if exchange.stream is None:
                raise unusable("it is no stream")
            events = exchange.events(exchange.stream.chunks, DIRECT_BATCH_SECONDS)
            # Read here, so a backend that ends at once fails the call before the client's stream starts.
            first = await anext(events, None)
        except BaseException:
            await exchange.close()
            raise
        return self.client_stream(self.message_frames(first, events, exchange), exchange)

    async def message_frames(
        self, first: Mapping[str, Any] | None, rest: AsyncIterator[Mapping[str, Any] | None], exchange: ChatExchange
    ) -> AsyncIterator[bytes]:
        """The client's frames for the event ``first`` of ``exchange`` and the ``rest``."""
        message = MessagesEvents(f"msg_{uuid.uuid4().hex}", model=str(self.payload.get("model") or "active"))
        for frame in [*message.start(), *message.add(first or {})]:
            yield frame
        async for event in rest:
            for frame in message.add(event or {}):
                yield frame
        for frame in message.finish(requested_tokens(exchange.completion)):
            yield frame

    def extensions(self) -> dict[str, Any]:
        known = MESSAGES_CONVERTED | MESSAGES_SERVICE_FIELDS | {"model", "output_config", "stream", "thinking"}
        fields = {key: value for key, value in self.payload.items() if key not in known}
        output = self.payload.get("output_config") or {}
        thinking = self.payload.get("thinking") or {}
        if not isinstance(output, Mapping) or not isinstance(thinking, Mapping):
            raise refused("output_config and thinking must be objects")
        if thinking.get("type") in ("disabled", "between_tools"):
            # A call without thinking can have few tokens for its answer: Claude Code checks each command with 64.
            fields["reasoning_effort"] = "none"
        elif output.get("effort") is not None:
            # Thinking that is on has no other field in Chat Completions: the deployment's own default applies.
            fields["reasoning_effort"] = output["effort"]
        shape = output.get("format")
        if shape is not None:
            if not isinstance(shape, Mapping) or shape.get("type") != "json_schema" or "schema" not in shape:
                raise refused("output_config.format must be a json_schema with a schema")
            fields["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": shape["schema"], "strict": True},
            }
        return fields

    async def convert(self, litellm: ModuleType, exchange: ChatExchange, *, stream: bool) -> Any:
        self.signed_thinking.clear()
        fields = {key: value for key, value in self.payload.items() if key in MESSAGES_CONVERTED and value is not None}
        system = fields.get("system")
        if isinstance(system, list):
            blocks = objects(system, "system")
            if any(block.get("type") != "text" for block in blocks):
                raise refused("system takes only text blocks")
            fields["system"] = strip_billing_header_blocks(blocks)
        return await litellm.anthropic.messages.acreate(
            **fields, stream=stream, litellm_router=NO_ROUTER, **litellm_settings(self.payload, exchange)
        )

    def reply(self, converted: Any, chat: Mapping[str, Any]) -> dict[str, Any]:
        content = [
            (
                {**block, "signature": thinking_signature(block.get("signature"))}
                if block.get("type") == "thinking"
                else block
            )
            for block in converted["content"]
        ]
        return {
            **{key: value for key, value in converted.items() if key != "stop_details"},
            "content": content,
            **requested_tokens(chat),
        }

    def event_frames(self, event: Any, chat: Mapping[str, Any]) -> tuple[bytes, ...]:
        if event.startswith(b"event: message_delta"):
            tokens = requested_tokens(chat)
            return (event_bytes({**json.loads(frame_data(event)), **tokens}),) if tokens else (event,)
        if event.startswith(b"event: content_block_start") and b"thinking" in event:
            payload = json.loads(frame_data(event))
            block = payload.get("content_block")
            index = payload.get("index")
            if (
                isinstance(block, Mapping)
                and block.get("type") == "thinking"
                and isinstance(index, int)
                and not isinstance(index, bool)
            ):
                signature = block.get("signature")
                self.signed_thinking[index] = isinstance(signature, str) and bool(signature.strip())
            return (event,)
        if event.startswith(b"event: content_block_delta") and b"signature_delta" in event:
            payload = json.loads(frame_data(event))
            delta = payload.get("delta")
            if isinstance(delta, Mapping) and delta.get("type") == "signature_delta":
                index = payload.get("index")
                has_index = isinstance(index, int) and not isinstance(index, bool)
                signature = delta.get("signature")
                resolved = thinking_signature(signature)
                if resolved != signature:
                    if has_index and self.signed_thinking.get(index):
                        return ()
                    if has_index:
                        self.signed_thinking[index] = True
                    return (event_bytes({**payload, "delta": {**delta, "signature": resolved}}),)
                if has_index:
                    self.signed_thinking[index] = True
            return (event,)
        if self.signed_thinking and event.startswith(b"event: content_block_stop"):
            payload = json.loads(frame_data(event))
            index = payload.get("index")
            if (
                isinstance(index, int)
                and not isinstance(index, bool)
                and index in self.signed_thinking
                and not self.signed_thinking.pop(index)
            ):
                signature_event = {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "signature_delta", "signature": LOCAL_THINKING_SIGNATURE},
                }
                return (event_bytes(signature_event), event)
            return (event,)
        return (event,)

    def error_frame(self, message: str) -> bytes:
        return event_bytes({"type": "error", "error": {"type": "api_error", "message": message}})


class ResponsesCall(ConvertedCall):
    """A call to the OpenAI Responses API. ``event_count`` numbers emitted events. ``finished`` holds
    completed items waiting for an earlier output index. ``next_output`` is the first index not yet emitted."""

    def __init__(self, handler: InferenceHandler, payload: Mapping[str, Any], *, model_name: str | None) -> None:
        super().__init__(handler, payload, model_name=model_name)
        self.event_count = 0
        self.next_output = 0
        self.finished: dict[int, dict[str, Any]] = {}
        if named := sorted(key for key in RESPONSES_REFUSED if payload.get(key)):
            raise refused(f"it cannot take the field {named[0]!r}")
        items = payload.get("input")
        if not isinstance(items, str):
            if not items:
                raise refused("input must not be empty")
            for item in objects(items, "input"):
                if item.get("type", "message") not in RESPONSES_ITEMS:
                    raise refused(f"it cannot take an input item of type {item['type']!r}")
        for tool in objects(payload.get("tools"), "tools"):
            grouped = objects(tool.get("tools"), "a namespace's tools") if tool.get("type") == "namespace" else []
            for entry in (tool, *grouped):
                if entry.get("type") not in RESPONSES_TOOLS:
                    raise refused(f"it cannot run the provider's tool {entry.get('type')!r}")
        reasoning = payload.get("reasoning")
        if reasoning is not None and not isinstance(reasoning, Mapping):
            raise refused("reasoning must be an object")
        text = payload.get("text")
        if text is not None and not isinstance(text, Mapping):
            raise refused("text must be an object")
        shape = (text or {}).get("format")
        if shape is not None:
            # LiteLLM drops a type that it does not know and replaces a missing schema by {}: the reply would be free
            # text that the client takes for the format it asked for.
            if not isinstance(shape, Mapping) or shape.get("type") not in RESPONSES_TEXT_FORMATS:
                raise refused(f"text.format must have one of the types {', '.join(RESPONSES_TEXT_FORMATS)}")
            if shape["type"] == "json_schema" and not isinstance(shape.get("schema"), Mapping):
                raise refused("text.format of type json_schema needs a schema object")

    def chat_prompt(self, converted: Mapping[str, Any]) -> dict[str, Any]:
        return responses_prompt(self.payload, converted)

    def extensions(self) -> dict[str, Any]:
        known = RESPONSES_CONVERTED | RESPONSES_SERVICE_FIELDS | RESPONSES_REFUSED
        known |= {"include", "model", "reasoning", "stream"}
        fields = {key: value for key, value in self.payload.items() if key not in known}
        effort = (self.payload.get("reasoning") or {}).get("effort")
        if effort is not None:
            fields["reasoning_effort"] = effort
        if RESPONSES_LOG_PROBS in (self.payload.get("include") or ()):
            fields["logprobs"] = True
        return fields

    async def convert(self, litellm: ModuleType, exchange: ChatExchange, *, stream: bool) -> Any:
        self.event_count = 0
        self.next_output = 0
        self.finished.clear()
        fields = responses_fields(self.payload)
        return await litellm.aresponses(
            **fields, stream=stream, use_chat_completions_api=True, **litellm_settings(self.payload, exchange)
        )

    def reply(self, converted: Any, chat: Mapping[str, Any]) -> dict[str, Any]:
        reply = converted.model_dump(mode="json", exclude_none=True)
        return {**reply, "output": self.output(reply["output"], chat)}

    def output(self, items: Sequence[dict[str, Any]], chat: Mapping[str, Any]) -> list[dict[str, Any]]:
        """The output ``items`` of a finished response, with the log probabilities of ``chat`` when the client asked
        for them. LiteLLM gives the text of the reasoning as message content; the Responses API, and LiteLLM's own
        stream events, give it as a summary."""
        logprobs = (requested_tokens(chat).get("logprobs") or {}).get("content")
        output: list[dict[str, Any]] = []
        for item in items:
            parts = item.get("content") or ()
            if item["type"] == "reasoning" and "summary" not in item:
                summary = [{"type": "summary_text", "text": part["text"]} for part in parts]
                item = {"type": "reasoning", "id": item["id"], "summary": summary}
            elif item["type"] == "message" and logprobs is not None and "logprobs" in self.extensions():
                item = {**item, "content": [{**part, "logprobs": logprobs} for part in parts]}
            output.append(item)
        return output

    def event_frames(self, event: Any, chat: Mapping[str, Any]) -> tuple[bytes, ...]:
        fields = event.model_dump(mode="json", exclude_none=True)
        response = fields.get("response")
        if response is not None and response.get("output"):
            fields["response"] = {**response, "output": self.output(response["output"], chat)}
        if fields.get("item", {}).get("type") == "reasoning":
            # Codex does not read an item without its summary, which LiteLLM leaves out while it is empty.
            fields["item"].setdefault("summary", [])
        if fields["type"] == "response.output_item.done":
            # LiteLLM finishes tools before the message. Clients such as Codex append each item as it arrives.
            index = fields["output_index"]
            if type(index) is not int or index < self.next_output or index in self.finished:
                raise ValueError("a finished output item needs a unique non-negative output index")
            self.finished[index] = fields
            frames = []
            while self.next_output in self.finished:
                frames.append(self.numbered_frame(self.finished.pop(self.next_output)))
                self.next_output += 1
            return tuple(frames)
        if fields["type"] == "response.completed" and self.finished:
            raise ValueError("a Responses stream completed with a missing output item")
        return (self.numbered_frame(fields),)

    def numbered_frame(self, fields: dict[str, Any]) -> bytes:
        """Number in emission order, including events held by ``event_frames``."""
        fields["sequence_number"] = self.event_count
        self.event_count += 1
        return event_bytes(fields)

    def error_frame(self, message: str) -> bytes:
        return event_bytes(
            {"type": "error", "code": "server_error", "message": message, "sequence_number": self.event_count}
        )


def litellm_settings(payload: Mapping[str, Any], exchange: ChatExchange) -> dict[str, Any]:
    """The arguments of one LiteLLM call that send it to ``exchange``, once, whatever the client's model is called."""
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    http_client = httpx.AsyncClient(transport=exchange, follow_redirects=True)
    exchange.http_client = http_client
    return {
        "model": f"hosted_vllm/{payload.get('model') or 'active'}",
        "client": AsyncHTTPHandler(transport=exchange, client=http_client),
        # The transport reads neither value. LiteLLM looks in the environment for a missing one.
        "api_base": "http://reef.invalid/v1",
        "api_key": "unused",
        "num_retries": 0,
        "max_retries": 0,
    }


#: The dialect of each path that Reef converts, with its call.
CONVERTED_PATHS: Mapping[str, tuple[str, type[MessagesCall] | type[ResponsesCall]]] = {
    MESSAGES_PATH: ("anthropic", MessagesCall),
    RESPONSES_PATH: ("responses", ResponsesCall),
}


def model_call(
    handler: InferenceHandler,
    path: str,
    payload: Mapping[str, Any],
    *,
    model_name: str | None,
    serving_config: Mapping[str, JsonValue],
) -> ModelCall:
    """The call of ``payload`` to ``path``, prepared for ``handler``. It is converted when the handler declares its
    dialects (``native_apis``), serves Chat Completions and does not serve the dialect of ``path``.

    ``ValueError`` for a body that the handler refuses, and ``UpstreamStatusError`` with status 400 for one that Chat
    Completions cannot express."""
    native = handler.native_apis
    if native is not None and "openai" in native and path in CONVERTED_PATHS:
        api, dialect = CONVERTED_PATHS[path]
        if api not in native:
            return dialect(handler, payload, model_name=model_name)
    return NativeCall(handler, path, payload, model_name=model_name, serving_config=serving_config)


__all__ = ["ModelCall", "model_call"]
