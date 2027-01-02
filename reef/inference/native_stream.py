"""The incremental stream lifecycle for token-native chat engines."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from typing import Any

from reef.core.errors import UpstreamStatusError
from reef.core.reasoning import ReasoningStreamSplitter
from reef.inference.chat import ChatCall, NativeGenerateClient, TokenNativeChatHandler, stream_ids
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamingToolParser,
    sse_json_event_batches,
    stream_error_frame,
)
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from reef.inference.types import InferenceArtifact, InferenceStream


class NativeStreamDecoder(ABC):
    """One engine's incremental state for a single chat call.

    The handler creates a decoder per request. Its tool parser sees only the streamed deltas. The decoder decides
    whether the reasoning splitter can safely emit its tail before the completed sample is reconciled.
    """

    tool_parser: StreamingToolParser | None = None
    flush_reasoning = True
    stream_errors: tuple[type[Exception], ...] = (ValueError,)

    def __init__(self, handler: TokenNativeChatHandler, call: ChatCall) -> None:
        self.handler = handler
        self.call = call
        self.wants_logprobs = not call.anthropic and call.request.get("logprobs") is True

    @abstractmethod
    async def decode_batch(
        self,
        events: list[dict[str, Any]],
        reasoning: ReasoningStreamSplitter,
        relay: ChatStreamRelay,
        frames: list[bytes],
    ) -> None:
        """Append frames in event order, including those preceding an event that fails."""

    @abstractmethod
    async def response(self) -> tuple[str, dict[str, Any]]:
        """Build the complete response off the event loop, preserving the engine's original finish reason."""


class IncrementalChatHandler(TokenNativeChatHandler):
    """Serve a token-native engine with an incremental decoder.

    Each handler supplies a default client and decoder class. Every call owns its decoder, tool parser and relay.
    The returned stream owns the upstream until EOF, cancellation or an explicit close before the first read.
    """

    default_client: type[NativeGenerateClient]
    stream_decoder: type[NativeStreamDecoder]

    def __init__(
        self,
        upstream_url: str,
        *,
        model_path: str,
        timeout_s: float = 300.0,
        tokenizer: object = None,
        tool_call_parser: str | None = None,
        sampling_defaults: Mapping[str, Any] | None = None,
        force_reasoning: bool | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        client: NativeGenerateClient | None = None,
        request_headers: UpstreamRequestHeaders | None = None,
    ) -> None:
        super().__init__(
            upstream_url,
            client=self.default_client() if client is None else client,
            model_path=model_path,
            timeout_s=timeout_s,
            tokenizer=tokenizer,
            tool_call_parser=tool_call_parser,
            sampling_defaults=sampling_defaults,
            force_reasoning=force_reasoning,
            chat_template_kwargs=chat_template_kwargs,
            request_headers=request_headers,
        )

    def stream_parameters(self, call: ChatCall) -> tuple[str, Mapping[str, Any]]:
        """The engine route and sampling parameters for this stream."""
        return self.client.generate_path, call.sampling_params

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        self._validate_stream_path(path)
        call = await asyncio.to_thread(self._chat_call, path, payload)
        target, sampling = self.stream_parameters(call)
        native = self.client.payload(call.request, call.prompt_ids, sampling, stream=True)
        ids = stream_ids()
        # OpenAI encodes the model name in the writer constructor. A failure must leave no upstream open.
        writer = self._stream_writer(call, *ids)
        decoder = self.stream_decoder(self, call)
        relay = ChatStreamRelay(writer, decoder.tool_parser)
        upstream = await HttpInferenceHandler.inference_stream(self, artifact, target, native)

        async def chunks() -> AsyncIterator[bytes]:
            try:
                pre_opened = await asyncio.to_thread(self.reasoning_is_pre_opened, call.prompt_ids)
                reasoning = ReasoningStreamSplitter(enabled=self.SPLIT_REASONING, force_reasoning=pre_opened)
                for frame in writer.start():
                    yield frame
                async for events in sse_json_event_batches(upstream.chunks):
                    # One write per upstream batch. A failed event still leaves the preceding events deliverable.
                    frames: list[bytes] = []
                    try:
                        await decoder.decode_batch(events, reasoning, relay, frames)
                    except Exception:
                        if frames:
                            yield b"".join(frames)
                        raise
                    if frames:
                        yield b"".join(frames)
                if decoder.flush_reasoning:
                    for kind, value in reasoning.finish():
                        for frame in relay.piece(kind, value):
                            yield frame

                finish_reason, response = await decoder.response()
                record, closing = self._finish_frames(call, relay, response, *ids, engine_finish_reason=finish_reason)
                stream.record_response = record
                for frame in closing:
                    yield frame
            except UpstreamStatusError as exc:
                # Headers have gone out. The replica records a ValueError after forwarding the error frame.
                yield stream_error_frame(path, str(exc))
                raise ValueError(str(exc)) from exc
            except decoder.stream_errors as exc:
                message = (
                    "the engine's stream timed out" if isinstance(exc, TimeoutError) and not str(exc) else str(exc)
                )
                yield stream_error_frame(path, message)
                raise
            finally:
                await stream.close()

        stream = InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            chunks=chunks(),
            close=upstream.close,
            record_response_pending=True,
        )
        return stream
