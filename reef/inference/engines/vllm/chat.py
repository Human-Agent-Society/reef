"""vLLM's token-native ``/inference/v1/generate`` behind Reef's chat facades.

vLLM returns sampled token ids and, when requested, one log probability per token.
vLLM returns no decoded text on this route, so the handler decodes the ids with its
own tokenizer for the client. Streaming relays vLLM's incremental SSE output.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.reasoning import ReasoningStreamSplitter
from reef.inference.chat import (
    CapturedGeneration,
    ChatCall,
    NativeGenerateClient,
    TokenNativeChatHandler,
    finite_log_prob,
    integer_tokens,
    normalize_finish_reason,
    positive_max_tokens,
    requests_logprobs,
    stream_ids,
)
from reef.inference.chat_streaming import ChatStreamRelay, StreamedToolCall, StreamingToolParser, sse_json_events
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from reef.inference.types import EngineAnswerError, InferenceArtifact, InferenceStream

VLLM_GENERATE_PATH = "/inference/v1/generate"
#: Trailing emitted tokens decoded alongside pending tokens for incremental detokenization context.
PREFIX_WINDOW_TOKENS = 6
#: Maximum pending tokens held back while waiting for a trailing replacement character to complete.
MAX_PENDING_TOKENS = 8


def require_full_distribution_sampling(sampling: Mapping[str, Any]) -> None:
    """Reject top-p, top-k and min-p: vLLM reports log-probs after them, the trainer recomputes without them."""
    top_p = sampling.get("top_p")
    top_k = sampling.get("top_k")
    min_p = sampling.get("min_p")
    truncated = (
        (isinstance(top_p, (int, float)) and top_p < 1)
        or (isinstance(top_k, (int, float)) and top_k > 0)
        or (isinstance(min_p, (int, float)) and min_p > 0)
    )
    if truncated:
        raise ValueError(
            "vLLM reports log-probs after top-p, top-k and min-p, which the trainer cannot reproduce; "
            f"send top_p=1, top_k<=0 and min_p=0 (got top_p={top_p}, top_k={top_k}, min_p={min_p})"
        )


class VLLMGenerateClient(NativeGenerateClient):
    """Request and response shapes of vLLM ``/inference/v1/generate``."""

    generate_path = VLLM_GENERATE_PATH
    error_label = "vLLM /inference/v1/generate"

    def sampling_params(self, request: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
        sampling: dict[str, Any] = {"max_tokens": positive_max_tokens(request, defaults, "max_tokens")}
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "stop",
            "stop_token_ids",
            "ignore_eos",
            "skip_special_tokens",
            "logit_bias",
            "seed",
        ):
            if key in request:
                sampling[key] = request[key]
        for key, value in defaults.items():
            if key != "max_tokens":
                sampling.setdefault(key, value)
        extra = request.get("vllm_sampling_params")
        if extra is not None:
            if not isinstance(extra, Mapping):
                raise ValueError("vllm_sampling_params must be an object")
            sampling.update(extra)
        require_full_distribution_sampling(sampling)
        return sampling

    def payload(
        self,
        request: Mapping[str, Any],
        prompt_ids: list[int],
        sampling_params: Mapping[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        params = dict(sampling_params)
        if requests_logprobs(request):
            # ``logprobs: N`` returns the sampled token's log-prob plus the top N; 0 keeps only the sampled token.
            logprobs = 0
            top_logprobs = request.get("top_logprobs")
            if isinstance(top_logprobs, int) and not isinstance(top_logprobs, bool) and top_logprobs > 0:
                logprobs = top_logprobs
            params["logprobs"] = logprobs
        native_payload: dict[str, Any] = {
            "token_ids": prompt_ids,
            "sampling_params": params,
            "stream": stream,
        }
        # SGLang names an adapter through ``lora_path``; vLLM selects it as the model name.
        if "lora_path" in request:
            native_payload["model"] = request["lora_path"]
        if "rid" in request:
            native_payload["request_id"] = request["rid"]
        return native_payload

    def parse(self, response: Mapping[str, Any]) -> CapturedGeneration:
        try:
            return self.captured(response)
        except ValueError as error:
            raise EngineAnswerError(str(error)) from error

    def captured(self, response: Mapping[str, Any]) -> CapturedGeneration:
        """The capture of one vLLM answer; ``parse`` gives its ``ValueError``s the engine-answer form."""
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
            raise ValueError("vLLM generate response must carry exactly one choice")
        choice = choices[0]
        finish_reason = normalize_finish_reason(choice.get("finish_reason"))
        raw_ids = choice.get("token_ids")
        if finish_reason == "abort" and not raw_ids:
            output_ids: list[int] = []
        else:
            output_ids = integer_tokens(raw_ids, "vLLM choice token_ids")
        logprobs = choice.get("logprobs")
        if logprobs is None:
            rollout_log_probs: list[float] | None = None
        else:
            entries = logprobs.get("content") if isinstance(logprobs, Mapping) else None
            if not isinstance(entries, list) or len(entries) != len(output_ids):
                raise ValueError("vLLM generate response lacks one log probability per sampled token")
            rollout_log_probs = [
                finite_log_prob(
                    entry.get("logprob") if isinstance(entry, Mapping) else None, f"vLLM logprob at index {index}"
                )
                for index, entry in enumerate(entries)
            ]
        public_meta = {
            key: value
            for key, value in (
                ("request_id", response.get("request_id")),
                ("finish_reason", choice.get("finish_reason")),
                ("usage", response.get("usage")),
            )
            if value is not None
        }
        return CapturedGeneration(
            output_ids=output_ids,
            rollout_log_probs=rollout_log_probs,
            finish_reason=finish_reason,
            text=None,
            public_meta=public_meta,
        )

    def tool_parser(self, tools: list[dict[str, Any]], parser_name: str, tokenizer: Any) -> Any:
        """Build the parser vLLM registers under ``--tool-call-parser``'s name, for buffered parsing."""
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.tool_parsers import ToolParserManager

        parser = ToolParserManager.get_tool_parser(parser_name)(tokenizer)
        request = ChatCompletionRequest(model="reef", messages=[{"role": "user", "content": ""}], tools=tools)
        return VLLMToolCallParser(parser, request)


@dataclass(frozen=True)
class ParsedToolCall:
    """One tool call in the shape the chat facade reads: a name and its JSON argument text."""

    name: str
    parameters: str


class VLLMToolCallParser:
    """Adapt vLLM's ``ToolParser`` to the buffered parsing interface the chat facade uses."""

    def __init__(self, parser: Any, request: Any) -> None:
        self._parser = parser
        self._request = request
        self._last: tuple[str, Any] | None = None

    def _extract(self, text: str) -> Any:
        if self._last is None or self._last[0] != text:
            self._last = (text, self._parser.extract_tool_calls(text, self._request))
        return self._last[1]

    def has_tool_call(self, text: str) -> bool:
        return bool(self._extract(text).tools_called)

    def parse_non_stream(self, text: str) -> tuple[str, list[ParsedToolCall]]:
        extracted = self._extract(text)
        calls = [
            ParsedToolCall(name=str(call.function.name), parameters=str(call.function.arguments or "{}"))
            for call in extracted.tool_calls
        ]
        return extracted.content or "", calls


class BufferedStreamingToolParser(StreamingToolParser):
    """Defer answer text and tool calls to ``ChatStreamRelay.reconcile`` for buffered tool parsers.

    Values: stateless.
    Purpose: ``VLLMInferenceHandler.inference_stream`` passes one when a request carries tools so reasoning streams
    live while ``VLLMToolCallParser`` parses tool calls from the complete reply.
    """

    def parse_stream_chunk(self, text: str) -> tuple[str, list[StreamedToolCall]]:
        return "", []


class IncrementalTokenDecoder:
    """Decode incremental vLLM token IDs with a sliding prefix window.

    Values: ``tokenizer`` provides ``decode(token_ids, skip_special_tokens=True)`` and ``lock`` serializes calls to
    it. ``emitted_ids`` holds every token already emitted. ``pending_ids`` holds tokens buffered while waiting for a
    trailing UTF-8 replacement character to resolve (bounded by ``MAX_PENDING_TOKENS``). ``prefix_ids`` holds at most
    the last ``PREFIX_WINDOW_TOKENS`` of ``emitted_ids``, and ``prefix_text`` is its decoded text.
    Purpose: ``VLLMInferenceHandler.relay_stream`` uses one per stream to emit text deltas without decoding the whole
    output history at each chunk.
    """

    def __init__(self, tokenizer: Any, lock: threading.Lock) -> None:
        self.tokenizer = tokenizer
        self.lock = lock
        self.emitted_ids: list[int] = []
        self.pending_ids: list[int] = []
        self.prefix_ids: list[int] = []
        self.prefix_text = ""

    def feed(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        self.pending_ids.extend(token_ids)
        with self.lock:
            combined = self.tokenizer.decode([*self.prefix_ids, *self.pending_ids], skip_special_tokens=True)
        if combined.startswith(self.prefix_text):
            delta = combined[len(self.prefix_text) :]
        else:
            with self.lock:
                previous = (
                    self.tokenizer.decode(self.emitted_ids, skip_special_tokens=True) if self.emitted_ids else ""
                )
                full = self.tokenizer.decode([*self.emitted_ids, *self.pending_ids], skip_special_tokens=True)
            if not full.startswith(previous):
                return ""
            delta = full[len(previous) :]
        if delta.endswith("\ufffd") and len(self.pending_ids) < MAX_PENDING_TOKENS:
            return ""
        self.emitted_ids.extend(self.pending_ids)
        self.pending_ids.clear()
        self.prefix_ids = self.emitted_ids[-PREFIX_WINDOW_TOKENS:]
        with self.lock:
            self.prefix_text = (
                self.tokenizer.decode(self.prefix_ids, skip_special_tokens=True) if self.prefix_ids else ""
            )
        return delta

    def finish(self) -> str:
        if not self.pending_ids:
            return ""
        with self.lock:
            combined = self.tokenizer.decode([*self.prefix_ids, *self.pending_ids], skip_special_tokens=True)
        if combined.startswith(self.prefix_text):
            delta = combined[len(self.prefix_text) :]
        else:
            with self.lock:
                previous = (
                    self.tokenizer.decode(self.emitted_ids, skip_special_tokens=True) if self.emitted_ids else ""
                )
                full = self.tokenizer.decode([*self.emitted_ids, *self.pending_ids], skip_special_tokens=True)
            delta = full.removeprefix(previous)
        self.emitted_ids.extend(self.pending_ids)
        self.pending_ids.clear()
        self.prefix_ids = self.emitted_ids[-PREFIX_WINDOW_TOKENS:]
        with self.lock:
            self.prefix_text = (
                self.tokenizer.decode(self.prefix_ids, skip_special_tokens=True) if self.prefix_ids else ""
            )
        return delta


class VLLMStreamCapture:
    """Accumulate incremental SSE events from one vLLM ``/inference/v1/generate`` stream.

    Values: ``require_logprobs`` is whether the request requires one log probability per token. ``output_ids`` holds
    all streamed token IDs in order. ``rollout_log_probs`` is None until log probability entries arrive, then holds
    one finite float per token. ``finish_reason``, ``request_id``, and ``usage`` hold the newest non-None values seen.
    ``seen`` is whether at least one choice event arrived.
    ``accept`` validates and appends one event, returning its ``(chunk_ids, chunk_log_probs)``. ``captured`` returns
    the complete ``CapturedGeneration``, raising ``ValueError`` if no choice event or finish reason arrived.
    Purpose: ``VLLMInferenceHandler.relay_stream`` makes one per stream.
    """

    def __init__(self, *, require_logprobs: bool) -> None:
        self.require_logprobs = require_logprobs
        self.output_ids: list[int] = []
        self.rollout_log_probs: list[float] | None = None
        self.finish_reason: Any = None
        self.request_id: Any = None
        self.usage: Any = None
        self.seen = False

    def accept(self, event: Mapping[str, Any]) -> tuple[list[int], list[float]]:
        if event.get("request_id") is not None:
            self.request_id = event["request_id"]
        if event.get("usage") is not None:
            self.usage = event["usage"]
        choices = event.get("choices")
        if isinstance(choices, list) and not choices and self.seen:
            return [], []
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
            raise ValueError("vLLM stream event must carry exactly one choice")
        choice = choices[0]
        event_finish_reason = choice.get("finish_reason")
        raw_ids = choice.get("token_ids")
        if event_finish_reason is not None and not raw_ids:
            chunk_ids: list[int] = []
        elif isinstance(raw_ids, list) and all(
            isinstance(token, int) and not isinstance(token, bool) for token in raw_ids
        ):
            chunk_ids = list(raw_ids)
        else:
            raise ValueError("vLLM stream choice token_ids must be an integer list")
        logprobs = choice.get("logprobs")
        if logprobs is not None:
            entries = logprobs.get("content") if isinstance(logprobs, Mapping) else None
            if not isinstance(entries, list) or len(entries) != len(chunk_ids):
                raise ValueError("vLLM stream event lacks one log probability per sampled token")
            chunk_log_probs = [
                finite_log_prob(
                    entry.get("logprob") if isinstance(entry, Mapping) else None, f"vLLM logprob at index {index}"
                )
                for index, entry in enumerate(entries)
            ]
            if self.rollout_log_probs is None:
                self.rollout_log_probs = []
            self.rollout_log_probs.extend(chunk_log_probs)
        elif chunk_ids and (self.require_logprobs or self.rollout_log_probs is not None):
            raise ValueError("vLLM stream event lacks one log probability per sampled token")
        else:
            chunk_log_probs = []
        self.output_ids.extend(chunk_ids)
        if event_finish_reason is not None:
            self.finish_reason = event_finish_reason
        self.seen = True
        return chunk_ids, chunk_log_probs

    def captured(self) -> CapturedGeneration:
        if not self.seen:
            raise ValueError("vLLM stream completed without a generation event")
        if self.finish_reason is None:
            raise ValueError("vLLM stream ended without a finish reason")
        if self.require_logprobs and self.rollout_log_probs is None:
            if self.output_ids:
                raise ValueError("vLLM stream completed without log probabilities")
            rollout_log_probs: list[float] | None = []
        else:
            rollout_log_probs = None if self.rollout_log_probs is None else list(self.rollout_log_probs)
        public_meta = {
            key: value
            for key, value in (
                ("request_id", self.request_id),
                ("finish_reason", self.finish_reason),
                ("usage", self.usage),
            )
            if value is not None
        }
        return CapturedGeneration(
            output_ids=list(self.output_ids),
            rollout_log_probs=rollout_log_probs,
            finish_reason=normalize_finish_reason(self.finish_reason),
            text=None,
            public_meta=public_meta,
        )


class VLLMInferenceHandler(TokenNativeChatHandler):
    """Serve OpenAI or Anthropic chat over vLLM, streaming its incremental output."""

    def __init__(
        self,
        upstream_url: str,
        *,
        model_path: str,
        timeout_s: float = 300.0,
        tokenizer: Any = None,
        tool_call_parser: str | None = None,
        sampling_defaults: Mapping[str, Any] | None = None,
        force_reasoning: bool | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        client: NativeGenerateClient | None = None,
        request_headers: UpstreamRequestHeaders | None = None,
    ) -> None:
        super().__init__(
            upstream_url,
            client=VLLMGenerateClient() if client is None else client,
            model_path=model_path,
            timeout_s=timeout_s,
            tokenizer=tokenizer,
            tool_call_parser=tool_call_parser,
            sampling_defaults=sampling_defaults,
            force_reasoning=force_reasoning,
            chat_template_kwargs=chat_template_kwargs,
            request_headers=request_headers,
        )

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        self._validate_stream_path(path)
        call = await asyncio.to_thread(self._chat_call, path, payload)
        if call.anthropic and call.tool_parser is not None:
            # Validate Anthropic tool calls before committing SSE response headers (matches #2770).
            return await super().inference_stream(artifact, path, payload)
        native_payload = self.client.payload(call.request, call.prompt_ids, call.sampling_params, stream=True)
        upstream = await HttpInferenceHandler.inference_stream(self, artifact, VLLM_GENERATE_PATH, native_payload)
        chat_id, message_id, created = stream_ids()
        parser = BufferedStreamingToolParser() if call.tool_parser is not None else None
        relay = ChatStreamRelay(self._stream_writer(call, chat_id, message_id, created), parser)

        async def chunks() -> AsyncIterator[bytes]:
            async for frame in self.relay_stream(stream, upstream, relay, call, chat_id, message_id, created):
                yield frame

        stream = InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            chunks=chunks(),
            close=upstream.close,
            record_response_pending=True,
        )
        return stream

    async def relay_stream(
        self,
        stream: InferenceStream,
        upstream: InferenceStream,
        relay: ChatStreamRelay,
        call: ChatCall,
        chat_id: str,
        message_id: str,
        created: int,
    ) -> AsyncIterator[bytes]:
        """Forward vLLM's incremental SSE events as client frames, then record the exact sample."""
        require_logprobs = requests_logprobs(call.request)
        capture = VLLMStreamCapture(require_logprobs=require_logprobs)
        tokenizer = await asyncio.to_thread(self._require_tokenizer)
        decoder = IncrementalTokenDecoder(tokenizer, self.tokenizer_lock)
        pre_opened = await asyncio.to_thread(self.reasoning_is_pre_opened, call.prompt_ids)
        reasoning = ReasoningStreamSplitter(enabled=self.SPLIT_REASONING, force_reasoning=pre_opened)
        wants_logprobs = not call.anthropic and call.request.get("logprobs") is True
        try:
            for frame in relay.writer.start():
                yield frame
            async for native_event in sse_json_events(upstream.chunks):
                chunk_ids, chunk_log_probs = capture.accept(native_event)
                if chunk_ids:
                    delta = await asyncio.to_thread(decoder.feed, chunk_ids)
                    for kind, value in reasoning.feed(delta):
                        for frame in relay.piece(kind, value):
                            yield frame
                    if wants_logprobs:
                        decoded_logprobs = await asyncio.to_thread(self._openai_logprobs, chunk_ids, chunk_log_probs)
                        for frame in relay.writer.logprobs(decoded_logprobs):
                            yield frame
            tail = await asyncio.to_thread(decoder.finish)
            if tail:
                for kind, value in reasoning.feed(tail):
                    for frame in relay.piece(kind, value):
                        yield frame
            for kind, value in reasoning.finish():
                for frame in relay.piece(kind, value):
                    yield frame
            captured = capture.captured()
            response = await asyncio.to_thread(self.build_stream_response, call, captured)
            provider_response, frames = self._finish_frames(call, relay, response, chat_id, message_id, created)
            stream.record_response = provider_response
            for frame in frames:
                yield frame
        finally:
            await upstream.close()


__all__ = [
    "VLLM_GENERATE_PATH",
    "BufferedStreamingToolParser",
    "IncrementalTokenDecoder",
    "VLLMGenerateClient",
    "VLLMInferenceHandler",
    "VLLMStreamCapture",
    "VLLMToolCallParser",
]
