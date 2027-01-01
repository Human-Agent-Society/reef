"""vLLM's token-native ``/inference/v1/generate`` behind Reef's chat facades.

vLLM returns the sampled token ids and one log probability per token. vLLM
returns no decoded text on this route, so the handler decodes the ids with its
own tokenizer for the client. Streaming relays vLLM's incremental SSE token
deltas and records the completed sample once the stream finishes.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import aiohttp

from reef.core.errors import UpstreamStatusError
from reef.core.reasoning import ReasoningStreamSplitter
from reef.inference.chat import (
    ANTHROPIC_MESSAGES_PATH,
    CHAT_COMPLETIONS_PATH,
    CapturedGeneration,
    ChatCall,
    NativeGenerateClient,
    TokenNativeChatHandler,
    finite_log_prob,
    integer_tokens,
    normalize_finish_reason,
    positive_max_tokens,
    response_json_schema,
    stream_ids,
)
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
    StreamingToolParser,
    sse_json_event_batches,
    stream_error_frame,
)
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from reef.inference.types import EngineAnswerError, InferenceArtifact, InferenceStream

VLLM_GENERATE_PATH = "/inference/v1/generate"
#: Maximum token window kept after the last non-whitespace anchor in ``IncrementalTokenDecoder``.
MAX_DECODE_WINDOW_TOKENS = 64
# The most tokens of one chunk that ``relay_stream`` decodes on the event loop, so that a large chunk does not hold it.
MAX_INLINE_DECODE_TOKENS = 16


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
        """Translate provider sampling fields to vLLM ``/inference/v1/generate`` names.

        Omits ``max_tokens`` when neither the request nor ``defaults`` sets a token limit so vLLM applies its
        server default (the rest of the context window, not ``SamplingParams``'s default of 16).
        """
        max_tokens = positive_max_tokens(request, defaults, "max_tokens")
        sampling: dict[str, Any] = {} if max_tokens is None else {"max_tokens": max_tokens}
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
            "include_stop_str_in_output",
            "ignore_eos",
            "skip_special_tokens",
            "logit_bias",
            "seed",
        ):
            if key in request:
                sampling[key] = request[key]
        schema = response_json_schema(request)
        if schema is not None:
            sampling["structured_outputs"] = {"json": dict(schema)}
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
        # ``logprobs: N`` returns the sampled token's log-prob plus the top N; 0 keeps only the sampled token.
        logprobs = 0
        top_logprobs = request.get("top_logprobs")
        if isinstance(top_logprobs, int) and not isinstance(top_logprobs, bool) and top_logprobs > 0:
            logprobs = top_logprobs
        native_payload: dict[str, Any] = {
            "token_ids": prompt_ids,
            "sampling_params": {**sampling_params, "logprobs": logprobs},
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
                ("stop_reason", choice.get("stop_reason")),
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


class DeferredStreamingToolParser(StreamingToolParser):
    """Defer text and tool-call emission to ``reconcile`` for buffered vLLM tool parsers.

    Values: stateless.
    Purpose: ``VLLMInferenceHandler`` passes one to ``ChatStreamRelay`` when a request carries a tool parser,
    because ``VLLMToolCallParser`` implements buffered extraction only. ``parse_stream_chunk`` always returns
    ``("", [])`` so raw tool-call tags are never emitted as visible assistant text.
    """

    def parse_stream_chunk(self, text: str) -> tuple[str, list[StreamedToolCall]]:
        return "", []


def complete_prefix(text: str) -> str:
    """Hold back the replacement characters that decoding an incomplete UTF-8 suffix can produce."""
    return text.rstrip("\ufffd")


class IncrementalTokenDecoder:
    """Decode appended token IDs incrementally without splitting UTF-8 sequences.

    Values: ``tokenizer`` supplies ``decode(ids, skip_special_tokens=...)``. ``lock`` serializes calls to
    ``tokenizer.decode``. ``token_ids`` holds every token ID passed to ``push`` so far. ``prefix_offset`` is an
    index into ``token_ids`` with ``0 <= prefix_offset <= len(token_ids)``. ``anchor_id`` is None or the latest
    non-whitespace anchor token ID; when set, ``anchor_text`` is its decoded text and ``tail_offset`` is the index
    in ``token_ids`` where the bounded trailing window begins (``prefix_offset < tail_offset <= len(token_ids)``).
    ``prefix_text`` is the already-emitted decoded text of the active decode window up to the last complete
    character boundary.

    ``push`` appends ``new_ids`` and returns the newly completed text suffix, or ``""`` when ``new_ids`` is empty,
    or when the decoded window does not start with ``prefix_text``. A split UTF-8 character holds back only its
    unfinished suffix. It advances the anchor to the newest token when that token decodes on its own
    to non-whitespace text without ``\\ufffd``, keeping SentencePiece-style leading spaces intact. When the trailing
    window exceeds ``MAX_DECODE_WINDOW_TOKENS``, it trims the window to ``MAX_DECODE_WINDOW_TOKENS // 2`` tokens
    only when the trimmed suffix decodes without ``\\ufffd`` and matches the tail of the current window; without an
    anchor, the suffix is non-empty unless the whole window decodes to empty text.
    Purpose: ``VLLMInferenceHandler`` creates one for each stream to feed decoded deltas to
    ``ReasoningStreamSplitter``.
    """

    def __init__(self, tokenizer: Any, lock: threading.Lock, *, skip_special_tokens: bool = True) -> None:
        self.skip_special_tokens = skip_special_tokens
        self.tokenizer = tokenizer
        self.lock = lock
        self.token_ids: list[int] = []
        self.prefix_offset = 0
        self.tail_offset = 0
        self.anchor_id: int | None = None
        self.anchor_text = ""
        self.prefix_text = ""

    def push(self, new_ids: Sequence[int]) -> str:
        """Append ``new_ids`` and return the newly completed text delta. It waits for ``lock``."""
        with self.lock:
            return self.push_locked(new_ids)

    def push_now(self, new_ids: Sequence[int]) -> str | None:
        """As ``push`` when no other thread holds ``lock`` and the decode is short. Otherwise return None and change
        nothing. The window outgrows its limit while its text does not end in a complete character."""
        if len(self.token_ids) - self.tail_offset > MAX_DECODE_WINDOW_TOKENS or not self.lock.acquire(blocking=False):
            return None
        try:
            return self.push_locked(new_ids)
        finally:
            self.lock.release()

    def push_locked(self, new_ids: Sequence[int]) -> str:
        """``push`` for a caller that holds ``lock``."""
        if not new_ids:
            return ""
        self.token_ids.extend(new_ids)
        if self.anchor_id is None:
            decode_ids = self.token_ids[self.prefix_offset :]
        else:
            decode_ids = [self.anchor_id, *self.token_ids[self.tail_offset :]]
        window = self.tokenizer.decode(decode_ids, skip_special_tokens=self.skip_special_tokens)
        if not window.startswith(self.prefix_text):
            return ""
        complete = complete_prefix(window)
        delta = complete[len(self.prefix_text) :]
        if complete != window:
            # Commit the complete characters now, before the next event can cross min_tokens. Keep
            # the window and anchor so the next decode can finish the trailing character.
            self.prefix_text = complete
            return delta
        last_index = len(self.token_ids) - 1
        if self.anchor_id is None or last_index > self.prefix_offset:
            anchor = self.tokenizer.decode(self.token_ids[last_index:], skip_special_tokens=self.skip_special_tokens)
            if anchor.strip() and "\ufffd" not in anchor:
                self.prefix_offset = last_index
                self.tail_offset = last_index + 1
                self.anchor_id = self.token_ids[last_index]
                self.anchor_text = anchor
                self.prefix_text = anchor
                return delta
        self.prefix_text = window
        if len(self.token_ids) - self.tail_offset > MAX_DECODE_WINDOW_TOKENS:
            base = len(self.token_ids) - (MAX_DECODE_WINDOW_TOKENS // 2)
            for new_tail in range(max(self.tail_offset + 1, base), min(len(self.token_ids), base + 8)):
                if self.anchor_id is None:
                    if new_tail <= self.prefix_offset:
                        continue
                    candidate = self.tokenizer.decode(
                        self.token_ids[new_tail:], skip_special_tokens=self.skip_special_tokens
                    )
                    # An empty window, such as a run of bare leading spaces, trims to an empty suffix.
                    if (candidate or not window) and "\ufffd" not in candidate and window.endswith(candidate):
                        self.prefix_offset = new_tail
                        self.tail_offset = new_tail
                        self.prefix_text = candidate
                        break
                else:
                    candidate = self.tokenizer.decode(
                        [self.anchor_id, *self.token_ids[new_tail:]], skip_special_tokens=self.skip_special_tokens
                    )
                    tail_text = candidate[len(self.anchor_text) :]
                    if (
                        "\ufffd" not in candidate
                        and candidate.startswith(self.anchor_text)
                        and window.endswith(tail_text)
                    ):
                        self.tail_offset = new_tail
                        self.prefix_text = candidate
                        break
        return delta


class VLLMStreamCapture:
    """Accumulate the incremental SSE events of one vLLM ``/inference/v1/generate`` stream.

    Values: ``output_ids`` holds every sampled token ID received so far, in arrival order. ``logprob_entries``
    holds one validated log-probability mapping per token ID in ``output_ids``. ``finish_reason`` is None until a
    terminal choice event supplies a non-None finish reason; once set, no further choice event is accepted.
    ``stop_reason`` holds the terminal choice's ``stop_reason``, or None.
    ``request_id`` holds the latest non-None top-level ``request_id`` seen, or None. ``usage`` holds the latest
    non-None top-level ``usage`` seen, or None. ``seen`` is true after at least one choice event arrives.

    ``accept`` validates and appends one decoded SSE JSON event. It ignores usage-only events with
    ``choices == []``. For a single-choice event, it returns the new token IDs and their finite log-probability
    values in arrival order. It raises ``ValueError`` for malformed choices, events after a finish reason,
    non-integer token IDs, or log-probability entries that do not match the chunk's token IDs.
    ``response`` returns the assembled response dictionary for ``VLLMGenerateClient.parse``. It raises
    ``ValueError`` if no choice event arrived or no event carried a finish reason.
    Purpose: ``VLLMInferenceHandler`` makes one for each stream.
    """

    def __init__(self) -> None:
        self.output_ids: list[int] = []
        self.logprob_entries: list[dict[str, Any]] = []
        self.finish_reason: Any = None
        self.stop_reason: object = None
        self.request_id: Any = None
        self.usage: Any = None
        self.seen = False

    def accept(self, event: Mapping[str, Any]) -> tuple[list[int], list[float]]:
        """Validate one streamed vLLM event and return its new token IDs and log-probs."""
        request_id = event.get("request_id")
        if request_id is not None:
            self.request_id = request_id
        usage = event.get("usage")
        if usage is not None:
            self.usage = usage
        choices = event.get("choices")
        if not isinstance(choices, list):
            raise ValueError("vLLM stream event choices must be a list")
        if not choices:
            return [], []
        if len(choices) != 1 or not isinstance(choices[0], Mapping):
            raise ValueError("vLLM stream event must carry at most one choice")
        if self.finish_reason is not None:
            raise ValueError("vLLM stream event carried a choice after finish_reason")
        self.seen = True
        choice = choices[0]
        finish = choice.get("finish_reason")
        raw_ids = choice.get("token_ids")
        if raw_ids is None:
            if finish is not None:
                new_ids: list[int] = []
            else:
                raise ValueError("vLLM stream choice token_ids must be a list")
        elif not isinstance(raw_ids, list) or any(
            not isinstance(token, int) or isinstance(token, bool) for token in raw_ids
        ):
            raise ValueError("vLLM stream choice token_ids must be an integer list")
        else:
            new_ids = list(raw_ids)

        logprobs = choice.get("logprobs")
        if logprobs is None:
            entries: list[Any] = []
        elif isinstance(logprobs, Mapping):
            raw_entries = logprobs.get("content")
            if raw_entries is None:
                entries = []
            elif isinstance(raw_entries, list):
                entries = raw_entries
            else:
                raise ValueError("vLLM stream choice logprobs.content must be a list")
        else:
            raise ValueError("vLLM stream choice logprobs must be an object or null")
        if len(entries) != len(new_ids):
            raise ValueError("vLLM stream event lacks one log probability per sampled token")

        new_logprobs: list[float] = []
        copied_entries: list[dict[str, Any]] = []
        base_index = len(self.output_ids)
        for offset, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"vLLM logprob at index {base_index + offset} must be an object")
            new_logprobs.append(finite_log_prob(entry.get("logprob"), f"vLLM logprob at index {base_index + offset}"))
            copied_entries.append(dict(entry))

        self.output_ids.extend(new_ids)
        self.logprob_entries.extend(copied_entries)
        if finish is not None:
            self.finish_reason = finish
            self.stop_reason = choice.get("stop_reason")
        return new_ids, new_logprobs

    def response(self) -> dict[str, Any]:
        """Assemble the buffered-shape vLLM response from accumulated events."""
        if not self.seen:
            raise ValueError("vLLM stream completed without a generation event")
        if self.finish_reason is None:
            raise ValueError("vLLM stream ended without a finish reason")
        choice: dict[str, Any] = {
            "index": 0,
            "token_ids": list(self.output_ids),
            "logprobs": {"content": list(self.logprob_entries)},
            "finish_reason": self.finish_reason,
        }
        if self.stop_reason is not None:
            choice["stop_reason"] = self.stop_reason
        result: dict[str, Any] = {"choices": [choice]}
        if self.request_id is not None:
            result["request_id"] = self.request_id
        if self.usage is not None:
            result["usage"] = self.usage
        return result


def stop_strings(sampling: Mapping[str, Any]) -> tuple[str, ...]:
    """The nonempty stop strings for vLLM's decoded sample."""
    stop = sampling.get("stop")
    if isinstance(stop, str):
        return (stop,) if stop else ()
    return tuple(s for s in stop if isinstance(s, str) and s) if isinstance(stop, list) else ()


def first_stop(text: str, stops: tuple[str, ...], *, after: int = 0) -> tuple[int, str] | None:
    """First stop ending strictly after the protected text, breaking ties in request order.

    A match can start in the protected prefix if it finishes in newly eligible text.
    """
    matches = (
        (index + len(stop), stop) for stop in stops if (index := text.find(stop, max(0, after - len(stop) + 1))) >= 0
    )
    return min(matches, key=lambda pair: pair[0], default=None)


class StopBuffer:
    """Keep possible stop-string prefixes out of the stream until the completed response reconciles them.

    A future match can reach back at most the length of the longest stop minus one. After a match, the finish
    reason determines how much of the rest to show. The final parse can supply that suffix in either case.
    """

    def __init__(self, stops: tuple[str, ...]) -> None:
        self.stops = stops
        self.hold = max(map(len, stops), default=1) - 1
        self.pending = ""
        self.matched = False

    def feed(self, delta: str, *, eligible: bool = True) -> str:
        """Return the part of the decoded text safe to show immediately."""
        if not self.stops:
            return delta
        if self.matched:
            return ""
        text = self.pending + delta
        match = first_stop(text, self.stops, after=len(self.pending)) if eligible else None
        if match is not None:
            self.matched = True
            end, stop = match
            return text[: end - len(stop)]
        boundary = max(0, len(text) - self.hold)
        self.pending = text[boundary:]
        return text[:boundary]


def minimum_tokens(call: ChatCall) -> int:
    """vLLM starts checking for stop-string endings after this many sampled tokens."""
    value = call.sampling_params.get("min_tokens")
    return value if isinstance(value, int) and value > 0 else 0


@dataclass(frozen=True)
class StreamTokens:
    """One decode step. Text can lag behind the unmodified sample used for log probabilities."""

    visible: list[int]
    sampled: list[int]
    logprobs: list[float]
    eligible: bool


class VLLMInferenceHandler(TokenNativeChatHandler):
    """Serve OpenAI or Anthropic chat over vLLM, streaming its incremental output.

    Values: same configuration as ``TokenNativeChatHandler`` with ``VLLMGenerateClient`` as the default client.
    Purpose: stream incremental token deltas from ``/inference/v1/generate`` through ``IncrementalTokenDecoder``,
    ``ReasoningStreamSplitter``, and ``ChatStreamRelay``. When a request uses a tool parser, text and tool emission
    defer to ``reconcile`` through ``DeferredStreamingToolParser``. A stream failure or missing finish reason emits
    an SSE error frame, raises ``ValueError``, and records no response.
    """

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

    def reply_tokens(self, call: ChatCall, captured: CapturedGeneration) -> list[int]:
        """Drop terminal EOS for parser input. Inclusion applies only to explicit, non-EOS stop tokens."""
        tokens = captured.output_ids
        if call.tool_parser is None or captured.finish_reason != "stop" or not tokens:
            return tokens
        eos = getattr(self.decoding_tokenizer, "eos_token_id", None)
        stopped = tokens[-1] == captured.public_meta.get("stop_reason")
        if tokens[-1] == eos or (stopped and not call.sampling_params.get("include_stop_str_in_output")):
            return tokens[:-1]
        return tokens

    def decoded_reply(self, call: ChatCall, captured: CapturedGeneration) -> tuple[str, dict[str, Any]]:
        """vLLM returns the whole token that completed a stop string, including any characters after the match."""
        text, meta = super().decoded_reply(call, captured)
        stops = stop_strings(call.sampling_params)
        if stops and captured.finish_reason == "stop" and not isinstance(meta.get("stop_reason"), int):
            minimum = minimum_tokens(call)
            after = 0
            if minimum:
                if len(captured.output_ids) <= minimum:
                    return text, meta
                with self.decoding_lock:
                    prefix = self.decoding_tokenizer.decode(
                        captured.output_ids[:minimum], skip_special_tokens=call.tool_parser is None
                    )
                # A partially decoded UTF-8 character is not part of the protected text yet.
                after = len(complete_prefix(prefix))
            match = first_stop(text, stops, after=after)
            if match is not None:
                end, stop = match
                meta.setdefault("stop_reason", stop)
                if not call.sampling_params.get("include_stop_str_in_output"):
                    end -= len(stop)
                text = text[:end]
        return text, meta

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        self._validate_stream_path(path)
        call = await asyncio.to_thread(self._chat_call, path, payload)
        native_payload = self.client.payload(call.request, call.prompt_ids, call.sampling_params, stream=True)
        chat_id, message_id, created = stream_ids()
        # The OpenAI writer encodes the model's name when it is made, which can fail: make it before a stream is open.
        # The Anthropic writer encodes the name in its first frame, so that failure comes after the stream is open.
        writer = self._stream_writer(call, chat_id, message_id, created)
        upstream = await HttpInferenceHandler.inference_stream(
            self, artifact, self.client.generate_path, native_payload
        )
        parser = DeferredStreamingToolParser() if call.tool_parser is not None else None
        relay = ChatStreamRelay(writer, parser)

        async def chunks() -> AsyncIterator[bytes]:
            # ``stream`` is bound below, before the first chunk is pulled; the
            # relay records the completed response on it.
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
        """Forward vLLM's incremental token events as client frames, then record the exact sample."""
        capture = VLLMStreamCapture()
        self.load_tokenizers()
        decoder = IncrementalTokenDecoder(
            self.decoding_tokenizer, self.decoding_lock, skip_special_tokens=call.tool_parser is None
        )
        stops = StopBuffer(stop_strings(call.sampling_params))
        wants_logprobs = not call.anthropic and call.request.get("logprobs") is True
        path = ANTHROPIC_MESSAGES_PATH if call.anthropic else CHAT_COMPLETIONS_PATH

        minimum = minimum_tokens(call)

        def accept(event: Mapping[str, Any]) -> None:
            sampled, logprobs = capture.accept(event)
            end = len(capture.output_ids)
            start = end - len(sampled)
            if call.tool_parser is not None:
                # A separate finish event can still identify the last ID as EOS or a stop token.
                # Hold one token for final reconciliation, including while streaming reasoning.
                start, end = max(0, start - 1), max(0, end - 1)
            if start < minimum < end:
                accepted.append(StreamTokens(capture.output_ids[start:minimum], [], [], False))
                start = minimum
            accepted.append(StreamTokens(capture.output_ids[start:end], sampled, logprobs, end > minimum))

        def decode_step(step: StreamTokens) -> tuple[str, list[dict[str, Any]] | None]:
            delta = decoder.push(step.visible)
            decoded_logprobs = (
                self._openai_logprobs(step.sampled, step.logprobs) if wants_logprobs and step.sampled else None
            )
            return delta, decoded_logprobs

        def decode_steps(accepted: list[StreamTokens], decoded: list[tuple[str, list[dict[str, Any]] | None]]) -> None:
            """Add to ``decoded`` what ``decode_step`` gives for each of ``accepted``, in order. When one raises,
            ``decoded`` holds those before it."""
            decoded.extend(map(decode_step, accepted))

        def decode_steps_now(
            accepted: list[StreamTokens], decoded: list[tuple[str, list[dict[str, Any]] | None]]
        ) -> None:
            """As ``decode_steps`` without log probabilities, up to the first event that ``push_now`` refuses."""
            for step in accepted:
                delta = decoder.push_now(step.visible) if step.visible else ""
                if delta is None:
                    return
                decoded.append((delta, None))

        def assemble_response() -> tuple[str | None, dict[str, Any]]:
            captured = self.client.parse(capture.response())
            return captured.finish_reason, self._response_from_capture(call, captured, call.tool_parser)

        try:
            pre_opened = await asyncio.to_thread(self.reasoning_is_pre_opened, call.prompt_ids)
            reasoning = ReasoningStreamSplitter(enabled=self.SPLIT_REASONING, force_reasoning=pre_opened)
            for frame in relay.writer.start():
                yield frame
            # The events that arrived in one chunk are decoded together, and their frames leave in one chunk. A few
            # tokens cost less to decode than to hand to a thread and back, so they are decoded here while no other
            # thread holds the tokenizer. The event loop never waits for it: one call of a thread decodes what is
            # left, a chunk of more than ``MAX_INLINE_DECODE_TOKENS`` tokens, and the log probabilities.
            async for native_events in sse_json_event_batches(upstream.chunks):
                accepted: list[StreamTokens] = []
                decoded: list[tuple[str, list[dict[str, Any]] | None]] = []
                frames: list[bytes] = []
                try:
                    # An event that fails ends the chunk. The events before it are still decoded, and their frames
                    # still leave: the engine does not send them again.
                    try:
                        for event in native_events:
                            accept(event)
                    finally:
                        try:
                            token_count = sum(len(step.sampled) for step in accepted)
                            if not token_count or (not wants_logprobs and token_count <= MAX_INLINE_DECODE_TOKENS):
                                decode_steps_now(accepted, decoded)
                            if len(decoded) < len(accepted):
                                await asyncio.to_thread(decode_steps, accepted[len(decoded) :], decoded)
                        finally:
                            for step, (delta, decoded_logprobs) in zip(accepted, decoded, strict=False):
                                for kind, value in reasoning.feed(stops.feed(delta, eligible=step.eligible)):
                                    frames.extend(relay.piece(kind, value))
                                if decoded_logprobs is not None:
                                    frames.extend(relay.writer.logprobs(decoded_logprobs))
                except Exception:
                    if frames:
                        yield b"".join(frames)
                    raise
                if frames:
                    yield b"".join(frames)
            # A stop buffer may hold part of a reasoning tag. Reconcile the entire suffix after the final split.
            if not stops.stops and call.tool_parser is None:
                for kind, value in reasoning.finish():
                    for frame in relay.piece(kind, value):
                        yield frame

            engine_finish_reason, response = await asyncio.to_thread(assemble_response)
            provider_response, frames = self._finish_frames(
                call,
                relay,
                response,
                chat_id,
                message_id,
                created,
                engine_finish_reason=engine_finish_reason,
            )
            stream.record_response = provider_response
            for frame in frames:
                yield frame
        except UpstreamStatusError as exc:
            # Emit an explicit SSE error event after start(), then raise ValueError so the inference replica records
            # the failure message instead of letting UpstreamStatusError escape after HTTP 200 headers went out.
            yield stream_error_frame(path, str(exc))
            raise ValueError(str(exc)) from exc
        except (ValueError, aiohttp.ClientError, TimeoutError) as exc:
            message = "the engine's stream timed out" if isinstance(exc, TimeoutError) and not str(exc) else str(exc)
            yield stream_error_frame(path, message)
            raise
        finally:
            await upstream.close()


__all__ = [
    "VLLM_GENERATE_PATH",
    "DeferredStreamingToolParser",
    "IncrementalTokenDecoder",
    "VLLMGenerateClient",
    "VLLMInferenceHandler",
    "VLLMStreamCapture",
    "VLLMToolCallParser",
]
