"""SGLang's token-native ``/generate`` behind Reef's chat facades.

The shared OpenAI and Anthropic handling lives in :mod:`reef.inference.chat`.
This module shapes SGLang's request, reads the exact sample out of its
``meta_info`` (sampled ids beside log-probs), and relays SGLang's incremental
stream so clients see tokens as they are produced.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from typing import Any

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
    requests_logprobs,
    response_json_schema,
    stream_ids,
)
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
    StreamingToolParser,
    argument_text,
    sse_json_event_batches,
    stream_error_frame,
)
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from reef.inference.types import EngineAnswerError, InferenceArtifact, InferenceStream

SGLANG_GENERATE_PATH = "/generate"
#: ``meta_info`` entries that hold per-token tensors; a client never receives them.
PRIVATE_META_KEYS = frozenset({"input_token_logprobs", "output_token_logprobs"})


def output_tensors(
    meta: Mapping[str, Any], raw_ids: object = None, *, incremental: bool = False
) -> tuple[list[int], list[float]]:
    """Read sampled IDs and log probabilities. When SGLang sends both views of the IDs they must agree."""
    pairs = meta.get("output_token_logprobs")
    if not isinstance(pairs, list) or (
        not pairs and not incremental and normalize_finish_reason(meta.get("finish_reason")) != "abort"
    ):
        raise ValueError("SGLang response is missing non-empty meta_info.output_token_logprobs")
    output_ids: list[int] = []
    log_probs: list[float] = []
    for index, pair in enumerate(pairs):
        if (
            not isinstance(pair, Sequence)
            or isinstance(pair, (str, bytes))
            or len(pair) < 2
            or not isinstance(pair[1], int)
            or isinstance(pair[1], bool)
        ):
            raise ValueError(f"invalid SGLang output_token_logprobs entry at index {index}")
        log_probs.append(finite_log_prob(pair[0], f"SGLang output_token_logprobs entry {index}"))
        output_ids.append(pair[1])
    # List equality alone accepts True and 1.0 as the integer token ID 1.
    if raw_ids is not None and (
        not isinstance(raw_ids, list)
        or raw_ids != output_ids
        or any(not isinstance(token, int) or isinstance(token, bool) for token in raw_ids)
    ):
        raise ValueError("SGLang response has inconsistent output ids and log-probs")
    return output_ids, log_probs


class SGLangGenerateClient(NativeGenerateClient):
    """Request and response shapes of SGLang ``/generate``."""

    generate_path = SGLANG_GENERATE_PATH
    error_label = "SGLang /generate"

    def sampling_params(self, request: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
        """Translate provider sampling fields to SGLang ``/generate`` names.

        When neither the request nor ``defaults`` sets a token limit, sends ``"max_new_tokens": None`` (JSON
        ``null``): omitting the field lets SGLang's ``SamplingParams`` default cap the reply at 128 tokens,
        whereas ``null`` asks ``Scheduler.init_req_max_new_tokens`` for the rest of the context window.
        """
        sampling: dict[str, Any] = {"max_new_tokens": positive_max_tokens(request, defaults, "max_new_tokens")}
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
        ):
            if key in request:
                sampling[key] = request[key]
        if "seed" in request:
            sampling["sampling_seed"] = request["seed"]
        schema = response_json_schema(request)
        if schema is not None:
            sampling["json_schema"] = json.dumps(schema)
        for key, value in defaults.items():
            if key != "max_new_tokens":
                sampling.setdefault(key, value)
        extra = request.get("sglang_sampling_params")
        if extra is not None:
            if not isinstance(extra, Mapping):
                raise ValueError("sglang_sampling_params must be an object")
            sampling.update(extra)
        if request.get("tools") and request.get("tool_choice") != "none":
            # SGLang decodes before returning text, so keep the tool parser's special markers here.
            sampling["skip_special_tokens"] = False
        return sampling

    def payload(
        self,
        request: Mapping[str, Any],
        prompt_ids: list[int],
        sampling_params: Mapping[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        wants_logprobs = requests_logprobs(request)
        native_payload: dict[str, Any] = {
            "input_ids": prompt_ids,
            "sampling_params": dict(sampling_params),
            "return_logprob": wants_logprobs,
            "stream": stream,
        }
        top_logprobs = request.get("top_logprobs")
        if (
            wants_logprobs
            and isinstance(top_logprobs, int)
            and not isinstance(top_logprobs, bool)
            and top_logprobs >= 0
        ):
            native_payload["top_logprobs_num"] = top_logprobs
        for key in ("lora_path", "rid"):
            if key in request:
                native_payload[key] = request[key]
        return native_payload

    def parse(self, response: Mapping[str, Any]) -> CapturedGeneration:
        try:
            normalized = normalize_native_response(dict(response))
            meta = normalized["meta_info"]
            text = normalized.get("text")
            if not isinstance(text, str):
                raise ValueError("SGLang response is missing generated text")
            finish_reason = normalize_finish_reason(meta.get("finish_reason"))
            if meta.get("output_token_logprobs") is not None:
                output_ids, rollout_log_probs = output_tensors(meta, normalized.get("output_ids"))
                parsed_log_probs: list[float] | None = rollout_log_probs
            else:
                raw_ids = normalized.get("output_ids")
                if finish_reason == "abort" and not raw_ids:
                    output_ids = []
                else:
                    output_ids = integer_tokens(raw_ids, "SGLang output_ids")
                parsed_log_probs = None
            return CapturedGeneration(
                output_ids=output_ids,
                rollout_log_probs=parsed_log_probs,
                finish_reason=finish_reason,
                text=text,
                public_meta={key: value for key, value in meta.items() if key not in PRIVATE_META_KEYS},
            )
        except ValueError as error:
            raise EngineAnswerError(str(error)) from error

    def tool_parser(self, tools: list[dict[str, Any]], parser_name: str, tokenizer: Any) -> Any:
        """Load the parser shipped with the selected SGLang runtime."""
        from sglang.srt.entrypoints.openai.protocol import Tool
        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        return FunctionCallParser([Tool.model_validate(tool) for tool in tools], parser_name)


def normalize_native_response(response: dict[str, Any]) -> dict[str, Any]:
    """Check the response's ``meta_info`` and give the engine's weight version Reef's name.

    SGLang's ``meta_info`` carries the runtime load ID as ``weight_version``.
    The result's ``meta_info`` also carries it as ``runtime_load_id`` when the
    engine reports a non-empty one.
    """
    meta = response.get("meta_info")
    if not isinstance(meta, Mapping):
        raise ValueError("SGLang /generate response lacks meta_info")
    if not isinstance(meta.get("output_token_logprobs"), list) and not isinstance(response.get("output_ids"), list):
        raise ValueError("SGLang /generate response lacks sampled output tokens")
    normalized_meta = dict(meta)
    version = meta.get("weight_version")
    if isinstance(version, str) and version:
        normalized_meta["runtime_load_id"] = version
    response["meta_info"] = normalized_meta
    return response


COALESCED_SGLANG_DETECTORS = frozenset({"Qwen25Detector", "HermesDetector", "MistralDetector"})


def json_call_start_offset(detector: object, buffer: str) -> int | None:
    """Return the index of the active JSON tool-call object ``{`` in ``detector._buffer``, or ``None``."""
    bot_token = getattr(detector, "bot_token", "")
    separator = getattr(detector, "tool_call_separator", "")
    current_tool_id = getattr(detector, "current_tool_id", -1)
    start_index = -1
    if (
        isinstance(current_tool_id, int)
        and current_tool_id > 0
        and isinstance(separator, str)
        and separator
        and buffer.startswith(separator)
    ):
        after_sep = buffer[len(separator) :].lstrip()
        if after_sep.startswith("{"):
            start_index = len(buffer) - len(after_sep)
    if start_index < 0:
        if not isinstance(bot_token, str) or not bot_token:
            return None
        bot_pos = buffer.find(bot_token)
        if bot_pos < 0:
            return None
        after_bot = buffer[bot_pos + len(bot_token) :].lstrip()
        if not after_bot.startswith("{"):
            return None
        start_index = len(buffer) - len(after_bot)
    return start_index


def advance_json_brace_state(
    text: str, brace_depth: int, in_string: bool, escaped: bool
) -> tuple[int, bool, bool, int]:
    """Advance JSON string/brace state across ``text`` and return ``(..., min_depth_after_char)``."""
    min_depth = brace_depth
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
        if index == 0 or brace_depth < min_depth:
            min_depth = brace_depth
    return brace_depth, in_string, escaped, min_depth


class SGLangStreamingToolParser(StreamingToolParser):
    """Adapt one SGLang tool parser to the chat relay.

    ``parser`` is the native parser for one request. Its incremental method may be absent on buffered parsers.
    Each native delta supplies argument text and may omit its name or index. Use its position in the returned
    list when the index is absent.

    For SGLang's JSON ``BaseFormatDetector`` parsers (``Qwen25Detector``, ``HermesDetector``, ``MistralDetector``),
    ``parse_streaming_increment`` reparses the active call from the start of ``_buffer`` on every call. Once the
    native detector has announced the active call's tool name (``current_tool_name_sent``) and its JSON call object
    is at brace depth >= 2 (strictly inside nested argument values), incoming pieces cannot end the call or emit
    visible text, so holding them until waiting text reaches 1/16 of ``len(detector._buffer)`` keeps total work
    linear in argument length while keeping call start, tool name, call end, and visible text token-by-token.
    """

    def __init__(self, parser: Any) -> None:
        self.parser = parser
        detector = getattr(parser, "detector", None)
        self.coalesce_detector = detector if type(detector).__name__ in COALESCED_SGLANG_DETECTORS else None
        self.waiting: list[str] = []
        self.waiting_len = 0
        self.brace_depth = 0
        self.in_string = False
        self.escaped = False
        self.synced_buffer_len = -1
        self.synced_call_start = -1

    def sync_from_detector(self, detector: object) -> bool:
        buffer = getattr(detector, "_buffer", None)
        if not isinstance(buffer, str):
            self.synced_buffer_len = -1
            return False
        call_start = json_call_start_offset(detector, buffer)
        if call_start is None:
            self.synced_buffer_len = -1
            self.synced_call_start = -1
            self.brace_depth = 0
            self.in_string = False
            self.escaped = False
            return False
        if self.synced_call_start == call_start and 0 <= self.synced_buffer_len <= len(buffer):
            tail = buffer[self.synced_buffer_len :]
            if tail:
                self.brace_depth, self.in_string, self.escaped, _ = advance_json_brace_state(
                    tail, self.brace_depth, self.in_string, self.escaped
                )
            self.synced_buffer_len = len(buffer)
            return True
        self.brace_depth, self.in_string, self.escaped, _ = advance_json_brace_state(
            buffer[call_start:], 0, False, False
        )
        self.synced_call_start = call_start
        self.synced_buffer_len = len(buffer)
        return True

    @staticmethod
    def convert_parse_output(visible: str, deltas: Iterable[object]) -> tuple[str, list[StreamedToolCall]]:
        calls = []
        for position, delta in enumerate(deltas):
            index = getattr(delta, "tool_index", None)
            name = getattr(delta, "name", None)
            calls.append(
                StreamedToolCall(
                    position if index is None else int(index),
                    str(name) if name else None,
                    argument_text(getattr(delta, "parameters", "")),
                )
            )
        return visible, calls

    def parse_stream_chunk(self, text: str) -> tuple[str, list[StreamedToolCall]]:
        parse = getattr(self.parser, "parse_stream_chunk", None)
        if parse is None:
            return "", []
        detector = self.coalesce_detector
        if detector is None or not text:
            if self.waiting and not text:
                return "", []
            visible, deltas = parse(text)
            return self.convert_parse_output(visible, deltas)

        in_call = True if self.waiting else self.sync_from_detector(detector)
        name_sent = bool(getattr(detector, "current_tool_name_sent", False))
        if in_call and name_sent and self.brace_depth >= 2:
            next_depth, next_in_string, next_escaped, min_depth = advance_json_brace_state(
                text, self.brace_depth, self.in_string, self.escaped
            )
            if min_depth >= 2:
                self.brace_depth = next_depth
                self.in_string = next_in_string
                self.escaped = next_escaped
                self.waiting.append(text)
                self.waiting_len += len(text)
                held = len(getattr(detector, "_buffer", ""))
                if self.waiting_len * 16 < held:
                    return "", []
                payload = "".join(self.waiting)
                self.waiting.clear()
                self.waiting_len = 0
                visible, deltas = parse(payload)
                self.synced_buffer_len = len(getattr(detector, "_buffer", ""))
                return self.convert_parse_output(visible, deltas)

        if self.waiting:
            self.waiting.append(text)
            payload = "".join(self.waiting)
            self.waiting.clear()
            self.waiting_len = 0
        else:
            payload = text
        self.synced_buffer_len = -1
        visible, deltas = parse(payload)
        self.sync_from_detector(detector)
        return self.convert_parse_output(visible, deltas)


class NativeStreamCapture:
    """Accumulate the disjoint incremental events of one SGLang stream into its complete native response.

    ``text_fragments`` starts empty. Each event appends its nonempty text delta.
    Reading ``text`` joins the fragments. ``output_ids`` joins the events' output token IDs.
    ``meta`` holds each list field of ``_LIST_META_KEYS`` joined over the events in order, and the newest value of
    every other ``meta_info`` field. ``last_output_logprobs`` holds the newest event's raw pairs and
    ``last_output_tensors`` its validated IDs and log probabilities, or None when the event has no scored tokens.
    ``seen`` is whether an event arrived.

    ``accept`` adds one event and returns its text delta. It raises ``ValueError`` for an event without
    ``meta_info``, for an event lacking ``output_token_logprobs`` when ``require_logprobs`` is True (or lacking both
    ``output_ids`` and ``output_token_logprobs`` otherwise), for an event whose ``completion_tokens`` is not the
    running token count (a cumulative stream: Reef requires ``--incremental-streaming-output``), and for inconsistent
    IDs, types or text. ``response`` gives the native response that ``SGLangGenerateClient.parse`` reads. It raises
    ``ValueError`` before any event and when no event gave a finish reason, so a truncated stream gives no response.
    Purpose: ``SGLangInferenceHandler`` makes one for each stream.
    """

    _LIST_META_KEYS = (
        "output_token_logprobs",
        "output_top_logprobs",
        "output_token_ids_logprobs",
        "output_token_sampling_mask",
        "output_token_sampling_logprobs",
    )

    def __init__(self, *, require_logprobs: bool = False) -> None:
        self.require_logprobs = require_logprobs
        self.text_fragments: list[str] = []
        self.output_ids: list[int] = []
        self.meta: dict[str, Any] = {}
        self.last_output_logprobs: list[Any] = []
        self.last_output_tensors: tuple[list[int], list[float]] | None = None
        self.seen = False

    @property
    def text(self) -> str:
        """The text received so far."""
        return "".join(self.text_fragments)

    def accept(self, event: Mapping[str, Any]) -> str:
        meta = event.get("meta_info")
        if not isinstance(meta, Mapping):
            raise ValueError("SGLang stream event lacks meta_info")
        self.seen = True
        self.last_output_logprobs = []
        self.last_output_tensors = None
        total = meta.get("completion_tokens")
        pairs = meta.get("output_token_logprobs")
        raw_ids = event.get("output_ids")
        if isinstance(pairs, list):
            if (
                not isinstance(total, int)
                or isinstance(total, bool)
                or total != len(self.meta.get("output_token_logprobs", [])) + len(pairs)
            ):
                raise ValueError(
                    "Reef requires SGLang --incremental-streaming-output; received a cumulative or malformed event"
                )
            ids, log_probs = output_tensors(meta, raw_ids, incremental=True)
            self.output_ids.extend(ids)
            self.last_output_logprobs = list(pairs)
            self.last_output_tensors = (ids, log_probs) if ids else None
        elif not self.require_logprobs and isinstance(raw_ids, list):
            if any(not isinstance(token_id, int) or isinstance(token_id, bool) for token_id in raw_ids):
                raise ValueError("incremental SGLang stream event has invalid output ids")
            ids = list(raw_ids)
            if not isinstance(total, int) or isinstance(total, bool) or total != len(self.output_ids) + len(ids):
                raise ValueError(
                    "Reef requires SGLang --incremental-streaming-output; received a cumulative or malformed event"
                )
            self.output_ids.extend(ids)
        else:
            message = (
                "incremental SGLang stream event lacks output_token_logprobs"
                if self.require_logprobs
                else "incremental SGLang stream event lacks output_ids or output_token_logprobs"
            )
            raise ValueError(message)

        for key, value in meta.items():
            if key in self._LIST_META_KEYS and isinstance(value, list):
                accumulated = self.meta.setdefault(key, [])
                if not isinstance(accumulated, list):
                    raise ValueError(f"incremental SGLang metadata {key} changed type")
                accumulated.extend(value)
            else:
                self.meta[key] = value

        current_text = event.get("text")
        if current_text is None:
            return ""
        if not isinstance(current_text, str):
            raise ValueError("SGLang stream event text must be a string")
        if current_text:
            self.text_fragments.append(current_text)
        return current_text

    def response(self) -> dict[str, Any]:
        if not self.seen:
            raise ValueError("SGLang stream completed without a generation event")
        if self.meta.get("finish_reason") is None:
            raise ValueError("SGLang stream ended without a finish reason")
        answer: dict[str, Any] = {"text": self.text, "meta_info": dict(self.meta)}
        if self.output_ids or "output_token_logprobs" not in self.meta:
            answer["output_ids"] = list(self.output_ids)
        return answer


class SGLangInferenceHandler(TokenNativeChatHandler):
    """Serve OpenAI or Anthropic chat over SGLang, streaming its incremental output.

    It is a ``TokenNativeChatHandler`` whose default client is ``SGLangGenerateClient``, and it adds conditions to
    streams. A stream's ``stream_interval`` defaults to 1, every decode step, and keeps a value that the sampling
    parameters set. The handler reads the events with a ``NativeStreamCapture``. A stream without a finish reason
    emits an SSE error frame, raises ``ValueError``, and records no response.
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
            client=SGLangGenerateClient() if client is None else client,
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
        # Flush every available decode step. NativeStreamCapture requires
        # SGLang's disjoint incremental output mode.
        call.sampling_params.setdefault("stream_interval", 1)
        native_payload = self.client.payload(call.request, call.prompt_ids, call.sampling_params, stream=True)
        chat_id, message_id, created = stream_ids()
        # The OpenAI writer encodes the model's name when it is made, which can fail: make it before a stream is open.
        # The Anthropic writer encodes the name in its first frame, so that failure comes after the stream is open.
        writer = self._stream_writer(call, chat_id, message_id, created)
        upstream = await HttpInferenceHandler.inference_stream(self, artifact, SGLANG_GENERATE_PATH, native_payload)
        parser = SGLangStreamingToolParser(call.tool_parser) if call.tool_parser is not None else None
        relay = ChatStreamRelay(writer, parser)

        async def chunks() -> AsyncIterator[bytes]:
            # ``stream`` is bound below, before the first chunk is pulled; the
            # relay records the completed response on it.
            async for frame in self._relay_stream(stream, upstream, relay, call, chat_id, message_id, created):
                yield frame

        stream = InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            chunks=chunks(),
            close=upstream.close,
            record_response_pending=True,
        )
        return stream

    async def _relay_stream(
        self,
        stream: InferenceStream,
        upstream: InferenceStream,
        relay: ChatStreamRelay,
        call: ChatCall,
        chat_id: str,
        message_id: str,
        created: int,
    ) -> AsyncIterator[bytes]:
        """Forward SGLang's incremental events as client frames, then record the exact sample."""
        require_logprobs = requests_logprobs(call.request)
        capture = NativeStreamCapture(require_logprobs=require_logprobs)
        pre_opened = await asyncio.to_thread(self.reasoning_is_pre_opened, call.prompt_ids)
        reasoning = ReasoningStreamSplitter(enabled=self.SPLIT_REASONING, force_reasoning=pre_opened)
        wants_logprobs = not call.anthropic and call.request.get("logprobs") is True
        path = ANTHROPIC_MESSAGES_PATH if call.anthropic else CHAT_COMPLETIONS_PATH
        try:
            for frame in relay.writer.start():
                yield frame
            # The frames of the events that arrived in one chunk leave in one chunk: an engine that is ahead of
            # this relay costs one write for each chunk, not one for each token.
            async for native_events in sse_json_event_batches(upstream.chunks):
                frames: list[bytes] = []
                try:
                    for native_event in native_events:
                        delta = capture.accept(native_event)
                        for kind, value in reasoning.feed(delta):
                            frames.extend(relay.piece(kind, value))
                        if wants_logprobs and capture.last_output_tensors is not None:
                            token_ids, log_probs = capture.last_output_tensors
                            if self._token_logprob_cache_ready(token_ids):
                                decoded_logprobs = self._openai_logprobs(token_ids, log_probs)
                            else:
                                decoded_logprobs = await asyncio.to_thread(self._openai_logprobs, token_ids, log_probs)
                            frames.extend(relay.writer.logprobs(decoded_logprobs))
                except Exception:
                    # The client gets what the events before the failed one gave.
                    if frames:
                        yield b"".join(frames)
                    raise
                if frames:
                    yield b"".join(frames)
            for kind, value in reasoning.finish():
                for frame in relay.piece(kind, value):
                    yield frame

            captured = self.client.parse(capture.response())
            if require_logprobs and captured.rollout_log_probs is None:
                raise ValueError("SGLang stream completed without output token log probabilities")
            # Streaming parsers are stateful. Parse the complete sample with a
            # fresh instance for the canonical response that the record keeps.
            response = await asyncio.to_thread(self.build_stream_response, call, captured)
            provider_response, frames = self._finish_frames(
                call,
                relay,
                response,
                chat_id,
                message_id,
                created,
                engine_finish_reason=captured.finish_reason,
            )
            stream.record_response = provider_response
            for frame in frames:
                yield frame
        except UpstreamStatusError as exc:
            # Emit an explicit SSE error event after start(), then raise ValueError so the inference replica records
            # the failure message instead of letting UpstreamStatusError escape after HTTP 200 headers went out.
            yield stream_error_frame(path, str(exc))
            raise ValueError(str(exc)) from exc
        except ValueError as exc:
            yield stream_error_frame(path, str(exc))
            raise
        finally:
            await upstream.close()


__all__ = ["NativeStreamCapture", "SGLangGenerateClient", "SGLangInferenceHandler"]
