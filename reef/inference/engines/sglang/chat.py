"""SGLang's token-native ``/generate`` behind Reef's chat facades.

The shared OpenAI and Anthropic handling lives in :mod:`reef.inference.chat`.
This module shapes SGLang's request, reads the exact sample out of its
``meta_info`` (sampled ids beside log-probs), and relays SGLang's incremental
stream so clients see tokens as they are produced.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from reef.core.prompt_encoding import PromptIds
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
    response_json_schema,
)
from reef.inference.chat_streaming import (
    ChatStreamRelay,
    StreamedToolCall,
    StreamingToolParser,
    argument_text,
)
from reef.inference.engines.sglang.sampling import (
    check_sampling_params,
    check_stop_token_ids,
    check_top_logprobs,
    engine_request_id,
)
from reef.inference.native_stream import IncrementalChatHandler, NativeStreamDecoder
from reef.inference.types import EngineAnswerError, HandlerFaultError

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

        Raises ``ValueError`` for a value that SGLang cannot take (``check_sampling_params``), since one such call can
        stop the engine for every other call.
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
        check_sampling_params(sampling)
        if requests_logprobs(request):
            check_top_logprobs(request.get("top_logprobs"))
        return sampling

    def payload(
        self,
        request: Mapping[str, Any],
        prompt_ids: PromptIds,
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
        if wants_logprobs and top_logprobs is not None:
            native_payload["top_logprobs_num"] = top_logprobs
        if "lora_path" in request:
            native_payload["lora_path"] = request["lora_path"]
        if request.get("rid") is not None:
            native_payload["rid"] = engine_request_id(request["rid"])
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

        checked = [Tool.model_validate(tool) for tool in tools]
        try:
            return FunctionCallParser(checked, parser_name)
        except ValueError as exc:
            raise HandlerFaultError(f"SGLang has no tool-call parser {parser_name!r}: {exc}") from exc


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


class SGLangStreamDecoder(NativeStreamDecoder):
    """Capture disjoint text and token deltas for one SGLang request, with an incremental tool detector when needed."""

    def __init__(self, handler: TokenNativeChatHandler, call: ChatCall) -> None:
        super().__init__(handler, call)
        self.capture = NativeStreamCapture(require_logprobs=requests_logprobs(call.request))
        if call.tool_parser is not None:
            self.tool_parser = SGLangStreamingToolParser(call.tool_parser)

    async def decode_batch(
        self,
        events: list[dict[str, Any]],
        reasoning: ReasoningStreamSplitter,
        relay: ChatStreamRelay,
        frames: list[bytes],
    ) -> None:
        for event in events:
            delta = self.capture.accept(event)
            for kind, value in reasoning.feed(delta):
                frames.extend(relay.piece(kind, value))
            if self.wants_logprobs and self.capture.last_output_tensors is not None:
                token_ids, log_probs = self.capture.last_output_tensors
                if self.handler._token_logprob_cache_ready(token_ids):
                    decoded = self.handler._openai_logprobs(token_ids, log_probs)
                else:
                    decoded = await asyncio.to_thread(self.handler._openai_logprobs, token_ids, log_probs)
                frames.extend(relay.writer.logprobs(decoded))

    async def response(self) -> tuple[str, dict[str, Any]]:
        captured = self.handler.client.parse(self.capture.response())
        if self.capture.require_logprobs and captured.rollout_log_probs is None:
            raise ValueError("SGLang stream completed without output token log probabilities")
        # The streaming parser has consumed deltas. Parse the complete sample with a fresh instance.
        response = await asyncio.to_thread(self.handler.build_stream_response, self.call, captured)
        return captured.finish_reason, response


class SGLangInferenceHandler(IncrementalChatHandler):
    """Serve OpenAI or Anthropic chat over SGLang, streaming its incremental output.

    It is a ``TokenNativeChatHandler`` whose default client is ``SGLangGenerateClient``. It refuses stop tokens outside
    the model's vocabulary with ``ValueError``, and it adds conditions to streams. A stream's ``stream_interval`` defaults to 1, every decode step, and keeps a value that the sampling
    parameters set. The handler reads the events with a ``NativeStreamCapture``. A stream without a finish reason
    emits an SSE error frame, raises ``ValueError``, and records no response.
    """

    default_client = SGLangGenerateClient
    stream_decoder = SGLangStreamDecoder

    def checked_sampling_params(self, request: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
        sampling = super().checked_sampling_params(request, defaults)
        if sampling.get("stop_token_ids"):
            self.load_tokenizers()
            check_stop_token_ids(sampling, len(self._tokenizer))
        return sampling

    def stream_parameters(self, call: ChatCall) -> tuple[str, Mapping[str, Any]]:
        # Flush each decode step by default, keeping a caller's explicit interval.
        call.sampling_params.setdefault("stream_interval", 1)
        return SGLANG_GENERATE_PATH, call.sampling_params


__all__ = ["NativeStreamCapture", "SGLangGenerateClient", "SGLangInferenceHandler"]
