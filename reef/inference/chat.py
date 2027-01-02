"""OpenAI and Anthropic chat facades over an engine's token-native generate API.

Clients use either ``/v1/chat/completions`` or ``/v1/messages`` while Reef
normalizes the provider request, renders the prompt once, calls the selected
engine's native generate route, and answers with the provider response. The
response carries no training tensors: a training component renders a recorded
call with its own chat template and computes the log probabilities that it
needs with its own weights.

The engine-specific part is a :class:`NativeGenerateClient`: it shapes the
native request and parses the native response into a
:class:`CapturedGeneration`. Everything else here is shared by every engine.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import jinja2
import orjson

from reef.core.chat_requests import prompt_text_parts
from reef.core.control_tokens import ControlTokens
from reef.core.errors import UpstreamStatusError
from reef.core.prompt_encoding import PromptEncoder, prompt_encoder, shapes_only_text
from reef.core.reasoning import PROMPT_TAIL_TOKEN_COUNT, ClosingTagWarning, is_reasoning_pre_opened, split_reasoning
from reef.core.trajectory.rendering import normalize_messages_for_template
from reef.inference.anthropic import anthropic_request, anthropic_response
from reef.inference.chat_streaming import ChatStreamRelay, _AnthropicEventWriter, _OpenAIChunkWriter, _StreamWriter
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from reef.inference.training_capture import training_capture
from reef.inference.types import (
    REQUEST_SESSION_KEY,
    EngineAnswerError,
    HandlerFaultError,
    InferenceArtifact,
    InferenceStream,
    RequestRefusedError,
    parse_full_weight_name,
)
from reef.protocol.base import JsonValue, finite_float

logger = logging.getLogger(__name__)

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
ANTHROPIC_MESSAGES_PATH = "/v1/messages"
ANTHROPIC_COUNT_TOKENS_PATH = "/v1/messages/count_tokens"


@dataclass(frozen=True)
class CapturedGeneration:
    """One request's exact engine output.

    Values: ``output_ids`` holds the sampled token IDs. ``rollout_log_probs`` holds one finite log probability per
    sampled token, or None when the request did not ask for log probabilities or the engine did not return them.
    ``text`` is the engine's own decoding when it provides one; ``None`` makes
    the handler decode the ids with its tokenizer. ``public_meta`` is the
    engine metadata exposed to clients as ``choice["meta_info"]``; it must not
    carry tensors.
    Purpose: a ``NativeGenerateClient.parse`` or streaming capture returns it for ``TokenNativeChatHandler`` to build
    the provider response.
    """

    output_ids: list[int]
    rollout_log_probs: list[float] | None
    finish_reason: str
    text: str | None
    public_meta: dict[str, Any]

    def __post_init__(self) -> None:
        count = len(self.output_ids)
        if self.rollout_log_probs is not None and len(self.rollout_log_probs) != count:
            raise ValueError("captured response tensors have inconsistent lengths")
        if not count and self.finish_reason != "abort":
            raise ValueError("captured response has no sampled tokens")
        if self.finish_reason not in {"stop", "length", "abort"}:
            raise ValueError(f"captured finish reason must be stop, length or abort, got {self.finish_reason!r}")


def requests_logprobs(request: Mapping[str, Any]) -> bool:
    """Whether a chat ``request`` asks the engine for sampled token log probabilities.

    Returns True when ``logprobs`` is True, False when ``logprobs`` is False, and otherwise True only when
    ``top_logprobs`` is a positive integer (excluding booleans).
    """
    logprobs = request.get("logprobs")
    if logprobs is True:
        return True
    if logprobs is False:
        return False
    top_logprobs = request.get("top_logprobs")
    return isinstance(top_logprobs, int) and not isinstance(top_logprobs, bool) and top_logprobs > 0


def response_json_schema(request: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The JSON schema that ``request``'s ``response_format`` asks the engine to hold the reply to, or None.

    Returns None when the request sets no response format or asks for plain text. ``json_object`` asks for any object. Raises ``ValueError`` naming
    ``response_format`` for an unsupported or malformed format.
    """
    response_format = request.get("response_format")
    if response_format is None:
        return None
    if not isinstance(response_format, Mapping):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return None
    if kind == "json_object":
        return {"type": "object"}
    if kind != "json_schema":
        raise ValueError(f"response_format type {kind!r} is not supported; json_object and json_schema are")
    shape = response_format.get("json_schema")
    if not isinstance(shape, Mapping):
        raise ValueError("response_format.json_schema must be an object")
    schema = shape.get("schema")
    if not isinstance(schema, Mapping):
        raise ValueError("response_format.json_schema.schema must be an object")
    return schema


def engine_request_id(meta: Mapping[str, Any]) -> str | None:
    """The engine's ID of a request in its public metadata ``meta`` (``CapturedGeneration.public_meta``): SGLang's
    ``id`` or vLLM's ``request_id``, as a string; None when ``meta`` names neither."""
    value = meta.get("id") or meta.get("request_id")
    return None if value is None else str(value)


def encode_native_request(payload: Mapping[str, Any]) -> bytes:
    """``payload`` as JSON. Its own lists, which hold a prompt's token IDs, take a fifth of the time of ``json``.

    The rest keeps ``json``'s encoding, which also has a form for NaN and for an int above 64 bits, so that an
    engine sees and refuses such a sampling value."""
    fields = (
        json.dumps(name).encode()
        + b": "
        + (orjson.dumps(value) if type(value) is list else json.dumps(value).encode())
        for name, value in payload.items()
    )
    return b"{" + b", ".join(fields) + b"}"


class NativeGenerateClient(ABC):
    """One engine's token-native generate API: prompt ids in, exact sample out."""

    #: Route under the engine URL that accepts token ids and returns sampled ids.
    generate_path: str
    #: Label for upstream errors, naming the engine and route.
    error_label: str

    @abstractmethod
    def sampling_params(self, request: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
        """Translate provider sampling fields to the engine's names, applying ``defaults`` for omitted ones."""

    @abstractmethod
    def payload(
        self,
        request: Mapping[str, Any],
        prompt_ids: list[int],
        sampling_params: Mapping[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """The native request body for ``prompt_ids``, asking for the sampled tokens' log-probs only when the request
        asks for them."""

    @abstractmethod
    def parse(self, response: Mapping[str, Any]) -> CapturedGeneration:
        """Validate one buffered native response and read the exact sample out of it.

        Raise ``EngineAnswerError`` when the answer lacks the sample or another field that the handler
        reads from it. Raise no other ``ValueError`` for data that the engine supplied."""

    @abstractmethod
    def tool_parser(self, tools: list[dict[str, Any]], parser_name: str, tokenizer: Any) -> Any:
        """Build the engine's tool-call parser for one request's ``tools``.

        The parser exposes ``has_tool_call(text)`` and
        ``parse_non_stream(text) -> (remaining_text, calls)`` where each call
        has ``name`` and ``parameters``; one with ``parse_stream_chunk(delta)``
        also supports incremental streaming. ``tokenizer`` is the handler's,
        for parsers that need one.
        """


@dataclass(frozen=True)
class ChatCall:
    """One validated chat request, rendered and ready for the engine's generate route."""

    anthropic: bool
    payload: Mapping[str, Any]
    request: dict[str, Any]
    prompt_ids: list[int]
    sampling_params: dict[str, Any]
    tool_parser: Any


def stream_ids() -> tuple[str, str, int]:
    """The chat id, message id and timestamp one streamed response shares across its frames."""
    return f"chatcmpl-{uuid.uuid4().hex}", f"msg_{uuid.uuid4().hex}", int(time.time())


def template_kwargs_of(value: Any, label: str) -> dict[str, Any]:
    """Validate chat template arguments: an object without ``tools``, which the top-level tools field owns."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    if "tools" in value:
        raise ValueError(f"{label}.tools is reserved; use the top-level tools field")
    return dict(value)


#: The sampling fields that a scenario may set for the token-native chat handler (RFC #1097). OpenAI chat and
#: Anthropic messages requests both carry them, so a scenario's value applies alike to either protocol.
SERVING_SAMPLING_FIELDS = ("temperature", "top_p", "top_k")


@contextmanager
def preparing_request() -> Iterator[None]:
    """Code that reads the body of a call: a ``ValueError`` in it is a ``RequestRefusedError``, except a
    ``HandlerFaultError``."""
    try:
        yield
    except HandlerFaultError:
        raise
    except ValueError as exc:
        raise RequestRefusedError(str(exc)) from exc


class TokenNativeChatHandler(HttpInferenceHandler):
    """Serve OpenAI or Anthropic chat over an engine's token-native generate API.

    Subclasses supply the :class:`NativeGenerateClient` for their engine and
    may override :meth:`inference_stream` with an incremental relay. The
    default streams the buffered result as one burst of protocol frames, so
    clients that requested a stream still receive a valid one.
    """

    #: A harness that parses raw thinking tags itself opts out by overriding
    #: this class attribute with False, which keeps the tags in the content.
    SPLIT_REASONING = True
    # Set when the chat template pre-opens ``<think>``: the sample then
    # carries only the closing tag, so a sample with no ``</think>`` is
    # reasoning that ran out of tokens, not an answer. Read from the end of
    # each request's rendered prompt; ``force_reasoning`` in the handler
    # config pins it either way.
    force_reasoning: bool | None = None

    @classmethod
    def from_config(
        cls, upstream_url: str, *, model_path: str, timeout_s: float, **config: Any
    ) -> TokenNativeChatHandler:
        """Construct the tokenizer-aware handler selected by deployment configuration."""
        return cls(upstream_url, model_path=model_path, timeout_s=timeout_s, **config)

    def __init__(
        self,
        upstream_url: str,
        *,
        client: NativeGenerateClient,
        model_path: str,
        timeout_s: float = 300.0,
        tokenizer: Any = None,
        tool_call_parser: str | None = None,
        sampling_defaults: Mapping[str, Any] | None = None,
        force_reasoning: bool | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        request_headers: UpstreamRequestHeaders | None = None,
    ) -> None:
        super().__init__(
            upstream_url,
            request_headers=request_headers,
            timeout_s=timeout_s,
            error_label=client.error_label,
            native_apis=("openai", "anthropic"),
        )
        # A handler without a model answers its serving fields; it tokenizes nothing (``load_tokenizers``).
        self._client = client
        self._model_path = model_path
        self._tokenizer = tokenizer
        # Guards the load of the tokenizers and the calls of the one that renders prompts (apply_chat_template
        # mutates backend truncation/padding state before encoding, which is not thread-safe on Rust tokenizers).
        self.tokenizer_lock = threading.Lock()
        # A second tokenizer with a lock of its own, so that a long prompt render does not stop the live streams.
        # Nothing changes its state after the load, so the prompt encoder shares its backend without a lock.
        # A supplied tokenizer does both under one lock: not every tokenizer can be copied, and a copy can lose state
        # that changes the IDs, such as how added tokens match.
        self.decoding_tokenizer = tokenizer
        self.decoding_lock = threading.Lock() if tokenizer is None else self.tokenizer_lock
        self.prompt_encoder: PromptEncoder | None = None
        # The control tokens of the tokenizer that renders prompts; None before the first render.
        self.control_tokens: ControlTokens | None = None
        self._tool_call_parser = tool_call_parser.strip() if tool_call_parser else None
        # Sampling values applied when the client omits a parameter. Native
        # generate routes have engine defaults (temperature 1.0), NOT the
        # model generation_config the chat endpoint would use — a deployment
        # that reproduces a reference run pins its effective temperature
        # here (e.g. OpenClaw-RL: 0.6/0.95/20).
        self._sampling_defaults = dict(sampling_defaults or {})
        # A default that the engine cannot take would refuse each request that omits the field.
        client.sampling_params({}, self._sampling_defaults)
        # None = read the end of each rendered prompt.
        self.force_reasoning = force_reasoning
        # Chat template arguments for a request that omits them, for example
        # {"enable_thinking": false}. A request's own chat_template_kwargs win key by key.
        self._chat_template_kwargs = template_kwargs_of(chat_template_kwargs, "chat_template_kwargs")
        self.closing_tag_warning = ClosingTagWarning()
        self._token_text_cache: dict[int, tuple[str, list[int]]] = {}

    @property
    def client(self) -> NativeGenerateClient:
        return self._client

    @property
    def model_path(self) -> str:
        return self._model_path

    def serving_config(self, override: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        """The sampling fields ``temperature``, ``top_p`` and ``top_k``, the ones that both chat protocols carry:
        the override's value of each, else the handler's ``sampling_defaults`` value.

        ``temperature`` is a number of at least 0, ``top_p`` a number in (0, 1], and ``top_k`` -1 (no limit) or a
        positive integer. ``ValueError`` for another field or value, and for a value that the engine refuses in a
        request (``NativeGenerateClient.sampling_params``)."""
        unknown = sorted(set(override) - set(SERVING_SAMPLING_FIELDS))
        if unknown:
            raise ValueError(
                f"unknown serving fields {unknown}: the chat handler takes {list(SERVING_SAMPLING_FIELDS)}"
            )
        for name, value in override.items():
            number = value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
            if name == "temperature" and not (number is not None and number >= 0):
                raise ValueError("serving field temperature must be a number of at least 0")
            if name == "top_p" and not (number is not None and 0 < number <= 1):
                raise ValueError("serving field top_p must be a number in (0, 1]")
            if name == "top_k" and not (isinstance(number, int) and (number == -1 or number > 0)):
                raise ValueError("serving field top_k must be -1 or a positive integer")
        effective = {
            name: override.get(name, self._sampling_defaults.get(name))
            for name in SERVING_SAMPLING_FIELDS
            if name in override or name in self._sampling_defaults
        }
        # A request without sampling fields of its own sends these values.
        self._client.sampling_params(effective, self._sampling_defaults)
        return effective

    def request_payload(
        self, payload: Mapping[str, Any], *, serving_config: Mapping[str, JsonValue]
    ) -> dict[str, Any]:
        """``payload`` with each sampling field of ``serving_config`` that the client did not set: the scenario's
        value is a default, as ``sampling_defaults`` is."""
        body = dict(payload)
        for name in SERVING_SAMPLING_FIELDS:
            if name in serving_config and body.get(name) is None:
                body[name] = serving_config[name]
        return body

    def post_arguments(self, artifact: InferenceArtifact | None, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Forward ``REQUEST_SESSION_KEY`` to token-native engines for session-aware routing."""
        arguments = super().post_arguments(artifact, path, payload)
        arguments.pop("json")
        arguments["data"] = encode_native_request(payload)
        arguments["headers"] = {"Content-Type": "application/json", **arguments["headers"]}
        session_key = REQUEST_SESSION_KEY.get()
        if session_key:
            headers = dict(arguments["headers"])
            # SGLang's manual and consistent hashing policies read only X-SMG-Routing-Key.
            # An explicit routing key from the deployment wins, in any HTTP header case.
            configured = {name.lower() for name in headers}
            for name in ("x-session-id", "x-reef-session-key", "x-smg-routing-key"):
                if name not in configured:
                    headers[name] = session_key
            arguments["headers"] = headers
        return arguments

    def address_model(self, payload: Mapping[str, Any], model_name: str) -> dict[str, Any]:
        """The engine serves the base model under its path and each adapter under its own name, which a native
        request names in ``lora_path``."""
        pinned = parse_full_weight_name(model_name)
        if pinned is not None:
            model_name = self.model_path
        addressed = {key: value for key, value in payload.items() if key != "lora_path"}
        if model_name == self.model_path:
            return {**addressed, "model": model_name}
        return {**addressed, "model": model_name, "lora_path": model_name}

    # -- Buffered requests ------------------------------------------------------

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path == ANTHROPIC_COUNT_TOKENS_PATH:
            return await asyncio.to_thread(self._anthropic_count_tokens, artifact, payload)
        if path not in {CHAT_COMPLETIONS_PATH, ANTHROPIC_MESSAGES_PATH}:
            raise RequestRefusedError(
                "chat training inference supports only "
                f"{CHAT_COMPLETIONS_PATH}, {ANTHROPIC_MESSAGES_PATH}, and {ANTHROPIC_COUNT_TOKENS_PATH}"
            )
        call = await asyncio.to_thread(self._chat_call, path, payload)
        response, provider_response = await self._complete(artifact, call)
        return provider_response if call.anthropic else response

    async def _complete(self, artifact: InferenceArtifact, call: ChatCall) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one buffered generation; return the OpenAI-shaped response and the provider-shaped one."""
        native = await super().inference(
            artifact,
            self._client.generate_path,
            self._client.payload(call.request, call.prompt_ids, call.sampling_params, stream=False),
        )
        try:
            captured = self._client.parse(native)
            if requests_logprobs(call.request) and captured.rollout_log_probs is None:
                raise EngineAnswerError("response lacks log probabilities")
            response = await asyncio.to_thread(self._response_from_capture, call, captured, call.tool_parser)
            if not call.anthropic:
                return response, response
            return response, anthropic_response(call.payload, response)
        except EngineAnswerError as exc:
            # The engine answered without a usable sample or another field that the handler reads: its
            # failure, which a 400 would lay on the caller's request.
            raise UpstreamStatusError(
                f"the engine's answer is not usable: {exc}", status=502, is_unusable_answer=True
            ) from exc

    def build_stream_response(self, call: ChatCall, captured: CapturedGeneration) -> dict[str, Any]:
        """Parse the completed stream sample with a fresh tool parser; run off the event loop."""
        return self._response_from_capture(call, captured, self._configured_tool_parser(call.request))

    def call_sampling_params(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """The engine's sampling parameters for the normalized ``request``. ``ValueError`` for one that it cannot take,
        and its subclass ``HandlerFaultError`` for one that it could take without the handler's defaults."""
        try:
            return self.checked_sampling_params(request, self._sampling_defaults)
        except ValueError as exc:
            # A request that is wrong by itself raises its own error here.
            self.checked_sampling_params(request, {})
            raise HandlerFaultError(f"the deployment's sampling defaults are not valid: {exc}") from exc

    def checked_sampling_params(self, request: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
        """``call_sampling_params`` for any ``defaults``, with ``ValueError`` whatever is wrong. A subclass adds the
        checks that need its engine or model."""
        return self._client.sampling_params(request, defaults)

    @preparing_request()
    def _chat_call(self, path: str, payload: dict[str, Any]) -> ChatCall:
        """Normalize the provider request and render the prompt once for either endpoint."""
        anthropic = path == ANTHROPIC_MESSAGES_PATH
        request = (
            anthropic_request(payload)
            if anthropic
            else {key: value for key, value in payload.items() if value is not None}
        )
        if request.get("n", 1) != 1:
            raise ValueError("token-native chat requires n=1")
        refused_choice = refused_tool_choice(request)
        if refused_choice is not None:
            raise ValueError(refused_choice)
        return ChatCall(
            anthropic=anthropic,
            payload=payload,
            request=request,
            prompt_ids=self._render_prompt(request),
            sampling_params=self.call_sampling_params(request),
            tool_parser=self._configured_tool_parser(request),
        )

    def decoded_reply(self, call: ChatCall, captured: CapturedGeneration) -> tuple[str, dict[str, Any]]:
        """The text for the parser and public metadata. Keep the sample intact for token IDs and log probabilities."""
        meta = dict(captured.public_meta)
        if captured.text is not None:
            return captured.text, meta
        self.load_tokenizers()
        tokenizer = self.decoding_tokenizer
        with self.decoding_lock:
            tokens = self.reply_tokens(call, captured)
            text = tokenizer.decode(tokens, skip_special_tokens=call.tool_parser is None)
        return text, meta

    def reply_tokens(self, call: ChatCall, captured: CapturedGeneration) -> list[int]:
        """Sampled tokens for local decoding. An engine can omit terminal tokens from the text only."""
        return captured.output_ids

    def _response_from_capture(self, call: ChatCall, captured: CapturedGeneration, tool_parser: Any) -> dict[str, Any]:
        """The OpenAI-shaped response of one exact sample."""
        text, meta = self.decoded_reply(call, captured)
        pre_opened = self.reasoning_is_pre_opened(call.prompt_ids)
        message, parsed_tool_calls = self._assistant_message(text, tool_parser, force_reasoning=pre_opened)
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        if self.SPLIT_REASONING:
            self.closing_tag_warning.check(
                text, pre_opened=pre_opened, request_id=engine_request_id(captured.public_meta) or response_id
            )
        # ``tool_calls`` replaces ``stop`` only: a tool parser also reads a call that the token limit cut short,
        # and the client must see ``length`` for that reply instead of running half of a call. As the serving
        # engines do (SGLang's ``serving_chat``, vLLM's ``resolve_finish_reason``), an engine abort keeps its own
        # reason too, so tool parsing does not hide it from the service's abort check.
        if parsed_tool_calls and captured.finish_reason == "stop":
            finish_reason = "tool_calls"
        else:
            finish_reason = captured.finish_reason
        choice: dict[str, Any] = {
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
            "meta_info": meta,
        }
        if call.request.get("logprobs") is True:
            if captured.rollout_log_probs is None:
                raise UpstreamStatusError(
                    "the engine's answer is not usable: response lacks log probabilities",
                    status=502,
                    is_unusable_answer=True,
                )
            choice["logprobs"] = {"content": self._openai_logprobs(captured.output_ids, captured.rollout_log_probs)}
        # vLLM's ``return_token_ids`` extension: the rendered prompt's ids and the sampled ids, as the client asked.
        return_token_ids = call.request.get("return_token_ids") is True
        if return_token_ids:
            choice["token_ids"] = list(captured.output_ids)
        response: dict[str, Any] = {
            "id": response_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(call.request.get("model", self._model_path)),
            "choices": [choice],
            "usage": {
                "prompt_tokens": len(call.prompt_ids),
                "completion_tokens": len(captured.output_ids),
                "total_tokens": len(call.prompt_ids) + len(captured.output_ids),
            },
        }
        if return_token_ids:
            response["prompt_token_ids"] = list(call.prompt_ids)
        return {**response, **training_capture(call.prompt_ids, captured.output_ids)}

    # -- Streaming --------------------------------------------------------------

    @preparing_request()
    def _validate_stream_path(self, path: str) -> None:
        if path == ANTHROPIC_COUNT_TOKENS_PATH:
            raise ValueError("Anthropic count_tokens does not support streaming")
        if path not in {CHAT_COMPLETIONS_PATH, ANTHROPIC_MESSAGES_PATH}:
            raise ValueError(
                "chat training inference supports streaming only for "
                f"{CHAT_COMPLETIONS_PATH} and {ANTHROPIC_MESSAGES_PATH}"
            )

    def _stream_writer(self, call: ChatCall, chat_id: str, message_id: str, created: int) -> _StreamWriter:
        if call.anthropic:
            return _AnthropicEventWriter(
                message_id,
                model=str(call.payload.get("model", self._model_path)),
                input_tokens=len(call.prompt_ids),
            )
        options = call.request.get("stream_options")
        return _OpenAIChunkWriter(
            chat_id,
            model=str(call.request.get("model", self._model_path)),
            created=created,
            include_usage=isinstance(options, Mapping) and options.get("include_usage") is True,
        )

    def _finish_frames(
        self,
        call: ChatCall,
        relay: ChatStreamRelay,
        response: dict[str, Any],
        chat_id: str,
        message_id: str,
        created: int,
        *,
        engine_finish_reason: str | None = None,
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Reconcile the canonical response with what streamed; return the record and closing frames.

        A reconcile failure is logged as a warning that names the stream's ``chat_id`` and the engine's request ID,
        then raised: the stream ends without its terminal event."""
        response["id"] = chat_id
        response["created"] = created
        choice = response["choices"][0]
        try:
            # A reply the engine cut inside its output may have announced a tool call its whole-text parse
            # keeps no closed call for, even after an earlier closed call rewrote the public finish_reason
            # to ``tool_calls``. Prefer the engine's original finish reason when deciding whether that is an error.
            frames = relay.reconcile(
                choice["message"],
                finish_reason=engine_finish_reason or choice.get("finish_reason") or "stop",
            )
        except ValueError as exc:
            logger.warning(
                "the stream %s (engine request %s) does not reconcile with its completed response: %s",
                chat_id,
                engine_request_id(response["choices"][0]["meta_info"]),
                exc,
            )
            raise
        output_tokens = response["usage"]["completion_tokens"]
        if call.anthropic:
            try:
                provider_response = anthropic_response(call.payload, response)
            except EngineAnswerError as exc:
                raise UpstreamStatusError(
                    f"the engine's answer is not usable: {exc}", status=502, is_unusable_answer=True
                ) from exc
            provider_response["id"] = message_id
        else:
            provider_response = response
        frames.extend(relay.writer.finish(provider_response, output_tokens=output_tokens))
        return provider_response, frames

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        """Stream the buffered result as one burst of protocol frames.

        The engine is asked for a buffered generation, so the exact sample is
        recorded atomically; the client receives the whole turn at once but
        in the stream format it asked for.
        """
        self._validate_stream_path(path)
        call = await asyncio.to_thread(self._chat_call, path, payload)
        response, _ = await self._complete(artifact, call)
        chat_id, message_id, created = stream_ids()
        relay = ChatStreamRelay(self._stream_writer(call, chat_id, message_id, created), None)
        frames = list(relay.writer.start())
        if not call.anthropic and call.request.get("logprobs") is True:
            logprobs = response["choices"][0].get("logprobs")
            if isinstance(logprobs, Mapping):
                frames.extend(relay.writer.logprobs(list(logprobs["content"])))
        provider_response, closing = self._finish_frames(call, relay, response, chat_id, message_id, created)
        frames.extend(closing)

        async def chunks() -> AsyncIterator[bytes]:
            for frame in frames:
                yield frame

        return InferenceStream(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            chunks=chunks(),
            record_response=provider_response,
        )

    # -- Anthropic Messages -----------------------------------------------------

    @preparing_request()
    def _anthropic_count_tokens(self, artifact: InferenceArtifact, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Count the exact templated input."""
        request = anthropic_request({**payload, "max_tokens": 1})
        return {"input_tokens": len(self._render_prompt(request))}

    # -- Prompt rendering and tool parsing -------------------------------------

    def load_tokenizers(self) -> None:
        """Load the two tokenizers of the model and make the prompt encoder at the first call. A handler with a
        supplied tokenizer loads nothing and has no prompt encoder. After this call, ``_tokenizer`` renders prompts
        under ``tokenizer_lock`` and a tool parser gets it, and ``decoding_tokenizer`` decodes under
        ``decoding_lock``. Raise ``HandlerFaultError`` when the handler has no model, or one that does not load."""
        if self.decoding_tokenizer is not None:
            return
        with self.tokenizer_lock:
            if self.decoding_tokenizer is not None:
                return
            if not self._model_path:
                raise HandlerFaultError("token-native chat needs a model_path or a tokenizer to render a request")
            from transformers import AutoTokenizer

            try:
                tokenizer = AutoTokenizer.from_pretrained(self._model_path, trust_remote_code=True)
                # A second load costs less than a copy, and gives the state that the first load gave.
                decoding_tokenizer = AutoTokenizer.from_pretrained(self._model_path, trust_remote_code=True)
            except ValueError as exc:
                raise HandlerFaultError(f"the tokenizer of {self._model_path} does not load: {exc}") from exc
            self.prompt_encoder = prompt_encoder(decoding_tokenizer)
            self._tokenizer = tokenizer
            # Set last: the check without the lock reads it.
            self.decoding_tokenizer = decoding_tokenizer

    def lacks_chat_template(self, render_kwargs: Mapping[str, Any], error: ValueError) -> bool:
        """Whether ``error``, which rendering a prompt with ``render_kwargs`` raised, says that the tokenizer has no
        template to render with. The lookup of ``transformers`` then fails with the same text. A tokenizer that
        renders without a template may fail in this lookup too, but with another text than its own errors."""
        try:
            self._tokenizer.get_chat_template(render_kwargs.get("chat_template"), render_kwargs.get("tools"))
        except ValueError as missing:
            return str(missing) == str(error)
        except AttributeError:
            return False  # A tokenizer that is not one of ``transformers``.
        return False

    def _render_prompt(self, payload: Mapping[str, Any]) -> list[int]:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("chat training requests require a non-empty messages list")
        template_kwargs = template_kwargs_of(payload.get("chat_template_kwargs"), "chat_template_kwargs")
        template_messages = self._template_messages(messages)
        tools = self._request_tools(payload)
        render_kwargs = {**self._chat_template_kwargs, **template_kwargs}
        if payload.get("reasoning_effort") == "none" and "enable_thinking" not in template_kwargs:
            # Messages thinking disabled and Chat Completions/Responses reasoning effort none turn thinking off
            # for a hybrid reasoning template that does not open an empty think block itself.
            render_kwargs["enable_thinking"] = False
        if tools is not None and payload.get("tool_choice") != "none":
            render_kwargs["tools"] = tools
        self.load_tokenizers()
        tokenizer = self._tokenizer
        encoder = self.prompt_encoder
        if encoder is not None and not shapes_only_text(tokenizer.apply_chat_template, render_kwargs):
            encoder = None
        render_kwargs["add_generation_prompt"] = True
        with self.tokenizer_lock:
            if self.control_tokens is None:
                self.control_tokens = ControlTokens(tokenizer)
            control_tokens = self.control_tokens
            try:
                if encoder is None:
                    rendered: object = control_tokens.full_encode(
                        tokenizer.apply_chat_template, template_messages, render_kwargs
                    )
                else:
                    text_messages, text_kwargs = control_tokens.as_text(template_messages, render_kwargs)
                    text = tokenizer.apply_chat_template(text_messages, tokenize=False, **text_kwargs)
            except jinja2.TemplateSyntaxError:
                raise  # The deployed template is broken, which no change of the messages repairs.
            except jinja2.TemplateError as exc:
                # A template that refuses the messages raises, as the transformers one does: the caller's messages are
                # the fault, so the reason of the template goes to the caller as a 400.
                raise ValueError(f"the model's chat template refuses these messages: {exc}") from exc
            except ValueError as exc:
                if self.lacks_chat_template(render_kwargs, exc):
                    raise HandlerFaultError(f"the model has no chat template for a request: {exc}") from exc
                raise
        if encoder is not None:
            # The encoder gives a list of ints, so the checks below, which read each ID of a long prompt, are not needed.
            prompt_ids = encoder.encode(text)
            if not prompt_ids:
                raise HandlerFaultError("chat template input_ids must be a non-empty integer list")
            return prompt_ids
        if isinstance(rendered, Mapping):
            rendered = rendered.get("input_ids")
        if hasattr(rendered, "tolist"):
            rendered = rendered.tolist()
        if isinstance(rendered, list) and rendered and isinstance(rendered[0], list):
            if len(rendered) != 1:
                raise HandlerFaultError("chat template unexpectedly returned a batched token tensor")
            rendered = rendered[0]
        try:
            return integer_tokens(rendered, "chat template input_ids")
        except ValueError as exc:
            raise HandlerFaultError(str(exc)) from exc

    def _configured_tool_parser(self, request: Mapping[str, Any]) -> Any:
        tools = self._request_tools(request)
        if tools is None or request.get("tool_choice") == "none":
            return None
        if not self._tool_call_parser:
            raise HandlerFaultError(
                "tool calls require inference_handler_config.tool_call_parser to match the engine's configuration"
            )
        self.load_tokenizers()
        return self._client.tool_parser(tools, self._tool_call_parser, self._tokenizer)

    @staticmethod
    def _request_tools(request: Mapping[str, Any]) -> list[dict[str, Any]] | None:
        tools = request.get("tools")
        if tools is None:
            return None
        if not isinstance(tools, list) or not tools or any(not isinstance(tool, Mapping) for tool in tools):
            raise ValueError("tools must be a non-empty list of objects")
        return [dict(tool) for tool in tools]

    @staticmethod
    def _template_messages(messages: list[Any]) -> list[dict[str, Any]]:
        """The request's messages as the chat template takes them: ``content`` of text parts as one string, and
        tool-call arguments as objects. ``ValueError``: a message is not an object with a string role, or its
        content holds anything but text."""
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, Mapping) or not isinstance(message.get("role"), str):
                raise ValueError("each message must be an object with a string role")
            entry = dict(message)
            if "content" in entry:
                entry["content"] = text_only_content(entry["content"])
            tool_calls = entry.get("tool_calls")
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    if not isinstance(call, Mapping) or not isinstance(call.get("function"), Mapping):
                        raise ValueError("assistant tool_calls must contain function objects")
            elif tool_calls:
                raise ValueError("assistant tool_calls must contain function objects")
            normalized.append(entry)
        return normalize_messages_for_template(normalized, strict_arguments=True)

    def reasoning_is_pre_opened(self, prompt_ids: list[int]) -> bool:
        """Whether the reply to the rendered prompt ``prompt_ids`` starts in reasoning.

        ``force_reasoning`` decides when the handler config sets it. Otherwise
        the result is ``is_reasoning_pre_opened`` of the prompt's last
        ``PROMPT_TAIL_TOKEN_COUNT`` tokens: true when the prompt ends with an
        open ``<think>``, as Qwen3.5, Kimi-K2.5, GLM-4.7 and MiniMax-M2 render
        it by default. The sample then carries only the closing tag, so a
        sample without one is cut reasoning. A template that closes the tag
        (``enable_thinking: false``) or opens none (Qwen3, GLM-4.5) starts the
        reply in its answer. The check reads the request's own prompt, so it
        follows its ``chat_template_kwargs``, tools and messages. This handler
        renders no assistant prefill, so the tail decides alone.
        """
        if self.force_reasoning is not None:
            return self.force_reasoning
        self.load_tokenizers()
        tokenizer = self.decoding_tokenizer
        with self.decoding_lock:
            tail = tokenizer.decode(prompt_ids[-PROMPT_TAIL_TOKEN_COUNT:], skip_special_tokens=False)
        return is_reasoning_pre_opened(tail)

    @classmethod
    def _assistant_message(
        cls,
        text: str,
        tool_parser: Any,
        *,
        force_reasoning: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        # The rule of ``split_reasoning``, which the live stream follows too.
        reasoning = ""
        if cls.SPLIT_REASONING:
            reasoning, text = split_reasoning(text, pre_opened=force_reasoning)
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_parser is None or not tool_parser.has_tool_call(text):
            return message, False
        try:
            remaining_text, parsed = tool_parser.parse_non_stream(text)
        except Exception as exc:
            raise ValueError("tool-call parser could not parse the sampled output") from exc
        if not parsed:
            return message, False
        tool_calls = []
        for call in parsed:
            arguments = call.parameters
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": call.name, "arguments": arguments},
                }
            )
        message["content"] = remaining_text or None
        message["tool_calls"] = tool_calls
        return message, True

    def _token_logprob_cache_ready(self, token_ids: list[int]) -> bool:
        return all(token_id in self._token_text_cache for token_id in token_ids)

    def _openai_logprobs(self, token_ids: list[int], log_probs: list[float]) -> list[dict[str, Any]]:
        self.load_tokenizers()
        tokenizer = self.decoding_tokenizer
        cache = self._token_text_cache
        missing = [token_id for token_id in dict.fromkeys(token_ids) if token_id not in cache]
        if missing:
            with self.decoding_lock:
                for token_id in missing:
                    if token_id not in cache:
                        token = tokenizer.decode([token_id], skip_special_tokens=False)
                        cache[token_id] = (token, list(token.encode("utf-8")))
        values = []
        for token_id, log_prob in zip(token_ids, log_probs, strict=True):
            token, token_bytes = cache[token_id]
            selected = {
                "token": token,
                "bytes": list(token_bytes),
                "logprob": log_prob,
            }
            values.append(
                {
                    **selected,
                    "top_logprobs": [selected],
                }
            )
        return values


def refused_tool_choice(request: Mapping[str, Any]) -> str | None:
    """Why a request's ``tool_choice`` cannot be served by a token-native engine, or None when it can.

    The engine's own generate route takes no tool choice, so nothing holds its reply to the tool that ``tool_choice``
    requires: a request would reach the engine as if the choice were ``auto`` and the client would get text with a
    200. ``"auto"``, ``"none"`` and an absent choice leave the model free and are served; ``"required"``, a named
    function and any other shape of the field are refused, with a message that names the field.
    """
    choice = request.get("tool_choice")
    if choice is None or choice in ("auto", "none"):
        return None
    return (
        "token-native chat serves tool_choice 'auto' or 'none' only: this engine's generate route takes no tool "
        f"choice, so {choice!r} would be dropped. Send 'auto' and let the model choose, or omit tool_choice"
    )


def text_only_content(content: JsonValue) -> str | None:
    """``content`` of a message as one string, when it is text alone.

    A string stays as it is and None stays None. A non-empty list of text parts becomes one string, with the parts
    joined by a line break as ``chat_messages`` joins them. Anything else, such as a part that holds an image, is
    refused because the sample could not be captured exactly."""
    if content is None or isinstance(content, str):
        return content
    text = prompt_text_parts(content)
    if text is not None:
        return text
    raise ValueError("exact chat capture currently requires text-only message content")


def integer_tokens(value: Any, label: str) -> list[int]:
    """Validate a non-empty list of token ids."""
    if (
        not isinstance(value, list)
        or not value
        # A prompt has many tokens and one type of token, so check each type once.
        or any(not issubclass(token_type, int) or token_type is bool for token_type in set(map(type, value)))
    ):
        raise ValueError(f"{label} must be a non-empty integer list")
    return list(value)


def finite_log_prob(value: Any, label: str) -> float:
    """Validate one rollout log probability."""
    number = finite_float(value)
    if number is None:
        raise ValueError(f"{label} must be a finite number")
    return number


def normalize_finish_reason(value: Any) -> str:
    """Map an engine finish reason (a string or a ``{"type": ...}`` object) to stop, length or abort."""
    reason = value.get("type") if isinstance(value, Mapping) else value
    if reason == "length":
        return "length"
    if reason == "abort":
        return "abort"
    return "stop"


def positive_max_tokens(request: Mapping[str, Any], defaults: Mapping[str, Any], default_key: str) -> int | None:
    """The completion budget from the OpenAI fields or the handler defaults, or None when none is set.

    Checks ``max_completion_tokens``, ``max_tokens``, ``max_new_tokens``, and ``defaults[default_key]`` in
    order, treating ``None`` as unset. Raises ``ValueError`` when the chosen value is not a positive integer.
    """
    value = next(
        (
            candidate
            for candidate in (
                request.get("max_completion_tokens"),
                request.get("max_tokens"),
                request.get("max_new_tokens"),
                defaults.get(default_key),
            )
            if candidate is not None
        ),
        None,
    )
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("max_completion_tokens must be a positive integer")
    return value


__all__ = [
    "ANTHROPIC_COUNT_TOKENS_PATH",
    "ANTHROPIC_MESSAGES_PATH",
    "CHAT_COMPLETIONS_PATH",
    "CapturedGeneration",
    "ChatCall",
    "NativeGenerateClient",
    "TokenNativeChatHandler",
    "finite_log_prob",
    "integer_tokens",
    "normalize_finish_reason",
    "positive_max_tokens",
    "refused_tool_choice",
    "requests_logprobs",
    "response_json_schema",
    "stream_ids",
    "text_only_content",
]
