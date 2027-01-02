"""Sampling on Tinker: the SDK sampler and the text chat request and response that Tinker serves.

The serving runtime ``reef.inference.tinker`` and the training component's rollouts
(``reef.train.tinker_backend.rollouts``) both sample through these. ``chat_request`` validates an
OpenAI text chat request into messages and sampling parameters, ``TinkerSampler`` renders and samples,
and ``TinkerSamplers`` holds one sampler per base model, and
``chat_completion`` shapes the answer with the training capture that Reef records: the token IDs,
the loss mask, the sampled log probabilities and, when asked, the sampler's top-k at each sampled token.

A request that names no reply limit may reply up to the rest of the model's context window, as on an
OpenAI-compatible server, or ``DEFAULT_MAX_TOKENS`` when the sampler does not know the window. ``sample_chat``
splits each reply into its reasoning and its answer as the token-native chat handlers do
(``reef.core.reasoning``), so the answer's ``reasoning_content`` carries the reasoning of a thinking model. A request
that ends with an assistant message is a prefill: the reply continues it, and a think tag in it decides whether the
reply starts in reasoning.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.control_tokens import ControlTokens
from reef.core.errors import CONTEXT_LENGTH_EXCEEDED, UpstreamStatusError
from reef.core.reasoning import PROMPT_TAIL_TOKEN_COUNT, ClosingTagWarning, is_reasoning_pre_opened, split_reasoning
from reef.core.trajectory.rendering import merge_leading_system
from reef.integration.tinker.service import (
    close_service,
    retryable_tinker_errors,
    served_context_windows,
    tinker_sdk,
    upstream_error_from_tinker,
)

#: The reply length of a request that names none, when the sampler does not know the model's context window.
DEFAULT_MAX_TOKENS = 1024


@dataclass(frozen=True)
class SampleResult:
    """One sampled continuation.

    Values: ``tokens`` are the sampled token IDs and ``logprobs`` the sampler's log probability of each, finite
    and as many as the tokens; ``stop_reason`` is the sampler's non-empty reason to stop, such as ``stop`` or
    ``length``. ``topk`` is empty, or holds one row per sampled token of the same width ``k >= 1``: the ``k``
    most likely ``(token ID, log probability)`` pairs at that position, with distinct non-negative IDs and finite
    log probabilities. Purpose: ``TinkerSampler.sample`` makes it; ``chat_completion`` shapes the answer and its
    training capture from it.
    """

    tokens: tuple[int, ...]
    logprobs: tuple[float, ...]
    stop_reason: str
    topk: tuple[tuple[tuple[int, float], ...], ...] = ()

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.logprobs):
            raise ValueError("Tinker must return exact log probabilities for every sampled token")
        if any(not math.isfinite(value) for value in self.logprobs):
            raise ValueError("Tinker returned non-finite sampled log probabilities")
        if not isinstance(self.stop_reason, str) or not self.stop_reason:
            raise ValueError("a sample needs the sampler's stop reason")
        if not self.topk:
            return
        widths = {len(row) for row in self.topk}
        if len(self.topk) != len(self.tokens) or len(widths) != 1 or 0 in widths:
            raise ValueError("Tinker must return top-k log probabilities of one width for every sampled token")
        for row in self.topk:
            ids = [token for token, _ in row]
            if len(set(ids)) != len(ids) or any(token < 0 for token in ids):
                raise ValueError("Tinker returned top-k token IDs that are not distinct and non-negative")
            if any(not math.isfinite(logprob) for _, logprob in row):
                raise ValueError("Tinker returned non-finite top-k log probabilities")


class TinkerSampler(ABC):
    """Remote sampling operations, also implementable by offline tests.

    ``sampler_path`` is the immutable remote sampler an artifact names, or
    None for the base model itself.
    """

    @abstractmethod
    def render(self, messages: list[dict[str, str]], *, template_kwargs: Mapping[str, Any]) -> list[int]: ...

    @abstractmethod
    def decode(self, tokens: Sequence[int], *, skip_special_tokens: bool = True) -> str: ...

    @abstractmethod
    def sample(
        self, sampler_path: str | None, prompt: list[int], params: Mapping[str, Any], *, topk_logprobs: int
    ) -> SampleResult:
        """One continuation of ``prompt`` with the SDK's ``SamplingParams`` ``params``; a positive ``topk_logprobs``
        also returns that many top log probabilities at each sampled token (``SampleResult.topk``)."""

    @abstractmethod
    def close(self) -> None: ...

    def context_window(self) -> int | None:
        """The model's context window in tokens, prompt and reply together, or None when the sampler does not know
        it."""
        return None


#: Part of the message of Tinker's refusal on a sampling client that it poisoned, for example after the client sat idle
#: too long. Only a new client samples again.
POISONED_CLIENT = "SamplingClient is poisoned"


class TinkerSDKSampler(TinkerSampler):
    """The SDK boundary for sampling; every request binds an immutable sampler path."""

    _sdk: Any
    _model: str
    _timeout_s: float
    _service: Any
    #: The base model's sampling client and its tokenizer, made at the first use.
    base_client: Any | None
    #: Guards lazy initialization, ``pending_base_client``, and poisoned-client eviction of ``base_client``.
    base_client_lock: threading.Lock
    tokenizer: Any | None
    #: The sampling client of each sampler path, made at its first request.
    clients: dict[str, Any]
    #: In-flight checkpoint creation futures keyed by sampler path, retained across wait timeouts.
    pending_clients: dict[str, Any]
    #: Guards reads, writes, pending creation futures, and poisoned-client eviction of ``clients``.
    clients_lock: threading.Lock
    #: The context window of each model that the service serves, read at the first need.
    context_windows: dict[str, int]

    def __init__(
        self,
        base_model: str,
        *,
        api_key: str,
        project_id: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        """Sample ``base_model`` on the Tinker-compatible service at ``base_url`` (``None``: hosted Tinker)."""
        self._sdk = tinker_sdk()
        self._model = base_model
        self._timeout_s = timeout_s
        # The SDK takes no client-wide timeout: each call is bounded with .result(timeout=...).
        self._service = self._sdk.ServiceClient(api_key=api_key, project_id=project_id, base_url=base_url)
        # On a service such as Spindle, a sampling client starts a sampler pool, which a component that only
        # trains never needs; and a rollout samples one checkpoint many times, so each client is kept.
        self.base_client = None
        self.pending_base_client = None
        self.base_client_lock = threading.Lock()
        self.tokenizer = None
        self.clients = {}
        self.pending_clients = {}
        self.clients_lock = threading.Lock()
        self.context_windows = {}

    def base_sampler(self) -> Any:
        """The base model's sampling client, made at the first call.

        A timed-out wait keeps ``pending_base_client`` so retries wait on the same creation future instead of
        starting another session; any other failure clears it.
        """
        with self.base_client_lock:
            if self.base_client is not None:
                return self.base_client
            future = self.pending_base_client
            if future is None:
                try:
                    future = self._service.create_sampling_client(base_model=self._model)
                except (self._sdk.TinkerError, *retryable_tinker_errors()) as exc:
                    raise upstream_error_from_tinker(exc) from exc
                self.pending_base_client = future
        try:
            client = future.result(timeout=self._timeout_s)
        except TimeoutError:
            raise
        except (self._sdk.TinkerError, *retryable_tinker_errors()) as exc:
            with self.base_client_lock:
                if self.pending_base_client is future:
                    self.pending_base_client = None
            raise upstream_error_from_tinker(exc) from exc
        except BaseException:
            with self.base_client_lock:
                if self.pending_base_client is future:
                    self.pending_base_client = None
            raise
        with self.base_client_lock:
            if self.pending_base_client is future:
                self.pending_base_client = None
                self.base_client = client
            return self.base_client if self.base_client is not None else client

    def base_tokenizer(self) -> Any:
        """The base model's tokenizer, from its sampling client at the first call."""
        if self.tokenizer is None:
            try:
                self.tokenizer = self.base_sampler().get_tokenizer()
            except (self._sdk.TinkerError, *retryable_tinker_errors()) as exc:
                raise upstream_error_from_tinker(exc) from exc
        return self.tokenizer

    def render(self, messages: list[dict[str, str]], *, template_kwargs: Mapping[str, Any]) -> list[int]:
        prefill = messages[-1]["role"] == "assistant"
        tokenizer = self.base_tokenizer()
        arguments = {
            **template_kwargs,
            "return_dict": False,
            "add_generation_prompt": not prefill,
            "continue_final_message": prefill,
        }
        return list(ControlTokens(tokenizer).full_encode(tokenizer.apply_chat_template, messages, arguments))

    def decode(self, tokens: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return str(self.base_tokenizer().decode(list(tokens), skip_special_tokens=skip_special_tokens))

    def context_window(self) -> int | None:
        if not self.context_windows:
            self.context_windows = served_context_windows(self._service)
        return self.context_windows.get(self._model)

    def sampling_client(self, sampler_path: str | None) -> Any:
        """The sampling client of ``sampler_path``, or of the base model for None, made at its first use.

        A timed-out wait keeps the pending creation future for ``sampler_path`` so retries wait on the same creation
        instead of starting another session; any other failure or a mismatched base model clears it.
        """
        if sampler_path is None:
            return self.base_sampler()
        with self.clients_lock:
            if sampler_path in self.clients:
                return self.clients[sampler_path]
            future = self.pending_clients.get(sampler_path)
            if future is None:
                try:
                    future = self._service.create_sampling_client(model_path=sampler_path)
                except (self._sdk.TinkerError, *retryable_tinker_errors()) as exc:
                    raise upstream_error_from_tinker(exc) from exc
                self.pending_clients[sampler_path] = future
        try:
            client = future.result(timeout=self._timeout_s)
            base_model = client.get_base_model()
        except TimeoutError:
            raise
        except (self._sdk.TinkerError, *retryable_tinker_errors()) as exc:
            with self.clients_lock:
                if self.pending_clients.get(sampler_path) is future:
                    self.pending_clients.pop(sampler_path, None)
            raise upstream_error_from_tinker(exc) from exc
        except BaseException:
            with self.clients_lock:
                if self.pending_clients.get(sampler_path) is future:
                    self.pending_clients.pop(sampler_path, None)
            raise
        if base_model != self._model:
            with self.clients_lock:
                if self.pending_clients.get(sampler_path) is future:
                    self.pending_clients.pop(sampler_path, None)
            raise ValueError("remote Tinker sampler checkpoint does not match the configured model")
        with self.clients_lock:
            if self.pending_clients.get(sampler_path) is future:
                self.pending_clients.pop(sampler_path, None)
                self.clients[sampler_path] = client
            return self.clients.get(sampler_path, client)

    def forget_client(self, sampler_path: str | None, *, client: object | None = None) -> None:
        """Drop the kept sampling client of ``sampler_path`` (only if it is still ``client``, when given), so that
        the next use makes a new one."""
        if sampler_path is None:
            with self.base_client_lock:
                if client is None:
                    self.base_client = None
                    self.pending_base_client = None
                elif self.base_client is client:
                    self.base_client = None
        else:
            with self.clients_lock:
                if client is None:
                    self.clients.pop(sampler_path, None)
                    self.pending_clients.pop(sampler_path, None)
                elif self.clients.get(sampler_path) is client:
                    self.clients.pop(sampler_path, None)

    def sample(
        self, sampler_path: str | None, prompt: list[int], params: Mapping[str, Any], *, topk_logprobs: int
    ) -> SampleResult:
        for attempt in range(2):
            sampler = self.sampling_client(sampler_path)
            try:
                result = sampler.sample(
                    prompt=self._sdk.ModelInput.from_ints(prompt),
                    num_samples=1,
                    sampling_params=self._sdk.SamplingParams(**params),
                    topk_sample_logprobs=topk_logprobs,
                ).result(timeout=self._timeout_s)
                break
            except self._sdk.BadRequestError as exc:
                if POISONED_CLIENT in str(exc) and attempt == 0:
                    # Tinker refuses every later call on a client that it poisoned, such as one left idle too long.
                    self.forget_client(sampler_path, client=sampler)
                    continue
                raise upstream_error_from_tinker(exc) from exc
            except (self._sdk.TinkerError, *retryable_tinker_errors()) as exc:
                raise upstream_error_from_tinker(exc) from exc
            except ValueError as exc:
                # The SDK wraps a status error from polling the result in a ValueError.
                if isinstance(exc.__cause__, self._sdk.TinkerError):
                    raise upstream_error_from_tinker(exc.__cause__) from exc
                raise
        if len(result.sequences) != 1:
            raise ValueError("Tinker returned an unexpected number of sequences")
        sequence = result.sequences[0]
        if sequence.logprobs is None:
            raise ValueError("Tinker must return exact log probabilities for every sampled token")
        topk: tuple[tuple[tuple[int, float], ...], ...] = ()
        if topk_logprobs:
            rows = sequence.topk_logprobs
            if rows is None or any(row is None for row in rows):
                raise ValueError("Tinker returned no top-k log probabilities for every sampled token")
            topk = tuple(tuple((int(token), float(logprob)) for token, logprob in row) for row in rows)
        return SampleResult(tuple(sequence.tokens), tuple(sequence.logprobs), sequence.stop_reason, topk)

    def close(self) -> None:
        close_service(self._sdk, self._service, "success", timeout_s=self._timeout_s)


class TinkerSamplers(ABC):
    """The samplers of one process on one Tinker-compatible service: one ``TinkerSampler`` per base model.

    ``sampler(model)`` is the sampler of the base model ``model``, the same object at each call for one model until
    ``close``. ``close`` closes each sampler that ``sampler`` made.

    Purpose: the Tinker serving runtime (``reef.inference.tinker``) and a Tinker training component sample the base
    model that each scenario names through it.
    """

    @abstractmethod
    def sampler(self, model: str) -> TinkerSampler:
        """The sampler of the base model ``model``, made at the first call for that model."""

    @abstractmethod
    def close(self) -> None: ...


class TinkerSDKSamplers(TinkerSamplers):
    """A ``TinkerSDKSampler`` of each base model, with the same key, project, service and timeout.

    Values: ``options`` are the keyword arguments of each ``TinkerSDKSampler``. ``samplers`` maps each model that
    ``sampler`` got to its sampler, under ``lock``.
    """

    def __init__(
        self, *, api_key: str, project_id: str | None = None, base_url: str | None = None, timeout_s: float = 300.0
    ) -> None:
        self.options: dict[str, Any] = {
            "api_key": api_key,
            "project_id": project_id,
            "base_url": base_url,
            "timeout_s": timeout_s,
        }
        self.samplers: dict[str, TinkerSDKSampler] = {}
        self.lock = threading.Lock()

    def sampler(self, model: str) -> TinkerSampler:
        with self.lock:
            if model not in self.samplers:
                self.samplers[model] = TinkerSDKSampler(model, **self.options)
            return self.samplers[model]

    def close(self) -> None:
        with self.lock:
            samplers, self.samplers = list(self.samplers.values()), {}
        for sampler in samplers:
            sampler.close()


def chat_completion(
    model: str,
    messages: list[dict[str, str]],
    prompt: list[int],
    result: SampleResult,
    content: str,
    runtime_load_id: str,
    reasoning: str = "",
) -> dict[str, Any]:
    """An OpenAI chat completion plus the private training capture Reef records; a non-empty ``reasoning`` rides the
    message's ``reasoning_content``, as an OpenAI-compatible server with a reasoning parser returns it."""
    message = {"role": "assistant", "content": content, **({"reasoning_content": reasoning} if reasoning else {})}
    finish = "length" if result.stop_reason == "length" else "stop"
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(result.tokens),
            "total_tokens": len(prompt) + len(result.tokens),
        },
        "training": {
            "tokens": [*prompt, *result.tokens],
            "loss_mask": [1] * len(result.tokens),
            "rollout_log_probs": list(result.logprobs),
            "prompt_length": len(prompt),
            "response_length": len(result.tokens),
            "runtime_load_id": runtime_load_id,
            "request_messages": messages,
            "response_message": message,
            "finish_reason": finish,
            **(
                {
                    "topk_indices": [[token for token, _ in row] for row in result.topk],
                    "topk_log_probs": [[logprob for _, logprob in row] for row in result.topk],
                }
                if result.topk
                else {}
            ),
        },
    }


def chat_request(payload: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Validate a text chat request into its messages and Tinker sampling parameters."""
    payload = {key: value for key, value in payload.items() if value is not None}
    supported = {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stop",
        "stream",
        "stream_options",
        "n",
        "return_meta_info",
        "chat_template_kwargs",
    }
    unknown = payload.keys() - supported
    if unknown or payload.get("n", 1) != 1:
        raise UpstreamStatusError(f"unsupported Tinker chat options: {sorted(unknown)}; n must be 1", status=400)
    raw = payload.get("messages")
    if not isinstance(raw, list) or not raw:
        raise UpstreamStatusError("Tinker requires non-empty text messages", status=400)
    messages = []
    for message in raw:
        # An assistant message may keep the reasoning_content that a Tinker answer carries, so a client can send its
        # history back as it got it; the chat template renders it as that reply's thinking.
        is_assistant = isinstance(message, dict) and message.get("role") == "assistant"
        keys = {"role", "content", "reasoning_content"} if is_assistant else {"role", "content"}
        if (
            not isinstance(message, dict)
            or not {"role", "content"} <= set(message) <= keys
            or message["role"] not in {"system", "user", "assistant"}
            or not isinstance(message["content"], str)
            or not isinstance(message.get("reasoning_content", ""), str)
        ):
            raise UpstreamStatusError("Tinker currently supports text system/user/assistant messages", status=400)
        messages.append(dict(message))
    params: dict[str, Any] = {
        key: payload[key] for key in ("temperature", "top_p", "top_k", "seed", "stop") if key in payload
    }
    # Tinker interprets an empty list as disabling even EOS, while chat clients use it for no extra stops.
    if params.get("stop") == []:
        params.pop("stop")
    maximum = payload.get("max_completion_tokens", payload.get("max_tokens"))
    if maximum is not None:
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            raise UpstreamStatusError("Tinker max_tokens must be a positive integer", status=400)
        params["max_tokens"] = maximum
    template = payload.get("chat_template_kwargs", {})
    if (
        not isinstance(template, dict)
        or template.keys() - {"enable_thinking"}
        or any(not isinstance(value, bool) for value in template.values())
    ):
        raise UpstreamStatusError("Tinker chat_template_kwargs supports only boolean enable_thinking", status=400)
    stream_options = payload.get("stream_options", {})
    if not isinstance(stream_options, dict) or stream_options.keys() - {"include_usage"}:
        raise UpstreamStatusError("unsupported Tinker stream_options", status=400)
    for field, minimum, maximum_value in (("temperature", 0, None), ("top_p", 0, 1)):
        value = params.get(field, 1.0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < minimum
            or (field == "top_p" and value == 0)
            or (maximum_value is not None and value > maximum_value)
        ):
            raise UpstreamStatusError(f"invalid Tinker {field}", status=400)
    top_k = params.get("top_k", -1)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or (top_k != -1 and top_k <= 0):
        raise UpstreamStatusError("Tinker top_k must be -1 or a positive integer", status=400)
    return messages, params


def text_before_stop(text: str, stop: object) -> str:
    """Return ``text`` up to the first stop string that it completes, or all of it when it holds none.

    ``stop`` is a request's ``stop``: a string, or a list whose strings are the stop strings. Other entries, such as
    token IDs, and empty strings cut nothing.
    """
    stops = [stop] if isinstance(stop, str) else stop if isinstance(stop, list) else []
    matches = [
        (index + len(value), index)
        for value in stops
        if isinstance(value, str) and value and (index := text.find(value)) >= 0
    ]
    return text[: min(matches)[1]] if matches else text


def sample_chat(
    sampler: TinkerSampler,
    sampler_path: str | None,
    payload: dict[str, Any],
    *,
    model: str,
    runtime_load_id: str,
    closing_tag_warning: ClosingTagWarning,
    topk_logprobs: int = 0,
) -> dict[str, Any]:
    """Answer one OpenAI text chat request from ``sampler_path`` (None: the base model), with its training capture.

    The reply starts in reasoning when ``is_reasoning_pre_opened`` says so for the rendered prompt's tail and, for a
    request that ends with an assistant message, that message's content: the prefill that the reply continues.
    ``split_reasoning`` then splits it, and ``closing_tag_warning`` reads it. Tinker's tokens can include the stop
    string that ended the reply, which an OpenAI answer leaves out, so the reply ends before it
    (``text_before_stop``). The training capture keeps every sampled token, whatever the split and the stop.

    A positive ``topk_logprobs`` records the sampler's top ``topk_logprobs`` log probabilities at each sampled
    token in the capture (``topk_indices``, ``topk_log_probs``). Those must be the log probabilities that the
    trainer reads, of the untruncated distribution at temperature 1, so such a request may set ``temperature``
    only to 1, ``top_p`` only to 1 and ``top_k`` only to -1. A request that names no reply limit may reply up to
    the rest of the sampler's context window (``TinkerSampler.context_window``), or ``DEFAULT_MAX_TOKENS`` tokens
    when the sampler does not know it. Raise ``UpstreamStatusError`` (400) for a request that Tinker cannot serve or
    that sets another value, and with ``CONTEXT_LENGTH_EXCEEDED`` for such a request whose prompt fills the window.
    """
    messages, params = chat_request(payload)
    if topk_logprobs and (
        params.get("temperature", 1.0) != 1 or params.get("top_p", 1.0) != 1 or params.get("top_k", -1) != -1
    ):
        raise UpstreamStatusError(
            "this sampler records the top-k log probabilities of the untruncated distribution at temperature 1: "
            "send temperature 1, top_p 1 and top_k -1, or leave them unset",
            status=400,
        )
    # Training's normalizer applies the same fold, so the sampled prompt and the prompt its sample trains on agree.
    prompt = sampler.render(merge_leading_system(messages), template_kwargs=payload.get("chat_template_kwargs") or {})
    if not prompt:
        raise ValueError("Tinker chat template produced an empty prompt")
    if "max_tokens" not in params:
        # Like an OpenAI-compatible server, a request without a limit may use the rest of the context window.
        window = sampler.context_window()
        if window is None:
            params["max_tokens"] = DEFAULT_MAX_TOKENS
        elif window <= len(prompt):
            raise UpstreamStatusError(
                f"{CONTEXT_LENGTH_EXCEEDED} {len(prompt)} prompt tokens fill the context window of {window}",
                status=400,
            )
        else:
            params["max_tokens"] = window - len(prompt)
    result = sampler.sample(sampler_path, prompt, params, topk_logprobs=topk_logprobs)
    pre_opened = is_reasoning_pre_opened(
        sampler.decode(prompt[-PROMPT_TAIL_TOKEN_COUNT:], skip_special_tokens=False),
        prefill=messages[-1]["content"] if messages[-1]["role"] == "assistant" else "",
    )
    text = text_before_stop(sampler.decode(result.tokens), params.get("stop"))
    reasoning, content = split_reasoning(text, pre_opened=pre_opened)
    response = chat_completion(
        model if payload.get("model") is None else payload["model"],
        messages,
        prompt,
        result,
        content,
        runtime_load_id,
        reasoning,
    )
    closing_tag_warning.check(text, pre_opened=pre_opened, request_id=response["id"])
    return response
