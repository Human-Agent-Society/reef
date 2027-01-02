"""The OpenAI text chat of a task job's rollouts, answered on Slime's own SGLang engines, with the training capture.

An agent's model call reaches ``EngineChat`` through ``ChatEndpoint`` (``reef.train.task_rollouts``). This module
imports no Ray, torch or Slime.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
import uuid
from bisect import bisect_left
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from itertools import takewhile
from typing import Any

from reef.core.control_tokens import ControlTokens
from reef.core.errors import CONTEXT_LENGTH_EXCEEDED, CONTEXT_LENGTH_EXCEEDED_CODE, ReefError
from reef.core.prompt_encoding import PromptEncoder, prompt_encoder, shapes_only_text
from reef.core.trajectory.rendering import merge_leading_system
from reef.protocol.base import JsonValue
from reef.train.task_rollouts import CHAT_COMPLETIONS_PATH, RolloutChat

#: The OpenAI chat sampling options that the engines take, and SGLang's name of each.
SAMPLING_OPTIONS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "stop": "stop",
    "seed": "sampling_seed",
}
#: The other OpenAI chat options a request may carry; the engines answer each request once and never stream.
REQUEST_OPTIONS = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "stream_options",
        "n",
        "chat_template_kwargs",
    }
)
#: The response tokens of a request that names no limit.
DEFAULT_MAX_TOKENS = 1024
#: How SGLang words its 400 for a prompt that, alone or with its response limit, does not fit the engine's context.
ENGINE_CONTEXT_REFUSALS = ("is longer than the model's context length", "exceeds the model's maximum context length")


#: The seconds before a call that lost its first tokens to a weight update is sent again.
ABORT_RETRY_SECONDS = 0.1


@dataclass(frozen=True)
class EngineReply:
    """What the engines sampled for one model call.

    Values: ``tokens`` and ``log_probs`` have one entry per response token. ``heads`` is None, or the top log-probs of
    each token (``recorded_heads``). ``finish`` is ``stop``, ``length`` or ``abort``. ``weight_versions`` holds the
    distinct engine weight versions that sampled the tokens, oldest first; it is empty when the engines gave none.
    ``cached_tokens`` counts the prompt tokens whose KV the engines still held, or is None when they did not say.
    Purpose: ``EngineChat.sample`` makes it from one engine answer, or from several when a weight update interrupted
    the call, and ``EngineChat.answer`` turns it into a chat completion.
    """

    text: str
    tokens: list[int]
    log_probs: list[float]
    finish: str
    heads: tuple[list[list[int]], list[list[float]]] | None
    weight_versions: tuple[str, ...]
    cached_tokens: int | None = None


@dataclass
class PromptReuse:
    """How much of one agent's conversations the engines computed again, over its calls.

    Values: ``reusable_tokens`` counts the prompt tokens that the agent had already sent or received when it made the
    call, so that the engines could have kept them, and ``recomputed_tokens``, from 0 to ``reusable_tokens``, those
    whose KV the answering engine did not hold. Both count whole blocks of ``block`` tokens. The agent can keep several
    conversations and make calls at the same time. A call counts only against the calls that the same weights answered
    before it, because a weight update always clears the KV, and only when the engines gave their version and
    ``cached_tokens``.
    Purpose: each ``TrialEngineChat`` keeps one, and ``HarborRolloutSession`` adds it to the rollout's result.
    """

    reusable_tokens: int = 0
    recomputed_tokens: int = 0
    block: int = 64
    #: A hash of every prefix of whole blocks that each version of the weights computed. Answers can come out of order
    #: around an update, so a version stays when another one answers.
    computed: dict[str, set[int]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def prefixes(self, tokens: list[int]) -> Iterator[int]:
        prefix = 0
        # An engine computes the KV of a token only when it samples the next one, so the last token has none.
        for end in range(self.block, len(tokens), self.block):
            prefix = hash((prefix, *tokens[end - self.block : end]))
            yield prefix

    def sent(self, prompt: list[int]) -> dict[str, int]:
        """As a call is sent: the tokens at the start of ``prompt`` that each version of the weights had computed."""
        prefixes = list(self.prefixes(prompt))
        with self.lock:
            return {
                version: sum(1 for _ in takewhile(computed.__contains__, prefixes)) * self.block
                for version, computed in self.computed.items()
            }

    def answered(self, prompt: list[int], reply: EngineReply, sent: Mapping[str, int]) -> None:
        """Count a call whose ``sent`` value ``PromptReuse.sent`` gave."""
        if len(reply.weight_versions) != 1:
            return
        version = reply.weight_versions[0]
        with self.lock:
            if version in sent and reply.cached_tokens is not None:
                self.reusable_tokens += sent[version]
                self.recomputed_tokens += max(sent[version] - reply.cached_tokens, 0)
            self.computed.setdefault(version, set()).update(self.prefixes([*prompt, *reply.tokens]))


class EngineCallError(ReefError):
    """A model call without a reply: the ``status`` and ``body`` that the agent gets instead."""

    def __init__(self, status: int, body: Mapping[str, Any]) -> None:
        super().__init__(f"{status}: {body}")
        self.status = status
        self.body = body


class TrialEngineChat(RolloutChat):
    """One trial's engine connection and sampler options.

    The options have nonempty SGLang parameter names and finite JSON values. If present, max_new_tokens
    is null or a positive integer. The trial keeps the JSON sent at construction, so later changes
    by the rollout manager cannot change model calls already assigned to this trial. ``context_refused`` is True
    exactly when the call that this trial answered last got the context refusal of ``context_refusal``, whose error
    ``code`` is ``CONTEXT_LENGTH_EXCEEDED_CODE``; it is False before the first call. For an agent that makes its calls
    one after another, as Terminus 2 does, the call answered last is the rollout's last call. ``reuse``, a new
    one without an argument, counts the conversation that the engines computed again.
    """

    def __init__(
        self, chat: EngineChat, sampling_params: Mapping[str, JsonValue], reuse: PromptReuse | None = None
    ) -> None:
        if not isinstance(chat, EngineChat) or not isinstance(sampling_params, Mapping):
            raise TypeError("A trial chat needs an engine chat and a mapping of sampler options.")
        if any(not isinstance(name, str) or not name for name in sampling_params):
            raise ValueError("Each trial sampling option needs a nonempty name.")
        limit = sampling_params.get("max_new_tokens")
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("Trial max_new_tokens must be a positive integer or None.")
        self.chat = chat
        # The engine client serves many trials. Sticky router policies need a distinct key per conversation.
        self.routing_key = uuid.uuid4().hex
        self.sampling_json = json.dumps(dict(sampling_params), allow_nan=False)
        self.context_refused = False
        self.reuse = PromptReuse() if reuse is None else reuse

    def answer(self, path: str, payload: Any) -> tuple[int, Mapping[str, Any]]:
        """Forward the request to the shared engine with this trial's recorded sampler options."""
        status, body = self.chat.answer(
            path,
            payload,
            sampling_params=json.loads(self.sampling_json),
            routing_key=self.routing_key,
            reuse=self.reuse,
        )
        self.context_refused = status == 400 and body["error"].get("code") == CONTEXT_LENGTH_EXCEEDED_CODE
        return status, body


class EngineChat(RolloutChat):
    """Answer a task job's OpenAI text chat calls on the rollout group's engines, with the training capture.

    ``router_url`` is the engines' router. ``model_path`` is the model directory whose tokenizer and chat template
    render each request; the tokenizer loads at the first call. ``timeout_s`` is a positive bound on one call,
    in seconds. ``topk_logprobs`` is 0, or the positive number of the engines' top log-probs to record at each
    response token, for score centering. ``distribution`` supplies the job's sampling defaults for ``temperature``,
    ``top_p`` and ``top_k``. These override the agent's values. A trial can override each default. ``max_response_tokens``
    is a positive bound on the response tokens of one call, or None. ``max_context_tokens`` is a positive bound on the
    prompt and response tokens of one call together (``rollouts.rollout_context_tokens``), or None. A call whose
    rendered prompt has at least that many tokens gets the 400 of ``context_refusal`` and reaches no engine; another
    call's response limit is at most the rest of that context. An engine's 400 that refuses a prompt for a tighter
    context of its own (``ENGINE_CONTEXT_REFUSALS``) gets the same answer. Each answer is a chat completion whose
    ``training`` block holds the prompt and response token IDs, the response's loss mask and sampled log-probs,
    ``runtime_load_id``, the weights the engines hold for the job, the engines' ``weight_version`` when they give it,
    and with ``topk_logprobs`` the heads ``topk_indices`` and ``topk_log_probs``, one list of ``topk_logprobs`` per
    response token. The reply's text has no special tokens; the token IDs keep them. Another path gets 404, a request
    outside text system, user and assistant messages (or with ``n`` other than 1) 400, an engine error status its own
    status, and an unusable engine answer 502.

    ``template_kwargs`` supplies the job's renderer defaults. A request may override individual template keys.
    The request token limit remains bounded by the job and trial limits and by the rest of the context.

    With ``continue_aborted``, a call that a weight update aborts goes on: the engines get the prompt and the tokens
    sampled so far again, and sample the rest with the new weights. Each token keeps the log-prob of the weights that
    sampled it, and ``weight_versions`` of the ``training`` block names all of them. The engines get no further
    request after ``timeout_s``. Without it, an aborted call is answered as it is, because the rollout that made it has
    ended.
    """

    def __init__(
        self,
        router_url: str,
        *,
        model_path: str,
        timeout_s: float,
        runtime_load_id: str,
        distribution: Mapping[str, float | int],
        max_response_tokens: int | None = None,
        max_context_tokens: int | None = None,
        topk_logprobs: int = 0,
        template_kwargs: Mapping[str, Any] | None = None,
        continue_aborted: bool = False,
    ) -> None:
        if not router_url or not model_path or not runtime_load_id:
            raise ValueError("EngineChat needs a router URL, a model path and a runtime load ID")
        if not timeout_s > 0:
            raise ValueError("EngineChat.timeout_s must be positive")
        if set(distribution) != {"temperature", "top_p", "top_k"}:
            raise ValueError("EngineChat.distribution must hold temperature, top_p and top_k")
        if max_response_tokens is not None and max_response_tokens <= 0:
            raise ValueError("EngineChat.max_response_tokens must be positive or None")
        if max_context_tokens is not None and (type(max_context_tokens) is not int or max_context_tokens <= 0):
            raise ValueError("EngineChat.max_context_tokens must be a positive int or None")
        if isinstance(topk_logprobs, bool) or not isinstance(topk_logprobs, int) or topk_logprobs < 0:
            raise ValueError("EngineChat.topk_logprobs must be a non-negative int")
        self.topk_logprobs = topk_logprobs
        self.router_url = router_url.rstrip("/")
        self.model_path = model_path
        self.timeout_s = timeout_s
        self.runtime_load_id = runtime_load_id
        self.distribution = dict(distribution)
        self.max_response_tokens = max_response_tokens
        self.max_context_tokens = max_context_tokens
        self.template_kwargs = dict(template_kwargs or {})
        self.continue_aborted = continue_aborted
        # The model's Hugging Face tokenizer, loaded at the first call. It renders each prompt under ``render_lock``,
        # because a fast tokenizer changes its state when it encodes.
        self.tokenizer: Any = None
        # The encoder of the rendered prompts, with a tokenizer of its own; None before the first call, and for a
        # tokenizer that needs the full encode (``prompt_encoder``).
        self.prompt_encoder: PromptEncoder | None = None
        # The control tokens of ``tokenizer``; None before the first render.
        self.control_tokens: ControlTokens | None = None
        self.render_lock = threading.Lock()

    def render(self, messages: list[dict[str, str]], template_kwargs: Mapping[str, Any]) -> list[int]:
        """The prompt token IDs of ``messages``; a last assistant message is continued, not answered.

        An agent sends its whole conversation again in each call. With a prompt encoder, the call encodes only the
        text that no earlier prompt held, and the IDs equal those of one encode of the full prompt
        (``reef.core.prompt_encoding``). The rollouts of a job call this from several threads."""
        prefill = messages[-1]["role"] == "assistant"
        with self.render_lock:
            if self.tokenizer is None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                # A second load costs less than a copy. The encoder takes this tokenizer over.
                self.prompt_encoder = prompt_encoder(AutoTokenizer.from_pretrained(self.model_path))
                # Set last: a load that fails leaves both for the next call.
                self.tokenizer = tokenizer
            encoder = self.prompt_encoder
            if encoder is not None and not shapes_only_text(self.tokenizer.apply_chat_template, template_kwargs):
                encoder = None
            if self.control_tokens is None:
                self.control_tokens = ControlTokens(self.tokenizer)
            # Training's normalizer applies the same fold, so the sampled and the trained prompt agree.
            folded = merge_leading_system(messages)
            arguments = {
                **template_kwargs,
                "return_dict": False,
                "add_generation_prompt": not prefill,
                "continue_final_message": prefill,
            }
            if encoder is None:
                return list(self.control_tokens.full_encode(self.tokenizer.apply_chat_template, folded, arguments))
            text_messages, text_arguments = self.control_tokens.as_text(folded, arguments)
            rendered = self.tokenizer.apply_chat_template(text_messages, tokenize=False, **text_arguments)
        return encoder.encode(rendered)

    def generate(self, body: Mapping[str, Any], *, routing_key: str | None = None) -> tuple[int, Any]:
        """POST ``body`` to the router's ``/generate``: the status and the decoded answer, or the error text."""
        headers = {"Content-Type": "application/json"}
        if routing_key is not None:
            headers["X-SMG-Routing-Key"] = routing_key
        request = urllib.request.Request(
            f"{self.router_url}/generate",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode(errors="replace")[:400]

    def answer(
        self,
        path: str,
        payload: Any,
        *,
        sampling_params: Mapping[str, Any] | None = None,
        routing_key: str | None = None,
        reuse: PromptReuse | None = None,
    ) -> tuple[int, Mapping[str, Any]]:
        """Answer one call, and count it in ``reuse`` when given."""
        if path != CHAT_COMPLETIONS_PATH:
            return 404, {"error": {"message": f"no route {path}"}}
        trial = dict(sampling_params or {})
        trial_limit = trial.pop("max_new_tokens", None)
        # Slime asks for a text with special tokens. The agent sends the text back in its next request, where the chat
        # template adds the end-of-turn token again. So the engines keep their default, a text without special tokens.
        trial.pop("skip_special_tokens", None)
        try:
            messages, sampling, template_kwargs = chat_request(
                payload, default_max_tokens=trial_limit if trial_limit is not None else DEFAULT_MAX_TOKENS
            )
        except ValueError as exc:
            return 400, {"error": {"message": str(exc)}}
        sampling.update(self.distribution)
        sampling.update(
            {name: value for name, value in trial.items() if value is not None and (name != "stop" or value)}
        )
        for limit in (self.max_response_tokens, trial_limit):
            if limit is not None:
                sampling["max_new_tokens"] = min(sampling["max_new_tokens"], limit)
        try:
            prompt = self.render(messages, {**self.template_kwargs, **template_kwargs})
        except (ValueError, TypeError) as exc:
            return 400, {"error": {"message": f"the chat template cannot render the request: {exc}"}}
        if self.max_context_tokens is not None:
            # The prompt as the engines get it, with its template options and prefill, leaves this much for the reply.
            room = self.max_context_tokens - len(prompt)
            if room <= 0:
                return context_refusal(
                    f"{len(prompt)} prompt tokens fill the rollout context of {self.max_context_tokens} tokens"
                )
            sampling["max_new_tokens"] = min(sampling["max_new_tokens"], room)
        sent = None if reuse is None else reuse.sent(prompt)
        try:
            reply = self.sample(prompt, sampling, routing_key=routing_key)
        except EngineCallError as exc:
            return exc.status, exc.body
        if reuse is not None and sent is not None:
            reuse.answered(prompt, reply, sent)
        tokens, heads = reply.tokens, reply.heads
        message = {"role": "assistant", "content": reply.text}
        # As in chat_request, a null option has the same default as an absent one.
        model = payload.get("model")
        return 200, {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_path if model is None else model,
            "choices": [{"index": 0, "message": message, "finish_reason": reply.finish}],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(tokens),
                "total_tokens": len(prompt) + len(tokens),
            },
            "training": {
                "tokens": [*prompt, *tokens],
                "loss_mask": [1] * len(tokens),
                "rollout_log_probs": reply.log_probs,
                "prompt_length": len(prompt),
                "response_length": len(tokens),
                "runtime_load_id": self.runtime_load_id,
                "request_messages": messages,
                "response_message": message,
                "finish_reason": reply.finish,
                **({"weight_version": reply.weight_versions[-1]} if reply.weight_versions else {}),
                **({"weight_versions": list(reply.weight_versions)} if len(reply.weight_versions) > 1 else {}),
                **({} if heads is None else {"topk_indices": heads[0], "topk_log_probs": heads[1]}),
            },
        }

    def sample(self, prompt: list[int], sampling: Mapping[str, Any], *, routing_key: str | None) -> EngineReply:
        """Sample a reply of up to ``sampling["max_new_tokens"]`` tokens to ``prompt``; ``EngineCallError`` if none."""
        limit = sampling["max_new_tokens"]
        deadline = time.monotonic() + self.timeout_s
        parts: list[EngineReply] = []
        tokens: list[int] = []
        while True:
            request: dict[str, Any] = {
                "sampling_params": {**sampling, "max_new_tokens": limit - len(tokens)},
                "return_logprob": True,
                "input_ids": [*prompt, *tokens],
            }
            if self.topk_logprobs:
                request["top_logprobs_num"] = self.topk_logprobs
            part = self.engine_reply(request, routing_key=routing_key)
            parts.append(part)
            tokens += part.tokens
            reply = part if len(parts) == 1 else self.joined(parts, sampling)
            if reply.finish != "abort" or not self.continue_aborted:
                return reply
            if len(tokens) >= limit:
                return replace(reply, finish="length")
            # A paused engine holds the next request until it has the new weights.
            if not part.tokens:
                time.sleep(ABORT_RETRY_SECONDS)
            if time.monotonic() >= deadline:
                raise EngineCallError(
                    502, {"error": {"message": f"weight updates interrupted the call for {self.timeout_s} seconds"}}
                )

    def engine_reply(self, request: Mapping[str, Any], *, routing_key: str | None) -> EngineReply:
        """One answer of the engines to ``request``; ``EngineCallError`` for an error or an unusable answer."""
        try:
            status, answer = self.generate(request, routing_key=routing_key)
        except (OSError, ValueError) as exc:
            raise EngineCallError(502, {"error": {"message": f"the rollout engines failed: {exc}"}}) from exc
        if status == 400 and any(refusal in str(answer) for refusal in ENGINE_CONTEXT_REFUSALS):
            raise EngineCallError(*context_refusal(f"the rollout engines answered 400: {answer}"))
        if status != 200:
            raise EngineCallError(status, {"error": {"message": f"the rollout engines answered {status}: {answer}"}})
        if self.continue_aborted and is_empty_abort(answer):
            # The update came before the first token, and nothing of this answer is kept.
            return EngineReply("", [], [], "abort", ([], []) if self.topk_logprobs else None, ())
        try:
            tokens, log_probs, finish = generated(answer)
            heads = recorded_heads(answer, len(tokens), self.topk_logprobs) if self.topk_logprobs else None
        except ValueError as exc:
            raise EngineCallError(502, {"error": {"message": f"the rollout engines failed: {exc}"}}) from exc
        version, cached = (answer["meta_info"].get(name) for name in ("weight_version", "cached_tokens"))
        return EngineReply(
            answer["text"],
            tokens,
            log_probs,
            finish,
            heads,
            () if version is None else (str(version),),
            cached if type(cached) is int and cached >= 0 else None,
        )

    def joined(self, parts: list[EngineReply], sampling: Mapping[str, Any]) -> EngineReply:
        """One reply of the ``parts`` of an interrupted call, in order, which ends at the first stop string.

        The engines look for a stop string only in the tokens of one request, and it can have tokens in two parts.
        """
        tokens = [token for part in parts for token in part.tokens]
        finish = parts[-1].finish
        option = sampling.get("stop") or ()
        stops = (option,) if isinstance(option, str) else tuple(option)
        with self.render_lock:

            def has_stop(length: int) -> bool:
                # As in the engines, a special token can complete a stop string.
                text = self.tokenizer.decode(tokens[:length], skip_special_tokens=False)
                return any(stop in text for stop in stops)

            if stops and has_stop(len(tokens)):
                finish = "stop"
                tokens = tokens[: bisect_left(range(len(tokens)), True, key=has_stop)]
            # A character can have tokens in two parts, so the parts' texts do not add up to the reply's text.
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if not sampling.get("no_stop_trim"):
            text = text[: min((text.index(stop) for stop in stops if stop in text), default=len(text))]
        heads = None
        if self.topk_logprobs:
            kept = [part.heads for part in parts if part.heads is not None]
            heads = (
                [row for ids, _ in kept for row in ids][: len(tokens)],
                [row for _, values in kept for row in values][: len(tokens)],
            )
        return EngineReply(
            text,
            tokens,
            [value for part in parts for value in part.log_probs][: len(tokens)],
            finish,
            heads,
            tuple(dict.fromkeys(version for part in parts for version in part.weight_versions)),
            parts[0].cached_tokens,
        )


def is_empty_abort(answer: object) -> bool:
    """Whether the engines aborted the call of ``answer`` before its first token."""
    meta = answer.get("meta_info") if isinstance(answer, dict) else None
    if not isinstance(meta, dict) or meta.get("output_token_logprobs"):
        return False
    reason = meta.get("finish_reason")
    return isinstance(reason, dict) and reason.get("type") == "abort"


def context_refusal(detail: str) -> tuple[int, Mapping[str, Any]]:
    """The 400 of a call whose prompt fills the context, an OpenAI error of code ``CONTEXT_LENGTH_EXCEEDED_CODE``.

    The code is what ``TrialEngineChat`` reads. The message is ``CONTEXT_LENGTH_EXCEEDED`` and then ``detail``: the
    wording that agents and LiteLLM match to a full context, as on Tinker's sampler, not to a call to send again.
    """
    error = {
        "message": f"{CONTEXT_LENGTH_EXCEEDED} {detail}",
        "type": "invalid_request_error",
        "code": CONTEXT_LENGTH_EXCEEDED_CODE,
    }
    return 400, {"error": error}


def chat_request(
    payload: Any, *, default_max_tokens: int = DEFAULT_MAX_TOKENS
) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    """The messages, SGLang sampling parameters and chat template options of an OpenAI text chat request.

    Raise ``ValueError`` for a request outside text system, user and assistant messages, with another option,
    with ``n`` other than 1, or with a ``max_tokens`` that is not a positive int.
    """
    if not isinstance(payload, dict):
        raise ValueError("the request body must be a JSON object")
    payload = {key: value for key, value in payload.items() if value is not None}
    unknown = payload.keys() - REQUEST_OPTIONS - SAMPLING_OPTIONS.keys()
    if unknown or payload.get("n", 1) != 1:
        raise ValueError(f"the rollout engines answer text chat only: no {sorted(unknown)}, and n must be 1")
    messages = payload.get("messages")
    if (
        not isinstance(messages, list)
        or not messages
        or any(
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in {"system", "user", "assistant"}
            or not isinstance(message["content"], str)
            for message in messages
        )
    ):
        raise ValueError("the rollout engines answer non-empty text system, user and assistant messages")
    maximum = payload.get("max_completion_tokens", payload.get("max_tokens", default_max_tokens))
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
        raise ValueError("max_tokens must be a positive int")
    sampling = {"max_new_tokens": maximum}
    sampling.update({name: payload[option] for option, name in SAMPLING_OPTIONS.items() if option in payload})
    template_kwargs = payload.get("chat_template_kwargs", {})
    if not isinstance(template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    return [dict(message) for message in messages], sampling, template_kwargs


def generated(answer: Any) -> tuple[list[int], list[float], str]:
    """The response token IDs, their finite sampled log-probs and the finish reason of an SGLang ``/generate`` answer.

    Raise ``ValueError`` for an answer without text, without one log-prob per token, or with a non-finite one.
    """
    if not isinstance(answer, dict) or not isinstance(answer.get("text"), str):
        raise ValueError("the answer has no text")
    meta = answer.get("meta_info")
    if not isinstance(meta, dict) or not isinstance(meta.get("output_token_logprobs"), list):
        raise ValueError("the answer has no output_token_logprobs")
    pairs = meta["output_token_logprobs"]
    tokens: list[int] = []
    log_probs: list[float] = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) < 2 or not isinstance(pair[1], int):
            raise ValueError("the answer has a malformed output_token_logprobs entry")
        if not isinstance(pair[0], int | float) or not math.isfinite(pair[0]):
            raise ValueError("the answer has a non-finite sampled log-prob")
        log_probs.append(float(pair[0]))
        tokens.append(pair[1])
    reason = meta.get("finish_reason")
    finish_type = reason.get("type") if isinstance(reason, dict) else reason
    finish = finish_type if finish_type in ("abort", "length") else "stop"
    return tokens, log_probs, finish


def recorded_heads(answer: dict[str, Any], length: int, top_k: int) -> tuple[list[list[int]], list[list[float]]]:
    """The top ``top_k`` token IDs and finite log-probs at each of the ``length`` response tokens of an answer.

    SGLang gives them in ``meta_info.output_top_logprobs`` as one list of ``[log-prob, token ID, ...]`` entries
    per response token. Raise ``ValueError`` for an answer without one list of ``top_k`` such entries per token.
    """
    rows = answer["meta_info"].get("output_top_logprobs")
    if not isinstance(rows, list) or len(rows) != length:
        raise ValueError(f"the answer has no output_top_logprobs for each of its {length} tokens")
    indices: list[list[int]] = []
    log_probs: list[list[float]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != top_k:
            raise ValueError(f"the answer has an output_top_logprobs entry without {top_k} log-probs")
        ids, values = [], []
        for entry in row:
            if (
                not isinstance(entry, list)
                or len(entry) < 2
                or not isinstance(entry[1], int)
                or not isinstance(entry[0], int | float)
                or not math.isfinite(entry[0])
            ):
                raise ValueError("the answer has a malformed output_top_logprobs entry")
            values.append(float(entry[0]))
            ids.append(entry[1])
        indices.append(ids)
        log_probs.append(values)
    return indices, log_probs
