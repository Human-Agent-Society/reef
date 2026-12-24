"""The teacher engine: a frozen SGLang server that scores the recorded response tokens.

This is the second of a distillation family's two teacher paths. ``teacher``
runs the teacher on the actor's weights inside the training step;
this module asks a separate engine and runs in the training component, which fills the
distillation columns before partitioning or starting the step. No
generation, retokenization or actor weight swap is involved, and the module
deliberately has no torch or serving-runtime imports.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

#: The columns the teacher engine fills in the training component: the top-K representation. The exact
#: full-vocabulary column stays with the checkpoint teacher, which scores on the actor.
ENGINE_TEACHER_BATCH_KEYS = (
    "distill_teacher_topk_ids",
    "distill_teacher_topk_log_probs",
    "distill_teacher_sampled_log_probs",
)
#: Scoring requests in flight at once; the engine batches them, and the columns are installed
#: only once every row is in.
SCORING_CONCURRENCY = 16


def validate_teacher_tokenizer(student_path: str, teacher_path: str) -> None:
    """Reject different token mappings before accepting a training batch."""
    from transformers import AutoTokenizer

    student = AutoTokenizer.from_pretrained(student_path, trust_remote_code=False)
    teacher = AutoTokenizer.from_pretrained(teacher_path, trust_remote_code=False)
    if student.get_vocab() != teacher.get_vocab():
        raise ValueError("a distillation teacher engine must use the student's token-to-ID vocabulary")
    # The teacher reads ids, never the chat template. Different instruction
    # templates are expected, but the token bytes behind the ids must agree.
    if not student.is_fast or not teacher.is_fast:
        raise ValueError("teacher engine validation requires fast tokenizers")
    student_decoder = json.loads(student.backend_tokenizer.to_str()).get("decoder")
    teacher_decoder = json.loads(teacher.backend_tokenizer.to_str()).get("decoder")
    if student_decoder is None or teacher_decoder is None:
        raise ValueError("teacher engine validation requires token decoders")
    if student_decoder != teacher_decoder:
        raise ValueError("a distillation teacher engine must use the student's token decoder")


def log_prob_entry(value: Any) -> tuple[float, int]:
    """Parse one SGLang log-prob entry ``[log_prob, token_id, text]`` into ``(log_prob, token_id)``.

    ``value`` must be an exact ``list`` with at least two elements. Element 0 must be a finite
    ``float`` or non-boolean ``int`` at most ``1e-5``. Element 1 must be a non-negative non-boolean ``int``.
    """
    if type(value) is not list or len(value) < 2:
        raise ValueError("teacher log-prob entry must contain a log-prob and token ID")
    log_prob, token = value[0], value[1]
    if type(log_prob) is not float and type(log_prob) is not int:
        raise ValueError("teacher returned an invalid log-prob or token ID")
    try:
        if not math.isfinite(log_prob) or log_prob > 1e-5:
            raise ValueError("teacher returned an invalid log-prob or token ID")
        log_prob_value = float(log_prob)
    except OverflowError as error:
        raise ValueError("teacher returned an invalid log-prob or token ID") from error
    if type(token) is not int or token < 0:
        raise ValueError("teacher returned an invalid log-prob or token ID")
    return log_prob_value, token


def teacher_vocab_size(model_path: str) -> int:
    """The teacher's vocabulary size from its HF config, ``text_config`` for multimodal models.

    This is the size SGLang serves. Checkpoints pad it past the tokenizer's last id,
    and the student samples from the padded rows too.
    """
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    text_config = config.get("text_config", config) if isinstance(config, Mapping) else None
    vocab_size = text_config.get("vocab_size") if isinstance(text_config, Mapping) else None
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0:
        raise ValueError("teacher config.json must declare a positive vocab_size")
    return vocab_size


def parse_teacher_scores(
    result: Any, tokens: Sequence[int], response_length: int, top_k: int, vocab_size: int
) -> dict[str, Any]:
    """Validate SGLang's prefill alignment, including its leading unscored token.

    We request from the last prompt token. SGLang returns that token with
    log-prob None, then exactly R scored response tokens. Requiring the
    IDs and row counts prevents silently shifting or truncating supervision.
    The one id SGLang does not echo is the last row of the vocabulary: its
    multimodal placeholder clip reports that row as 0 while the log-prob stays
    the row's own, so a recorded ``vocab_size - 1`` accepts a returned 0.
    """
    if not isinstance(result, Mapping) or not isinstance(result.get("meta_info"), Mapping):
        raise ValueError("teacher response is missing meta_info")
    meta = result["meta_info"]
    if meta.get("completion_tokens") != 0 or result.get("output_ids", []):
        raise ValueError("teacher scoring must not generate tokens")
    sampled = meta.get("input_token_logprobs")
    top_rows = meta.get("input_top_logprobs")
    if not isinstance(sampled, list) or not isinstance(top_rows, list):
        raise ValueError("teacher response is missing input log-prob rows")
    if len(sampled) != response_length + 1 or len(top_rows) != response_length + 1:
        raise ValueError("teacher log-prob row count does not match the recorded response")
    first = sampled[0]
    if (
        not isinstance(first, list)
        or len(first) < 2
        or first[0] is not None
        or first[1] != tokens[-response_length - 1]
        or top_rows[0] is not None
    ):
        raise ValueError("teacher response has an invalid leading prompt-token row")
    selected_ids: list[list[int]] = []
    selected_log_probs: list[list[float]] = []
    sampled_log_probs: list[float] = []
    list_types = {list}
    int_types = {int}
    float_types = {float}
    numeric_types = {float, int}
    isfinite = math.isfinite
    for token, sample, entries in zip(tokens[-response_length:], sampled[1:], top_rows[1:], strict=True):
        log_prob, actual_token = log_prob_entry(sample)
        if actual_token != token and not (actual_token == 0 and token == vocab_size - 1):
            raise ValueError("teacher log-prob token IDs do not match the recorded response")
        if type(entries) is not list or len(entries) != top_k:
            raise ValueError("teacher top-K row has the wrong number of entries")
        if not entries:
            selected_ids.append([])
            selected_log_probs.append([])
            sampled_log_probs.append(log_prob)
            continue
        if set(map(type, entries)) != list_types:
            raise ValueError("teacher log-prob entry must contain a log-prob and token ID")
        try:
            ids = [entry[1] for entry in entries]
            log_probs = [entry[0] for entry in entries]
        except IndexError as error:
            raise ValueError("teacher log-prob entry must contain a log-prob and token ID") from error
        if set(map(type, ids)) != int_types or min(ids) < 0:
            raise ValueError("teacher returned an invalid log-prob or token ID")
        if len(set(ids)) != top_k:
            raise ValueError("teacher top-K row contains duplicate token IDs")
        lp_types = set(map(type, log_probs))
        if lp_types != float_types:
            if not (lp_types <= numeric_types):
                raise ValueError("teacher returned an invalid log-prob or token ID")
            try:
                if max(log_probs) > 1e-5 or not all(map(isfinite, log_probs)):
                    raise ValueError("teacher returned an invalid log-prob or token ID")
                if int in lp_types:
                    log_probs = list(map(float, log_probs))
            except OverflowError as error:
                raise ValueError("teacher returned an invalid log-prob or token ID") from error
        elif max(log_probs) > 1e-5 or not all(map(isfinite, log_probs)):
            raise ValueError("teacher returned an invalid log-prob or token ID")
        selected_ids.append(ids)
        selected_log_probs.append(log_probs)
        sampled_log_probs.append(log_prob)
    return dict(zip(ENGINE_TEACHER_BATCH_KEYS, (selected_ids, selected_log_probs, sampled_log_probs), strict=True))


class TeacherEngine:
    """A synchronous, thread-safe client of the teacher engine backed by a pooled ``httpx.Client``.

    ``url`` is the SGLang teacher server origin, without a trailing slash.
    ``model_path`` is the checkpoint directory used for ``vocab_size`` and ``/model_info`` checks.
    ``timeout_seconds`` applies to each HTTP request phase.
    ``top_k`` is the number of top log-probabilities requested per response token.
    The client ignores environment proxies and does not follow redirects.
    Call ``close()`` or use a context manager to release pooled connections.
    """

    def __init__(self, *, url: str, model_path: str, timeout_seconds: float, top_k: int) -> None:
        self.url = url.rstrip("/")
        self.model_path = model_path
        self.timeout_seconds = timeout_seconds
        self.top_k = top_k
        self.vocab_size = teacher_vocab_size(model_path)
        self.close_lock = threading.Lock()
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            limits=httpx.Limits(
                max_connections=SCORING_CONCURRENCY,
                max_keepalive_connections=SCORING_CONCURRENCY,
            ),
            trust_env=False,
            follow_redirects=False,
        )

    def close(self) -> None:
        """Close the pooled HTTP client and release its open connections."""
        with self.close_lock:
            if not self.client.is_closed:
                self.client.close()

    def __enter__(self) -> TeacherEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def score(self, tokens: list[int], response_length: int) -> dict[str, Any]:
        """Score exact IDs with a prefill-only request; HTTP errors fail the batch."""
        if not 0 < response_length < len(tokens):
            raise ValueError("teacher scoring needs a nonempty prompt and response")
        body = {
            "input_ids": tokens,
            "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
            "return_logprob": True,
            "logprob_start_len": len(tokens) - response_length - 1,
            "top_logprobs_num": self.top_k,
        }
        response = self.client.post(self.url + "/generate", json=body)
        response.raise_for_status()
        result = response.json()
        return parse_teacher_scores(result, tokens, response_length, self.top_k, self.vocab_size)

    def validate_model(self) -> None:
        """Refuse an endpoint serving a different model than the validated tokenizer."""
        response = self.client.get(self.url + "/model_info")
        response.raise_for_status()
        info = response.json()
        actual = info.get("model_path") if isinstance(info, Mapping) else None
        if not isinstance(actual, str) or os.path.realpath(actual) != os.path.realpath(self.model_path):
            raise ValueError("teacher endpoint model_path does not match teacher_model_path")

    def prepare(self, rollout_data: dict[str, Any]) -> dict[str, float]:
        """Install all teacher columns atomically before a training job starts."""
        started = time.monotonic()
        self.validate_model()
        samples = list(zip(rollout_data["teacher_tokens"], rollout_data["response_lengths"], strict=True))
        with ThreadPoolExecutor(max_workers=SCORING_CONCURRENCY) as pool:
            rows = list(pool.map(lambda sample: self.score(*sample), samples))
        rollout_data.update({key: [row[key] for row in rows] for key in ENGINE_TEACHER_BATCH_KEYS})
        return {"perf/distill_teacher_time": time.monotonic() - started}
