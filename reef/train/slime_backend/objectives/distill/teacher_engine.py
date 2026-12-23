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
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral, Real
from typing import Any

import httpx

#: Negative infinity sentinel for fast log-prob validation without math.isfinite calls.
NEG_INF = float("-inf")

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
    """One SGLang log-prob entry, ``[log_prob, token_id, text]``, as a finite log-prob and a token id."""
    if type(value) is not list or len(value) < 2:
        raise ValueError("teacher log-prob entry must contain a log-prob and token ID")
    log_prob, token = value[0], value[1]
    lp_type = type(log_prob)
    if (
        (lp_type is float or lp_type is int)
        and type(token) is int
        and log_prob <= 1e-5
        and log_prob != NEG_INF
        and token >= 0
    ):
        return float(log_prob), token
    if (
        not isinstance(log_prob, Real)
        or isinstance(log_prob, bool)
        or not math.isfinite(log_prob)
        or float(log_prob) > 1e-5
        or not isinstance(token, Integral)
        or isinstance(token, bool)
        or token < 0
    ):
        raise ValueError("teacher returned an invalid log-prob or token ID")
    return float(log_prob), int(token)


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
    append_ids = selected_ids.append
    append_lps = selected_log_probs.append
    append_sampled = sampled_log_probs.append
    last_vocab_id = vocab_size - 1
    neg_inf = NEG_INF
    for token, sample, entries in zip(tokens[-response_length:], sampled[1:], top_rows[1:], strict=True):
        if type(sample) is list and len(sample) >= 2:
            s_lp, s_tok = sample[0], sample[1]
            s_lp_type = type(s_lp)
            if (
                (s_lp_type is float or s_lp_type is int)
                and type(s_tok) is int
                and s_lp <= 1e-5
                and s_lp != neg_inf
                and s_tok >= 0
            ):
                log_prob = float(s_lp)
                actual_token = s_tok
            else:
                log_prob, actual_token = log_prob_entry(sample)
        else:
            log_prob, actual_token = log_prob_entry(sample)
        if actual_token != token and not (actual_token == 0 and token == last_vocab_id):
            raise ValueError("teacher log-prob token IDs do not match the recorded response")
        if type(entries) is not list or len(entries) != top_k:
            raise ValueError("teacher top-K row has the wrong number of entries")
        ids: list[int] = []
        lps: list[float] = []
        push_id = ids.append
        push_lp = lps.append
        for entry in entries:
            if type(entry) is list and len(entry) >= 2:
                e_lp, e_tok = entry[0], entry[1]
                e_lp_type = type(e_lp)
                if (
                    (e_lp_type is float or e_lp_type is int)
                    and type(e_tok) is int
                    and e_lp <= 1e-5
                    and e_lp != neg_inf
                    and e_tok >= 0
                ):
                    push_lp(float(e_lp))
                    push_id(e_tok)
                    continue
            parsed_lp, parsed_id = log_prob_entry(entry)
            push_lp(parsed_lp)
            push_id(parsed_id)
        if len(set(ids)) != top_k:
            raise ValueError("teacher top-K row contains duplicate token IDs")
        append_ids(ids)
        append_lps(lps)
        append_sampled(log_prob)
    return dict(zip(ENGINE_TEACHER_BATCH_KEYS, (selected_ids, selected_log_probs, sampled_log_probs), strict=True))


class TeacherEngine:
    """A synchronous, bounded client of the teacher engine; the bound distillation family holds one for the run.

    Values: ``url`` is the stripped endpoint URL, ``model_path`` is the expected local model directory,
    ``timeout_seconds`` bounds each request, ``top_k`` is the number of top-K entries requested per response token,
    ``vocab_size`` is loaded from ``config.json``, and ``client`` is a persistent pooled ``httpx.Client``.
    Purpose: ``DistillAlgorithm.bind`` creates one per run to score batches concurrently over keep-alive connections
    until ``close()`` shuts down the connection pool.
    """

    def __init__(self, *, url: str, model_path: str, timeout_seconds: float, top_k: int) -> None:
        self.url = url.rstrip("/")
        self.model_path = model_path
        self.timeout_seconds = timeout_seconds
        self.top_k = top_k
        self.vocab_size = teacher_vocab_size(model_path)
        self.client = httpx.Client(
            timeout=timeout_seconds,
            limits=httpx.Limits(
                max_connections=SCORING_CONCURRENCY,
                max_keepalive_connections=SCORING_CONCURRENCY,
            ),
            trust_env=False,
        )

    def close(self) -> None:
        """Close the persistent HTTP connection pool."""
        self.client.close()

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
