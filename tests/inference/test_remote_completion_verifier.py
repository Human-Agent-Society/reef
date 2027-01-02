"""The answers that prove that an engine stopped a pinned generation."""

from __future__ import annotations

import json
import tracemalloc

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.inference.remote.pins import (
    StreamCompletionVerifier,
    generation_stopped,
    is_single_generation,
    is_vllm_usage_chunk,
    sglang_ended_generation,
)
from tests.support.remote_inference import SGLANG_QUEUE_FULL, final_frame_bytes


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_a_stream_proves_that_its_generation_stopped_only_when_it_ends_as_the_engine_ends_one(engine):
    done = b"data: [DONE]\n\n"
    final = b"data: " + final_frame_bytes(engine, text="café 中文 🚀") + b"\n\n"
    partial = (
        b'data: {"text": "hi"}\n\n'
        if engine == "sglang"
        else b'data: {"choices": [{"text": "hi", "finish_reason": null}]}\n\n'
    )
    bad_last = (
        b'data: {"meta_info": "stop"}\n\n'
        if engine == "sglang"
        else b'data: {"choices": [{"finish_reason": "stop"}, {"finish_reason": null}]}\n\n'
    )
    empty_last = b'data: {"meta_info": {}}\n\n' if engine == "sglang" else b'data: {"choices": []}\n\n'
    cases = [
        ("single_valid", final + done, True),
        ("single_valid_no_done", final, True),
        ("multi_valid", partial + partial + final + done, True),
        ("valid_with_trailing_whitespace", final + done + b"   \n", True),
        ("valid_with_trailing_comment_event", final + done + b": keepalive\n\n", True),
        ("valid_with_empty_data_event", b"data:\n\n" + b"data: \n\n" + final + done, True),
        (
            "valid_with_leading_spaces_and_tab",
            b"data:  " + final_frame_bytes(engine) + b"\n\ndata:\t" + final_frame_bytes(engine) + b"\n\n",
            True,
        ),
        ("valid_without_space_after_colon", b"data:" + final_frame_bytes(engine) + b"\n\n", True),
        ("valid_multiline_json_event", b'data: {"text": "a",\ndata: ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_leading_empty_data_line", b"data:\ndata: " + final_frame_bytes(engine) + b"\n\n", True),
        ("valid_crlf", (partial + final + done).replace(b"\n", b"\r\n"), True),
        ("valid_cr_only", (partial + final + done).replace(b"\n", b"\r"), True),
        ("valid_mixed_crlf_cr_cr", b"data: " + final_frame_bytes(engine) + b"\r\n\r\rdata: [DONE]\r\n\r\n", True),
        ("valid_trailing_crlf_cr", b"data: " + final_frame_bytes(engine) + b"\r\n\r", True),
        ("valid_form_feed_event_ignored", final + b"\x0c\n\n" + done, True),
        ("valid_form_feed_remainder", final + done + b"\x0c\r\n", True),
        ("valid_invalid_utf8_replaced", b'data: {"text": "\xff", ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_falsy_error_with_finish", b'data: {"error": "", ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_null_error_with_finish", b'data: {"error": null, ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_falsy_error_then_finish", b'data: {"error": ""}\n\n' + final + done, True),
        ("refusal_string", b'data: {"error": "bad"}\n\n', True),
        ("refusal_string_with_done", b'data: {"error": "bad"}\n\n' + done, True),
        ("refusal_dict", b'data: {"error": {"message": "bad"}}\n\n' + done, True),
        ("refusal_empty_string", b'data: {"error": ""}\n\n' + done, True),
        ("refusal_false", b'data: {"error": false}\n\n', True),
        ("refusal_zero", b'data: {"error": 0}\n\n', True),
        ("refusal_with_none_meta_info", b'data: {"error": "bad", "meta_info": null}\n\n', False),
        ("refusal_with_none_text", b'data: {"error": "bad", "text": null}\n\n', False),
        ("refusal_with_none_choices", b'data: {"error": "bad", "choices": null}\n\n', False),
        ("refusal_with_none_output_ids", b'data: {"error": "bad", "output_ids": null}\n\n', False),
        ("truthy_error_with_finish", b'data: {"error": "boom", ' + final_frame_bytes(engine)[1:] + b"\n\n", False),
        ("truthy_error_first_frame", b'data: {"error": "boom"}\n\n' + final + done, False),
        ("truthy_error_last_frame", final + b'data: {"error": "boom"}\n\n' + done, False),
        ("refusal_then_valid", b'data: {"error": "bad"}\n\n' + final + done, False),
        ("trailing_json_after_done", final + done + final, False),
        ("duplicate_done", final + done + done, False),
        ("trailing_unfinished_after_done", final + done + b"data: {}", False),
        ("done_only", done, False),
        ("double_space_done", final + b"data:  [DONE]\n\n", False),
        ("invalid_json", b"data: {not json}\n\n" + done, False),
        ("invalid_json_before_valid", b"data: {bad}\n\n" + final + done, False),
        ("double_empty_data_lines", b"data:\ndata:\n\n" + done, False),
        ("non_object_list", b"data: []\n\n" + done, False),
        ("non_object_number", b"data: 123\n\n" + done, False),
        ("non_object_string", b'data: "text"\n\n' + done, False),
        ("non_object_null", b"data: null\n\n" + done, False),
        ("non_object_bool", b"data: true\n\n" + done, False),
        ("truncated_no_blank_line", b"data: " + final_frame_bytes(engine) + b"\n", False),
        ("truncated_lone_cr", b"data: " + final_frame_bytes(engine) + b"\r", False),
        ("truncated_comment_at_eof", final + done + b": keepalive\n", False),
        ("truncated_incomplete_utf8", final + done + b"\xc3", False),
        ("nbsp_remainder", final + done + b"\xc2\xa0\n", False),
        ("missing_finish_reason_last", final + partial + done, False),
        ("bad_last_frame", bad_last + done, False),
        ("empty_last_frame", empty_last + done, False),
        ("empty_body", b"", False),
        ("whitespace_only", b"   \n\n", False),
        ("comment_only", b": ping\n\n", False),
    ]
    for name, body, expected in cases:
        for chunk_size in (len(body) or 1, 1, 2, 3, 7):
            verifier = StreamCompletionVerifier(engine)
            for offset in range(0, len(body), chunk_size):
                verifier.feed(body[offset : offset + chunk_size])
            result = verifier.finish()
            assert result is expected, f"{name} chunk_size={chunk_size}"
            assert verifier.finish() is expected, f"{name} repeat finish"
            with pytest.raises(RuntimeError, match="finished"):
                verifier.feed(b"")


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_stream_completion_verifier_splits_utf8_and_crlf_across_chunks(engine):
    frame = final_frame_bytes(engine, text="é中🚀")
    raw = b"data: " + frame + b"\r\n\r\ndata: [DONE]\r\n\r\n"
    # Split every byte boundary to cut mid-UTF-8 (2-, 3-, and 4-byte), mid-"data:", and between \r and \n.
    for split in range(1, len(raw)):
        verifier = StreamCompletionVerifier(engine)
        verifier.feed(raw[:split])
        verifier.feed(raw[split:])
        assert verifier.finish() is True, f"split={split}"
    crlf_first = raw.index(b"\r\n")
    verifier = StreamCompletionVerifier(engine)
    verifier.feed(raw[: crlf_first + 1])
    verifier.feed(raw[crlf_first + 1 : crlf_first + 3])
    verifier.feed(raw[crlf_first + 3 :])
    assert verifier.finish() is True
    # Also ensure a multi-byte character split immediately after a bare CR preserves the CR state.
    cr_utf8 = b"data: " + final_frame_bytes(engine, text="x") + b"\r\n\r\xc3\xa9\r\n\r\n"
    pos = cr_utf8.index(b"\xc3")
    verifier = StreamCompletionVerifier(engine)
    verifier.feed(cr_utf8[:pos])
    verifier.feed(cr_utf8[pos : pos + 1])
    verifier.feed(cr_utf8[pos + 1 :])
    assert verifier.finish() is True


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_a_json_answer_proves_that_its_generation_stopped_only_with_a_finish_reason_or_a_refusal(engine):
    valid = final_frame_bytes(engine)
    cases = [
        ("valid", valid, True),
        ("refusal", b'{"error": {"message": "bad"}}', True),
        ("refusal_empty_error", b'{"error": ""}', True),
        ("refusal_with_generation_key", b'{"error": "bad", "text": ""}', False),
        ("refusal_with_none_generation_key", b'{"error": "bad", "meta_info": null}', False),
        ("error_with_finish", b'{"error": "boom", ' + valid[1:], False),
        ("missing_finish", final_frame_bytes(engine, finish_reason=None), False),
        ("invalid_json", b"{", False),
        ("non_object", b"[1, 2]", False),
    ]
    for name, body, expected in cases:
        assert generation_stopped(body, engine) is expected, name


@pytest.mark.property
@given(
    status=st.sampled_from([500, 502, 503, 504]),
    answer=st.one_of(
        st.just(SGLANG_QUEUE_FULL),
        st.fixed_dictionaries(
            {},
            optional={
                "object": st.sampled_from(["error", "list"]),
                "message": st.one_of(st.text(max_size=5), st.none()),
                "code": st.sampled_from([500, 503, "no_available_workers"]),
                "error": st.one_of(st.none(), st.just({"code": "no_available_workers", "message": "none"})),
            },
        ),
    ),
    prompt=st.sampled_from(
        [{"text": "a"}, {"input_ids": [1, 2]}, {"text": ["a", "b"]}, {"input_ids": [[1], [2]]}, {}]
    ),
    samples=st.sampled_from(
        [{}, {"sampling_params": {}}, {"sampling_params": {"n": 1}}, {"sampling_params": {"n": 2}}]
    ),
    cut=st.integers(0, 3),
)
def test_only_sglangs_own_503_for_one_generation_proves_that_it_ended(status, answer, prompt, samples, cut):
    body = json.dumps(answer).encode()
    body = body[: len(body) - cut]
    batch = not prompt or any(isinstance(value, list) and not isinstance(value[0], int) for value in prompt.values())
    own = {"object": "error", "code": 503}.items() <= answer.items() and isinstance(answer.get("message"), str)
    expected = (
        status == 503
        and not cut
        and not batch
        and samples.get("sampling_params", {}).get("n", 1) == 1
        and own
        and "error" not in answer
    )
    assert sglang_ended_generation(status, body, single=is_single_generation({**prompt, **samples})) is expected


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_stream_completion_verifier_constant_memory_on_large_stream(engine):
    chunk_frame = b"data: " + final_frame_bytes(engine, text="x" * 100, finish_reason=None) + b"\n\n"
    final_frame = b"data: " + final_frame_bytes(engine, text="done", finish_reason="stop") + b"\n\n"
    done_frame = b"data: [DONE]\n\n"
    frame_count = 10_000
    verifier = StreamCompletionVerifier(engine)
    tracemalloc.start()
    try:
        for _ in range(frame_count - 1):
            verifier.feed(chunk_frame)
            assert not verifier.line_parts
            assert not verifier.data_lines
        # Mid-frame split keeps at most one frame buffered.
        half = len(final_frame) // 2
        verifier.feed(final_frame[:half])
        assert sum(len(part) for part in verifier.line_parts) == half
        verifier.feed(final_frame[half:])
        verifier.feed(done_frame)
        assert verifier.finish() is True
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    total_bytes = len(chunk_frame) * (frame_count - 1) + len(final_frame) + len(done_frame)
    assert total_bytes > 1_000_000
    assert verifier.frame_count == frame_count
    assert peak_bytes < 64 * 1024


def test_vllm_usage_chunk_preserves_prior_finish_reason_without_proving_completion():
    usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    done = b"data: [DONE]\n\n"
    finish = b"data: " + final_frame_bytes("vllm", finish_reason="stop") + b"\n\n"
    partial = b"data: " + final_frame_bytes("vllm", finish_reason=None) + b"\n\n"
    usage_frame = b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n"
    error_usage = b"data: " + json.dumps({"choices": [], "usage": usage, "error": "boom"}).encode() + b"\n\n"
    empty_error_usage = b"data: " + json.dumps({"choices": [], "usage": usage, "error": ""}).encode() + b"\n\n"
    empty_choices = b'data: {"choices": []}\n\n'

    assert is_vllm_usage_chunk({"choices": [], "usage": usage}) is True
    assert is_vllm_usage_chunk({"choices": [], "usage": usage, "error": None}) is True
    assert is_vllm_usage_chunk({"choices": [], "usage": usage, "error": ""}) is False
    assert is_vllm_usage_chunk({"choices": [], "usage": usage, "error": "boom"}) is False
    assert is_vllm_usage_chunk({"choices": []}) is False
    assert is_vllm_usage_chunk({"choices": [{"finish_reason": "stop"}], "usage": usage}) is False

    cases = [
        ("vllm", finish + usage_frame + done, True),
        ("vllm", partial + finish + usage_frame + done, True),
        ("vllm", usage_frame + done, False),
        ("vllm", partial + usage_frame + done, False),
        ("vllm", finish + error_usage + done, False),
        ("vllm", finish + empty_error_usage + done, False),
        ("vllm", finish + usage_frame + partial + done, False),
        ("vllm", finish + empty_choices + done, False),
        ("sglang", b"data: " + final_frame_bytes("sglang") + b"\n\n" + usage_frame + done, False),
    ]
    for engine_name, body, expected in cases:
        verifier = StreamCompletionVerifier(engine_name)
        verifier.feed(body)
        assert verifier.finish() is expected, (engine_name, body)


# Fixes: 83f77f4a8
@given(st.booleans(), st.integers(0, 100000), st.integers(0, 100000), st.integers(1, 64))
def test_vllm_usage_trailer_preserves_completion_across_transport_boundaries(finished, prompt, generated, width):
    usage = {"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated}
    frame = final_frame_bytes("vllm", finish_reason="stop" if finished else None)
    trailer = json.dumps({"choices": [], "usage": usage}).encode()
    body = b"data: " + frame + b"\n\ndata: " + trailer + b"\n\ndata: [DONE]\n\n"
    verifier = StreamCompletionVerifier("vllm")
    for offset in range(0, len(body), width):
        verifier.feed(body[offset : offset + width])
    assert verifier.finish() is finished
