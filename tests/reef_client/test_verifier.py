"""The separately distributed verifier writer and Reef's rollout reader must agree on calls.jsonl."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.verifier import CALLS_FILE, MAX_CALLS_FILE_BYTES, append_verifier_call
from tests.support.rollout_worker import rollout

from reef.evaluation.service.calls import MAX_VERIFIER_BYTES, verifier_output


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    text=st.text(max_size=60),
    label=st.none()
    | st.text(alphabet=st.characters(exclude_characters="\0", codec="utf-8"), min_size=1, max_size=200),
    status=st.sampled_from([400, 429, 502, 503]),
    duration=st.floats(min_value=0, max_value=120),
)
@example("雪\n\u2028🌊", "x" * 200, 502, 0.0)
def test_reef_reads_the_client_verifier_calls_in_order(text, label, status, duration):
    request = {"messages": [{"role": "user", "content": text}]}
    response = {
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }
    error = None if status == 502 else {"error": {"message": text}}
    assert MAX_CALLS_FILE_BYTES == MAX_VERIFIER_BYTES
    with TemporaryDirectory() as directory:
        trial = Path(directory)
        file = trial / CALLS_FILE.relative_to("/logs")
        assert append_verifier_call(request, response, started_at=2.5, duration_s=duration, file=file)
        assert append_verifier_call(
            {"input": text},
            error,
            started_at=3.0,
            duration_s=0.25,
            path="/v1/responses",
            status=status,
            label=label,
            file=file,
        )
        calls, trajectories, skipped = verifier_output(trial, rollout(repeat=1), attempt=3)
    assert (trajectories, skipped) == ([], 0)
    first, second = calls
    for index, call in enumerate(calls):
        summary = call.summary
        assert (summary.task_index, summary.repeat, summary.attempt, summary.caller, summary.index) == (
            2,
            1,
            3,
            "verifier",
            index,
        )
    assert (first.request, first.response) == (request, response)
    success = first.summary
    assert (success.status, success.path, success.label) == (200, "/v1/chat/completions", None)
    assert (success.started_at, success.duration_s) == (2.5, duration)
    assert (success.prompt_tokens, success.completion_tokens, success.finish_reason) == (7, 2, "stop")
    assert (second.request, second.response) == ({"input": text}, error)
    failure = second.summary
    assert (failure.status, failure.path, failure.label) == (status, "/v1/responses", label)
    assert (failure.started_at, failure.duration_s) == (3.0, 0.25)
    assert (failure.prompt_tokens, failure.completion_tokens, failure.finish_reason) == (None, None, None)
