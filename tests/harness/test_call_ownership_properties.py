"""A shared binding attributes each response to the thread that requested it."""

import io
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.runs.model_binding import ModelBinding
from reef.train.harness_backend.calls import JobCalls, RecordedBinding


# Fixes: a4518b4ce
@pytest.mark.unit
@settings(max_examples=15, deadline=None)
@given(st.lists(st.integers(1, 999), unique=True, min_size=2, max_size=5))
def test_shared_binding_retains_each_calls_response_and_usage(ids: list[int]) -> None:
    class Record(list):
        def append(self, entry):
            assert calls.lock.locked()
            super().append(entry)

    calls = JobCalls(record=Record())
    inner = ModelBinding(base_url="https://example.invalid", model="demo")
    recorded = RecordedBinding(inner, calls)
    finished = threading.Barrier(len(ids))
    chat = ModelBinding.chat

    def reply(request, timeout=None):
        i = int(json.loads(request.data)["messages"][0]["content"])
        result = {
            "id": f"answer-{i}",
            "choices": [{"message": {"role": "assistant", "content": f"reply-{i}"}}],
            "usage": {"prompt_tokens": 100 + i, "completion_tokens": 200 + i},
        }
        return io.BytesIO(json.dumps(result).encode())

    def rendezvous(binding, *args, **kwargs):
        result = chat(binding, *args, **kwargs)
        # Every thread has written its response before any thread reads it to construct the record.
        finished.wait(timeout=30)
        return result

    def invoke(i: int) -> str:
        return recorded.chat([{"role": "user", "content": str(i)}])

    with (
        patch.object(urllib.request, "urlopen", reply),
        patch.object(ModelBinding, "chat", rendezvous),
        ThreadPoolExecutor(max_workers=len(ids)) as pool,
    ):
        assert list(pool.map(invoke, ids)) == [f"reply-{i}" for i in ids]
    assert len(calls.entries) == len(ids)
    by_request = {int(entry["messages"][0]["content"]): entry for entry in calls.entries}
    for i in ids:
        assert by_request[i]["response"]["id"] == f"answer-{i}"
        assert by_request[i]["reply"] == f"reply-{i}"
        assert by_request[i]["usage"] == {"input_tokens": 100 + i, "output_tokens": 200 + i}
