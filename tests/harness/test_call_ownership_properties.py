"""A shared binding attributes each response to the thread that requested it."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.runs.model_binding import ModelBinding, ModelBindingError
from reef.train.harness_backend.calls import JobCalls, RecordedBinding, call_tokens


# Fixes: a4518b4ce
@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.integers(1, 999), unique=True, min_size=2, max_size=5))
def test_overlapping_http_replies_and_a_failed_followup_keep_per_thread_token_totals(ids: list[int]) -> None:
    class Record(list):
        def append(self, entry):
            assert calls.lock.locked()
            super().append(entry)

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            i = int(payload["messages"][0]["content"])
            if i < 0:
                self.send_error(503, "provider unavailable")
                return
            result = {
                "id": f"answer-{i}",
                "choices": [{"message": {"role": "assistant", "content": f"reply-{i}"}}],
                "usage": {"prompt_tokens": 100 + i, "completion_tokens": 200 + i},
            }

            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    calls = JobCalls(record=Record())
    inner = ModelBinding(base_url=f"http://127.0.0.1:{server.server_port}", model="demo")
    recorded = RecordedBinding(inner, calls)
    finished = threading.Barrier(len(ids))
    chat = ModelBinding.chat

    def rendezvous(binding, *args, **kwargs):
        result = chat(binding, *args, **kwargs)
        # Every thread has written its response before any thread reads it to construct the record.
        finished.wait(timeout=30)
        return result

    def invoke(i: int) -> str:
        reply = recorded.chat([{"role": "user", "content": str(i)}])
        with pytest.raises(ModelBindingError, match="503"):
            recorded.chat([{"role": "user", "content": str(-i)}])
        assert recorded.last_response() is None
        return reply

    thread.start()
    try:
        with patch.object(ModelBinding, "chat", rendezvous), ThreadPoolExecutor(max_workers=len(ids)) as pool:
            assert list(pool.map(invoke, ids)) == [f"reply-{i}" for i in ids]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert len(calls.entries) == 2 * len(ids)
    assert call_tokens(calls.entries) == (100 * len(ids) + sum(ids), 200 * len(ids) + sum(ids))
    by_request = {int(entry["messages"][0]["content"]): entry for entry in calls.entries}
    for i in ids:
        assert by_request[i]["response"]["id"] == f"answer-{i}"
        assert by_request[i]["reply"] == f"reply-{i}"
        assert by_request[i]["usage"] == {"input_tokens": 100 + i, "output_tokens": 200 + i}

        assert "503" in by_request[-i]["error"]
        assert {"response", "usage", "reply"}.isdisjoint(by_request[-i])
