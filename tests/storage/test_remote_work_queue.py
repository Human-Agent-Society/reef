"""Client failures must not look like absent tasks or change the addressed task."""

import json
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from reef.storage.coordination.queue_wire import task_response
from reef.storage.coordination.remote import RemoteQueueSizeError, RemoteQueueUnavailableError, RemoteWorkQueue
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import NewWork, WorkItem


@pytest.mark.parametrize(
    "body",
    [b"Not Found", b"<html>upstream unavailable</html>", b"{}", b'{"error":{"code":"route_not_found"}}'],
)
def test_proxy_404_does_not_hide_a_missing_queue_endpoint(body):
    def respond(request):
        return httpx.Response(404, content=body)

    with (
        closing(
            RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
        ) as queue,
        pytest.raises(RemoteQueueUnavailableError),
    ):
        queue.read("jobs", "job-1")


def test_only_the_explicit_not_found_error_means_the_task_is_absent():
    def respond(request):
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "unknown queue or task"}})

    with closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
    ) as queue:
        assert queue.read("jobs", "job-1") is None


def test_control_lease_conflicts_preserve_the_domain_exception():
    def respond(request):
        return httpx.Response(409, json={"error": {"code": "control_lease_lost", "message": "lease expired"}})

    with (
        closing(
            RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
        ) as queue,
        pytest.raises(ControlLeaseConflictError, match="lease expired"),
    ):
        queue.request_json("POST", "/serving/recover", {})


@pytest.mark.parametrize("item_id", [".", "..", "../job", "job/../other", "job/./part", "job\\..\\other"])
def test_dot_segment_identifiers_are_rejected_before_submission_or_lookup(item_id):
    def unexpected(request):
        pytest.fail("an ambiguous task identifier must not reach HTTP")

    with closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(unexpected))
    ) as queue:
        with pytest.raises(ValueError, match="dot path segments"):
            queue.append(NewWork("jobs", item_id, "scenario", "training_job:tinker", {}))
        with pytest.raises(ValueError, match="dot path segments"):
            queue.read("jobs", item_id)
        with pytest.raises(ValueError, match="dot path segments"):
            queue.read_items("jobs", [item_id])
        with pytest.raises(ValueError, match="dot path segments"):
            queue.cancel_items("jobs", [item_id], "cancelled")
        with pytest.raises(ValueError, match="dot path segments"):
            queue.read(item_id, "job-1")


@pytest.mark.parametrize(
    "url",
    [
        " https://data.example.test",
        "https://data.example.test/ba\nse",
        "https://data.example.test/ba\x00se",
        "https://data.example.test\\@other.example.test",
        "https://data.example.test?",
        "https://data.example.test/#",
        "https://data.example.test:/base",
        "https://data.example.test:0/base",
        "https://data.example.test:65536/base",
        "https://data.example.test:invalid/base",
        "https://data.example.test//base",
        "https://data.example.test/base/../other",
        "https://data.example.test/./base",
        "https://data.example.test/base/%2e%2e",
        "https://data.example.test/%2Fother",
        "https://d%61ta.example.test/base",
    ],
)
def test_ambiguous_base_urls_are_rejected(url):
    with pytest.raises(ValueError):
        RemoteWorkQueue(url, token="example")


def test_base_prefix_and_literal_reserved_identifier_characters_are_preserved():
    paths = []

    def respond(request):
        paths.append(request.url.raw_path)
        return httpx.Response(404, json={"error": {"code": "not_found"}})

    with closing(
        RemoteWorkQueue(
            "https://data.example.test/deployment/", token="example", transport=httpx.MockTransport(respond)
        )
    ) as queue:
        assert queue.read("jobs", "job/part %2e?x#y") is None
    assert paths == [b"/deployment/internal/v1/queues/jobs/tasks/job%2Fpart%20%252e%3Fx%23y"]


def test_transient_and_invalid_responses_release_the_single_pooled_connection():
    connections = []
    replies = [
        (503, b"temporarily unavailable"),
        (404, b"proxy route not found"),
        (404, json.dumps({"error": {"code": "not_found"}}).encode()),
    ]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            connections.append(self.client_address)
            status, body = replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        transport = httpx.HTTPTransport(limits=httpx.Limits(max_connections=1, max_keepalive_connections=1))
        try:
            with closing(
                RemoteWorkQueue(
                    f"http://127.0.0.1:{server.server_port}",
                    token="example",
                    timeout_seconds=1,
                    retries=1,
                    transport=transport,
                )
            ) as queue:
                with pytest.raises(RemoteQueueUnavailableError):
                    queue.read("jobs", "first")
                assert queue.read("jobs", "second") is None
        finally:
            server.shutdown()
            thread.join()
    assert len(connections) == 3
    assert len(set(connections)) == 1


def queued_item(sequence: int) -> WorkItem:
    return WorkItem(
        "jobs",
        f"job-{sequence}",
        "scenario",
        "training_job:tinker",
        {},
        created_sequence=sequence,
        changed_sequence=sequence + 1000,
    )


def test_search_walks_creation_order_and_preserves_filters_on_each_page():
    stored = tuple(queued_item(sequence) for sequence in range(1, 252))
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        remaining = [item for item in stored if item.created_sequence > body["after_sequence"]]
        return httpx.Response(
            200,
            json={
                "items": [task_response(item) for item in remaining[: body["limit"]]],
                "has_more": len(remaining) > body["limit"],
            },
        )

    with closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
    ) as queue:
        found = queue.items("jobs", scenario="scenario", kind="training_job:tinker", id_prefix="job-", payload=False)
    assert found == stored
    assert [(body["after_sequence"], body["limit"]) for body in requests] == [(0, 200), (200, 200)]
    assert all(
        (body["scenario"], body["kind"], body["id_prefix"], body["payload"])
        == ("scenario", "training_job:tinker", "job-", False)
        for body in requests
    )


def test_changes_uses_change_order_and_never_exceeds_the_total_requested_limit():
    stored = tuple(queued_item(sequence) for sequence in range(1, 301))
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        remaining = [item for item in stored if item.changed_sequence > body["after_sequence"]]
        return httpx.Response(
            200,
            json={
                "items": [task_response(item) for item in remaining[: body["limit"]]],
                "has_more": len(remaining) > body["limit"],
            },
        )

    with closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
    ) as queue:
        assert queue.read_changes("jobs", 1000, limit=250) == stored[:250]
    assert [(body["after_sequence"], body["limit"]) for body in requests] == [(1000, 200), (1200, 50)]


@pytest.mark.parametrize("action", ["search", "changes"])
def test_oversized_pages_shrink_without_skipping_items(action):
    stored = tuple(queued_item(sequence) for sequence in range(1, 71))
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if body["limit"] > 50:
            return httpx.Response(413, content=b"response too large")
        remaining = [
            item
            for item in stored
            if (item.created_sequence if action == "search" else item.changed_sequence) > body["after_sequence"]
        ]
        return httpx.Response(
            200,
            json={
                "items": [task_response(item) for item in remaining[: body["limit"]]],
                "has_more": len(remaining) > body["limit"],
            },
        )

    with closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
    ) as queue:
        found = queue.items("jobs") if action == "search" else queue.read_changes("jobs", 1000, limit=200)
    assert found == stored
    assert [body["limit"] for body in requests] == [200, 100, 50, 50]
    start = 0 if action == "search" else 1000
    assert [body["after_sequence"] for body in requests] == [start, start, start, start + 50]


def test_batch_reads_split_oversized_batches_and_keep_repeated_ids_in_input_order():
    stored = {f"job-{sequence}": queued_item(sequence) for sequence in range(1, 221)}
    item_ids = (
        [f"job-{sequence}" for sequence in range(1, 221)]
        + ["missing", "job-1"]
        + [f"job-{sequence}" for sequence in range(1, 221)]
    )
    batches = []

    def respond(request):
        body = json.loads(request.content)
        batch = body["task_ids"]
        batches.append(batch)
        assert body["payload"] is False
        if len(batch) > 80:
            return httpx.Response(413, json={"error": {"code": "limit_exceeded"}})
        return httpx.Response(
            200, json={"items": [task_response(stored[item_id]) for item_id in batch if item_id in stored]}
        )

    with closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
    ) as queue:
        found = queue.read_items("jobs", item_ids, payload=False)
    assert found == tuple(stored[item_id] for item_id in item_ids if item_id in stored)
    assert [len(batch) for batch in batches[:3]] == [200, 100, 50]
    assert all(len(batch) <= 200 for batch in batches)


@pytest.mark.parametrize("action", ["search", "changes", "read-batch"])
def test_one_oversized_item_stops_size_retries(action):
    limits = []

    def respond(request):
        body = json.loads(request.content)
        limits.append(len(body["task_ids"]) if action == "read-batch" else body["limit"])
        return httpx.Response(413, content=b"item too large")

    with (
        closing(
            RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
        ) as queue,
        pytest.raises(RemoteQueueSizeError),
    ):
        if action == "search":
            queue.items("jobs")
        elif action == "changes":
            queue.read_changes("jobs", 0)
        else:
            queue.read_items("jobs", ["job-1"])
    assert limits[-1] == 1
    assert len(limits) <= 8


@pytest.mark.parametrize("invalid_page", ["repeated", "empty", "invalid_flag"])
def test_invalid_paging_responses_cannot_loop(invalid_page):
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "items": [] if invalid_page == "empty" else [task_response(queued_item(1))],
                "has_more": "true" if invalid_page == "invalid_flag" else True,
            },
        )

    with (
        closing(
            RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
        ) as queue,
        pytest.raises(ValueError),
    ):
        queue.items("jobs")
    assert calls <= 2


def test_a_response_without_has_more_is_one_final_page():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"items": [task_response(queued_item(1))]})

    with closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
    ) as queue:
        assert queue.items("jobs") == (queued_item(1),)
    assert calls == 1
