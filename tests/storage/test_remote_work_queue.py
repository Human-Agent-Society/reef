"""Client failures must not look like absent tasks or change the addressed task."""

import json
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import cycle

import httpx
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.http.data import task_incarnation, task_response, utc_time
from reef.core.http.resources import RESOURCES
from reef.core.work.queue import NewWork, WorkItem
from reef.data import client_reads
from reef.data.client import RemoteWorkQueue
from reef.data.http_client import RemoteQueueSizeError, RemoteQueueUnavailableError
from reef.data.wire import claim_for
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import PrefixChanges, WorkBacklog, WorkConflictError


def remote_queue(respond: Callable[[httpx.Request], httpx.Response]) -> AbstractContextManager[RemoteWorkQueue]:
    """A queue client of a data service that answers each request with ``respond``; the context closes it."""
    return closing(
        RemoteWorkQueue("https://data.example.test", token="example", transport=httpx.MockTransport(respond))
    )


@pytest.mark.parametrize(
    "body",
    [b"Not Found", b"<html>upstream unavailable</html>", b"{}", b'{"error":{"code":"route_not_found"}}'],
)
def test_proxy_404_does_not_hide_a_missing_queue_endpoint(body):
    def respond(request):
        return httpx.Response(404, content=body)

    with remote_queue(respond) as queue, pytest.raises(RemoteQueueUnavailableError):
        queue.read("jobs", "job-1")


def test_only_the_explicit_not_found_error_means_the_task_is_absent():
    def respond(request):
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "unknown queue or task"}})

    with remote_queue(respond) as queue:
        assert queue.read("jobs", "job-1") is None


def test_control_lease_conflicts_preserve_the_domain_exception():
    def respond(request):
        return httpx.Response(409, json={"error": {"code": "control_lease_lost", "message": "lease expired"}})

    with remote_queue(respond) as queue, pytest.raises(ControlLeaseConflictError, match="lease expired"):
        queue.http.request_json("POST", "/serving/recover", {})


@pytest.mark.parametrize("item_id", [".", "..", "../job", "job/../other", "job/./part", "job\\..\\other"])
def test_dot_segment_identifiers_are_rejected_before_submission_or_lookup(item_id):
    def unexpected(request):
        pytest.fail("an ambiguous task identifier must not reach HTTP")

    with remote_queue(unexpected) as queue:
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
    assert paths == [b"/deployment/internal/v1/training/jobs/job%2Fpart%20%252e%3Fx%23y"]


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
        assert request.url.path == "/internal/v1/training/jobs/search"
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

    with remote_queue(respond) as queue:
        found = queue.items("jobs", scenario="scenario", kind="training_job:tinker", id_prefix="job-", payload=False)
    assert found == stored
    assert [(body["after_sequence"], body["limit"]) for body in requests] == [(0, 200), (200, 200)]
    assert all(
        (body["scenario"], body["operation"], body["id_prefix"], body["payload"])
        == ("scenario", "tinker", "job-", False)
        and "states" not in body
        for body in requests
    )


def test_items_sends_states_when_filtered_and_rejects_invalid_states():
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(200, json={"items": [task_response(queued_item(1))], "has_more": False})

    with remote_queue(respond) as queue:
        found = queue.items("jobs", scenario="scenario", states=("assigned", "running", "assigned"), payload=False)
        with pytest.raises(ValueError):
            queue.items("jobs", states=())
        with pytest.raises(ValueError):
            queue.items("jobs", states=("bogus",))
    assert len(found) == 1
    assert requests[0]["states"] == ["assigned", "running"]
    assert len(requests) == 1


def test_a_backlog_reads_the_counts_of_the_data_service_and_refuses_an_invalid_answer():
    answers = [
        {"ready": 2, "waiting": 1, "held": 3, "oldest_ready_age_seconds": 4.5},
        {"ready": 0, "waiting": 0, "held": 0, "oldest_ready_age_seconds": None},
        {"ready": 1, "waiting": 0, "held": 0, "oldest_ready_age_seconds": None},
        {"ready": 1, "waiting": 0, "held": 0},
        {},
    ]
    requests = []

    def respond(request):
        assert request.url.path == "/internal/v1/training/jobs/backlog"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=answers[len(requests) - 1])

    with remote_queue(respond) as queue:
        assert queue.backlog("jobs") == WorkBacklog(2, 1, 3, 4.5)
        assert queue.backlog("jobs", kinds=["training_job:tinker"]) == WorkBacklog(0, 0, 0, None)
        for _ in answers[2:]:
            with pytest.raises(ValueError):
                queue.backlog("jobs")
        with pytest.raises(ValueError, match="not a string"):
            queue.backlog("jobs", kinds="training_job:tinker")
    assert requests == [{}, {"operations": ["tinker"]}, {}, {}, {}]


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

    with remote_queue(respond) as queue:
        assert queue.read_changes("jobs", 1000, limit=250) == stored[:250]
    assert [(body["after_sequence"], body["limit"]) for body in requests] == [(1000, 200), (1200, 50)]


def test_prefix_changes_read_the_changes_of_the_queue_and_the_whole_set_only_when_they_are_too_many(monkeypatch):
    def item(sequence: int, changed: int, *, item_id: str | None = None, scenario: str = "scenario") -> WorkItem:
        return replace(
            queued_item(sequence), id=item_id or f"job-{sequence}", scenario=scenario, changed_sequence=changed
        )

    stored = [item(1, 11), item(2, 12), item(3, 13), item(4, 14, item_id="other-4"), item(5, 15, scenario="other")]
    routes: list[str] = []

    def respond(request):
        route = request.url.path.rsplit("/", 1)[1]
        routes.append(route)
        body = json.loads(request.content)
        of_set = [entry for entry in stored if entry.scenario == "scenario" and entry.id.startswith("job-")]
        if route == "prefix-state-counts":
            assert (body["scenario"], body["operation"], body["id_prefix"]) == ("scenario", "tinker", "job-")
            return httpx.Response(200, json={"counts": {"queued": [len(of_set), max(e.id for e in of_set), False]}})
        if route == "search":
            found = sorted(
                (entry for entry in of_set if entry.created_sequence > body["after_sequence"]),
                key=lambda entry: entry.created_sequence,
            )
        else:
            found = sorted(
                (entry for entry in stored if entry.changed_sequence > body["after_sequence"]),
                key=lambda entry: entry.changed_sequence,
            )
        return httpx.Response(
            200,
            json={
                "items": [task_response(entry) for entry in found[: body["limit"]]],
                "has_more": len(found) > body["limit"],
            },
        )

    asked = {"scenario": "scenario", "kind": "training_job:tinker", "id_prefix": "job-"}
    with remote_queue(respond) as queue:
        # The first read is the whole set, after it found the newest change of the queue: the changes of a queue
        # from 0 are its whole history.
        first = queue.prefix_changes("jobs", 0, **asked)
        assert (first.count, [entry.id for entry in first.items], first.sequence) == (
            3,
            ["job-1", "job-2", "job-3"],
            15,
        )
        assert set(routes[:-1]) == {"changes"} and routes[-1] == "search"
        # Later reads take the changes of the queue, keep those of the set, and go on after the last of them all.
        stored[1] = item(2, 16)
        stored.append(item(6, 17))
        stored.append(item(7, 18, item_id="other-7"))
        del routes[:]
        second = queue.prefix_changes("jobs", first.sequence, **asked)
        assert (second.count, [entry.id for entry in second.items], second.sequence) == (4, ["job-2", "job-6"], 18)
        assert routes == ["changes", "prefix-state-counts"]
        assert all(entry.payload == {} for entry in second.items)
        assert queue.prefix_changes("jobs", second.sequence, **asked) == PrefixChanges(4, (), 18)
        # With too many changes the answer is the whole set, and the next read goes on after the changes read.
        monkeypatch.setattr(client_reads, "READ_PAGE_SIZE", 1)
        monkeypatch.setattr(client_reads, "PREFIX_FEED_LIMIT", 2)
        stored.extend([item(8, 19), item(9, 20, item_id="other-9"), item(10, 21)])
        del routes[:]
        third = queue.prefix_changes("jobs", second.sequence, **asked)
        assert (third.count, len(third.items), third.sequence) == (6, 6, 20)
        assert routes[:2] == ["changes", "changes"] and set(routes[2:]) == {"search"}
        del routes[:]
        fourth = queue.prefix_changes("jobs", third.sequence, **asked)
        assert (fourth.count, [entry.id for entry in fourth.items], fourth.sequence) == (6, ["job-10"], 21)
        assert routes == ["changes", "prefix-state-counts"]


def test_prefix_changes_never_go_past_a_change_that_a_search_page_missed():
    """The search reads its pages one after the other. A rollout of the first page that changes before a later page
    is read has its change found by the next read."""
    stored = {
        f"job-{index}": replace(queued_item(index), id=f"job-{index}", changed_sequence=10 + index) for index in (1, 2)
    }
    searched: list[int] = []

    def respond(request):
        route = request.url.path.rsplit("/", 1)[1]
        body = json.loads(request.content)
        if route == "prefix-state-counts":
            return httpx.Response(200, json={"counts": {"queued": [len(stored), "job-2", False]}})
        if route == "search":
            searched.append(body["after_sequence"])
            if len(searched) == 2:
                # Between the two pages: job-1, already read, changes, then job-2 changes.
                stored["job-1"] = replace(stored["job-1"], changed_sequence=13, metadata={"seen": "late"})
                stored["job-2"] = replace(stored["job-2"], changed_sequence=14)
            found = [entry for entry in stored.values() if entry.created_sequence > body["after_sequence"]]
        else:
            found = [entry for entry in stored.values() if entry.changed_sequence > body["after_sequence"]]
        found.sort(key=lambda entry: entry.created_sequence if route == "search" else entry.changed_sequence)
        page = found[: min(body["limit"], 1)] if route == "search" else found[: body["limit"]]
        return httpx.Response(
            200, json={"items": [task_response(entry) for entry in page], "has_more": len(found) > len(page)}
        )

    asked = {"scenario": "scenario", "kind": "training_job:tinker", "id_prefix": "job-"}
    with remote_queue(respond) as queue:
        first = queue.prefix_changes("jobs", 0, **asked)
        assert [entry.metadata for entry in first.items] == [{}, {}]
        second = queue.prefix_changes("jobs", first.sequence, **asked)
        assert {entry.id: entry.metadata for entry in second.items}["job-1"] == {"seen": "late"}


def test_prefix_changes_ask_for_a_bounded_number_of_pages_when_the_same_items_keep_changing(monkeypatch):
    """The server halves each page for its size, and two items change before each page, so the queue always has
    more changes. The read stops after a bounded number of pages, and reads the whole set after them."""
    monkeypatch.setattr(client_reads, "READ_PAGE_SIZE", 2)
    monkeypatch.setattr(client_reads, "PREFIX_FEED_LIMIT", 6)
    changed = [replace(queued_item(index), id=f"job-{index}", changed_sequence=10 + index) for index in (1, 2)]
    routes: list[str] = []

    def respond(request):
        route = request.url.path.rsplit("/", 1)[1]
        body = json.loads(request.content)
        routes.append(f"{route}:{body.get('limit')}")
        assert len(routes) < 20, "the read of the changes does not end"
        if route == "prefix-state-counts":
            return httpx.Response(200, json={"counts": {"queued": [len(changed), "job-2", False]}})
        if route == "search":
            return httpx.Response(200, json={"items": [task_response(entry) for entry in changed], "has_more": False})
        if body["limit"] > 1:
            return httpx.Response(413, content=b"response too large")
        # The two items change again before each page, so the queue always has more changes.
        newest = max(entry.changed_sequence for entry in changed)
        changed[:] = [replace(entry, changed_sequence=newest + offset) for offset, entry in enumerate(changed, 1)]
        return httpx.Response(200, json={"items": [task_response(changed[0])], "has_more": True})

    asked = {"scenario": "scenario", "kind": "training_job:tinker", "id_prefix": "job-"}
    with remote_queue(respond) as queue:
        later = queue.prefix_changes("jobs", 11, **asked)
    assert routes == ["changes:2", "changes:1"] * 3 + ["search:2"]
    assert later == PrefixChanges(2, tuple(changed), changed[0].changed_sequence, complete=True)


@pytest.mark.property
@settings(deadline=None)
@given(
    st.lists(st.integers(0, 3), max_size=12),
    st.lists(st.tuples(st.integers(1, 9), st.booleans()), min_size=1, max_size=12),
    st.sampled_from([0, *range(9, 22)]),
)
def test_prefix_changes_hide_no_change_when_the_server_shortens_its_pages(changes, pages, after):
    """Each change of a job comes back, whatever size the server cuts each page to and whatever it refuses first."""
    stored: dict[str, WorkItem] = {}
    for sequence, index in enumerate(changes, 10):
        stored[f"job-{index}"] = replace(queued_item(index + 1), id=f"job-{index}", changed_sequence=sequence)
    answers = cycle(pages)

    def respond(request):
        route = request.url.path.rsplit("/", 1)[1]
        body = json.loads(request.content)
        if route == "prefix-state-counts":
            return httpx.Response(200, json={"counts": {"queued": [len(stored), "job-3", False]} if stored else {}})
        key = "created_sequence" if route == "search" else "changed_sequence"
        found = sorted(
            (item for item in stored.values() if getattr(item, key) > body["after_sequence"]),
            key=lambda item: getattr(item, key),
        )
        size, refuses = next(answers)
        if refuses and min(body["limit"], len(found)) > size:
            return httpx.Response(413, content=b"response too large")
        page = found[: min(body["limit"], size)]
        return httpx.Response(
            200, json={"items": [task_response(item) for item in page], "has_more": len(found) > len(page)}
        )

    with remote_queue(respond) as queue:
        asked = {"scenario": "scenario", "kind": "training_job:tinker", "id_prefix": "job-"}
        read = queue.prefix_changes("jobs", after, **asked)
    assert read.count == len(stored)
    assert {item.id: item.changed_sequence for item in read.items if item.changed_sequence > after} == {
        item.id: item.changed_sequence for item in stored.values() if item.changed_sequence > after
    }


def test_prefix_changes_read_the_whole_set_when_a_change_of_the_queue_cannot_be_read():
    stored = [replace(queued_item(index), id=f"job-{index}", changed_sequence=10 + index) for index in (1, 2)]
    refused: set[str] = set()
    unavailable: set[str] = set()

    def respond(request):
        route = request.url.path.rsplit("/", 1)[1]
        body = json.loads(request.content)
        if route in unavailable:
            return httpx.Response(503, content=b"temporarily unavailable")
        if route in refused:
            # A change of another item of the queue is larger than any response, or the count fails.
            return httpx.Response(413, content=b"response too large")
        if route == "prefix-state-counts":
            return httpx.Response(200, json={"counts": {"queued": [len(stored), "job-2", False]}})
        if route == "search":
            return httpx.Response(200, json={"items": [task_response(entry) for entry in stored], "has_more": False})
        found = [entry for entry in stored if entry.changed_sequence > body["after_sequence"]]
        page = [task_response(entry) for entry in found[: body["limit"]]]
        return httpx.Response(200, json={"items": page, "has_more": len(found) > body["limit"]})

    asked = {"scenario": "scenario", "kind": "training_job:tinker", "id_prefix": "job-"}
    with remote_queue(respond) as queue:
        whole = PrefixChanges(2, tuple(stored), 11, complete=True)
        for route in ("changes", "prefix-state-counts"):
            refused.add(route)
            assert queue.prefix_changes("jobs", 11, **asked) == whole
            refused.clear()
        # A route that does not answer after its retries.
        unavailable.add("changes")
        assert queue.prefix_changes("jobs", 11, **asked) == whole
        unavailable.clear()
        # The first read: no change of the queue is found, so the next read is a first read again.
        refused.add("changes")
        assert queue.prefix_changes("jobs", 0, **asked) == PrefixChanges(2, tuple(stored), 0, complete=True)


def test_changes_keeps_the_latest_row_when_an_item_changes_between_pages():
    first_page = tuple(queued_item(sequence) for sequence in range(1, 201))
    updated = replace(first_page[0], changed_sequence=1201, metadata={"observed": "latest"})
    next_item = replace(queued_item(201), changed_sequence=1202)
    last_item = replace(queued_item(202), changed_sequence=1203)
    pages = {1000: first_page, 1200: (updated, next_item), 1202: (last_item,)}
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append((body["after_sequence"], body["limit"]))
        page = pages[body["after_sequence"]]
        return httpx.Response(
            200,
            json={
                "items": [task_response(item) for item in page],
                "has_more": body["after_sequence"] != 1202,
            },
        )

    with remote_queue(respond) as queue:
        found = queue.read_changes("jobs", 1000, limit=202)
    assert found == (*first_page[1:], updated, next_item, last_item)
    assert len({item.id for item in found}) == len(found) == 202
    assert requests == [(1000, 200), (1200, 2), (1202, 1)]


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

    with remote_queue(respond) as queue:
        found = queue.items("jobs") if action == "search" else queue.read_changes("jobs", 1000, limit=200)
    assert found == stored
    assert [body["limit"] for body in requests] == [200, 100, 50, 50]
    start = 0 if action == "search" else 1000
    assert [body["after_sequence"] for body in requests] == [start, start, start, start + 50]


def test_a_page_size_that_keeps_failing_is_tried_less_often():
    stored = tuple(queued_item(sequence) for sequence in range(1, 1001))
    limits = []

    def respond(request):
        body = json.loads(request.content)
        limits.append(body["limit"])
        if body["limit"] > 50:
            return httpx.Response(413, content=b"response too large")
        start = body["after_sequence"]
        return httpx.Response(
            200,
            json={
                "items": [task_response(item) for item in stored[start : start + body["limit"]]],
                "has_more": start + body["limit"] < len(stored),
            },
        )

    with remote_queue(respond) as queue:
        assert queue.items("jobs") == stored
    # Two failures find the size 50. The size 100 is tried again after 2, 4 and 8 more pages.
    assert limits == [200, 100, *[50] * 2, 100, *[50] * 4, 100, *[50] * 8, 100, *[50] * 6]


def test_the_page_size_recovers_after_one_oversized_item():
    stored = tuple(queued_item(sequence) for sequence in range(1, 1001))
    limits = []

    def respond(request):
        body = json.loads(request.content)
        limits.append(body["limit"])
        start = body["after_sequence"]
        page = stored[start : start + body["limit"]]
        if len(page) > 25 and page[0].created_sequence <= 10:
            return httpx.Response(413, content=b"response too large")
        return httpx.Response(
            200,
            json={"items": [task_response(item) for item in page], "has_more": start + len(page) < len(stored)},
        )

    with remote_queue(respond) as queue:
        assert queue.items("jobs") == stored
    assert limits == [200, 100, 50, 25, 25, 50, 50, 100, 100, 200, 200, 200, 200]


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
        batch = body["ids"]
        batches.append(batch)
        assert body["payload"] is False
        if len(batch) > 80:
            return httpx.Response(413, json={"error": {"code": "limit_exceeded"}})
        return httpx.Response(
            200, json={"items": [task_response(stored[item_id]) for item_id in batch if item_id in stored]}
        )

    with remote_queue(respond) as queue:
        found = queue.read_items("jobs", item_ids, payload=False)
    assert found == tuple(stored[item_id] for item_id in item_ids if item_id in stored)
    assert [len(batch) for batch in batches[:3]] == [200, 100, 50]
    assert all(len(batch) <= 200 for batch in batches)


@pytest.mark.parametrize("action", ["search", "changes", "read-batch"])
def test_one_oversized_item_stops_size_retries(action):
    limits = []

    def respond(request):
        body = json.loads(request.content)
        limits.append(len(body["ids"]) if action == "read-batch" else body["limit"])
        return httpx.Response(413, content=b"item too large")

    with remote_queue(respond) as queue, pytest.raises(RemoteQueueSizeError):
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

    with remote_queue(respond) as queue, pytest.raises(ValueError):
        queue.items("jobs")
    assert calls <= 2


def test_a_response_without_has_more_is_one_final_page():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"items": [task_response(queued_item(1))]})

    with remote_queue(respond) as queue:
        assert queue.items("jobs") == (queued_item(1),)
    assert calls == 1


@pytest.mark.parametrize(
    ("queue_name", "kinds", "path", "selector", "operations"),
    [
        ("jobs", ["training_job:tinker"], "/training/jobs", "backends", ["tinker"]),
        ("training_checks", ["training_check:tinker"], "/training/checks", "backends", ["tinker"]),
        ("training_requests", ["training_request:demo"], "/training/requests", "scenarios", ["demo"]),
        (
            "evaluations",
            ["evaluation_rollout", "evaluation_task_template"],
            "/evaluations",
            "operations",
            ["rollout", "template"],
        ),
        (
            "serving",
            ["serve", "stop_serving", "serve_artifact"],
            "/serving/requests",
            "operations",
            ["serve", "stop", "candidate"],
        ),
        ("inference-owner", ["inference-owner"], "/serving/owners", "operations", ["acquire"]),
        (
            "data",
            ["data_import", "data_export", "artifact_copy"],
            "/data/transfers",
            "operations",
            ["import", "export", "copy_artifacts"],
        ),
        ("data_sync", ["data_sync"], "/data/syncs", "operations", ["sync"]),
        ("harness_sync", ["harness_sync"], "/harness/imports", "operations", ["import"]),
        ("recipe_rounds", ["recipe_round"], "/recipes/rounds", "operations", ["run"]),
        (
            "recipe_rounds",
            ["recipe_round_isolated", "recipe_round"],
            "/recipes/rounds",
            "operations",
            ["run_isolated", "run"],
        ),
        ("scenario_deletes", ["scenario_delete"], "/scenarios/deletions", "operations", ["delete"]),
    ],
)
def test_claims_name_domain_resources_and_business_operations(queue_name, kinds, path, selector, operations):
    requests = []

    def respond(request):
        requests.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"assignments": []})

    with remote_queue(respond) as queue:
        assert queue.take(queue_name, "worker-1", kinds, run_scope="example-run") is None
    assert requests == [
        (
            "POST",
            "/internal/v1" + path + "/claim",
            {
                "worker_id": "worker-1",
                selector: operations,
                "limit": 1,
                "wait_seconds": 0,
                "lease_seconds": 60,
                "run_scope": "example-run",
            },
        )
    ]


def test_the_default_operation_of_a_collection_is_not_sent():
    """A data service of a release that knew one operation refuses a body that names it."""
    rounds = RESOURCES["recipe_rounds"]
    fields = {"item_id": "item", "serial_key": None, "available_at": None, "max_attempts": 3}
    ordinary = rounds.submission("recipe_round", "s", {"round": 0}, **fields)
    assert ordinary == {"round": 0, "scenario": "s", "round_id": "item", "max_attempts": 3}
    isolated = rounds.submission("recipe_round_isolated", "s", {"round": 0}, **fields)
    assert isolated == {**ordinary, "operation": "run_isolated"}


def test_remote_retry_fences_the_selected_attempt_with_the_observed_revision():
    item = replace(queued_item(1), state="failed", error="failed", ended_at=2.0, attempt_count=2)
    writes = []

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json=task_response(item))
        writes.append(json.loads(request.content))
        return httpx.Response(200, json=task_response(queued_item(1)))

    with remote_queue(respond) as queue:
        assert queue.retry(item.queue, item.id, expected_attempt=1).attempt_count == 2
        assert not writes
        assert queue.retry(item.queue, item.id, expected_attempt=2).state == "queued"
    assert [body["expected_revision"] for body in writes] == [item.changed_sequence]


def test_remote_take_and_fail_forward_fair_group_and_retry_options():
    requests = []
    item = replace(
        queued_item(1),
        state="assigned",
        worker_id="worker-1",
        attempt_count=1,
        lease_expires_at=time.time() + 60.0,
    )

    def respond(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if request.url.path.endswith("/claim"):
            return httpx.Response(
                200,
                json={
                    "assignments": [
                        {
                            **task_response(item),
                            "lease": {
                                "token": "tok",
                                "incarnation": task_incarnation(item),
                                "attempt": 1,
                                "worker_id": "worker-1",
                                "expires_at": utc_time(time.time() + 60.0),
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json=task_response(item))

    with remote_queue(respond) as queue:
        claimed = queue.take("jobs", "worker-1", ["training_job:tinker"], fair_group="id_prefix")
        assert claimed is not None
        queue.fail(
            "jobs",
            claimed.id,
            "worker-1",
            "transient",
            retryable=True,
            claim=claimed,
            available_at=100.0,
            requeue_at_back=True,
        )
    assert requests[0][1]["fair_group"] == "id_prefix"
    assert requests[1][1]["available_at"] == utc_time(100.0)
    assert requests[1][1]["requeue_at_back"] is True


def test_job_submission_progress_and_completion_have_domain_request_bodies():
    payload = {
        "backend": "tinker",
        "start": "snapshot:0",
        "data": {
            "data_id": "data-1",
            "uri": "file:///data/job-1",
            "key": "job-1",
            "sample_count": 3,
            "kind": "trajectory",
        },
        "parameters": {"learning_rate": 0.001},
        "request": None,
        "component": "weights",
        "previous_job_id": None,
        "train_from_artifact_id": None,
        "model": None,
    }
    queued = replace(queued_item(1), payload=payload, serial_key="trainer:demo")
    assigned = replace(
        queued, state="assigned", worker_id="worker-1", attempt_count=1, started_at=1, lease_expires_at=60
    )
    progress = {
        "step": 1,
        "path": "/worker/checkpoint-1",
        "content": "checkpoint-1",
        "metrics": {"loss": 0.5},
        "changed_parts": ["weights"],
    }
    progressed = replace(assigned, state="running", progress=(progress,))
    result = {"state": "finished", "metrics": {"loss": 0.5}}
    finished = replace(progressed, state="finished", worker_id=None, lease_expires_at=None, result=result, ended_at=2)
    credential = claim_for(assigned, "example-signing-secret")
    requests = []

    def respond(request):
        path = request.url.path
        requests.append((path, json.loads(request.content)))
        if path == "/internal/v1/training/jobs":
            return httpx.Response(202, json=task_response(queued))
        if path == "/internal/v1/training/jobs/claim":
            return httpx.Response(200, json={"assignments": [{**task_response(assigned), "lease": credential}]})
        if path.endswith("/progress"):
            return httpx.Response(200, json=task_response(progressed))
        if path.endswith("/complete"):
            return httpx.Response(200, json=task_response(finished))
        pytest.fail(f"unexpected endpoint {path}")

    with remote_queue(respond) as queue:
        work = NewWork("jobs", queued.id, queued.scenario, queued.kind, payload, serial_key=queued.serial_key)
        assert queue.append(work) == queued
        assert queue.take("jobs", "worker-1", [queued.kind]) == assigned
        assert queue.append_progress("jobs", queued.id, "worker-1", progress, number=0, claim=assigned) == progressed
        assert queue.finish("jobs", queued.id, "worker-1", result, claim=assigned) == finished
    assert requests[0] == (
        "/internal/v1/training/jobs",
        {
            **payload,
            "job_id": queued.id,
            "scenario": queued.scenario,
            "ordering_key": queued.serial_key,
            "max_attempts": 3,
        },
    )
    assert requests[2] == (
        "/internal/v1/training/jobs/job-1/progress",
        {
            "claim": credential,
            "number": 0,
            "entry_id": "1:0",
            "progress": progress,
        },
    )
    assert requests[3] == ("/internal/v1/training/jobs/job-1/complete", {"claim": credential, "result": result})


def test_coalesced_sync_submission_uses_a_domain_body_without_a_task_id_or_mode():
    stored = WorkItem(
        "data_sync",
        "generated-sync-id",
        "scenario",
        "data_sync",
        {"owner": "owner-1"},
        serial_key="sync:scenario",
        available_at=1,
        submission_mode="coalesce",
    )
    requests = []

    def respond(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(202, json=task_response(stored))

    with remote_queue(respond) as queue:
        assert (
            queue.request("data_sync", "scenario", "data_sync", "sync:scenario", stored.payload, available_at=1)
            == stored
        )
    assert requests == [
        (
            "/internal/v1/data/syncs",
            {
                "owner": "owner-1",
                "scenario": "scenario",
                "ordering_key": "sync:scenario",
                "available_at": "1970-01-01T00:00:01.000000Z",
                "max_attempts": 3,
            },
        )
    ]


def test_maintenance_uses_resource_paths_and_bulk_cancellation_uses_ids():
    requests = []

    def respond(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={"items": []}
            if request.url.path.endswith("requeue-expired")
            else {"count": 1 if request.url.path.endswith("drop-payload") else 2},
        )

    with remote_queue(respond) as queue:
        assert (
            queue.maintenance.delete_final(finished_before=0, keep={"jobs": ["job-1"], "evaluations": ["rollout-1"]})
            == 2
        )
        assert queue.cancel_items("jobs", ["job-1", "job-2"], "scenario removed") == 2
        stop = {"stop_reason": {"reason": "cancelled", "error": "stop"}}
        assert queue.cancel_items("evaluations", ["rollout-1"], "stop", metadata=stop) == 2
        assert queue.maintenance.requeue_expired() == ()
        assert queue.maintenance.drop_payload("recipe_rounds", "run:0:1")
    assert requests == [
        (
            "/internal/v1/maintenance/retention",
            {
                "finished_before": "1970-01-01T00:00:00.000000Z",
                "keep": {"/training/jobs": ["job-1"], "/evaluations": ["rollout-1"]},
            },
        ),
        ("/internal/v1/training/jobs/cancel-batch", {"ids": ["job-1", "job-2"], "reason": "scenario removed"}),
        ("/internal/v1/evaluations/cancel-batch", {"ids": ["rollout-1"], "reason": "stop", "metadata": stop}),
        ("/internal/v1/maintenance/requeue-expired", {}),
        ("/internal/v1/maintenance/drop-payload", {"resource": "/recipes/rounds", "id": "run:0:1"}),
    ]


def test_unregistered_queues_have_no_generic_http_fallback():
    def unexpected(request):
        pytest.fail("unregistered resources must not reach HTTP")

    with remote_queue(unexpected) as queue:
        with pytest.raises(ValueError, match="registered domain resource"):
            queue.read("unknown", "item-1")
        with pytest.raises(ValueError, match="registered domain resource"):
            queue.items("unknown", kind="unknown")
        with pytest.raises(ValueError, match="registered domain resource"):
            queue.take("unknown", "worker-1", ["unknown"])
        with pytest.raises(ValueError, match="registered domain resource"):
            queue.read_items("unknown", [])


@pytest.mark.parametrize("race", ["claimed", "same_field", "replacement", "constant_changes"])
def test_metadata_retry_preserves_concurrent_edits_and_resource_identity(race):
    original = replace(queued_item(1), queue="training_checks", kind="training_check:tinker")
    writes = []

    def respond(request):
        if request.method == "GET":
            item = original
            if writes:
                item = replace(original, changed_sequence=original.changed_sequence + len(writes))
                if race == "same_field":
                    item = replace(item, metadata={"asked_at": 200})
                elif race == "replacement":
                    item = replace(item, created_sequence=2)
                else:
                    item = replace(item, worker_id="trainer", attempt_count=1, state="running", lease_expires_at=42.0)
            return httpx.Response(200, json=task_response(item))
        writes.append((request.headers["Idempotency-Key"], json.loads(request.content)))
        if len(writes) == 1 or race == "constant_changes":
            return httpx.Response(409, json={"error": {"code": "revision_conflict", "message": "revision changed"}})
        return httpx.Response(200, json=task_response(replace(original, metadata={"asked_at": 100})))

    with remote_queue(respond) as queue:
        if race == "claimed":
            result = queue.write_metadata(original.queue, original.id, "asked_at", 100)
            assert result.metadata == {"asked_at": 100}
            assert writes[0][0] != writes[1][0]
            assert writes[1][1] == {**writes[0][1], "expected_revision": original.changed_sequence + 1}
        else:
            with pytest.raises(WorkConflictError):
                queue.write_metadata(original.queue, original.id, "asked_at", 100)
            assert len(writes) == (4 if race == "constant_changes" else 1)


@pytest.mark.parametrize("host", ["data.example.test", "192.168.1.20", "127.0.0.1.example.test", "[2001:db8::1]"])
def test_domain_credentials_require_tls_outside_loopback(host):
    with pytest.raises(ValueError, match="requires HTTPS"):
        RemoteWorkQueue(f"http://{host}:8901", token="example")


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_local_data_service_allows_plaintext_for_loopback(host):
    with closing(RemoteWorkQueue(f"http://{host}:8901", token="example")) as queue:
        assert queue.http.base_url.startswith("http://")


def test_read_pages_recovers_page_size_and_read_changes_forwards_payload_flag():
    limits: list[int] = []
    change_bodies: list[dict[str, object]] = []
    retried = False

    def respond(request):
        nonlocal retried
        body = json.loads(request.content)
        if request.url.path.endswith("/changes"):
            change_bodies.append(body)
            return httpx.Response(200, json={"items": [], "has_more": False})
        limits.append(body["limit"])
        if not retried:
            retried = True
            raise RemoteQueueSizeError("too large")
        after = body["after_sequence"]
        if after == 0:
            return httpx.Response(200, json={"items": [task_response(queued_item(1))], "has_more": True})
        if after == 1:
            return httpx.Response(200, json={"items": [task_response(queued_item(2))], "has_more": True})
        return httpx.Response(200, json={"items": [task_response(queued_item(3))], "has_more": False})

    with remote_queue(respond) as queue:
        found, more = queue.read_pages("jobs", "search", {"scenario": "scenario"}, after_sequence=0)
        queue.read_changes("jobs", 0, payload=True)
        queue.read_changes("jobs", 0, payload=False)

    assert [item.id for item in found] == ["job-1", "job-2", "job-3"] and not more
    assert limits == [200, 100, 100, 200]
    assert change_bodies == [
        {"after_sequence": 0, "limit": 200},
        {"payload": False, "after_sequence": 0, "limit": 200},
    ]


def test_remote_work_logs_and_leased_write_metadata_skip_get_and_cancel_in_one_request():
    from reef.core.work.queue import WorkLogLine

    requests: list[tuple[str, str]] = []
    leased = replace(
        queued_item(1),
        state="assigned",
        worker_id="worker-1",
        attempt_count=1,
        lease_expires_at=time.time() + 60.0,
    )
    leased_response = {
        **task_response(leased),
        "lease": {"incarnation": task_incarnation(leased), "attempt": 1, "worker_id": "worker-1", "token": "tok-1"},
    }

    def respond(request):
        requests.append((request.method, request.url.path))
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json={"item": leased_response})
        if request.url.path.endswith("/logs"):
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json=leased_response)
        if request.url.path.endswith("/cancel-batch"):
            return httpx.Response(200, json={"count": len(json.loads(request.content)["ids"])})
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    with remote_queue(respond) as queue:
        claimed = queue.response_item(leased_response)
        queue.logs.append(
            claimed.queue,
            claimed.id,
            claimed.attempt_count,
            [WorkLogLine(0, 1.0, "INFO", "test", "hello")],
            created_sequence=claimed.created_sequence,
        )
        queue.write_metadata(claimed.queue, claimed.id, "k", "v", lease=claimed)
        cancelled = queue.cancel_items("jobs", [f"job-{index}" for index in range(205)], "stop")

    assert cancelled == 205
    assert ("GET", "/internal/v1/training/jobs/job-1") not in requests
    assert requests == [
        ("POST", "/internal/v1/training/jobs/job-1/logs"),
        ("POST", "/internal/v1/training/jobs/job-1/metadata"),
        ("POST", "/internal/v1/training/jobs/cancel-batch"),
    ]


def test_read_changes_falls_back_when_server_rejects_payload_field():
    bodies: list[dict[str, object]] = []
    empty_item = queued_item(1)
    nonempty_item = replace(queued_item(2), payload={"prompt": "hello"})

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "payload" in body:
            return httpx.Response(400, json={"error": {"code": "bad_request", "message": "unexpected field: payload"}})
        return httpx.Response(
            200, json={"items": [task_response(empty_item), task_response(nonempty_item)], "has_more": False}
        )

    with remote_queue(respond) as queue:
        first = queue.read_changes("jobs", 0, payload=False)
        second = queue.read_changes("jobs", 0, payload=False)
        with_payload = queue.read_changes("jobs", 0, payload=True)

    assert [(item.id, item.payload) for item in first] == [("job-1", {}), ("job-2", {})]
    assert [(item.id, item.payload) for item in second] == [("job-1", {}), ("job-2", {})]
    assert [(item.id, item.payload) for item in with_payload] == [("job-1", {}), ("job-2", {"prompt": "hello"})]
    assert bodies == [
        {"payload": False, "after_sequence": 0, "limit": 200},
        {"after_sequence": 0, "limit": 200},
        {"after_sequence": 0, "limit": 200},
        {"after_sequence": 0, "limit": 200},
    ]


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    st.lists(
        st.one_of(st.characters(), st.sampled_from(["\x00", "\udce9", "\udfff", " ", "\n", "\t"])), max_size=32
    ).map("".join)
)
@example("")
@example("   \n\t")
@example("Stderr: None. ")
@example("bad\x00record")
@example("caf\udce9")
def test_remote_failure_messages_round_trip_as_storage_safe_text_across_all_five_writes(raw_error):
    def escape(char):
        if char == "\0":
            return r"\x00"
        if 0xD800 <= ord(char) <= 0xDFFF:
            return f"\\u{ord(char):04x}"
        return char

    expected = "".join(map(escape, raw_error.strip())) or "no message"
    sent: dict[str, dict[str, object]] = {}
    base = queued_item(1)
    leased = replace(
        base,
        state="assigned",
        worker_id="worker-1",
        attempt_count=1,
        lease_expires_at=time.time() + 60.0,
    )
    leased_response = {
        **task_response(leased),
        "lease": {"incarnation": task_incarnation(leased), "attempt": 1, "worker_id": "worker-1", "token": "tok-1"},
    }
    failed = replace(base, state="failed", error=expected, ended_at=10.0)
    requeued = replace(base, state="queued", error=expected, attempt_count=1, stopped_attempt_count=1)

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json=task_response(base))
        body = json.loads(request.content)
        action = request.url.path.rsplit("/", 1)[-1]
        sent[action] = body
        if action in ("fail", "cancel", "failure-annotation"):
            message = (
                body["error"]["message"]
                if action == "fail"
                else body["reason"]
                if action == "cancel"
                else body["error"]
            )
            return httpx.Response(200, json=task_response(replace(failed, error=message)))
        if action == "release":
            return httpx.Response(200, json=task_response(replace(requeued, error=body["error"])))
        if action == "cancel-batch":
            return httpx.Response(200, json={"count": 1})
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    with remote_queue(respond) as queue:
        claimed = queue.response_item(leased_response)
        assert queue.fail(claimed.queue, claimed.id, "worker-1", raw_error, retryable=False, claim=claimed).error == (
            expected
        )
        assert queue.give_back(claimed.queue, claimed.id, "worker-1", error=raw_error, claim=claimed).error == expected
        assert queue.cancel(base.queue, base.id, raw_error).error == expected
        assert queue.cancel_items(base.queue, [base.id], raw_error) == 1
        assert queue.relabel_failed(base.queue, base.id, raw_error, {"note": "x"}).error == expected

    assert sent["fail"]["error"]["message"] == expected
    assert sent["release"]["error"] == expected
    assert sent["cancel"]["reason"] == expected
    assert sent["cancel-batch"]["reason"] == expected
    assert sent["failure-annotation"]["error"] == expected
    assert set(sent) == {"fail", "release", "cancel", "cancel-batch", "failure-annotation"}
    assert "\x00" not in expected and expected.encode().decode() == expected
