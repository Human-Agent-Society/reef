"""The recorder of a run's model calls keeps each captured call as a record item of its session (RFC #2246)."""

from __future__ import annotations

import threading
import time

from reef_client.serve import CapturedTurn

from reef.core.trajectory.index import RecordLink
from reef.harness.run_calls import CallWriters, RunCalls
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.record_items import RunCallStore
from reef.storage.sql.data.store import SQLiteDataStore


def turn(messages: list[dict[str, str]], reply: str, *, status: int = 200) -> CapturedTurn:
    """A captured chat completion with ``messages`` that ended at second 10 after half a second."""
    response = {
        "choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
        "training": {"token_ids": [1]},
    }
    request = {"model": "m", "messages": messages, "metadata": {"tags": {"client": "pi"}}}
    return CapturedTurn("", "/v1/chat/completions", status, request, response, None, False, 0.5, at=10.0)


def test_each_captured_call_becomes_a_record_item_of_its_session(tmp_path):
    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    first = [{"role": "user", "content": "hi"}]
    second = [*first, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "go on"}]
    calls = RunCalls(
        RunCallStore(store, "acme", "coding", "generation", "r1", "s1", artifact_id="a1"), tags={"stage": "mine"}
    )
    other = RunCalls(RunCallStore(store, "acme", "coding", "generation", "r1", "s2"))
    calls.call_captured(turn(first, "hello"))
    calls.call_captured(turn(second, "done"))
    other.call_captured(turn(second, "done"))
    # A body that is no JSON object is kept as an empty request and a null response.
    other.call_captured(CapturedTurn("", "/v1/chat/completions", 502, None, None, None, False, 0.1, at=11.0))
    calls.close()
    other.close()
    calls.call_captured(turn(first, "late"))  # A call after the session's end is not kept.

    ids = ["coding/generation:r1:s1:0", "coding/generation:r1:s1:1", "coding/generation:r1:s2:0"]
    failed = "coding/generation:r1:s2:1"
    kept = {item.item_id: item for item in store.query("acme", ItemFilter(kind="record"))}
    assert sorted(kept) == [*ids, failed]
    links = store.record_links("acme", ids)
    assert links[ids[1]].parent == ids[0]
    assert links[ids[0]].parent is None and links[ids[2]] == RecordLink(None, links[ids[1]].entry_count)

    item = kept[ids[1]]
    assert item.scenarios == {}
    assert item.metadata["origin"] == {
        "scenario": "coding",
        "artifact_id": "a1",
        "source": "generation",
        "run": {"id": "r1", "session": "s1"},
        "call": {
            "index": 1,
            "path": "/v1/chat/completions",
            "status": 200,
            "started_at": 9.5,
            "duration_s": 0.5,
            "prompt_tokens": 4,
            "completion_tokens": 1,
            "finish_reason": "stop",
            "tool_calls": 0,
        },
    }
    assert (kept[failed].metadata["origin"]["call"]["status"], kept[failed].metadata["origin"]["call"]["index"]) == (
        502,
        1,
    )
    assert item.content["created_at"] == 9.5
    payload = item.content["payload"]
    assert payload["messages"] == second
    assert payload["response"] == {
        "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
    }
    assert payload["metadata"] == {"tags": {"client": "pi", "stage": "mine"}}
    assert kept[failed].content["payload"] == {"response": None}
    assert kept[ids[2]].content["payload"]["metadata"] == {"tags": {"client": "pi"}}


def test_a_call_that_the_store_refuses_does_not_stop_the_session(tmp_path, caplog):
    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    calls = RunCalls(RunCallStore(store, "acme", "coding", "generation", "r:1", "s1"))
    calls.call_captured(turn([{"role": "user", "content": "hi"}], "hello"))
    calls.close()
    assert store.query("acme", ItemFilter(kind="record")) == ()
    assert "could not keep call coding/generation:r:1:s1:0" in caplog.text


def test_run_calls_merges_tags_when_body_has_non_mapping_metadata_tags(tmp_path):
    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    calls = RunCalls(RunCallStore(store, "acme", "coding", "generation", "r1", "s1"), tags={"stage": "mine"})
    for bad_tags in ("prod", ["prod", "eu"]):
        captured = turn([{"role": "user", "content": "hi"}], "hello")
        request = {**captured.request, "metadata": {"tags": bad_tags}}
        calls.call_captured(
            CapturedTurn("", "/v1/chat/completions", 200, request, captured.response, None, False, 0.5, at=10.0)
        )
    calls.close()
    kept = store.query("acme", ItemFilter(kind="record"))
    assert len(kept) == 2
    assert [item.content["payload"]["metadata"]["tags"] for item in kept] == [{"stage": "mine"}, {"stage": "mine"}]


def test_a_call_after_the_end_of_a_generation_goes_to_the_current_one(tmp_path):
    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    session = RunCallStore(store, "acme", "coding", "generation", "r1", "s1")
    calls = RunCalls(session)
    ended = session.generation
    store.delete_scenario("acme", "coding")
    calls.call_captured(turn([{"role": "user", "content": "hi"}], "hello"))
    calls.close()
    assert session.generation != ended
    assert [item.item_id for item in store.query("acme", ItemFilter(kind="record"))] == ["coding/generation:r1:s1:0"]


class SlowStore:
    """A session's store that counts the writes at one time and keeps the order of the calls it got."""

    def __init__(self, session: str, state: dict) -> None:
        self.session, self.state, self.kept = session, state, []

    def item_id(self, index: int) -> str:
        return f"{self.session}:{index}"

    def append(self, summary, payload) -> None:
        state = self.state
        with state["lock"]:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        assert state["release"].wait(30)
        self.kept.append(summary.index)
        with state["lock"]:
            state["now"] -= 1


def test_the_sessions_of_a_run_share_its_writers_and_keep_their_calls_in_order():
    state = {"lock": threading.Lock(), "now": 0, "most": 0, "release": threading.Event()}
    writers = CallWriters(2)
    stores = [SlowStore(f"s{number}", state) for number in range(5)]
    sessions = [RunCalls(store, writers=writers) for store in stores]
    for _ in range(4):
        for session in sessions:
            session.call_captured(turn([{"role": "user", "content": "hi"}], "hello"))
    # The store is slow: the agents of the five sessions went on, and no session is kept yet.
    assert not any(session.kept.is_set() for session in sessions)
    # Both writers are in the store before it answers.
    for _ in range(300):
        if state["now"] == 2:
            break
        time.sleep(0.01)
    state["release"].set()
    for session in sessions:
        session.close()
    # At most two writes ran at a time, and each session's calls reached the store in call order.
    assert state["most"] == 2 and [store.kept for store in stores] == [[0, 1, 2, 3]] * 5
    # A session's close leaves the writers of the run open for the others.
    late = RunCalls(stores[0], writers=writers)
    late.call_captured(turn([{"role": "user", "content": "hi"}], "hello"))
    late.close()
    assert stores[0].kept[-1] == 0
    writers.close()


def test_a_session_whose_writers_ended_keeps_no_call_and_closes(caplog):
    writers = CallWriters(1)
    writers.close()
    state = {"lock": threading.Lock(), "now": 0, "most": 0, "release": threading.Event()}
    calls = RunCalls(SlowStore("s1", state), writers=writers)
    calls.call_captured(turn([{"role": "user", "content": "hi"}], "hello"))
    calls.close()
    assert "the writers ended before session s1; 1 calls not kept" in caplog.text


def test_shared_model_binding_is_thread_safe_under_budgeted_calls(monkeypatch) -> None:
    import io
    import json
    import urllib.request

    from reef.harness.runs.model_binding import ModelBinding
    from reef.train.harness_backend.calls import JobCalls, RecordedBinding

    def fake_urlopen(request, timeout=None):
        body = json.loads(request.data.decode("utf-8"))
        worker_id = int(body["messages"][0]["content"])
        # Stagger responses so overlapping calls finish out of start order.
        time.sleep(0.05 if worker_id % 2 == 0 else 0.01)
        payload = {
            "id": f"resp-{worker_id}",
            "choices": [{"message": {"role": "assistant", "content": f"reply-{worker_id}"}}],
            "usage": {"prompt_tokens": 100 + worker_id, "completion_tokens": 200 + worker_id},
        }
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    inner = ModelBinding(base_url="http://127.0.0.1:9", model="demo")
    calls = JobCalls(record=[])
    wrapped = RecordedBinding(inner, calls)
    barrier = threading.Barrier(12)
    errors: list[BaseException] = []

    def invoke(worker_id: int) -> None:
        try:
            barrier.wait(timeout=60)
            reply = wrapped.chat([{"role": "user", "content": str(worker_id)}])
            assert reply == f"reply-{worker_id}"
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=invoke, args=(worker_id,)) for worker_id in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert errors == []
    assert len(calls.entries) == 12
    seen: set[int] = set()
    for entry in calls.entries:
        worker_id = int(entry["messages"][0]["content"])
        seen.add(worker_id)
        assert entry["reply"] == f"reply-{worker_id}"
        assert entry["response"]["id"] == f"resp-{worker_id}"
        assert entry["usage"] == {"input_tokens": 100 + worker_id, "output_tokens": 200 + worker_id}
    assert seen == set(range(12))
