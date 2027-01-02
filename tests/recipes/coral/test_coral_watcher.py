"""The attempt watcher: CORAL's on-disk attempt records -> one reef report each.

Covers the real-runtime integration surface — attempt JSON layouts (single- and
multi-island), terminal-state filtering, budget classes, the calls of each
attempt at its (agent, parent) coordinate, references to the last call of each conversation,
exactly-once reporting across restarts, and retried vs. refused reports.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client import ReefClient, ReefClientError

from recipes.beta.coral.examples.adapter.journal import CallJournal, CallRecord, commit_matches
from recipes.beta.coral.examples.adapter.watcher import AttemptWatcher, read_finalized_attempts
from reef.protocol.records import RequestType
from tests.support.records import inference, memory_records
from tests.support.round_scripts import REPLY, TOKEN, ServedReef

PARENT_A = "a" * 40
PARENT_B = "b" * 40
COMMIT_1 = "1" * 40
COMMIT_2 = "2" * 40
COMMIT_3 = "3" * 40


def _write_attempt(
    coral_dir,
    commit,
    *,
    agent="agent-1",
    score=0.5,
    status="improved",
    parent=PARENT_A,
    timestamp="2026-01-01T00:00:30+00:00",
    metadata=None,
    island=None,
):
    attempts_dir = coral_dir / "islands" / island / "attempts" if island else coral_dir / "public" / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "commit_hash": commit,
        "agent_id": agent,
        "title": "t",
        "score": score,
        "status": status,
        "parent_hash": parent,
        "timestamp": timestamp,
        "feedback": "",
    }
    if metadata:
        record["metadata"] = metadata
    (attempts_dir / f"{commit}.json").write_text(json.dumps(record), encoding="utf-8")


def _journal_with(tmp_path, *entries):
    """entries: (agent, commit12, record_id) tuples."""
    journal = CallJournal(tmp_path / "journal.jsonl")
    for i, (agent, commit, record_id) in enumerate(entries):
        journal.append(
            CallRecord(
                request_id=f"req-{i}",
                timestamp=f"2026-01-01T00:00:{i:02d}+00:00",
                scenario="s",
                agent_id=agent,
                commit_hash=commit,
                path="/v1/chat/completions",
                status_code=200,
                agent_record_id=record_id,
            )
        )
    return journal


class FakeReef:
    """Capture reports, or fail with the next error. Each record is one call alone, unless ``records`` has it."""

    def __init__(self):
        self.reports = []
        self.fail_with = None
        self.records = {}

    def __call__(self, reef_url, report, *, token=None, timeout=30.0):
        if self.fail_with is not None:
            error, self.fail_with = self.fail_with, None
            raise error
        self.reports.append(report)
        return {"agent_record_id": f"ack-{report.commit_hash[:8]}"}

    def record(self, scenario, record_id):
        alone = {"messages": [{"role": "user", "content": record_id}], "response": REPLY}
        return self.records.get(record_id, {"sequence": 1, "payload": alone})


@pytest.fixture()
def fake_reef(monkeypatch):
    fake = FakeReef()
    monkeypatch.setattr("recipes.beta.coral.examples.adapter.watcher.report_attempt", fake)
    monkeypatch.setattr(ReefClient, "record", lambda self, *record: fake.record(*record))
    return fake


def _watcher(tmp_path, journal, **kwargs):
    return AttemptWatcher(
        coral_dir=tmp_path / ".coral",
        journal=journal,
        reef_url="http://reef",
        scenario="s",
        run_id="run-1",
        token="tok",
        state_path=tmp_path / "reported.json",
        **kwargs,
    )


def test_commit_matches_prefixes_but_never_placeholders():
    assert commit_matches(PARENT_A[:12], PARENT_A)
    assert commit_matches(PARENT_A, PARENT_A[:12])
    assert not commit_matches(PARENT_A[:12], PARENT_B)
    assert not commit_matches("unknown", PARENT_A)
    assert not commit_matches("", PARENT_A)


def test_reads_terminal_attempts_across_island_layouts(tmp_path):
    coral_dir = tmp_path / ".coral"
    _write_attempt(coral_dir, COMMIT_1, timestamp="2026-01-01T00:00:02+00:00")
    _write_attempt(coral_dir, COMMIT_2, island="0", timestamp="2026-01-01T00:00:01+00:00")
    _write_attempt(coral_dir, COMMIT_3, status="pending", score=None)
    (coral_dir / "public" / "attempts" / "torn.json").write_text("{not json", encoding="utf-8")

    attempts = read_finalized_attempts(coral_dir)
    # pending and torn skipped; sorted oldest-first across layouts
    assert [a.commit_hash for a in attempts] == [COMMIT_2, COMMIT_1]


def test_archived_attempts_are_ignored(tmp_path):
    coral_dir = tmp_path / ".coral"
    _write_attempt(coral_dir, COMMIT_1, metadata={"archived": True})
    assert read_finalized_attempts(coral_dir) == []


def test_reports_each_finalized_attempt_once_with_its_references(tmp_path, fake_reef):
    journal = _journal_with(
        tmp_path,
        ("agent-1", PARENT_A[:12], "rec-1"),
        ("agent-1", PARENT_A[:12], "rec-2"),
        ("agent-1", PARENT_A[:12], "rec-2"),  # a retry with the same receipt
        ("agent-2", PARENT_A[:12], "rec-other-agent"),
    )
    _write_attempt(tmp_path / ".coral", COMMIT_1, agent="agent-1", parent=PARENT_A)

    watcher = _watcher(tmp_path, journal)
    posted = watcher.poll_once()

    assert len(posted) == 1
    report = posted[0]
    assert report.commit_hash == COMMIT_1
    assert report.references == ("rec-1", "rec-2")  # the other agent's record untouched
    assert report.run_id == "run-1"
    # second poll: nothing new
    assert watcher.poll_once() == []
    assert len(fake_reef.reports) == 1


def test_consecutive_attempts_from_the_same_parent_do_not_share_references(tmp_path, fake_reef):
    # A revert: two attempts by one agent, both from PARENT_A. Each has the calls that ended since the one before.
    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "rec-1"))
    _write_attempt(tmp_path / ".coral", COMMIT_1, parent=PARENT_A, timestamp="2026-01-01T00:00:01+00:00")
    watcher = _watcher(tmp_path, journal)
    (first,) = watcher.poll_once()
    assert first.references == ("rec-1",)

    journal.append(
        CallRecord(
            request_id="req-9",
            timestamp="2026-01-01T00:00:09+00:00",
            scenario="s",
            agent_id="agent-1",
            commit_hash=PARENT_A[:12],
            path="/v1/chat/completions",
            status_code=200,
            agent_record_id="rec-2",
        )
    )
    _write_attempt(tmp_path / ".coral", COMMIT_2, parent=PARENT_A, timestamp="2026-01-01T00:00:10+00:00")
    (second,) = watcher.poll_once()
    assert second.references == ("rec-2",)


def test_grader_error_and_tune_attempts_are_skipped_terminally(tmp_path, fake_reef):
    journal = _journal_with(tmp_path)
    _write_attempt(
        tmp_path / ".coral",
        COMMIT_1,
        status="crashed",
        score=None,
        metadata={"budget_class": "grader_error"},
    )
    _write_attempt(tmp_path / ".coral", COMMIT_2, metadata={"budget_class": "tune"})
    watcher = _watcher(tmp_path, journal)
    assert watcher.poll_once() == []
    assert fake_reef.reports == []
    # skips are terminal: still nothing on the next poll
    assert watcher.poll_once() == []


def test_state_survives_restart_no_duplicate_reports(tmp_path, fake_reef):
    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "rec-1"))
    _write_attempt(tmp_path / ".coral", COMMIT_1, parent=PARENT_A)
    _watcher(tmp_path, journal).poll_once()
    assert len(fake_reef.reports) == 1

    # a fresh watcher (crash + restart) sees the persisted state
    restarted = _watcher(tmp_path, journal)
    assert restarted.poll_once() == []
    assert len(fake_reef.reports) == 1


def test_transport_error_is_retried_next_poll(tmp_path, fake_reef):
    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "rec-1"))
    _write_attempt(tmp_path / ".coral", COMMIT_1, parent=PARENT_A)
    watcher = _watcher(tmp_path, journal)

    fake_reef.fail_with = OSError("connection refused")
    assert watcher.poll_once() == []
    assert fake_reef.reports == []

    (report,) = watcher.poll_once()  # retried, references intact
    assert report.references == ("rec-1",)


@pytest.mark.parametrize("status", [400, 409])
def test_a_refused_report_does_not_stop_the_later_attempts(tmp_path, fake_reef, caplog, status):
    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "rec-1"))
    _write_attempt(tmp_path / ".coral", COMMIT_1)
    _write_attempt(tmp_path / ".coral", COMMIT_2, timestamp="2026-01-01T00:00:40+00:00")
    watcher = _watcher(tmp_path, journal)
    fake_reef.fail_with = ReefClientError(status, "invalid_report: the reason")
    (second,) = watcher.poll_once()
    # The refused attempt keeps its calls, and its report does not go out again.
    assert second.commit_hash == COMMIT_2 and second.references == ()
    assert "the reason" in caplog.text
    assert _watcher(tmp_path, journal).poll_once() == []


@pytest.mark.parametrize("error", [OSError("refused"), ReefClientError(502, "bad gateway"), ReefClientError(401, "")])
def test_a_report_that_waits_is_sent_again_as_it_was(tmp_path, fake_reef, error):
    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "rec-1"))
    _write_attempt(tmp_path / ".coral", COMMIT_1)
    _write_attempt(tmp_path / ".coral", COMMIT_2, timestamp="2026-01-01T00:00:40+00:00")
    fake_reef.fail_with = error
    # The later attempt of the same parent does not take the calls of the one that waits.
    (second,) = _watcher(tmp_path, journal).poll_once()
    assert second.commit_hash == COMMIT_2 and second.references == ()
    (first,) = _watcher(tmp_path, journal).poll_once()
    assert first.commit_hash == COMMIT_1 and first.references == ("rec-1",)


@pytest.mark.property
@settings(deadline=None, max_examples=100)
@given(st.lists(st.sampled_from(["call", "submit", "grade", "poll", "restart", "lose", "refuse"]), max_size=14))
@example(["call", "submit", "call", "grade", "poll", "submit", "grade", "poll"])  # a call between submission and poll
@example(["call", "submit", "submit", "grade", "lose", "poll"])  # the next attempt goes out first
@example(["call", "submit", "call", "submit", "grade last", "poll", "grade", "poll"])  # graded out of order
def test_each_attempt_is_reported_with_its_own_calls_whatever_the_order(events):
    """One agent makes calls and submits attempts from one parent. Whenever the attempts are graded and polled, and
    whichever posts Reef loses or refuses, each report names the calls since the submission before, in each resend."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        sent = FakeReef()
        posts = {}
        post = sent.__call__

        def record_post(reef_url, report, **options):
            posts.setdefault(report.commit_hash, []).append((report.references, report.calls))
            return post(reef_url, report, **options)

        patch.setattr("recipes.beta.coral.examples.adapter.watcher.report_attempt", record_post)
        patch.setattr(ReefClient, "record", lambda self, *record: sent.record(*record))
        journal = CallJournal(root / "journal.jsonl")
        watcher = _watcher(root, journal)
        own, submitted, pending = [], {}, []
        for second, event in enumerate([*events, "submit", *["grade"] * 14, "poll", "poll"]):
            now = f"2026-01-01T00:00:{second:02d}+00:00"
            if event == "call":
                own.append(f"call-{second}")
                journal.append(CallRecord("r", now, "s", "agent-1", PARENT_A[:12], "/v1", 200, own[-1]))
            elif event == "submit":
                commit = f"{second:040x}"
                _write_attempt(root / ".coral", commit, status="pending", score=None, timestamp=now)
                submitted[commit], own = (now, tuple(own)), []
                pending.append(commit)
            elif event.startswith("grade") and pending:
                commit = pending.pop(-1 if event == "grade last" else 0)
                _write_attempt(root / ".coral", commit, timestamp=submitted[commit][0])
            elif event in ("poll", "lose", "refuse"):
                sent.fail_with = {"lose": OSError("lost"), "refuse": ReefClientError(400, "no")}.get(event)
                watcher.poll_once()
                sent.fail_with = None
            elif event == "restart":
                watcher = _watcher(root, journal)
        assert posts.keys() == submitted.keys()
        for commit, references in posts.items():
            own = submitted[commit][1]
            assert set(references) == {(own, own)}


def test_a_call_that_reef_no_longer_keeps_is_left_out(tmp_path, fake_reef, monkeypatch):
    def record(self, scenario, record_id):
        if record_id == "gone":
            raise ReefClientError(404, '{"error": {"code": "record_not_found", "message": "unknown"}}')
        return fake_reef.record(scenario, record_id)

    monkeypatch.setattr(ReefClient, "record", record)
    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "gone"), ("agent-1", PARENT_A[:12], "rec-1"))
    _write_attempt(tmp_path / ".coral", COMMIT_1)
    (report,) = _watcher(tmp_path, journal).poll_once()
    assert report.references == ("rec-1",)


@pytest.mark.property
@settings(deadline=None, max_examples=60)
@given(st.lists(st.integers(0, 12), min_size=1, max_size=12), st.randoms(use_true_random=False))
@example([0, 1], None)  # one call that continues another
@example([0, 1, 1], None)  # two that continue the same one
def test_a_report_names_the_last_call_of_each_conversation(parents, random):
    """Call ``n`` continues the call ``parents[n] - 1``, or starts a conversation for 0 or a later number. Reef takes no
    reference inside the trajectory of another one, and the trajectories of the references hold every call."""
    store = memory_records("s")
    replies = {}
    records = {}
    for number, parent in enumerate(parents):
        name = f"call-{number}"
        before = replies[parent - 1] if 0 < parent <= number else []
        messages = [*before, {"role": "user", "content": f"turn {number}"}]
        reply = {"role": "assistant", "content": f"reply {number}"}
        replies[number] = [*messages, reply]
        called = inference(name, scenario="s", messages=messages, response={"choices": [{"message": reply}]})
        store.append(called)
        records[name] = {"sequence": number + 1, "payload": called.payload}
    journaled = list(records)
    if random is not None:
        # The gateway journals a call when it ends, so calls that overlap come in any order.
        random.shuffle(journaled)
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        sent = FakeReef()
        sent.records = records
        patch.setattr("recipes.beta.coral.examples.adapter.watcher.report_attempt", sent)
        patch.setattr(ReefClient, "record", lambda self, *record: sent.record(*record))
        journal = _journal_with(Path(root), *(("agent-1", PARENT_A[:12], name) for name in journaled))
        _write_attempt(Path(root) / ".coral", COMMIT_1)
        (report,) = _watcher(Path(root), journal).poll_once()
    trajectories = {reference: set(store.trajectory("s", reference)) for reference in report.references}
    for reference, calls in trajectories.items():
        assert calls & set(report.references) == {reference}
    assert set().union(*trajectories.values()) == set(records) == set(report.calls)


@pytest.mark.integration
def test_reef_takes_the_report_of_an_attempt_with_a_tool_loop(tmp_path):
    reef = ServedReef(tmp_path / "reef")
    try:
        reef.dispatcher.lifecycle.registry.get_or_create("s")
        messages = [{"role": "user", "content": "improve the program"}]
        for turn in range(3):
            called = inference(f"call-{turn}", scenario="s", messages=list(messages), response=REPLY)
            reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
            messages += [REPLY["choices"][0]["message"], {"role": "user", "content": f"tool result {turn}"}]
        calls = [("agent-1", PARENT_A[:12], name) for name in ("call-0", "gone", "call-1", "call-2")]
        _write_attempt(tmp_path / ".coral", COMMIT_1)
        watcher = AttemptWatcher(
            coral_dir=tmp_path / ".coral",
            journal=_journal_with(tmp_path, *calls),
            reef_url=f"http://127.0.0.1:{reef.served.port}",
            scenario="s",
            run_id="run-1",
            token=TOKEN,
        )
        (report,) = watcher.poll_once()
        assert report.references == ("call-2",)
        (stored,) = reef.dispatcher.records.read_records(
            "s", after_sequence=0, limit=10, request_type=RequestType.REPORT
        )["records"]
        assert stored["references"] == ["call-2"]
    finally:
        reef.close()


def test_an_attempt_without_a_score_is_not_reported_and_keeps_its_calls(tmp_path, fake_reef):
    # The recipe requires a score, so Reef would refuse the report of an attempt that crashed.
    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "rec-1"))
    _write_attempt(tmp_path / ".coral", COMMIT_1, parent=PARENT_A, status="crashed", score=None)
    watcher = _watcher(tmp_path, journal)
    assert watcher.poll_once() == [] and fake_reef.reports == []
    # A later attempt from the same parent does not take the calls of the crashed one, also after a restart.
    _write_attempt(tmp_path / ".coral", COMMIT_2, parent=PARENT_A, timestamp="2026-01-01T00:00:40+00:00")
    (second,) = _watcher(tmp_path, journal).poll_once()
    assert second.commit_hash == COMMIT_2 and second.references == ()


def test_run_drains_once_after_stop(tmp_path, fake_reef):
    import threading

    journal = _journal_with(tmp_path, ("agent-1", PARENT_A[:12], "rec-1"))
    watcher = _watcher(tmp_path, journal)
    stop = threading.Event()
    stop.set()  # loop body never runs; the final drain still must
    _write_attempt(tmp_path / ".coral", COMMIT_1, parent=PARENT_A)
    watcher.run(stop, interval_s=0.01)
    assert len(fake_reef.reports) == 1
