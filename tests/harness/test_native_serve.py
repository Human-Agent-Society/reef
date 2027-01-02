"""The serve form: one resident process holds the tree live, follows Reef's head between steps, and lets the model inspect and try.

A fake Reef on localhost plays the model (a scripted reply per request, the
receipt and artifact headers on every answer), the snapshot catalog, and one
source tree per snapshot, so every path of ``reef-native serve`` runs
hermetically."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import socketserver
import stat
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.harness.capture import CaptureProxy, SharedCaptureProxy
from reef.harness.runners.native import serve, serve_socket, serve_types
from reef.harness.runners.native.__main__ import main
from reef.harness.runners.native.artifact_client import ArtifactClient, ArtifactClientError, EventWriter, HeadWatch
from reef.harness.runners.native.host import NativeHost
from reef.harness.runners.native.serve import Server
from reef.harness.runners.native.serve_types import HARNESS_SNAPSHOT_FILE, ServeError
from reef.harness.tree.checks import NATIVE_RESERVED_TOOL_NAMES
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.harness.tree.validate import validate_tree
from tests.support.harness_render import native_hook, native_json, native_tool
from tests.support.native_serve import (
    NATIVE,
    SCENARIO,
    SEED_EDGES,
    SEED_STAGES,
    FakeReef,
    HeadMove,
    Lines,
    logged_events,
    main_graph,
    model_reply,
    pulled_tree,
    run_turn,
    running,
    session_file,
    tool_call,
    tool_files,
    typed,
)
from tests.support.polling import wait_until

RULES = {"rules.md": "Be brief."}


@pytest.fixture
def reef() -> Iterator[FakeReef]:
    with contextlib.closing(FakeReef()) as server:
        yield server


def mounted_tools(server: Server) -> list[str]:
    """The tool files of every mount directory left on disk: only the current mount stays."""
    return sorted(path.name for path in server.mounts_dir.glob("*/native/tools/*.py"))


# -- sessions and turns ------------------------------------------------------------------------------------


def test_serve_keeps_only_a_receipt_for_an_answered_call_during_the_turn(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", RULES)
    reef.replies = [model_reply("answer")]
    captured = []

    class Observer(serve_types.EventSink):
        def send(self, line: str) -> None:
            if json.loads(line)["type"] == "assistant/message":
                captured.extend(server._proxy.store.snapshot())

    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        result = server.turn("hello", None, server.dest, Observer())
        assert result["receipts"] == ["r-1"]
        assert [(turn["receipt"], turn["request"], turn["response"]) for turn in captured] == [("r-1", None, None)]
        assert server._proxy.store.snapshot() == []


def test_two_turns_in_one_session_keep_the_messages_and_number_the_turns(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout", "    return 'LOUD'")})
    reef.replies = [
        model_reply("hi"),
        model_reply(tool_calls=[tool_call("shout", {}, "c1")]),
        model_reply("still here"),
    ]
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        first, streamed = run_turn(server, "say hi")
        assert not server._proxy.store.keeps_bodies
        assert server._proxy.store.snapshot() == []
        assert first == {"exit": 0, "session": first["session"], "turn": 1, "text": "hi", "receipts": ["r-1"]}
        assert len(first["session"]) == 12
        assert [event["type"] for event in streamed][:3] == ["session", "turn/start", "stage/enter"]
        second, _ = run_turn(server, "and again", session=first["session"])
        assert server._proxy.store.snapshot() == []
        # Each turn returns the receipts of its own model calls, so its caller reports against them.
        assert second == {
            "exit": 0,
            "session": first["session"],
            "turn": 2,
            "text": "still here",
            "receipts": ["r-2", "r-3"],
        }
        assert server.status()["sessions"] == 1

    assert [message["content"] for message in reef.requests[1]["body"]["messages"]] == [
        "Be brief.",
        "say hi",
        "hi",
        "and again",
    ]
    events = logged_events(session_file(server, first["session"]))
    assert [event["seq"] for event in events] == list(range(len(events)))
    assert len(typed(events, "session")) == 1
    header = typed(events, "session")[0]
    assert header["mode"] == "serve" and header["artifact_id"] == "r1"
    assert [start["turn"] for start in typed(events, "turn/start")] == [1, 2]
    assert [start["prompt"] for start in typed(events, "turn/start")] == ["say hi", "and again"]
    assert [end["turn"] for end in typed(events, "turn/end")] == [1, 2]
    assert [step["turn"] for step in typed(events, "step/start")] == [1, 2, 2]
    # One header for the whole session: nothing the model saw changed between the turns.
    assert len(typed(events, "request/header")) == 1
    assert typed(events, "tool/result")[0]["content"] == "LOUD"
    assert {request["headers"]["x-reef-tag-artifact_id"] for request in reef.requests} == {"r1"}
    assert {request["headers"]["x-reef-scenario"] for request in reef.requests} == {SCENARIO}
    assert list(server.sessions_dir.glob("*/session.jsonl")) == [session_file(server, first["session"])]
    # stop took the mounts and the socket down
    assert not server.mounts_dir.exists() and not server.socket_path.exists()


def test_a_poll_during_a_turn_moves_the_head_and_the_mount_lands_between_two_steps(
    tmp_path: Path, reef: FakeReef
) -> None:
    reef.publish("r1", {**RULES, **tool_files("whisper", "    return 'quiet'")})
    reef.replies = [
        model_reply(tool_calls=[tool_call("shout", {}, "c1")]),
        model_reply(tool_calls=[tool_call("shout", {}, "c2")]),
        model_reply("ok"),
    ]
    dest = pulled_tree(tmp_path, reef, "r1")
    r2 = {**RULES, **tool_files("whisper", "    return 'quiet'"), **tool_files("shout", "    return 'LOUD'")}
    with running(dest) as server:
        # The head moves during the first model call, and a poll finds it before the answer returns.
        wait_until(lambda: reef.polls >= 1)
        reef.head_move = HeadMove("r2", r2, server)
        result, _ = run_turn(server, "shout")
        assert result["exit"] == 0 and server.status()["artifact_id"] == "r2"
        assert sorted(server.host.tools) == ["shout", "whisper"]

    events = logged_events(session_file(server, result["session"]))
    kinds = [(event["type"], event["data"].get("step", event["data"].get("artifact_id"))) for event in events]
    assert kinds.index(("harness/mount", "r2")) > kinds.index(("step/end", 1))
    assert kinds.index(("harness/mount", "r2")) < kinds.index(("step/start", 2))
    mount = typed(events, "harness/mount")[0]
    assert mount == {"artifact_id": "r2", "parent_artifact_id": "r1", "source": "release", "files": 3}
    headers = typed(events, "request/header")
    assert [[t["function"]["name"] for t in h["tools"]] for h in headers] == [["whisper"], ["shout", "whisper"]]
    results = typed(events, "tool/result")
    assert results[0]["error"]["code"] == "UNKNOWN_TOOL" and results[1]["content"] == "LOUD"
    assert [request["headers"]["x-reef-tag-artifact_id"] for request in reef.requests] == ["r1", "r2", "r2"]
    # What a restart boots from: the stored source tree and the snapshot file name the mounted artifact.
    assert json.loads((dest / HARNESS_SNAPSHOT_FILE).read_text())["artifact_id"] == "r2"
    assert HarnessTree.read(dest / serve_types.SOURCE_DIR) == HarnessTree(r2)


def test_a_restart_boots_from_the_stored_source_tree_without_asking_reef(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest) as server:
        assert server.status()["artifact_id"] == "r1"
    # Reef no longer knows r1: the next start boots from source/ as the snapshot file names it.
    reef.snapshots.pop("r1")
    reef.order.remove("r1")
    with running(dest) as server:
        log = server.sessions_dir / serve_types.SERVE_LOG
        assert server.status()["artifact_id"] == "r1" and list(server.host.tools) == ["shout"]
        assert [(m["artifact_id"], m["source"]) for m in typed(logged_events(log), "harness/mount")][-1] == (
            "r1",
            "boot",
        )


def test_the_poll_mounts_a_new_head_at_the_turn_boundary_and_the_next_turn_runs_the_new_graph(
    tmp_path: Path, reef: FakeReef
) -> None:
    reef.publish("r1", main_graph(SEED_STAGES, SEED_EDGES))
    reef.replies = [model_reply("one"), model_reply("two")]
    with running(pulled_tree(tmp_path, reef, "r1"), poll_interval_s=0.1) as server:
        first, _ = run_turn(server, "first")
        stages = {**SEED_STAGES, "hello": {"kind": "message", "text": "Hello from r2."}}
        edges = [*SEED_EDGES, {"from": "hello", "when": "done", "to": "think"}]
        reef.publish("r2", main_graph(stages, edges, start="hello"), parent="r1")
        log = server.sessions_dir / serve_types.SERVE_LOG
        wait_until(
            lambda: any(m["artifact_id"] == "r2" for m in typed(logged_events(log), "harness/mount")),
        )
        assert server.status()["artifact_id"] == "r2" and server.status()["pending_mount"] is None
        _, streamed = run_turn(server, "second", session=first["session"])

    # The mount landed while no turn was open, so it went to the process's own log, not a session.
    assert [m["source"] for m in typed(logged_events(log), "harness/mount")] == ["boot", "release"]
    assert "harness/mount" not in {event["type"] for event in logged_events(session_file(server, first["session"]))}
    assert [e["stage"] for e in typed(streamed, "stage/enter")][:2] == ["hello", "think"]
    assert reef.requests[1]["body"]["messages"][-1]["content"] == "Hello from r2."


def test_a_failed_mount_keeps_the_previous_tree_serving(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**tool_files("good"), **tool_files("spare")})
    reef.replies = [model_reply(tool_calls=[tool_call("good", {}, "c1")]), model_reply("fine")]
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, poll_interval_s=0.1) as server:
        broken = native_tool("broken", "def helper(args, workdir):\n    return 1\n")
        # r2 changes good, drops spare and adds a file that cannot load: none of it may reach the host.
        reef.publish("r2", {**tool_files("good", "    return 'changed'"), **broken}, parent="r1")
        log = server.sessions_dir / serve_types.SERVE_LOG
        wait_until(lambda: bool(typed(logged_events(log), "harness/mount-failed")))
        failed = typed(logged_events(log), "harness/mount-failed")[0]
        assert failed["artifact_id"] == "r2" and failed["source"] == "release"
        assert "no top level statement of broken.py binds run" in failed["error"]
        assert server.status()["artifact_id"] == "r1" and sorted(server.host.tools) == ["good", "spare"]
        assert mounted_tools(server) == ["good.py", "spare.py"]
        result, streamed = run_turn(server, "go")
        assert result["exit"] == 0 and typed(streamed, "tool/result")[0]["content"] == "ok"
        # Announced once: the head that failed is not retried every poll while it stands.
        polls = reef.polls
        # The second request can only start after the previous poll and its mount attempt return.
        wait_until(lambda: reef.polls >= polls + 2)
        assert len(typed(logged_events(log), "harness/mount-failed")) == 1

    assert json.loads((dest / HARNESS_SNAPSHOT_FILE).read_text())["artifact_id"] == "r1"
    assert [m["artifact_id"] for m in typed(logged_events(log), "harness/mount")] == ["r1"]
    assert reef.requests[0]["headers"]["x-reef-tag-artifact_id"] == "r1"


def test_follow_pinned_announces_the_head_and_the_mount_control_applies_it(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", tool_files("one"))
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, follow="pinned", poll_interval_s=0.1) as server:
        reef.publish("r2", {**tool_files("one"), **tool_files("two")}, parent="r1")
        log = server.sessions_dir / serve_types.SERVE_LOG
        wait_until(lambda: bool(typed(logged_events(log), "artifact/available")))
        assert typed(logged_events(log), "artifact/available") == [{"artifact_id": "r2"}]
        assert server.status()["artifact_id"] == "r1" and server.status()["follow"] == "pinned"
        reply = serve.request(server.socket_path, {"control": "mount", "artifact_id": "r2"})
        assert reply == {"type": "control/result", "data": {"mounted": True, "artifact_id": "r2", "error": None}}
        assert server.status()["artifact_id"] == "r2" and sorted(server.host.tools) == ["one", "two"]
        missing = serve.request(server.socket_path, {"control": "mount", "artifact_id": "r9"})
        assert missing["data"]["mounted"] is False and "404" in missing["data"]["error"]

    assert json.loads((dest / HARNESS_SNAPSHOT_FILE).read_text())["parent_artifact_id"] == "r1"
    assert [m["artifact_id"] for m in typed(logged_events(log), "harness/mount")] == ["r1", "r2"]


def test_a_poll_failure_is_logged_with_backoff_and_the_process_keeps_serving(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", tool_files("one"))
    reef.replies = [model_reply("served")]
    reef.fail_artifacts = True
    with running(pulled_tree(tmp_path, reef, "r1"), poll_interval_s=0.1) as server:
        log = server.sessions_dir / serve_types.SERVE_LOG
        wait_until(lambda: len(typed(logged_events(log), "artifact/poll-failed")) >= 2)
        failures = typed(logged_events(log), "artifact/poll-failed")
        assert "500" in failures[0]["error"] and [f["retry_in_s"] for f in failures[:2]] == [0.1, 0.2]
        result, _ = run_turn(server, "go")
        assert result["text"] == "served"
        reef.fail_artifacts = False
        reef.publish("r2", {**tool_files("one"), **tool_files("two")}, parent="r1")
        wait_until(lambda: server.status()["artifact_id"] == "r2")


def test_a_poll_that_times_out_retries_at_the_interval_and_a_reef_that_is_down_backs_off() -> None:
    """A catalog read that waits behind a running evolve step's lock times out: a busy Reef, polled again at
    the interval so the head lands as soon as the step ends. Only a Reef that does not answer at all backs off."""

    class _Client:
        def __init__(self, outcomes: list[Any]) -> None:
            self.outcomes = outcomes

        def poll(self) -> str | None:
            outcome = self.outcomes.pop(0) if self.outcomes else "r1"
            if isinstance(outcome, Exception):
                raise outcome
            return str(outcome)

    class _ArtifactListener(serve.ArtifactUpdateListener):
        def __init__(self) -> None:
            self.heads: list[tuple[str, str]] = []

        def new_head(self, artifact_id: str, source: str) -> None:
            self.heads.append((artifact_id, source))

    events: list[dict[str, Any]] = []

    class _Log(EventWriter):
        def write(self, type_: str, data: Any) -> None:
            events.append({"type": type_, **data})

    busy = ArtifactClientError("GET /reef/harness/artifacts failed: TimeoutError: timed out", timed_out=True)
    down = ArtifactClientError("GET /reef/harness/artifacts failed: URLError: Connection refused")
    artifact_listener = _ArtifactListener()
    watch = HeadWatch(_Client([busy, busy, busy, down, down, "r2"]), artifact_listener, _Log(), 0.01, mounted="r1")  # type: ignore[arg-type]
    watch.start()
    try:
        wait_until(lambda: artifact_listener.heads == [("r2", "poll")])
    finally:
        watch.stop()
    assert [event["type"] for event in events] == ["artifact/poll-failed"] * 5
    assert [event["retry_in_s"] for event in events] == [0.01, 0.01, 0.01, 0.01, 0.02]


def mount_logged(log: Path, artifact_id: str) -> bool:
    return any(event["artifact_id"] == artifact_id for event in typed(logged_events(log), "harness/mount"))


# Fixes: a026d69b0
@pytest.mark.property
@given(
    st.lists(st.sampled_from(["harness/mount-failed", "artifact/poll-failed", "harness/mount"]), max_size=12),
    st.integers(min_value=2, max_value=999),
)
def test_reopened_serve_log_keeps_mount_sequence_and_excludes_turn_events(intervening: list[str], target: int) -> None:
    """Simulate a status change that precedes installation by any number of log entries."""
    artifact = f"r{target}"
    with TemporaryDirectory() as directory:
        log = Path(directory) / serve_types.SERVE_LOG
        assert not mount_logged(log, artifact)
        with contextlib.closing(serve_types.EventLog(log)) as events:
            events.write("harness/mount", {"artifact_id": "r1"})
            events.write("harness/mount-failed", {"artifact_id": artifact})
        with contextlib.closing(serve_types.EventLog(log)) as events:
            with contextlib.closing(serve_types.ServeSession(log.with_name("turn.jsonl"))) as turn:
                events.bind(turn)
                events.write("harness/mount", {"artifact_id": artifact})
                events.bind(None)
                assert mount_logged(turn.path, artifact)
            assert not mount_logged(log, artifact)
            for kind in intervening:
                events.write(kind, {"artifact_id": "r1" if kind == "harness/mount" else artifact})
                assert not mount_logged(log, artifact)
            events.write("harness/mount", {"artifact_id": artifact})
            assert mount_logged(log, artifact)

        assert [entry["seq"] for entry in logged_events(log)] == list(range(len(intervening) + 3))


def test_a_manifest_fetch_that_times_out_is_retried_by_the_next_poll(tmp_path: Path, reef: FakeReef) -> None:
    """The head moved, the poll saw it, and the manifest read then waited behind the next step's lock: the mount
    fails on the timeout, and the next poll that names the head announces it again instead of leaving it."""
    reef.publish("r1", tool_files("one"))
    with running(pulled_tree(tmp_path, reef, "r1"), poll_interval_s=0.1, artifact_timeout_s=0.2) as server:
        log = server.sessions_dir / serve_types.SERVE_LOG
        reef.hang_manifest_s = 0.6
        reef.publish("r2", {**tool_files("one"), **tool_files("two")}, parent="r1")
        # The artifact ID changes before installation and the mount log write finish.
        wait_until(
            lambda: mount_logged(log, "r2"),
        )
        assert server.status()["artifact_id"] == "r2"
        failed = typed(logged_events(log), "harness/mount-failed")
        assert [f["artifact_id"] for f in failed] == ["r2"] and "timed out" in failed[0]["error"]
        assert [m["artifact_id"] for m in typed(logged_events(log), "harness/mount")] == ["r1", "r2"]


def test_an_artifact_request_that_times_out_is_marked_busy_and_a_refused_one_is_not() -> None:
    listener = socket.socket()
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        # A port that accepts the connection and never answers: the read times out, as behind a step's lock.
        client = ArtifactClient(f"http://127.0.0.1:{listener.getsockname()[1]}", None, "s", timeout_s=0.05)
        with pytest.raises(ArtifactClientError) as busy:
            client.artifacts()
        assert busy.value.timed_out is True and "timed out" in str(busy.value)
        listener.close()
        with pytest.raises(ArtifactClientError) as refused:
            client.artifacts()
        assert refused.value.timed_out is False and refused.value.status is None
    finally:
        with contextlib.suppress(OSError):
            listener.close()


def test_the_turn_timeout_ends_the_turn_before_the_next_step(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", tool_files("slow"))
    reef.replies = [model_reply(tool_calls=[tool_call("slow", {}, "c1")]), model_reply("never")]
    reef.delay_s = 0.15
    with running(pulled_tree(tmp_path, reef, "r1"), turn_timeout_s=0.05) as server:
        result, streamed = run_turn(server, "go")
    assert result["exit"] == 0 and result["text"] == ""
    assert typed(streamed, "turn/end") == [{"turn": 1, "reason": {"kind": "turn-timeout", "seconds": 0.05}}]
    assert len(reef.requests) == 1 and len(typed(streamed, "tool/result")) == 1


def test_a_malformed_request_answers_an_error_and_the_socket_path_falls_back_to_tmp(
    tmp_path: Path, reef: FakeReef
) -> None:
    reef.publish("r1", {})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest) as server:
        assert serve.request(server.socket_path, {"nothing": 1}) == {
            "type": "error",
            "data": {"message": "request must carry turn or control"},
        }
        assert serve.request(server.socket_path, {"turn": {"prompt": 3}})["type"] == "error"
        assert serve.request(server.socket_path, {"control": "reboot"})["data"]["message"].startswith(
            "unknown control"
        )
        assert serve.request(server.socket_path, {"turn": {"prompt": "x", "session": "bad id"}})["type"] == "error"
        with pytest.raises(ServeError, match="already listens"):
            Server(dest, scenario=SCENARIO).start()
    with pytest.raises(ServeError, match="no serve process"):
        serve.request(server.socket_path, {"control": "status"})
    deep = tmp_path / ("d" * 60) / ("e" * 60)
    (deep / "native").mkdir(parents=True)
    (deep / "native" / "models.json").write_text("{}")
    assert (
        str(serve_types.socket_path(deep)).startswith(f"/tmp/reef-native-{os.getuid()}/")
        and serve_types.socket_path(deep).suffix == ".sock"
    )
    assert serve_types.socket_path(deep) == serve_types.socket_path(deep / "native") != serve_types.socket_path(dest)
    assert serve_types.socket_path(dest, Path("/x/own.sock")) == Path("/x/own.sock")
    assert len(str(serve_types.socket_path(dest)).encode()) <= serve_types.MAX_SOCKET_PATH_BYTES
    assert serve_types.tree_layout(dest / "native") == (dest, dest / "native")
    with pytest.raises(ServeError, match="scenario is required"):
        Server(dest, scenario="")
    # No stored source tree, and a snapshot Reef does not know: nothing to boot.
    (dest / HARNESS_SNAPSHOT_FILE).write_text(json.dumps({"artifact_id": "r9"}) + "\n", encoding="utf-8")
    shutil.rmtree(dest / serve_types.SOURCE_DIR)
    with pytest.raises(ServeError, match=r"no source tree under .* and Reef answered none"):
        Server(dest, scenario=SCENARIO).start()


def deep_tree(tmp_path: Path) -> Path:
    """A tree whose ``native/serve.sock`` path is too long for a socket address, so the fallback is used."""
    deep = tmp_path / ("d" * 60) / ("e" * 60)
    (deep / "native").mkdir(parents=True)
    (deep / "native" / "models.json").write_text("{}")
    return deep


def test_the_fallback_socket_lives_in_a_private_directory_of_this_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serve_types, "SHORT_SOCKET_ROOT", tmp_path)
    directory = serve_types.private_socket_directory()
    assert directory == tmp_path / f"reef-native-{os.getuid()}"
    assert stat.S_ISDIR(directory.lstat().st_mode)
    assert directory.lstat().st_uid == os.getuid()
    assert stat.S_IMODE(directory.lstat().st_mode) == 0o700
    assert serve_types.socket_path(deep_tree(tmp_path)).parent == directory


def test_the_fallback_socket_refuses_a_directory_open_to_other_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serve_types, "SHORT_SOCKET_ROOT", tmp_path)
    directory = tmp_path / f"reef-native-{os.getuid()}"
    directory.mkdir()
    directory.chmod(0o755)
    with pytest.raises(ServeError, match="not a private directory"):
        serve_types.socket_path(deep_tree(tmp_path))


def test_the_fallback_socket_refuses_a_symlink_in_place_of_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serve_types, "SHORT_SOCKET_ROOT", tmp_path)
    (tmp_path / f"reef-native-{os.getuid()}").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ServeError, match="not a private directory"):
        serve_types.socket_path(deep_tree(tmp_path))


def test_the_fallback_socket_refuses_a_file_in_place_of_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serve_types, "SHORT_SOCKET_ROOT", tmp_path)
    (tmp_path / f"reef-native-{os.getuid()}").write_text("taken")
    with pytest.raises(ServeError, match="not a private directory"):
        serve_types.socket_path(deep_tree(tmp_path))


# -- the subcommands, end to end ---------------------------------------------------------------------------


def launcher(tmp_path: Path) -> Path:
    """reef-native as the console script would be: this interpreter running the subcommand dispatch."""
    root = Path(__file__).resolve().parents[2]
    path = tmp_path / "reef-native"
    path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(root)!r})\n"
        "from reef.harness.runners.native.__main__ import main\nsys.exit(main())\n"
    )
    path.chmod(0o755)
    return path


def test_the_serve_status_turn_and_mount_subcommands_run_end_to_end(
    tmp_path: Path, reef: FakeReef, capsys: pytest.CaptureFixture[str]
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout", "    return 'LOUD'")})
    reef.replies = [
        model_reply("hello"),
        model_reply(tool_calls=[tool_call("shout", {}, "c1")]),
        model_reply("loud enough"),
    ]
    dest = pulled_tree(tmp_path, reef, "r1")
    binary = launcher(tmp_path)
    env = {**os.environ, "REEF_HARNESS_SCENARIO": SCENARIO}
    env.pop("REEF_NATIVE_ENFORCE", None)
    process = subprocess.Popen(
        [str(binary), "serve", "--tree", str(dest), "--poll-interval", "0.1"],
        env=env,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        socket_path = serve_types.socket_path(dest)  # under /tmp when the tree's own path is too long for a socket
        wait_until(lambda: socket_path.exists() or process.poll() is not None, timeout_seconds=30.0)
        assert process.poll() is None, process.stderr.read()  # type: ignore[union-attr]

        def run(*args: str) -> tuple[int, str]:
            """One client command against the serve process: its exit code and its output."""
            return main([*args, "--tree", str(dest)]), capsys.readouterr().out

        exit_code, output = run("status")
        assert exit_code == 0 and json.loads(output) == {
            "artifact_id": "r1",
            "parent_artifact_id": None,
            "follow": "head",
            "files": 2,
            "pending_mount": None,
            "sessions": 0,
            "socket": str(socket_path),
            "self_tools": False,
        }
        exit_code, output = run("turn", "-p", "say hello", "--workdir", str(tmp_path))
        lines = [json.loads(line) for line in output.splitlines()]
        assert exit_code == 0 and lines[0]["type"] == "session" and lines[-1]["type"] == "turn/result"
        session = lines[-1]["data"]["session"]
        assert lines[-1]["data"] == {"exit": 0, "session": session, "turn": 1, "text": "hello", "receipts": ["r-1"]}
        assert run("turn", "-p", "shout", "--session", session, "--quiet") == (0, "loud enough\n")
        assert len(reef.requests) == 3 and reef.requests[2]["body"]["messages"][1]["content"] == "say hello"

        reef.publish("r2", {**RULES, **tool_files("shout", "    return 'LOUD'"), **tool_files("hum")}, parent="r1")
        wait_until(
            lambda: serve.request(socket_path, {"control": "status"})["data"]["artifact_id"] == "r2",
        )
        exit_code, output = run("mount", "r1")
        assert exit_code == 0 and json.loads(output)["mounted"] is True
        # A manual move off the head sticks: the head was announced once and is not redone every poll.
        polls = reef.polls
        wait_until(lambda: reef.polls >= polls + 2)
        assert json.loads(run("status")[1])["artifact_id"] == "r1"
        assert run("mount", "r9")[0] == 1
    finally:
        process.send_signal(signal.SIGTERM)
        stderr = process.communicate(timeout=30)[1]
    assert process.returncode == 0, stderr
    assert "artifact r1 on" in stderr
    assert not socket_path.exists() and not (dest / "native" / "mounts").exists()
    # The run form and its flags are untouched behind the dispatch.
    assert main(["--version"]) == 0 and capsys.readouterr().out.startswith("reef-native ")


# -- the self tools ----------------------------------------------------------------------------------------

WHISPER = tool_files("whisper", "    return 'quiet'")


def test_a_trial_mount_tags_its_calls_and_is_unmounted_at_turn_end(tmp_path: Path, reef: FakeReef) -> None:
    served = {**RULES, **tool_files("shout", "    return 'LOUD'")}
    reef.publish("r1", served)
    reef.replies = [
        model_reply(tool_calls=[tool_call("harness_try", {"patch": WHISPER}, "c1")]),
        model_reply(tool_calls=[tool_call("whisper", {}, "c2")]),
        model_reply("done"),
    ]
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, self_tools=True) as server:
        assert sorted(server.host.tools) == ["harness_inspect", "harness_try", "shout"]
        result, streamed = run_turn(server, "try a whisper")
        assert result["exit"] == 0 and result["text"] == "done"
        assert result["receipts"] == ["r-1"]
        assert sorted(server.host.tools) == ["harness_inspect", "harness_try", "shout"]
        assert server.live_tree() == HarnessTree(served)
        assert "whisper.py" not in mounted_tools(server)

    results = typed(streamed, "tool/result")
    tried = json.loads(results[0]["content"])
    assert tried["mounted"] is True and len(tried["try_id"]) == 8
    assert results[0]["enforcement"] == {"mode": "none", "denied": []} and results[1]["content"] == "quiet"
    mount = typed(streamed, "harness/mount")[0]
    assert mount["source"] == "try" and mount["try_id"] == tried["try_id"] and mount["artifact_id"] == "r1"
    assert mount["paths"] == ["native/tools/whisper.py"] and mount["files"] == 3
    headers = typed(streamed, "request/header")
    assert [t["function"]["name"] for t in headers[1]["tools"]][-2:] == ["shout", "whisper"]
    types = [event["type"] for event in streamed]
    assert types.index("harness/unmount") > types.index("turn/end")
    assert typed(streamed, "harness/unmount")[0]["try_id"] == tried["try_id"]
    assert [r["headers"].get("x-reef-tag-trial") for r in reef.requests] == [None, tried["try_id"], tried["try_id"]]
    assert {r["headers"]["x-reef-tag-artifact_id"] for r in reef.requests} == {"r1"}
    # A trial is not served: the snapshot file and the stored source tree still name r1.
    assert json.loads((dest / HARNESS_SNAPSHOT_FILE).read_text())["artifact_id"] == "r1"
    assert HarnessTree.read(dest / serve_types.SOURCE_DIR) == HarnessTree(served)


def test_a_trial_that_fails_validation_or_load_is_refused_and_the_served_tree_stays(
    tmp_path: Path, reef: FakeReef
) -> None:
    reef.publish("r1", tool_files("shout", "    return 'LOUD'"))
    off_layout = {"native/tools/shout.md": "not a tool"}
    broken = native_tool("whisper", "def helper(args, workdir):\n    return 1\n")
    # Validation passes it (listen is bound, EVENT is a literal), and its top level raises when the mount imports it.
    raising = native_hook(
        "boom", "pre_step", "raise RuntimeError('boom')\ndef listen(payload, next):\n    return next()\n"
    )
    loop = native_json("graphs", {"name": "x"}) | {"native/loops/main.py": "def run_turn(ctx):\n    return\n"}
    reef.replies = [
        model_reply(tool_calls=[tool_call("harness_try", {"patch": off_layout}, "c1")]),
        model_reply(tool_calls=[tool_call("harness_try", {"patch": broken}, "c2")]),
        model_reply(tool_calls=[tool_call("harness_try", {"patch": raising}, "c6")]),
        model_reply(tool_calls=[tool_call("harness_try", {"patch": loop}, "c3")]),
        model_reply(tool_calls=[tool_call("harness_try", {"patch": {}}, "c4")]),
        model_reply(tool_calls=[tool_call("harness_try", {"patch": "nope"}, "c5")]),
        model_reply("done"),
    ]
    with running(pulled_tree(tmp_path, reef, "r1"), self_tools=True) as server:
        result, streamed = run_turn(server, "try things")
        assert result["exit"] == 0 and server.live_tree() == HarnessTree(tool_files("shout", "    return 'LOUD'"))
    results = typed(streamed, "tool/result")
    assert "native/tools/shout.md: not a path of the native harness tree" in json.loads(results[0]["content"])["error"]
    assert "binds no run(args, workdir) at its top level" in json.loads(results[1]["content"])["error"]
    assert "boom.py failed to import: RuntimeError: boom" in json.loads(results[2]["content"])["error"]
    # A trial never mounts a native loop, which would run in this process.
    assert results[3]["error"]["code"] == "TOOL_FAILED" and "is a native loop" in results[3]["content"]
    assert (
        results[4]["error"]["code"] == "TOOL_FAILED" and "patch must change at least one path" in results[4]["content"]
    )
    assert results[5]["error"]["code"] == "INVALID_ARGS"  # the declaration's schema holds before run sees the call
    # Validation refuses the first two before a mount; only the hook that raises on import reaches one and fails.
    failed = typed(streamed, "harness/mount-failed")
    assert [f["source"] for f in failed] == ["try"]
    assert "harness/unmount" not in {event["type"] for event in streamed}
    assert [r["headers"].get("x-reef-tag-trial") for r in reef.requests] == [None] * 7


def test_harness_inspect_reads_the_tree_the_graphs_the_results_and_the_status(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r0", tool_files("shout"))
    rejected = [{"step": 2, "patch": {"skills/x/SKILL.md": "# x"}, "reason": "lost"}]
    served = {**tool_files("shout"), **main_graph(SEED_STAGES, SEED_EDGES)}
    reef.publish("r1", served, parent="r0", rejected=rejected)
    reef.replies = [
        model_reply(tool_calls=[tool_call("harness_inspect", {"what": what}, f"c-{what}")])
        for what in ("tree", "graph", "results", "status", "nope")
    ]
    reef.replies.append(model_reply("looked"))
    with running(pulled_tree(tmp_path, reef, "r1"), self_tools=True) as server:
        result, streamed = run_turn(server, "look around")
        socket_path = server.socket_path
    assert result["text"] == "looked"
    tree, graph, results, status, nope = typed(streamed, "tool/result")
    assert json.loads(tree["content"]) == {"artifact_id": "r1", "files": served}
    graphs = json.loads(graph["content"])
    assert graphs["main"]["start"] == "think" and list(graphs["graphs"]) == ["main"]
    seen = json.loads(results["content"])
    assert [row["artifact_id"] for row in seen["artifacts"]] == ["r1", "r0"]
    assert seen["artifacts"][0]["evaluation"] == {"wins": 1, "rejected": rejected} and seen["head"] == "r1"
    assert seen["rejected"] == rejected
    assert json.loads(status["content"]) == {
        "artifact_id": "r1",
        "parent_artifact_id": "r0",
        "follow": "head",
        "files": 2,
        "pending_mount": None,
        "sessions": 1,
        "socket": str(socket_path),
        "self_tools": True,
    }
    assert nope["error"]["code"] == "TOOL_FAILED" and "what must be one of" in nope["content"]


def test_a_tree_tool_with_a_self_tools_name_does_not_mount(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", tool_files("shout"))
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, self_tools=True, poll_interval_s=0.1) as server:
        reef.publish("r2", {**tool_files("shout"), **tool_files(NATIVE_RESERVED_TOOL_NAMES[0])}, parent="r1")
        log = server.sessions_dir / serve_types.SERVE_LOG
        wait_until(lambda: bool(typed(logged_events(log), "harness/mount-failed")))
        failed = typed(logged_events(log), "harness/mount-failed")[0]
        assert failed["artifact_id"] == "r2" and "'harness_inspect' is already installed" in failed["error"]
        assert server.status()["artifact_id"] == "r1" and "shout" in server.host.tools
    # A stored source tree that holds one does not boot either.
    (dest / serve_types.SOURCE_DIR / "native" / "tools" / "harness_try.py").write_text(
        tool_files(NATIVE_RESERVED_TOOL_NAMES[1])["native/tools/harness_try.py"], encoding="utf-8"
    )
    # A record of an earlier Reef has no checksum, so the start takes the stored tree as it is.
    record_path = dest / HARNESS_SNAPSHOT_FILE
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record.pop("tree_checksum", None)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ServeError, match="'harness_try' is already installed"):
        Server(dest, scenario=SCENARIO, self_tools=True).start()
    assert not (dest / "native" / "serve.sock").exists()


def test_validation_refuses_a_tree_tool_with_a_self_tools_name() -> None:
    for name in NATIVE_RESERVED_TOOL_NAMES:
        (problem,) = validate_tree(HarnessTree(tool_files(name)), NATIVE).problems
        assert problem == f"native/tools/{name}.py: tool name {name!r} is reserved for a built-in tool"


# -- the pieces on their own -------------------------------------------------------------------------------


@given(st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=8))
@example([1])
def test_draining_each_batch_releases_its_capture_entries(counts: list[int]) -> None:
    from reef_client.serve import CapturedTurn

    from reef.harness.capture import TaggedStore

    store = TaggedStore({})
    for batch, count in enumerate(counts):
        for i in range(count):
            store.add(CapturedTurn("", "/v1/chat/completions", 200, {}, {}, f"{batch}-{i}", False, 0.0))
        assert [row["receipt"] for row in store.drain()] == [f"{batch}-{i}" for i in range(count)]
        assert store.snapshot() == []


def test_the_capture_proxy_tags_calls_live_and_drains_each_capture_with_its_tags(reef: FakeReef) -> None:
    import urllib.request

    reef.publish("r1", {})
    proxy = CaptureProxy(reef.base_url, SCENARIO, "tok", tags={"artifact_id": "r1"})
    proxy.start()
    try:

        def call() -> None:
            request = urllib.request.Request(
                f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {proxy.api_key}"},
                method="POST",
            )
            urllib.request.urlopen(request, timeout=5).read()

        call()
        proxy.tags["trial"] = "t1"
        call()
        proxy.tags.pop("trial")
        first = [(capture["receipt"], capture["tags"]) for capture in proxy.drain()]
        assert proxy.store.snapshot() == []
        assert proxy.drain() == []
        call()
        second = [(capture["receipt"], capture["tags"]) for capture in proxy.drain()]
    finally:
        proxy.stop()
    tags = [(r["headers"].get("x-reef-tag-artifact_id"), r["headers"].get("x-reef-tag-trial")) for r in reef.requests]
    assert tags == [("r1", None), ("r1", "t1"), ("r1", None)]
    assert {r["headers"]["authorization"] for r in reef.requests} == {"Bearer tok"}
    assert first == [("r-1", {"artifact_id": "r1"}), ("r-2", {"artifact_id": "r1", "trial": "t1"})]
    assert second == [("r-3", {"artifact_id": "r1"})]


@pytest.mark.parametrize("shared", [False, True])
def test_capture_proxy_requires_its_own_key_and_forwards_only_inference(reef: FakeReef, shared: bool) -> None:
    from http.client import HTTPConnection

    reef.publish("r1", {})
    if shared:
        proxy = SharedCaptureProxy()
        prefix = proxy.register_trial("trial", upstream=reef.base_url, scenario=SCENARIO, token="tok")
        other_prefix = proxy.register_trial("other", upstream=reef.base_url, scenario=SCENARIO, token="tok")
    else:
        proxy = CaptureProxy(reef.base_url, SCENARIO, "tok")
        key, wrong_key = proxy.api_key, "tok"
        prefix = ""

    def status(method: str, path: str, headers: dict[str, str]) -> int:
        connection = HTTPConnection("127.0.0.1", proxy.port, timeout=5)
        try:
            connection.request(method, path, '{"messages":[]}' if method == "POST" else None, headers)
            response = connection.getresponse()
            response.read()
            return response.status
        finally:
            connection.close()

    proxy.start()
    try:
        chat = "/v1/chat/completions"
        headers = {} if shared else {"X-Api-Key": key}
        if shared:
            assert status("POST", "/t/trial" + chat, {}) == 404
            assert status("POST", "/t/trial/" + other_prefix.rsplit("/", 1)[1] + chat, {}) == 404
        else:
            assert status("POST", chat, {}) == 401
            assert status("POST", chat, {"Authorization": f"Bearer {wrong_key}"}) == 401
        assert status("GET", prefix + chat, headers) == 404
        assert status("POST", prefix + "/not-an-inference-route", headers) == 404
        assert reef.requests == []
        assert status("POST", prefix + chat, headers) == 200
    finally:
        proxy.stop()

    (request,) = reef.requests
    assert request["headers"]["authorization"] == "Bearer tok"
    assert "x-api-key" not in request["headers"]


def test_a_mount_that_orphans_the_pinned_graph_closes_the_turn_with_an_error(tmp_path: Path, reef: FakeReef) -> None:
    helper = native_json("agents", {"name": "helper", "prompt": "You help.", "max_steps": 1})
    stages = {
        "think": {"kind": "model"},
        "act": {"kind": "tools"},
        "delegate": {"kind": "subagent", "agent": "helper"},
        "done": {"kind": "end", "reason": "completed"},
    }
    edges = [
        {"from": "think", "when": "tool_calls", "to": "act"},
        {"from": "think", "when": "text", "to": "delegate"},
        {"from": "act", "when": "done", "to": "think"},
        *(
            {"from": "delegate", "when": outcome, "to": "done"}
            for outcome in ("completed", "gave_up", "budget", "ask")
        ),
    ]
    reef.publish("r1", {**tool_files("shout", "    return 'LOUD'"), **helper, **main_graph(stages, edges)})
    dest = pulled_tree(tmp_path, reef, "r1")
    # The first answer names r2, which drops the helper and the delegate stage; the graph this turn walks is r1's.
    reef.replies = [
        model_reply(tool_calls=[tool_call("shout", {}, "c1")]),
        model_reply("thinking done"),
        model_reply("helper"),
    ]
    with running(dest) as server:
        wait_until(lambda: reef.polls >= 1)
        tree = {**tool_files("shout", "    return 'LOUD'"), **main_graph(SEED_STAGES, SEED_EDGES)}
        reef.head_move = HeadMove("r2", tree, server)
        result, streamed = run_turn(server, "go")
        assert result["exit"] == 1 and result["text"] == ""
        ended = typed(streamed, "turn/end")[-1]
        assert ended["reason"]["kind"] == "error" and ended["reason"]["error"]["code"] == "TURN_ERROR"
        assert "helper" in ended["reason"]["error"]["message"]
        assert server.status()["artifact_id"] == "r2"
        # The process and the session both survive: the next turn runs the mounted graph.
        reef.replies = [model_reply("second")]
        again, _ = run_turn(server, "again", session=result["session"])
        assert again["exit"] == 0 and again["text"] == "second" and again["turn"] == 2


def test_a_failed_mount_keeps_the_current_host_without_importing_it_again(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "once.marker"
    monkeypatch.setenv("ONCE_MARKER", str(marker))
    # A hook imports at mount (a tool module imports only where a call runs), and this import is not idempotent:
    # a second import of the same module fails on the marker it left.
    once = native_hook(
        "once",
        "pre_step",
        "import os\nopen(os.environ['ONCE_MARKER'], 'x').close()\n\n\ndef listen(payload, next):\n    return next()\n",
    )
    reef.publish("r1", {**once, **tool_files("other")})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, poll_interval_s=0.1) as server:
        assert [hook.name for hook in server.host.hooks["pre_step"]] == ["once"] and marker.exists()
        reef.publish("r2", native_tool("broken", "def helper(args, workdir):\n    return 1\n"), parent="r1")
        log = server.sessions_dir / serve_types.SERVE_LOG
        wait_until(lambda: bool(typed(logged_events(log), "harness/mount-failed")))
        # The new tree was built beside the current one, so the current host stands as it was.
        assert server.status()["artifact_id"] == "r1" and sorted(server.host.tools) == ["other"]
        assert [hook.name for hook in server.host.hooks["pre_step"]] == ["once"]
        assert [m["artifact_id"] for m in typed(logged_events(log), "harness/mount")] == ["r1"]
        # A mount of a tree with the hook imports it afresh in its own directory.
        marker.unlink()
        reef.publish("r3", {**once, **tool_files("other")}, parent="r1")
        wait_until(lambda: server.status()["artifact_id"] == "r3")
        assert [hook.name for hook in server.host.hooks["pre_step"]] == ["once"] and marker.exists()


def test_a_session_from_a_previous_process_is_not_silently_resumed(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", main_graph(SEED_STAGES, SEED_EDGES))
    dest = pulled_tree(tmp_path, reef, "r1")
    reef.replies = [model_reply("first")]
    with running(dest) as server:
        first, _ = run_turn(server, "one", session="abc123")
        assert first["turn"] == 1
    reef.replies = [model_reply("second")]
    with running(dest) as server:
        payload = {"turn": {"prompt": "two", "session": "abc123", "workdir": str(dest)}}
        reply = serve.request(server.socket_path, payload, Lines())
        assert reply["type"] == "error" and "predates this process" in reply["data"]["message"]
        fresh, _ = run_turn(server, "two")
        assert fresh["turn"] == 1 and fresh["session"] != "abc123"
    events = logged_events(session_file(server, "abc123"))
    assert [e["data"]["turn"] for e in events if e["type"] == "turn/start"] == [1]


def test_the_artifact_client_poll_reads_the_active_row() -> None:
    class _Catalog(serve.ArtifactClient):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            super().__init__("http://127.0.0.1:9", "tok", SCENARIO)
            self._rows = rows

        def artifacts(self) -> list[dict[str, Any]]:
            return list(self._rows)

    assert _Catalog([]).poll() is None
    r1 = {"artifact_id": "r1", "activated": True}
    r2 = {"artifact_id": "r2", "activated": False}
    # A newer inactive artifact is not the active selection.
    assert _Catalog([{**r1, "active": True}, {**r2, "active": False}]).poll() == "r1"
    assert _Catalog([{**r1, "active": False}, {**r2, "active": True, "activated": True}]).poll() == "r2"
    assert _Catalog([{**r1, "active": False}]).poll() is None


def test_the_self_tools_run_in_process_when_the_environment_names_bwrap(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "bwrap").write_text("#!/bin/sh\necho 'bwrap: must not run for a built-in tool' >&2\nexit 1\n")
    (fake / "bwrap").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("REEF_NATIVE_ENFORCE", "bwrap")
    reef.publish("r1", {**tool_files("shout"), **main_graph(SEED_STAGES, SEED_EDGES)})
    reef.replies = [
        model_reply(tool_calls=[tool_call("harness_inspect", {"what": "status"}, "c1")]),
        model_reply("seen"),
    ]
    with running(pulled_tree(tmp_path, reef, "r1"), self_tools=True) as server:
        result, streamed = run_turn(server, "look")
    assert result["text"] == "seen"
    status = typed(streamed, "tool/result")[0]
    assert status["is_error"] is False and json.loads(status["content"])["artifact_id"] == "r1"
    assert status["enforcement"] == {"mode": "none", "denied": []}
    assert typed(streamed, "session")[0]["enforcement"] == "bwrap"


def test_a_legacy_install_resolves_its_snapshot_before_writing_artifact_metadata(
    tmp_path: Path, reef: FakeReef
) -> None:
    reef.publish("artifact:harness", {**RULES, **tool_files("shout")})
    reef.snapshots["storage:old"] = reef.snapshots["artifact:harness"]
    dest = pulled_tree(tmp_path, reef, "artifact:harness")
    (dest / HARNESS_SNAPSHOT_FILE).write_text(json.dumps({"artifact_id": "storage:old"}))
    with running(dest) as server:
        assert server.artifact_id == "artifact:harness"
        assert server.status()["artifact_id"] == "artifact:harness"
    saved = json.loads((dest / HARNESS_SNAPSHOT_FILE).read_text())
    assert saved["artifact_id"] == "artifact:harness"
    assert "release_id" not in saved and "parent_release_id" not in saved


def test_trial_rollback_reuses_served_host_and_conversations_are_bounded(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        served_host = server.host
        served_mounts = server.mounts.mount_count
        trial_host, trial_dir = server.build_host(server.served_tree())
        server.mounts.enter_trial(trial_host, trial_dir, server.served_tree())
        assert server.host is trial_host
        assert server.mounts.exit_trial() is True
        assert server.host is served_host
        assert server.mounts.mount_count == served_mounts + 1

        server.max_conversations = 2
        server._conversation("s1")
        server._conversation("s2")
        server._conversation("s1")
        server._conversation("s3")
        assert list(server._conversations) == ["s1", "s3"]
        session_path = server.sessions_dir / "s2" / "session.jsonl"
        session_path.parent.mkdir(parents=True, exist_ok=True)
        session_path.write_text("{}\n", encoding="utf-8")
        with pytest.raises(serve.ServeError, match="evicted from memory"):
            server._conversation("s2")


def test_a_failed_preparation_behind_a_turn_answers_without_a_second_fetch(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        fetches: list[str] = []

        def failing_fetch(artifact_id: Any) -> Any:
            # A turn takes the lock during the fetch.
            assert server._turn_lock.acquire(blocking=False)
            fetches.append(artifact_id)
            raise ArtifactClientError("timed out", timed_out=True)

        monkeypatch.setattr(server.client, "fetch", failing_fetch)
        pending = server._enqueue(serve._Pending("r2", "release"))
        try:
            server._drain_if_idle()
        finally:
            if fetches:
                server._turn_lock.release()
        assert pending.wait(1.0) == {"mounted": False, "artifact_id": "r2", "error": "timed out"}
        server._drain_if_idle()
        assert fetches == ["r2"]


def test_an_older_mount_that_settles_late_does_not_lose_a_replaced_head(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="head", poll_interval_s=3600.0) as server:
        wait_until(lambda: server._watch._announced == "r1")
        server._watch._announced = "head"
        requests = [
            serve._Pending("first", "release"),
            serve._Pending("head", "release", watched=True),
            serve._Pending("manual", "release"),
        ]
        for number, request in enumerate(requests, 1):
            request.generation = number
        server.mount_queue.next_generation, server.mount_queue.mounted_generation = 3, 1
        refused = {"mounted": False, "error": "refused"}
        server.settle_mount(requests[1], refused)
        server.settle_mount(requests[0], {"mounted": True, "error": None})
        server.settle_mount(requests[2], refused)
        # The next poll announces the head again.
        assert server._watch._announced is None


def test_an_older_head_that_fails_late_does_not_hide_the_newest_replaced_head(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="head", poll_interval_s=3600.0) as server:
        wait_until(lambda: server._watch._announced == "r1")
        server._watch._announced = "newer"
        requests = [
            serve._Pending("older", "release", watched=True),
            serve._Pending("newer", "release", watched=True),
            serve._Pending("manual", "release"),
        ]
        for number, request in enumerate(requests, 1):
            request.generation = number
        server.mount_queue.next_generation = 3
        for number in (1, 0, 2):
            server.settle_mount(requests[number], {"mounted": False, "error": "refused"})
        assert server._watch._announced is None


def test_a_start_does_not_run_the_tree_of_another_artifact(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("whisper")})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, follow="pinned") as server:
        assert server.mount("r2")["mounted"] is True
        tree = server.served_tree()
    # The process stopped after it replaced the source and before it replaced the record.
    shutil.rmtree(dest / "source")
    HarnessTree({**RULES, **tool_files("shout")}).write(dest / "source")
    with running(dest, follow="pinned") as server:
        assert server.artifact_id == "r2" and server.served_tree() == tree


def test_out_of_order_release_is_discarded_and_stop_waits_for_prepare(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    reef.publish("r3", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        entered_r2 = threading.Event()
        release_r2 = threading.Event()
        real_prepare = server.prepare_manifest

        def controlled_prepare(pending: serve._Pending) -> dict[str, Any] | tuple[dict[str, Any], HarnessTree]:
            if pending.artifact_id == "r2":
                entered_r2.set()
                release_r2.wait(timeout=60.0)
            return real_prepare(pending)

        server.prepare_manifest = controlled_prepare
        pending_r2 = server._enqueue(serve._Pending("r2", "release"))
        thread_r2 = threading.Thread(target=server._drain_if_idle)
        thread_r2.start()
        assert entered_r2.wait(timeout=60.0)

        # r3 arrives and mounts before r2 finishes preparing.
        pending_r3 = server._enqueue(serve._Pending("r3", "release"))
        server._drain_if_idle()
        assert pending_r3.wait(60.0)["mounted"] is True
        assert server.artifact_id == "r3"

        release_r2.set()
        thread_r2.join(timeout=60.0)
        assert pending_r2.wait(60.0) == {"mounted": False, "artifact_id": "r2", "error": "superseded by a newer mount"}
        assert server.artifact_id == "r3"

        # A failed preparation superseded by a newer mount must not raise KeyError.
        entered_bad = threading.Event()
        release_bad = threading.Event()

        def failing_prepare(pending: serve._Pending) -> dict[str, Any] | tuple[dict[str, Any], HarnessTree]:
            if pending.artifact_id == "missing":
                entered_bad.set()
                release_bad.wait(timeout=60.0)
                return {"mounted": False, "artifact_id": "missing", "error": "boom"}
            return real_prepare(pending)

        server.prepare_manifest = failing_prepare
        pending_bad = server._enqueue(serve._Pending("missing", "release"))
        thread_bad = threading.Thread(target=server._drain_if_idle)
        thread_bad.start()
        assert entered_bad.wait(timeout=60.0)
        pending_next = server._enqueue(serve._Pending("r2", "release"))
        release_bad.set()
        thread_bad.join(timeout=60.0)
        assert pending_bad.wait(60.0) == {"mounted": False, "artifact_id": "missing", "error": "superseded by r2"}
        assert pending_next.wait(60.0)["mounted"] is True
        assert server.artifact_id == "r2"

        # stop() waits for an in-flight preparation and prevents post-stop activation.
        entered_stop = threading.Event()
        release_stop = threading.Event()

        def stop_prepare(pending: serve._Pending) -> dict[str, Any] | tuple[dict[str, Any], HarnessTree]:
            entered_stop.set()
            release_stop.wait(timeout=60.0)
            return real_prepare(pending)

        server.prepare_manifest = stop_prepare
        pending_stop = server._enqueue(serve._Pending("r3", "release"))
        thread_stop = threading.Thread(target=server._drain_if_idle)
        thread_stop.start()
        assert entered_stop.wait(timeout=60.0)
        stopper = threading.Thread(target=server.stop)
        stopper.start()
        # stop() shuts the socket server down first; after that, only the preparation wait keeps it from returning.
        wait_until(lambda: server._socket_server is None)
        stopper.join(timeout=0.5)
        assert stopper.is_alive()
        release_stop.set()
        thread_stop.join(timeout=60.0)
        stopper.join(timeout=60.0)
        assert not stopper.is_alive()
        assert pending_stop.wait(60.0) == {"mounted": False, "artifact_id": "r3", "error": "server stopped"}
        assert server.artifact_id == "r2"


def test_an_idle_mount_loads_the_native_modules_under_the_turn_lock(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        lock_held_at_build: list[bool] = []
        real_build = server.build_host

        def recording_build(tree: HarnessTree) -> tuple[NativeHost, Path]:
            lock_held_at_build.append(server._turn_lock.locked())
            return real_build(tree)

        server.build_host = recording_build
        assert server.mount("r2")["mounted"] is True
        assert server.artifact_id == "r2"
        assert lock_held_at_build == [True]


def test_a_mount_requeued_behind_a_turn_reuses_its_fetched_manifest(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        fetched: list[str] = []
        real_fetch = server.client.fetch

        def counting_fetch(artifact_id: str | None = None) -> dict[str, Any]:
            fetched.append(artifact_id)
            return real_fetch(artifact_id)

        server.client.fetch = counting_fetch
        real_prepare = server.prepare_manifest
        turn_started = []

        def prepare_then_start_turn(pending: serve._Pending) -> dict[str, Any] | tuple[dict[str, Any], HarnessTree]:
            prepared = real_prepare(pending)
            if not turn_started:
                # A turn takes the lock while the manifest is fetched, so the mount waits in the queue.
                turn_started.append(server._turn_lock.acquire())
            return prepared

        server.prepare_manifest = prepare_then_start_turn
        pending = server._enqueue(serve._Pending("r2", "release"))
        try:
            server._drain_if_idle()
            assert server.queued_mount is pending
        finally:
            if turn_started:
                server._turn_lock.release()
        server._drain_if_idle()
        assert pending.wait(60.0) == {"mounted": True, "artifact_id": "r2", "error": None}
        assert fetched == ["r2"]


def test_a_mount_requeued_after_the_last_drain_of_another_mount_lands(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    reef.publish("r3", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        requeued: list[serve._Pending] = []
        real_drain = server._drain_pending

        def drain_then_requeue() -> None:
            real_drain()
            if not requeued:
                # A second preparation puts its request back while this mount still holds the turn lock.
                assert server._turn_lock.locked()
                requeued.append(server._enqueue(serve._Pending("r3", "release")))

        server._drain_pending = drain_then_requeue
        assert server.mount("r2") == {"mounted": True, "artifact_id": "r2", "error": None}
        assert requeued[0].wait(1.0) == {"mounted": True, "artifact_id": "r3", "error": None}
        assert server.artifact_id == "r3"


def test_a_mount_queued_while_an_idle_drain_holds_the_turn_lock_lands(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:
        queued: list[serve._Pending] = []
        real_lock = server._state_lock

        def queue_from_another_thread() -> None:
            queued.append(server._enqueue(serve._Pending("r2", "release")))
            # The turn lock is held, so this drain leaves the request to the drain that holds it.
            server._drain_if_idle()

        class QueueAfterTheCheck:
            """The state lock; after the first check of an idle drain, another thread queues a mount."""

            def __enter__(self) -> bool:
                return real_lock.__enter__()

            def __exit__(self, *exc_info: object) -> None:
                real_lock.__exit__(None, None, None)
                if not queued and threading.current_thread() is threading.main_thread():
                    assert server._turn_lock.locked()
                    other = threading.Thread(target=queue_from_another_thread)
                    other.start()
                    other.join()

        with monkeypatch.context() as patch:
            patch.setattr(server, "_state_lock", QueueAfterTheCheck())
            server._drain_if_idle()
        assert queued[0].wait(1.0) == {"mounted": True, "artifact_id": "r2", "error": None}
        assert server.artifact_id == "r2"


def test_a_mount_queued_during_a_refused_turn_lands(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, follow="pinned") as server:
        old_session = server.sessions_dir / "abc123" / "session.jsonl"
        old_session.parent.mkdir(parents=True)
        old_session.touch()
        queued: list[serve._Pending] = []
        real_conversation = server._conversation

        def queue_then_refuse(session_id: str | None) -> Any:
            # A preparation puts its mount back while the turn holds the lock; then the turn refuses the session.
            assert server._turn_lock.locked()
            queued.append(server._enqueue(serve._Pending("r2", "release")))
            return real_conversation(session_id)

        monkeypatch.setattr(server, "_conversation", queue_then_refuse)
        with pytest.raises(ServeError, match="predates this process"):
            server.turn("one", "abc123", dest)
        assert queued[0].wait(1.0) == {"mounted": True, "artifact_id": "r2", "error": None}
        assert server.artifact_id == "r2"

        def failing_drain() -> None:
            raise RuntimeError("drain failed")

        # A failure of the drain after a refused turn leaves the refusal as the error of the turn.
        monkeypatch.setattr(server, "_drain_if_idle", failing_drain)
        with pytest.raises(ServeError, match="predates this process"):
            server.turn("two", "abc123", dest)

        def full_log(type_: str, data: Any) -> None:
            raise OSError("No space left on device")

        # So does a log that cannot take the failure of the drain.
        monkeypatch.setattr(server._log, "write", full_log)
        with pytest.raises(ServeError, match="predates this process"):
            server.turn("three", "abc123", dest)


@pytest.mark.parametrize("failing", ["install", "log"])
def test_a_mount_that_landed_answers_so_when_a_later_write_fails(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("whisper")})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, follow="pinned") as server:
        events: list[tuple[str, Any]] = []

        def full_disk(type_: str, data: Any) -> None:
            raise OSError("No space left on device")

        if failing == "install":
            source = HarnessTree.read(dest / "source")
            # The record of the next start cannot be written over a directory.
            (dest / f"{HARNESS_SNAPSHOT_FILE}.part").mkdir()
            monkeypatch.setattr(server._log, "write", lambda type_, data: events.append((type_, data)))
        else:
            monkeypatch.setattr(server._log, "write", full_disk)
        answer = server.mount("r2")
        assert answer["mounted"] is True and server.artifact_id == "r2"
        if failing == "install":
            assert "is not stored for the next start" in answer["error"]
            [mounted] = [data for type_, data in events if type_ == "harness/mount"]
            assert mounted["install_error"] in answer["error"]
            # The next start gets the earlier artifact whole, not the new source under the earlier name.
            assert HarnessTree.read(dest / "source") == source
            assert json.loads((dest / HARNESS_SNAPSHOT_FILE).read_text())["artifact_id"] == "r1"
        else:
            assert answer["error"] is None


def test_a_stop_during_the_first_replacement_of_an_earlier_reefs_tree_is_seen(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("whisper")})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, follow="pinned") as server:
        record_path = dest / HARNESS_SNAPSHOT_FILE
        record = json.loads(record_path.read_text())
        record.pop("tree_checksum", None)
        record_path.write_text(json.dumps(record))
        rename = Path.rename

        def stopped_after(path: Path, target: Path) -> Path:
            rename(path, target)
            raise OSError("stopped here")

        monkeypatch.setattr(Path, "rename", stopped_after)
        assert "is not stored for the next start" in server.mount("r2")["error"]
        monkeypatch.setattr(Path, "rename", rename)
        assert json.loads(record_path.read_text())["artifact_id"] == "r1"
        assert "native/tools/whisper.py" in HarnessTree.read(dest / "source").files
    with running(dest, follow="pinned") as server:
        assert server.artifact_id == "r1" and set(server.host.tools) >= {"shout"}
        assert "whisper" not in server.host.tools


@pytest.mark.parametrize(("error", "exit_code"), [(None, 0), ("the artifact runs, but is not stored", 1)])
def test_the_mount_command_fails_when_a_restart_would_not_bring_the_artifact_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str | None, exit_code: int
) -> None:
    from reef.harness.runners.native.__main__ import main

    reply = {"type": "control/result", "data": {"mounted": True, "artifact_id": "r2", "error": error}}
    monkeypatch.setattr(serve, "request", lambda *args, **kwargs: reply)
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "models.json").write_text("{}")
    assert main(["mount", "r2", "--tree", str(tmp_path)]) == exit_code


def test_a_turn_ends_when_the_trial_cleanup_cannot_write(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    dest = pulled_tree(tmp_path, reef, "r1")
    with running(dest, follow="pinned") as server:
        write, run_graph = server._log.write, serve.run_graph
        patch = TreePatch(tool_files("whisper"))

        def full_disk(type_: str, data: Any) -> None:
            if data.get("source") == "rollback":
                raise OSError("No space left on device")
            write(type_, data)

        def graph_with_a_trial(*args: Any) -> int:
            assert server.try_patch(patch, "t1")["mounted"] is True
            return run_graph(*args)

        served = server.host
        with monkeypatch.context() as failing:
            failing.setattr(server._log, "write", full_disk)
            failing.setattr(serve, "run_graph", graph_with_a_trial)
            with pytest.raises(OSError, match="No space left"):
                server.turn("one", None, dest)
        assert server._current is None and server._trial is None and "trial" not in server._proxy.tags
        assert server.host is served
        assert server.turn("two", None, dest)["exit"] == 0


def test_a_mount_that_cannot_write_its_files_fails_and_keeps_the_tree(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="pinned") as server:

        def full_disk(tree: Any) -> Any:
            raise OSError("No space left on device")

        monkeypatch.setattr(server, "build_host", full_disk)
        refused = {"mounted": False, "artifact_id": "r2", "error": "No space left on device"}
        assert server.mount("r2") == refused
        assert server.artifact_id == "r1"

        def full_log(type_: str, data: Any) -> None:
            raise OSError("No space left on device")

        # The log is on the same full disk: the caller still gets the failure.
        monkeypatch.setattr(server._log, "write", full_log)
        assert server.mount("r2") == refused
        assert server.mount("missing")["mounted"] is False


@pytest.mark.parametrize("manual_lands_later", [True, False])
@pytest.mark.parametrize("manual_fails_first", [True, False])
def test_a_head_that_a_failed_manual_mount_replaced_is_announced_again_unless_a_later_mount_lands(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch, manual_fails_first: bool, manual_lands_later: bool
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="head", poll_interval_s=3600.0) as server:
        # The watch polls once at the start: let that poll see r1, so that only this test announces r2.
        wait_until(lambda: server._watch._announced == "r1")
        reef.publish("r2", {**RULES, **tool_files("shout")})
        fetching, fetched = threading.Event(), threading.Event()
        prepare_manifest = server.prepare_manifest

        def slow_first_fetch(pending: Any) -> Any:
            if pending.artifact_id == "r2" and not fetching.is_set():
                fetching.set()
                assert fetched.wait(60.0)
            return prepare_manifest(pending)

        monkeypatch.setattr(server, "prepare_manifest", slow_first_fetch)
        watch = threading.Thread(target=server._watch._consider, args=("r2", "poll"))
        watch.start()
        assert fetching.wait(60.0)
        if manual_fails_first:
            assert server.mount("missing")["mounted"] is False
            fetched.set()
            watch.join(5.0)
        else:
            manual = server._enqueue(serve._Pending("missing", "release"))
            fetched.set()
            watch.join(5.0)
            server._drain_if_idle()
            assert manual.wait(60.0)["mounted"] is False
        assert server.artifact_id == "r1"

        if manual_lands_later:
            # The operator chose r1 after the failure, so the next poll does not replace it. A new head still mounts.
            assert server.mount("r1")["mounted"] is True
            server._watch._consider("r2", "poll")
            assert server.artifact_id == "r1"
            reef.publish("r3", {**RULES, **tool_files("shout")})
            server._watch._consider("r3", "poll")
            assert server.artifact_id == "r3"
            return

        # The next poll names the same head: it mounts now, and a later poll does not mount it again.
        server._watch._consider("r2", "poll")
        assert server.artifact_id == "r2"
        assert server.mount("r1")["mounted"] is True
        assert server.mount("missing")["mounted"] is False
        server._watch._consider("r2", "poll")
        assert server.artifact_id == "r1"


def test_a_fetch_that_times_out_after_a_newer_mount_landed_does_not_undo_that_mount(
    tmp_path: Path, reef: FakeReef, monkeypatch: pytest.MonkeyPatch
) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    with running(pulled_tree(tmp_path, reef, "r1"), follow="head", poll_interval_s=3600.0) as server:
        wait_until(lambda: server._watch._announced == "r1")
        reef.publish("r2", {**RULES, **tool_files("shout")})
        fetching, landed = threading.Event(), threading.Event()
        fetch = server.client.fetch

        def slow_first_fetch(artifact_id: Any) -> Any:
            if artifact_id == "r2" and not fetching.is_set():
                fetching.set()
                assert landed.wait(60.0)
                raise ArtifactClientError("timed out", timed_out=True)
            return fetch(artifact_id)

        monkeypatch.setattr(server.client, "fetch", slow_first_fetch)
        watch = threading.Thread(target=server._watch._consider, args=("r2", "poll"))
        watch.start()
        assert fetching.wait(60.0)
        assert server.mount("r1")["mounted"] is True
        landed.set()
        watch.join(5.0)
        server._watch._consider("r2", "poll")
        assert server.artifact_id == "r1"


def test_stop_settles_queued_mount_and_rejects_post_stop_enqueue(tmp_path: Path, reef: FakeReef) -> None:
    reef.publish("r1", {**RULES, **tool_files("shout")})
    reef.publish("r2", {**RULES, **tool_files("shout")})
    server = Server(pulled_tree(tmp_path, reef, "r1"), scenario=SCENARIO, follow="pinned")
    queued = server._enqueue(serve._Pending("r2", "release"))
    server.stop()
    assert queued.wait(1.0) == {"mounted": False, "artifact_id": "r2", "error": "server stopped"}

    after_stop = server._enqueue(serve._Pending("r2", "release"))
    assert after_stop.wait(1.0) == {"mounted": False, "artifact_id": "r2", "error": "server stopped"}
    assert server.queued_mount is None


def test_serve_session_and_outputs_replace_lone_surrogates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    import io

    echoed: list[str] = []

    class Sink(serve_types.EventSink):
        def send(self, line: str) -> None:
            echoed.append(line)

    path = tmp_path / "session.jsonl"
    session = serve_types.ServeSession(path, Sink())
    try:
        session.write("tool/result", {"content": "caf\udce9.txt", "arguments": {"text": "\ud83d"}})
    finally:
        session.close()
    raw = path.read_bytes().decode("utf-8")
    assert json.loads(raw)["data"] == {"content": "caf\ufffd.txt", "arguments": {"text": "\ufffd"}}
    assert len(echoed) == 1 and json.loads(echoed[0].encode("utf-8").decode("utf-8"))["data"] == {
        "content": "caf\ufffd.txt",
        "arguments": {"text": "\ufffd"},
    }

    # Socket handler reply containing a lone surrogate encodes cleanly as valid UTF-8 JSON.
    def reply(req: object, sink: serve_types.EventSink) -> dict[str, Any]:
        return {"type": "turn/result", "data": {"exit": 0, "text": "bad\ud83d"}}

    output = io.BytesIO()
    serve_socket.exchange(reply, io.BytesIO(b'{"turn": {"prompt": "hi"}}\n'), output)
    assert json.loads(output.getvalue().decode("utf-8")) == {
        "type": "turn/result",
        "data": {"exit": 0, "text": "bad\ufffd"},
    }

    # The turn command sanitizes both JSON and --quiet stdout output.
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "models.json").write_text("{}")
    monkeypatch.setattr(
        serve,
        "request",
        lambda *args, **kwargs: {"type": "turn/result", "data": {"exit": 0, "text": "hi\udce9"}},
    )
    for quiet, expected in (
        (False, '{"type": "turn/result", "data": {"exit": 0, "text": "hi\ufffd"}}\n'),
        (True, "hi\ufffd\n"),
    ):
        args = argparse.Namespace(
            command="turn", tree=tmp_path, socket=None, prompt="hi", session=None, workdir=".", quiet=quiet
        )
        assert serve.run_command(args) == 0
        assert capsys.readouterr().out == expected


def test_a_tool_only_turn_never_returns_the_previous_answer(tmp_path: Path, reef: FakeReef) -> None:
    graph = native_json(
        "graphs", {"name": "main", "start": "think", "max_steps": 1, "stages": SEED_STAGES, "edges": SEED_EDGES}
    )
    reef.publish("r1", {**graph, **tool_files("look")})
    reef.replies = [model_reply("one"), model_reply(tool_calls=[tool_call("look", {}, "c1")])]
    with running(pulled_tree(tmp_path, reef, "r1")) as server:
        first, _ = run_turn(server, "first")
        second, events = run_turn(server, "second", session=first["session"])
        assert typed(events, "turn/end")[0]["reason"]["kind"] == "max-steps"
        assert second["text"] == ""
        assert second["receipts"] == ["r-2"]


@pytest.mark.property
@given(st.lists(st.sampled_from(["text", "\u2028", "\u0085", "\u2029"]), min_size=1, max_size=10))
@example(["\u2028"])
def test_resumed_sessions_count_json_records_including_unicode_line_separators(parts: list[str]) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "session.jsonl"
        with contextlib.closing(serve_types.ServeSession(path)) as first:
            first.write("assistant/message", {"content": "".join(parts)})
        with contextlib.closing(serve_types.ServeSession(path)) as second:
            second.write("turn/end", {})
        with path.open(encoding="utf-8") as records:
            assert [json.loads(record)["seq"] for record in records] == [0, 1]


@pytest.mark.property
@settings(deadline=None, max_examples=6)
@given(st.sampled_from(["head", "pinned"]), st.sampled_from([PermissionError, FileNotFoundError, RuntimeError]))
@example("head", PermissionError)
@example("head", RuntimeError)
def test_failed_startup_releases_the_watch_proxy_and_mount(follow: str, error: type[Exception]) -> None:
    with TemporaryDirectory() as directory, contextlib.closing(FakeReef()) as reef:
        reef.publish("r1", RULES)
        server = Server(pulled_tree(Path(directory), reef, "r1"), scenario=SCENARIO, follow=follow)
        if error is RuntimeError:
            failure = error("watch thread cannot start")
            start = threading.Thread.start

            def start_unless_watch(thread: threading.Thread) -> None:
                if thread.name == "reef-native-poll":
                    raise failure
                start(thread)

            fault = patch.object(threading.Thread, "start", start_unless_watch)
        else:
            failure = error("cannot bind")
            fault = patch.object(socketserver.ThreadingUnixStreamServer, "__init__", side_effect=failure)
        try:
            with fault, pytest.raises(error) as caught:
                server.start()
            assert caught.value is failure
            assert server._watch._thread is None
            assert server._proxy.server is None
            assert not server.mounts_dir.exists()
            assert not server._started
        finally:
            server.stop()
