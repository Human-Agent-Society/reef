"""State changes at the native runner's process and graph boundaries."""

import json
import os
import socket
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.harness.runners import native
from reef.harness.runners.native import _Loop, serve_types
from reef.harness.runners.native.artifact_client import ArtifactClientError, HeadWatch
from reef.harness.runners.native.enforce import SandboxFailedError, ToolFailedError
from reef.harness.runners.native.graph import Run
from reef.harness.runs.trajectory import stage_path
from reef.harness.tree.checks import graph_stage


# Fixes: 508a5b5e5
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 80), st.sampled_from(["a", "é", "本"]))
@example(80, "本")
def test_tree_and_native_socket_paths_connect_to_the_same_private_listener(length, letter):
    with TemporaryDirectory(dir="/tmp") as tmp, patch.object(serve_types, "SHORT_SOCKET_ROOT", Path(tmp)):
        tree = Path(tmp).resolve() / (length * letter)
        native = tree / "native"
        native.mkdir(parents=True)
        (native / "models.json").write_text("{}")
        local = native / "serve.sock"
        found = serve_types.socket_path(tree)
        assert found == serve_types.socket_path(native)
        if len(str(local).encode()) <= 100:
            assert found == local
        else:
            assert found.parent.parent == Path(tmp)
            assert found.parent.stat().st_uid == os.getuid()
            assert found.parent.stat().st_mode & 0o077 == 0
            assert found.suffix == ".sock"
        with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
            server.settimeout(5)
            client.settimeout(5)
            server.bind(str(found))
            server.listen()
            client.connect(str(serve_types.socket_path(native)))
            client.sendall(b"!")
            with server.accept()[0] as peer:
                assert peer.recv(1) == b"!"


# Fixes: aafadf5ff
@pytest.mark.property
@settings(max_examples=35, deadline=None)
@given(
    st.integers(1, 300),
    st.lists(st.sampled_from(["busy", "down", "ready", "next"]), min_size=1, max_size=15),
    st.booleans(),
)
@example(30, ["down", "down", "busy", "busy", "down", "ready", "down"], False)
@example(30, ["down", "busy", "ready"], True)
def test_watch_backoff_and_head_delivery_track_repeated_and_changed_heads_even_with_a_full_log(
    interval, polls, log_full
):
    replies = [
        status if status in {"ready", "next"} else ArtifactClientError(status, timed_out=status == "busy")
        for status in polls
    ]
    client = Mock()
    client.poll.side_effect = replies
    listener, events = Mock(), Mock()
    if log_full:
        events.write.side_effect = OSError("No space left on device")
    watch = HeadWatch(client, listener, events, interval, mounted="old")
    with patch.object(watch._stop, "wait", side_effect=[False] * len(polls) + [True]) as wait:
        watch._run()
    expected = [0]
    consecutive = 0
    for status in polls:
        consecutive = consecutive + 1 if status == "down" else 0
        expected.append(min(600, interval * 2 ** max(consecutive - 1, 0)))
    assert [call.args[0] for call in wait.call_args_list] == expected
    assert [call.args[1]["retry_in_s"] for call in events.write.call_args_list] == [
        delay for status, delay in zip(polls, expected[1:], strict=True) if status in {"down", "busy"}
    ]
    expected_heads = []
    for status in polls:
        if status in {"ready", "next"} and expected_heads[-1:] != [status]:
            expected_heads.append(status)
    assert [call.args for call in listener.new_head.call_args_list] == [(head, "poll") for head in expected_heads]


# Fixes: b5192a58e
@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(st.lists(st.sampled_from(["sandbox", "tool", "ok"]), min_size=1, max_size=10), st.integers(1, 8))
@example(["sandbox", "sandbox"], 1)
@example(["tool", "ok", "sandbox", "tool"], 2)
def test_each_batch_charges_all_calls_but_only_tool_failures_accumulate_toward_the_branch(outcomes, threshold):
    enforcer = Mock()
    enforcer.run.side_effect = [
        {"sandbox": SandboxFailedError("offline"), "tool": ToolFailedError("failed"), "ok": "done"}[result]
        for result in outcomes
    ]
    loop = _Loop(Mock(), Path("root"), Path("logs"), enforcer=enforcer)
    tool = SimpleNamespace(name="demo", capabilities=(), builtin_tool=False, validate=lambda args: None)
    host = SimpleNamespace(
        system_prompt=lambda **kwargs: "", tools={"demo": tool}, hooks={"pre_execute": [], "post_execute": []}
    )
    run = Run(loop, "task", Mock(), host, Path("workspace"))
    stage = {"cases": [{"when": "tool_errors_at_least", "value": threshold, "outcome": "stop"}]}
    split = max(1, len(outcomes) // 2)
    start = 0
    for end in sorted({split, len(outcomes)}):
        run.last = {"tool_calls": [{"id": str(i), "function": {"name": "demo"}} for i in range(start, end)]}
        assert run.tools_stage(Mock(), {}) == "done"
        assert enforcer.run.call_count == run.tool_calls == end
        errors = outcomes[:end].count("tool")
        assert run.tool_errors == errors
        outcome, _ = run.branch(Mock(), stage)
        assert outcome == ("stop" if errors >= threshold else "else")
        start = end


# Fixes: ceefbabbd
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 240), st.sampled_from(["a", "é", "本"]))
@example(200, "é")
@example(201, "a")
def test_graph_pattern_validation_and_execution_agree_on_admitted_unicode_patterns(length, letter):
    pattern = letter * length
    case = {"when": "last_text_matches", "value": pattern, "outcome": "match"}
    branch = {"kind": "branch", "cases": [case]}
    verify = {"kind": "verify", "check": "last_line_matches", "pattern": pattern}
    for stage in (branch, verify):
        if length > 200:
            with pytest.raises(ValueError, match="at most 200"):
                graph_stage("check", stage)
        else:
            assert graph_stage("check", stage) == stage["kind"]
    if length <= 200:
        run = Run(_Loop(Mock(), Path("root"), Path("logs")), "task", Mock(), Mock(), Path("workspace"))
        run.answer = pattern
        assert run.branch(Mock(), branch)[0] == "match" and run.verify(Mock(), verify, "check")[0] == "pass"
        run.answer = pattern + "\nother"
        assert run.branch(Mock(), branch)[0] == "match" and run.verify(Mock(), verify, "check")[0] == "fail"


# Fixes: ceefbabbd
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=6), st.sampled_from(["error", "done", None]))
@example([False, True, True], None)
@example([True], "done")
def test_native_stage_path_replay_prefers_a_root_outcome_over_prior_helper_errors(agent_errors, root):
    events = []
    for agent, failed in enumerate(agent_errors):
        events.append({"type": "session", "data": {"agent": f"helper{agent}"}})
        events.append({"type": "stage/exit", "data": {"stage": f"substage{agent}"}})
        reason = {"kind": "error", "error": {"message": f"failure{agent}"}} if failed else {"kind": "done"}
        events.append({"type": "turn/end", "data": {"reason": reason}})
    events.extend([{"type": "session", "data": {"agent": "root"}}, {"type": "stage/exit", "data": {"stage": "plan"}}])
    partial = {"reason": None, "stages": ["plan"]}
    if any(agent_errors):
        first = agent_errors.index(True)
        partial.update(error={"message": f"failure{first}"}, errored_agent=f"helper{first}")
    assert stage_path(events) == partial
    if root is not None:
        end = {"type": "turn/end", "data": {"reason": {"kind": root, "error": {"message": "root error"}}}}
        expected = {"reason": root, "stages": ["plan"]}
        if root == "error":
            expected["error"] = {"message": "root error"}
        assert stage_path([*events, end]) == expected
        assert stage_path(events) == partial


# Fixes: b5192a58e
@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.from_regex("[a-z]{2,10}", fullmatch=True), st.booleans())
def test_enforcer_selection_failure_prevents_loading_and_a_retry_starts_with_the_selected_mode(task, custom_loop):
    from reef.harness.runners.native import graph, graph_loop
    from reef.harness.runners.native.host import NativeHost

    events = []
    enforcer = SimpleNamespace(mode="test")

    def choose(environment):
        events.append("select")
        if len(events) == 1:
            raise ValueError("unavailable")
        return enforcer

    def load(root):
        events.append("load")
        return Mock(tools={}, hooks={}, agents={}, loop=SimpleNamespace(name="custom") if custom_loop else None)

    def execute(run, program):
        events.append("execute")
        assert run.loop.enforcer is enforcer
        return 0

    with (
        TemporaryDirectory() as directory,
        patch.object(
            native, "binding_from", return_value=SimpleNamespace(model="test", base_url="http://model.invalid")
        ),
        patch.object(native, "select_enforcer", side_effect=choose),
        patch.object(NativeHost, "from_root", side_effect=load),
        patch.object(graph, "run_graph", side_effect=execute),
        patch.object(graph_loop, "run_loop_module", side_effect=execute),
    ):
        root = Path(directory)
        assert native.run_loop(task, root, root / "failed", root) == 1
        assert events == ["select"]
        end = json.loads((root / "failed" / "session.jsonl").read_text().splitlines()[-1])
        assert end["data"]["reason"]["error"] == {"code": "LOAD_ERROR", "message": "unavailable"}
        assert native.run_loop(task, root, root / "session", root) == 0
        header = json.loads((root / "session" / "session.jsonl").read_text().splitlines()[0])["data"]
        assert header["enforcement"] == enforcer.mode and header["task"] == task
    assert events == ["select", "select", "load", "execute"]
