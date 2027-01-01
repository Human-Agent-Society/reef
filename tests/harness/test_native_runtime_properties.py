"""State changes at the native runner's process and graph boundaries."""

import json
import os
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

pytestmark = pytest.mark.unit


# Fixes: 508a5b5e5
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 80), st.sampled_from(["a", "é", "本"]))
@example(80, "本")
def test_socket_location_depends_on_the_encoded_path_and_is_shared_only_with_this_user(length, letter):
    """Both forms of a mount resolve to the same socket, including a long multibyte path."""
    with TemporaryDirectory() as tmp, patch.object(serve_types, "SHORT_SOCKET_ROOT", Path(tmp)):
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


# Fixes: aafadf5ff
@settings(max_examples=35, deadline=None)
@given(
    st.integers(1, 300), st.lists(st.sampled_from(["busy", "down", "ready"]), min_size=1, max_size=15), st.booleans()
)
@example(30, ["down", "down", "busy", "busy", "down", "ready", "down"], False)
@example(30, ["down", "busy", "ready"], True)
def test_a_busy_catalog_or_a_success_resets_the_watch_backoff(interval, polls, log_full):
    """Drive the real poll loop with a virtual clock, recording each delay through its stop event."""
    replies = [
        "head" if status == "ready" else ArtifactClientError(status, timed_out=status == "busy") for status in polls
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
        delay for status, delay in zip(polls, expected[1:], strict=True) if status != "ready"
    ]
    assert listener.new_head.call_count == int("ready" in polls)


# Fixes: b5192a58e
@settings(max_examples=30, deadline=None)
@given(st.lists(st.sampled_from(["sandbox", "tool", "ok"]), min_size=1, max_size=10), st.integers(1, 8))
@example(["sandbox", "sandbox"], 1)
@example(["tool", "ok", "sandbox", "tool"], 2)
def test_only_a_failed_tool_contributes_to_the_error_branch(outcomes, threshold):
    """Attempted calls consume their budget even when the sandbox never started the tool."""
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
    run.last = {"tool_calls": [{"id": str(i), "function": {"name": "demo"}} for i in range(len(outcomes))]}
    assert run.tools_stage(Mock(), {}) == "done"
    assert enforcer.run.call_count == run.tool_calls == len(outcomes)
    assert run.tool_errors == outcomes.count("tool")
    stage = {"cases": [{"when": "tool_errors_at_least", "value": threshold, "outcome": "stop"}]}
    outcome, _ = run.branch(Mock(), stage)
    assert outcome == ("stop" if outcomes.count("tool") >= threshold else "else")


# Fixes: ceefbabbd
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 240), st.sampled_from(["a", "é", "本"]))
@example(200, "é")
@example(201, "a")
def test_branch_and_verification_admit_the_same_pattern_lengths(length, letter):
    """Both pattern sites enforce the same character cap before the interpreter sees a proposed graph."""
    pattern = letter * length
    case = {"when": "last_text_matches", "value": pattern, "outcome": "match"}
    for stage in (
        {"kind": "branch", "cases": [case]},
        {"kind": "verify", "check": "last_line_matches", "pattern": pattern},
    ):
        if length > 200:
            with pytest.raises(ValueError, match="at most 200"):
                graph_stage("check", stage)
        else:
            assert graph_stage("check", stage) == stage["kind"]


# Fixes: ceefbabbd
@settings(max_examples=25, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=6), st.sampled_from(["error", "done", None]))
@example([False, True, True], None)
@example([True], "done")
def test_native_error_attribution_follows_the_root_or_the_first_agent_that_aborted_it(agent_errors, root):
    """Classify a failed turn separately from scoring, whose policy changed after Cordis."""
    events = []
    for agent, failed in enumerate(agent_errors):
        events.append({"type": "session", "data": {"agent": f"helper{agent}"}})
        events.append({"type": "stage/exit", "data": {"stage": f"substage{agent}"}})
        reason = {"kind": "error", "error": {"message": f"failure{agent}"}} if failed else {"kind": "done"}
        events.append({"type": "turn/end", "data": {"reason": reason}})
    events.extend([{"type": "session", "data": {"agent": "root"}}, {"type": "stage/exit", "data": {"stage": "plan"}}])
    if root is not None:
        events.append({"type": "turn/end", "data": {"reason": {"kind": root, "error": {"message": "root error"}}}})
    expected = {"reason": root, "stages": ["plan"]}
    if root == "error":
        expected["error"] = {"message": "root error"}
    elif root is None and any(agent_errors):
        first = agent_errors.index(True)
        expected.update(error={"message": f"failure{first}"}, errored_agent=f"helper{first}")
    assert stage_path(events) == expected


# Fixes: b5192a58e
@settings(max_examples=8, deadline=None)
@given(st.from_regex("[a-z]{2,10}", fullmatch=True), st.booleans())
def test_the_runner_selects_the_enforcer_before_loading_the_tree(task, custom_loop):
    from reef.harness.runners.native import graph, graph_loop
    from reef.harness.runners.native.host import NativeHost

    events = []
    enforcer = SimpleNamespace(mode="test")

    def choose(environment):
        events.append("select")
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
        assert native.run_loop(task, root, root / "session", root) == 0
        header = json.loads((root / "session" / "session.jsonl").read_text().splitlines()[0])["data"]
        assert header["enforcement"] == enforcer.mode and header["task"] == task
    assert events == ["select", "load", "execute"]
