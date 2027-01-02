"""The native adapter: a loop inside the tree whose tools and events are files, driven through the real run engine.

A stdlib HTTP server plays the served model: it answers by conversation state
(write a file, then read it back, then answer), so the whole loop, the tool
and hook modules, and the trajectory run hermetically."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import pytest
import reef_client
from hypothesis import given
from hypothesis import strategies as st

import reef
from reef.evaluation.harness.policy import NoEvaluationPolicy
from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.seatbelt import SeatbeltExecutor
from reef.harness.runners.native import (
    _DEFAULTS,
    MAX_COMPLETION_TOKENS,
    MAX_RESULT_CHARS,
    TOOL_OUTPUT_TAIL_CHARS,
    _invoke,
    _waterfall,
    enforcer_for,
    run_loop,
)
from reef.harness.runners.native.enforce import BwrapEnforcer
from reef.harness.runners.native.host import NativeHost
from reef.harness.runners.native.loader import HookModule, LoadError, ToolModule, ToolRunner, load_hooks, load_tools
from reef.harness.runners.native.text import DEFAULT_SYSTEM_PROMPT
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import run_task
from reef.harness.tree.checks import validate_native_graph
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.protocol.training.job_data import JobData
from reef.train.harness_backend.state import HarnessState
from tests.support.harness_jobs import head_of
from tests.support.harness_render import (
    NATIVE_SEED_FILES,
    NATIVE_SEED_TOOLS,
    native_hook,
    native_json,
    native_tool,
    write_rendered,
)
from tests.support.native_harness import (
    PROBE,
    ConstantToolRun,
    FakeModel,
    model_completion,
    require_nested_jail,
    tool_call_completion,
)
from tests.support.native_harness_runs import (
    NATIVE,
    SHOUT_CODE,
    SHOUT_PARAMETERS,
    _branch_graph,
    _events,
    _launcher,
    loop_turn,
    native_backend,
    problems,
    rendered,
    write_tree,
)
from tests.support.trajectories import recorded_trajectory

HOOK = native_hook("echo", "pre_step", "def listen(payload, next):\n    return next()\n")


# One hook per event: retry the first failed request, block writes with a note, stop before the third step.
EVENT_HOOKS = {
    **native_hook(
        "retry", "request_error", "def listen(payload, next):\n    return {'kind': 'retry', 'delay_ms': 0}\n"
    ),
    **native_hook(
        "veto",
        "post_execute",
        "def listen(payload, next):\n"
        "    decision = next()\n"
        "    if payload['name'] == 'write_file':\n"
        "        return {'kind': 'block', 'feedback': 'writes are off', 'contexts': ['Writes are disabled here.']}\n"
        "    return decision\n",
    ),
    **native_hook(
        "stop",
        "pre_step",
        "def listen(payload, next):\n"
        "    if payload['step'] == 3:\n"
        "        return {'kind': 'reject', 'reason': 'two steps are enough'}\n"
        "    return next()\n",
    ),
}


def _hook_module(name, event, listen):
    module = ModuleType(name)
    module.__dict__["listen"] = listen
    return HookModule(name, event, module)


class _FlakyModel(FakeModel):
    """Fails the first request with a 500, then plays the script."""

    def status(self, body: dict) -> int:
        return 500 if len(self.requests) == 1 else 200


class _RepeatingModel(FakeModel):
    """Asks for the same read three times, then answers."""

    def script(self, body: dict) -> dict:
        if len(self.requests) <= 3:
            return model_completion(
                tool_calls=[tool_call_completion("read_file", {"path": "missing.txt"}, f"c{len(self.requests)}")]
            )
        return model_completion(content="giving up")


def _run(tmp_path: Path, model, files, prompt="put hello in notes.txt and read it back"):
    """One run of the tree ``files`` hold, bound to ``model``."""
    return run_task(NATIVE, rendered(model, files), prompt, binary=_launcher(tmp_path))


def fake_bwrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
    """Put a bwrap that runs ``body`` (Python) on PATH, and name bwrap as the loop's enforcer."""
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "bwrap").write_text(f"#!{sys.executable}\n{body}")
    (fake / "bwrap").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("REEF_NATIVE_ENFORCE", "bwrap")


#: A bwrap that only runs the command after "--": it stands in for the jail, so a test checks the loop's side.
PASS_THROUGH_BWRAP = "import os, sys\nargv = sys.argv[sys.argv.index('--') + 1:]\nos.execv(argv[0], argv)\n"


@pytest.mark.parametrize(
    "files",
    [
        pytest.param(
            native_hook("echo", "tool_router", "def listen(payload, next):\n    return next()\n"), id="event"
        ),
        pytest.param(native_hook("echo", "pre_step", "X = 1\n"), id="no-listen"),
        pytest.param(native_hook("echo", "pre_step", "def listen(:\n"), id="hook-syntax"),
        pytest.param(native_tool("shout", "def run(args, workdir)\n    return 1\n"), id="tool-syntax"),
        pytest.param(native_tool("shout", "def helper(args, workdir):\n    return 1\n"), id="no-run"),
        pytest.param({"native/tools/shout.py": f"{SHOUT_CODE}\nNAME = str(1)\n"}, id="name-not-a-literal"),
        pytest.param(native_tool("shout", SHOUT_CODE, capabilities=["fly"]), id="capability"),
        pytest.param(native_tool("shout", SHOUT_CODE, capabilities=["read", "read"]), id="repeated-capability"),
        pytest.param(
            {"native/tools/shout.py": f"{SHOUT_CODE}\nNAME = 'shout'\nPARAMETERS = ['nope']\n"}, id="parameters"
        ),
    ],
)
def test_validation_refuses_a_native_file_the_loader_cannot_read_as_declared(files: dict[str, str]) -> None:
    assert problems(files), "validate_tree passed a native file whose declaration the loop refuses or misreads"


def test_the_last_declaration_binds_and_validation_refuses_a_name_that_is_not_the_files(tmp_path: Path) -> None:
    # The code assigns EVENT, and the declaration after it rebinds: the module's last assignment is what loads.
    sneaky = native_hook(
        "sneaky", "pre_step", "EVENT = 'post_execute'\ndef listen(payload, next):\n    return next()\n"
    )
    assert problems(sneaky) == ()
    write_rendered(tmp_path, HarnessTree(sneaky), NATIVE)
    hooks = load_hooks(tmp_path / "native" / "hooks")
    assert [(hook.name, hook.event) for hook in hooks["pre_step"]] == [("sneaky", "pre_step")]
    assert hooks["post_execute"] == []
    # A NAME the code assigns must be the file's too, so a file cannot pass for another hook.
    impostor = native_hook(
        "sneaky", "pre_step", "NAME = 'loop_guard'\ndef listen(payload, next):\n    return next()\n"
    )
    assert problems(impostor) == ("native/hooks/sneaky.py: NAME 'loop_guard' must be the file name 'sneaky'",)


def test_hooks_form_a_waterfall_where_next_runs_once_and_a_raising_hook_is_skipped() -> None:
    calls: list[str] = []

    def a(payload, next_):
        calls.append("a")
        below = next_()
        assert next_() is below
        return {**below, "messages": [*below["messages"], "from a"]}

    def b(payload, next_):
        calls.append("b")
        raise RuntimeError("boom")

    def c(payload, next_):
        calls.append("c")
        return {"kind": "enter", "messages": ["from c"]}

    def d(payload, next_):
        calls.append("d")
        return next_()

    hooks = [_hook_module(name, "pre_step", listen) for name, listen in (("a", a), ("b", b), ("c", c), ("d", d))]
    trace: list[dict] = []
    decision = _waterfall(hooks, 0, {"step": 1}, _DEFAULTS["pre_step"], trace)
    assert decision == {"kind": "enter", "messages": ["from c", "from a"]}
    # c owned the event, so d never ran; b's error fell through to c.
    assert calls == ["a", "b", "c"]
    assert trace == [
        {"hook": "b", "error": "RuntimeError: boom"},
        {"hook": "c", "owned": True, "decision": {"kind": "enter", "messages": ["from c"]}},
        {"hook": "a", "owned": False, "decision": {"kind": "enter", "messages": ["from c", "from a"]}},
    ]
    # No hooks: the loop's default, as a fresh copy.
    assert _waterfall([], 0, {}, _DEFAULTS["post_execute"], trace) == {"kind": "accept", "contexts": []}
    assert _waterfall([], 0, {}, _DEFAULTS["post_execute"], trace) is not _DEFAULTS["post_execute"]


def test_hooks_get_a_copy_so_in_place_edits_are_traced_and_bad_decisions_are_skipped() -> None:
    def in_place(payload, next_):
        decision = next_()
        decision["contexts"].append("from in_place")
        return decision

    def forgetful(payload, next_):
        next_()["contexts"].append("lost")

    def cyclic(payload, next_):
        decision = dict(next_())
        decision["self"] = decision
        return decision

    def odd_keys(payload, next_):
        return {**next_(), (1, 2): "x"}

    def fresh(payload, next_):
        return {"kind": "accept", "contexts": "not a list"}

    names = (
        ("in_place", in_place),
        ("forgetful", forgetful),
        ("cyclic", cyclic),
        ("odd_keys", odd_keys),
        ("fresh", fresh),
    )
    hooks = [_hook_module(name, "post_execute", listen) for name, listen in names]
    trace: list[dict] = []
    decision = _waterfall(hooks, 0, {"step": 1}, _DEFAULTS["post_execute"], trace)
    # fresh's non-list contexts read as empty; every hook above edited a copy, so only in_place changed the decision.
    assert decision == {"kind": "accept", "contexts": ["from in_place"]}
    assert trace == [
        {"hook": "fresh", "owned": True, "decision": {"kind": "accept", "contexts": []}},
        {"hook": "odd_keys", "error": "TypeError: keys must be str, int, float, bool or None, not tuple"},
        {"hook": "cyclic", "error": "ValueError: Circular reference detected"},
        {"hook": "in_place", "owned": False, "decision": {"kind": "accept", "contexts": ["from in_place"]}},
    ]


def test_tool_results_carry_closed_error_codes_and_validate_arguments(tmp_path: Path) -> None:
    class Shout(ToolRunner):
        def __call__(self, args, workdir):
            if args.get("text") == "boom":
                raise RuntimeError("kaboom")
            return "x" * (MAX_RESULT_CHARS + 5) if args.get("text") == "long" else args["text"].upper()

    tools = {"shout": ToolModule("shout", "Upper-case a string.", SHOUT_PARAMETERS, Shout())}
    assert _invoke(tools, "nope", "{}", tmp_path)["error"]["code"] == "UNKNOWN_TOOL"
    assert _invoke(tools, "shout", "{}", tmp_path)["error"] == {
        "code": "INVALID_ARGS",
        "message": "missing required argument 'text'",
    }
    assert _invoke(tools, "shout", '{"text": 3}', tmp_path)["error"]["code"] == "INVALID_ARGS"
    assert _invoke(tools, "shout", "not json", tmp_path)["error"]["code"] == "INVALID_ARGS"
    failed = _invoke(tools, "shout", '{"text": "boom"}', tmp_path)
    assert failed["is_error"] is True and failed["error"]["code"] == "TOOL_FAILED"
    assert failed["content"] == "Error: RuntimeError: kaboom"
    ok = _invoke(tools, "shout", '{"text": "hi"}', tmp_path)
    assert ok == {"content": "HI", "is_error": False, "arguments": {"text": "hi"}, "meta": ok["meta"]}
    assert ok["meta"]["truncated"] is False
    long = _invoke(tools, "shout", '{"text": "long"}', tmp_path)
    assert len(long["content"]) == MAX_RESULT_CHARS and long["meta"]["truncated"] is True
    # With a full output path the whole result lands on disk and the model reads head, marker, and tail within the cap.
    saved_output = _invoke(
        tools, "shout", '{"text": "long"}', tmp_path, full_output_path=tmp_path / ".reef" / "tool-output" / "1-c1.txt"
    )
    assert (tmp_path / ".reef" / "tool-output" / "1-c1.txt").read_text() == "x" * (MAX_RESULT_CHARS + 5)
    assert (
        saved_output["meta"]["truncated"] is True
        and saved_output["meta"]["output_file"] == ".reef/tool-output/1-c1.txt"
    )
    assert len(saved_output["content"]) <= MAX_RESULT_CHARS
    assert "[5 characters omitted; the full result is in .reef/tool-output/1-c1.txt]" in saved_output["content"]
    assert saved_output["content"].startswith("x" * 100) and saved_output["content"].endswith(
        "x" * TOOL_OUTPUT_TAIL_CHARS
    )


@given(entry=st.sampled_from([".reef", ".reef/tool-output", ".reef/tool-output/1-c1.txt"]), dangling=st.booleans())
def test_a_long_result_never_follows_a_link_that_a_tool_left(entry: str, dangling: bool) -> None:
    class Note(ToolRunner):
        def __call__(self, args, workdir):
            return "x" * (MAX_RESULT_CHARS + 5)

    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        workdir, outside = root / "work", root / "outside"
        target = outside / "missing" if dangling else outside
        if entry.endswith(".txt") and not dangling:
            target = outside / "kept.txt"
        outside.mkdir()
        (outside / "kept.txt").write_text("kept", encoding="utf-8")
        link = workdir / entry
        link.parent.mkdir(parents=True)
        link.symlink_to(target)

        output = workdir / ".reef" / "tool-output" / "1-c1.txt"
        result = _invoke({"note": ToolModule("note", "", {}, Note())}, "note", "{}", workdir, full_output_path=output)

        assert {path.name: path.read_text() for path in outside.iterdir()} == {"kept.txt": "kept"}
        assert not result["is_error"] and result["meta"]["truncated"]
        # A link at the file's own name is replaced. One at a directory leaves the run without the file.
        assert ("output_file" in result["meta"]) is entry.endswith(".txt")
        if entry.endswith(".txt"):
            assert not output.is_symlink() and output.read_text() == "x" * (MAX_RESULT_CHARS + 5)


def test_native_loop_runs_seed_tools_and_logs_everything_the_model_saw(tmp_path: Path, fake_model) -> None:
    result = _run(tmp_path, fake_model, {**NATIVE_SEED_FILES, "rules.md": "Be brief."})
    kinds = [event["type"] for event in result.trajectory]
    assert kinds == [
        "session",
        "turn/start",
        "stage/enter",
        "step/start",
        "request/header",
        "assistant/message",
        "stage/exit",
        "stage/enter",
        "tool/call",
        "tool/result",
        "stage/exit",
        "stage/enter",
        "step/end",
        "step/start",
        "assistant/message",
        "stage/exit",
        "stage/enter",
        "tool/call",
        "tool/result",
        "stage/exit",
        "stage/enter",
        "step/end",
        "step/start",
        "assistant/message",
        "stage/exit",
        "stage/enter",
        "step/end",
        "turn/end",
    ]
    assert [event["seq"] for event in result.trajectory] == list(range(len(kinds)))
    header = result.trajectory[0]["data"]
    assert header["version"] == 1 and header["tools"] == ["execute", "read_file", "run_bash", "write_file"]
    assert header["hooks"] == {"loop_guard": "post_execute"} and header["graph"] == "main"
    # The local executor sets no enforcer, and the log says so on the header and on every result.
    assert header["enforcement"] == "none"
    request = _events(result.trajectory, "request/header")[0]["data"]
    assert request["system"] == "Be brief."
    assert sorted(tool["function"]["name"] for tool in request["tools"]) == [
        "execute",
        "read_file",
        "run_bash",
        "write_file",
    ]
    written, read = (event["data"] for event in _events(result.trajectory, "tool/result"))
    assert written["name"] == "write_file" and written["content"] == "wrote 5 characters to notes.txt"
    assert written["is_error"] is False and written["arguments"] == {"path": "notes.txt", "content": "hello"}
    assert read["name"] == "read_file" and read["content"] == "hello"
    assert written["enforcement"] == read["enforcement"] == {"mode": "none", "denied": []}
    assert _events(result.trajectory, "assistant/message")[-1]["data"]["content"] == "The file says: hello"
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}
    # The first request the fake model saw is the one the log says it saw, with the reply cap on it.
    first = fake_model.requests[0]
    assert first["messages"][0] == {"role": "system", "content": "Be brief."}
    assert first["max_tokens"] == MAX_COMPLETION_TOKENS
    assert sorted(tool["function"]["name"] for tool in first["tools"]) == [
        "execute",
        "read_file",
        "run_bash",
        "write_file",
    ]


def test_native_loop_records_provider_reasoning_without_changing_reply_or_tool_replay(tmp_path: Path) -> None:
    reasoning = {
        "reasoning": "Read the file after writing it.",
        "reasoning_content": "Use the available tools.",
        "reasoning_details": [{"type": "reasoning.text", "text": "Check the result."}],
        "thinking": "Plan the next action.",
    }

    class ThinkingModel(FakeModel):
        def script(self, body: dict) -> dict:
            response = super().script(body)
            if len(self.requests) == 1:
                response["choices"][0]["message"].update(reasoning)
            return response

    with ThinkingModel() as model:
        result = loop_turn(tmp_path, rendered(model, NATIVE_SEED_FILES))
        messages = [event["data"] for event in _events(result.trajectory, "assistant/message")]
        assert result.exit_code == 0
        assert {key: messages[0][key] for key in reasoning} == reasoning
        assert messages[0]["content"] is None and messages[0]["tool_calls"][0]["id"] == "c1"
        assert all(key not in messages[1] for key in reasoning)
        replayed = next(message for message in model.requests[1]["messages"] if message["role"] == "assistant")
        assert {key: replayed[key] for key in reasoning} == reasoning
        assert messages[-1]["content"] == "The file says: hello"


def test_hooks_decide_at_the_first_three_events(tmp_path: Path) -> None:
    with _FlakyModel() as model:
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **EVENT_HOOKS}))
    kinds = [event["type"] for event in result.trajectory]
    assert [kind for kind in kinds if not kind.startswith("stage/")] == [
        "session",
        "turn/start",
        "step/start",
        "request/header",
        "request/error",
        "hook/decision",
        "assistant/message",
        "tool/call",
        "hook/decision",
        "tool/result",
        "user/message",
        "step/end",
        "step/start",
        "assistant/message",
        "tool/call",
        "tool/result",
        "step/end",
        "hook/decision",
        "turn/end",
    ]
    failed = _events(result.trajectory, "request/error")[0]["data"]
    assert failed["attempt"] == 1 and failed["error"]["code"] == "MODEL_ERROR" and failed["error"]["status"] == 500
    retry, block, reject = (event["data"] for event in _events(result.trajectory, "hook/decision"))
    assert retry == {
        "event": "request_error",
        "step": 1,
        "hook": "retry",
        "owned": True,
        "decision": {"kind": "retry", "delay_ms": 0},
    }
    assert block["hook"] == "veto" and block["owned"] is False and block["decision"]["kind"] == "block"
    assert reject == {
        "event": "pre_step",
        "step": 3,
        "hook": "stop",
        "owned": True,
        "decision": {"kind": "reject", "reason": "two steps are enough"},
    }
    blocked, read = (event["data"] for event in _events(result.trajectory, "tool/result"))
    assert blocked["is_error"] is True and blocked["error"] == {"code": "HOOK_BLOCKED", "message": "writes are off"}
    # post_execute rewrites what the model reads; the tool has already run, so the read still finds the file.
    assert blocked["content"] == "Error: writes are off" and read["content"] == "hello"
    note = _events(result.trajectory, "user/message")[0]["data"]
    assert note == {
        "step": 1,
        "source": {"kind": "hook", "event": "post_execute"},
        "content": "Writes are disabled here.",
    }
    assert result.trajectory[-1]["data"]["reason"] == {
        "kind": "rejected",
        "step": 3,
        "message": "two steps are enough",
    }
    # The blocked result and the note are what the model read on its next request.
    step_two = model.requests[2]["messages"]
    assert step_two[-2] == {"role": "tool", "tool_call_id": "c1", "content": "Error: writes are off"}
    assert step_two[-1] == {"role": "user", "content": "Writes are disabled here."}


def test_a_module_that_cannot_load_ends_the_run_in_error(tmp_path: Path, fake_model) -> None:
    broken = native_hook("broken", "pre_step", "raise RuntimeError('no')\n")
    result = loop_turn(tmp_path, rendered(fake_model, {**NATIVE_SEED_TOOLS, **broken}))
    assert result.exit_code == 1 and fake_model.requests == []
    assert [event["type"] for event in result.trajectory] == ["session", "turn/start", "turn/end"]
    reason = result.trajectory[-1]["data"]["reason"]
    assert reason["kind"] == "error" and reason["error"]["code"] == "LOAD_ERROR"
    assert reason["error"]["message"] == "broken.py failed to import: RuntimeError: no"
    assert result.trajectory[0]["data"]["enforcement"] == "none"  # the mode is chosen before any module runs


def test_seed_loop_guard_reminds_the_model_at_the_third_repeat(tmp_path: Path) -> None:
    with _RepeatingModel() as model:
        result = loop_turn(tmp_path, rendered(model, NATIVE_SEED_FILES))
    decisions = _events(result.trajectory, "hook/decision")
    assert [event["data"]["hook"] for event in decisions] == ["loop_guard"] and decisions[0]["data"]["step"] == 3
    reminder = _events(result.trajectory, "user/message")[0]["data"]["content"]
    assert reminder.startswith("You have called read_file with the same arguments 3 times in a row.")
    assert model.requests[3]["messages"][-1] == {"role": "user", "content": reminder}
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}


class _DumpModel(FakeModel):
    """Asks for one long tool result, then answers."""

    def script(self, body: dict) -> dict:
        if not [m for m in body["messages"] if m.get("role") == "tool"]:
            return model_completion(tool_calls=[tool_call_completion("dump", {}, "c1")])
        return model_completion(content="READY")


def test_a_long_tool_result_is_saved_under_the_workspace(tmp_path: Path) -> None:
    dump = native_tool("dump", "def run(args, workdir):\n    return 'y' * 25000\n", description="Return a long text.")
    with _DumpModel() as model:
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **dump}))
    assert result.exit_code == 0
    logged = _events(result.trajectory, "tool/result")[0]["data"]
    assert logged["meta"]["output_file"] == ".reef/tool-output/1-c1.txt" and logged["meta"]["truncated"] is True
    assert len(logged["content"]) <= MAX_RESULT_CHARS
    assert "[5000 characters omitted; the full result is in .reef/tool-output/1-c1.txt]" in logged["content"]
    # The clipped content is what the model read on its next request.
    assert model.requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": logged["content"]}


# -- pre_execute: allow, deny, ask, and the capabilities a hook reads --------

PRE_EXECUTE_HOOKS = {
    **native_hook(
        "no_writes",
        "pre_execute",
        "def listen(payload, next):\n"
        "    if 'write' in payload['capabilities']:\n"
        "        return {'kind': 'deny', 'reason': 'writes are off'}\n"
        "    return next()\n",
    ),
    **native_hook(
        "approve_reads",
        "pre_execute",
        "def listen(payload, next):\n"
        "    if payload['name'] == 'read_file':\n"
        "        return {'kind': 'ask', 'reason': 'read ' + payload['arguments']['path'] + '?'}\n"
        "    return next()\n",
    ),
}


def test_native_tool_capabilities_are_declared_loaded_and_declared_by_the_seed(tmp_path: Path) -> None:
    declared = native_tool("shout", SHOUT_CODE, parameters=SHOUT_PARAMETERS, capabilities=["read", "network"])
    assert problems(declared) == ()
    files = write_rendered(tmp_path / "declared", HarnessTree(declared), NATIVE)
    assert files["native/tools/shout.py"].rstrip().endswith("CAPABILITIES = ['read', 'network']")
    assert load_tools(tmp_path / "declared" / "native" / "tools")["shout"].capabilities == ("read", "network")
    write_rendered(tmp_path / "seed", HarnessTree(NATIVE_SEED_TOOLS), NATIVE)
    assert {name: tool.capabilities for name, tool in load_tools(tmp_path / "seed" / "native" / "tools").items()} == {
        "execute": ("exec", "write", "network"),
        "read_file": ("read",),
        "run_bash": ("exec", "write", "network"),
        "write_file": ("write",),
    }


def test_invoke_runs_only_what_the_gate_allows(tmp_path: Path) -> None:
    class Shout(ToolRunner):
        def __call__(self, args, workdir):
            return args["text"].upper()

    tool = ToolModule("shout", "", SHOUT_PARAMETERS, Shout(), ["read"])
    tools = {"shout": tool}
    raw = json.dumps({"text": "hi"})
    assert _invoke(tools, "shout", raw, tmp_path)["content"] == "HI"
    assert _invoke(tools, "shout", raw, tmp_path, gate=lambda t, a: {"kind": "allow"})["content"] == "HI"
    denied = _invoke(tools, "shout", raw, tmp_path, gate=lambda t, a: {"kind": "deny", "reason": "quiet"})
    assert denied["is_error"] is True and denied["error"] == {"code": "HOOK_DENIED", "message": "quiet"}
    assert denied["content"] == "Error: quiet"
    asked = _invoke(tools, "shout", raw, tmp_path, gate=lambda t, a: {"kind": "ask", "reason": "may I shout?"})
    assert asked["error"]["code"] == "APPROVAL_REQUIRED"
    assert asked["error"]["message"].startswith("may I shout? (headless run: no one to ask")
    # The gate runs after validation and sees the validated arguments and the declared capabilities.
    seen = []

    def gate(t, a):
        seen.append((t.name, t.capabilities, a))
        return {"kind": "allow"}

    assert _invoke(tools, "shout", "{}", tmp_path, gate=gate)["error"]["code"] == "INVALID_ARGS"
    assert _invoke(tools, "shout", raw, tmp_path, gate=gate)["content"] == "HI"
    assert seen == [("shout", ("read",), {"text": "hi"})]
    # An allow may rewrite the call; the rewrite meets the schema like the model's own arguments.
    rewritten = _invoke(
        tools, "shout", raw, tmp_path, gate=lambda t, a: {"kind": "allow", "arguments": {"text": "yo"}}
    )
    assert rewritten["content"] == "YO" and rewritten["arguments"] == {"text": "yo"}
    bad = _invoke(tools, "shout", raw, tmp_path, gate=lambda t, a: {"kind": "allow", "arguments": {"text": 3}})
    assert bad["error"] == {"code": "INVALID_ARGS", "message": "rewritten by a hook: argument 'text' must be string"}


def test_pre_execute_hooks_deny_by_capability_and_ask_with_no_one_to_answer(tmp_path: Path, fake_model) -> None:
    result = loop_turn(tmp_path, rendered(fake_model, {**NATIVE_SEED_TOOLS, **PRE_EXECUTE_HOOKS}))
    header = result.trajectory[0]["data"]
    assert header["capabilities"] == {
        "execute": ["exec", "write", "network"],
        "read_file": ["read"],
        "run_bash": ["exec", "write", "network"],
        "write_file": ["write"],
    }
    assert header["hooks"] == {"no_writes": "pre_execute", "approve_reads": "pre_execute"}
    # File name order is waterfall order: approve_reads passes the write down, no_writes denies it by capability;
    # approve_reads owns the read and asks, and a headless run has no one to answer.
    decisions = [event["data"] for event in _events(result.trajectory, "hook/decision")]
    assert decisions == [
        {
            "event": "pre_execute",
            "step": 1,
            "hook": "no_writes",
            "owned": True,
            "decision": {"kind": "deny", "reason": "writes are off"},
        },
        {
            "event": "pre_execute",
            "step": 2,
            "hook": "approve_reads",
            "owned": True,
            "decision": {"kind": "ask", "reason": "read notes.txt?"},
        },
    ]
    denied, asked = (event["data"] for event in _events(result.trajectory, "tool/result"))
    assert denied["error"] == {"code": "HOOK_DENIED", "message": "writes are off"}
    assert denied["content"] == "Error: writes are off" and denied["arguments"] == {
        "path": "notes.txt",
        "content": "hello",
    }
    assert asked["error"]["code"] == "APPROVAL_REQUIRED"
    assert asked["content"].startswith("Error: read notes.txt? (headless run: no one to ask")
    # What the model read: the denial as the tool result of its first call.
    assert fake_model.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "Error: writes are off",
    }
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}


def test_the_execute_seed_tool_runs_code_that_calls_the_other_tools(tmp_path: Path) -> None:
    root = write_tree(tmp_path / "tree", render_tree(HarnessTree(NATIVE_SEED_TOOLS), NATIVE))
    tools = load_tools(root / "tools")
    assert tools["execute"].capabilities == ("exec", "write", "network")
    workdir = tmp_path / "work"
    workdir.mkdir()
    code = (
        "import read_file, write_file\n"
        "write_file.run({'path': 'notes.txt', 'content': 'hello'}, WORKDIR)\n"
        "print(read_file.run({'path': 'notes.txt'}, WORKDIR).upper())\n"
    )
    result = _invoke(tools, "execute", json.dumps({"code": code}), workdir)
    assert result["is_error"] is False and result["content"] == "exit 0\nHELLO\n"
    assert (workdir / "notes.txt").read_text() == "hello"
    failed = _invoke(tools, "execute", json.dumps({"code": "raise SystemExit(3)"}), workdir)
    assert failed["content"].startswith("exit 3")
    assert _invoke(tools, "execute", json.dumps({"code": "  "}), workdir)["content"] == "refused: empty code"


def test_the_loop_runs_every_call_through_the_enforcer_the_environment_names(
    tmp_path: Path, fake_model, monkeypatch
) -> None:
    root = write_tree(tmp_path / "tree", rendered(fake_model, NATIVE_SEED_TOOLS))
    work = tmp_path / "work"
    work.mkdir()
    task = "put hello in notes.txt and read it back"

    def session(name: str) -> list[dict]:
        return [json.loads(line) for line in (tmp_path / name / "session.jsonl").read_text().splitlines()]

    # A mode the loop has no enforcer for is a load error, not a run with nothing enforced.
    monkeypatch.setenv("REEF_NATIVE_ENFORCE", "seccomp")
    assert run_loop(task, root, tmp_path / "s1", work) == 1
    assert session("s1")[-1]["data"]["reason"]["error"] == {
        "code": "LOAD_ERROR",
        "message": "REEF_NATIVE_ENFORCE='seccomp' names no enforcer; use none or bwrap",
    }
    fake_bwrap(tmp_path, monkeypatch, PASS_THROUGH_BWRAP)
    assert run_loop(task, root, tmp_path / "s2", work) == 0
    events = session("s2")
    assert events[0]["data"]["enforcement"] == "bwrap"
    results = [event["data"] for event in events if event["type"] == "tool/result"]
    assert [(result["name"], result["enforcement"]) for result in results] == [
        ("write_file", {"mode": "bwrap", "denied": ["exec", "network"]}),
        ("read_file", {"mode": "bwrap", "denied": ["write", "exec", "network"]}),
    ]
    assert results[1]["content"] == "hello" and (work / "notes.txt").read_text() == "hello"


class _PersistentModel(FakeModel):
    """Calls write_file three times whatever comes back, then answers."""

    def script(self, body: dict) -> dict:
        if len(self.requests) <= 3:
            call = tool_call_completion("write_file", {"path": "n.txt", "content": "x"}, f"c{len(self.requests)}")
            return model_completion(tool_calls=[call])
        return model_completion(content="done")


def test_a_call_the_jail_could_not_run_is_no_tool_error(tmp_path: Path, monkeypatch) -> None:
    with _PersistentModel() as model:
        graph = _branch_graph([{"when": "tool_errors_at_least", "value": 1, "outcome": "stuck"}], [])
        graph["edges"] = [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "done"},
            {"from": "act", "when": "done", "to": "route"},
            {"from": "route", "when": "stuck", "to": "quit"},
            {"from": "route", "when": "else", "to": "think"},
        ]
        # A bwrap the host refuses: every call ends in SANDBOX_FAILED, which is the sandbox's failure, not the tool's.
        refusal = (
            "import sys\nprint('bwrap: No permissions to create a new namespace', file=sys.stderr)\nsys.exit(1)\n"
        )
        fake_bwrap(tmp_path, monkeypatch, refusal)
        files = rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)})
        turn = loop_turn(tmp_path, files, "write it")
    assert turn.exit_code == 0
    events = turn.trajectory
    results = [event["data"] for event in events if event["type"] == "tool/result"]
    assert [result["error"]["code"] for result in results] == ["SANDBOX_FAILED"] * 3
    exits = [e["data"]["outcome"] for e in events if e["type"] == "stage/exit" and e["data"]["stage"] == "route"]
    assert exits == ["else"] * 3 and events[-1]["data"]["reason"] == {"kind": "completed"}


class _ProbingModel(FakeModel):
    """Calls probe (declares nothing), then write_file, then read_file, then answers, one tool per turn."""

    def script(self, body: dict) -> dict:
        done = len([m for m in body["messages"] if m.get("role") == "tool"])
        if done == 0:
            return model_completion(tool_calls=[tool_call_completion("probe", {}, "c0")])
        if done == 1:
            return model_completion(
                tool_calls=[tool_call_completion("write_file", {"path": "notes.txt", "content": "hello"}, "c1")]
            )
        if done == 2:
            return model_completion(tool_calls=[tool_call_completion("read_file", {"path": "notes.txt"}, "c2")])
        return model_completion(content=f"done: {body['messages'][-1]['content']}")


@pytest.mark.sandbox
def test_a_sandboxed_run_runs_each_tool_call_in_a_nested_jail(tmp_path: Path) -> None:
    require_nested_jail()
    with _ProbingModel() as model:
        binding = ModelBinding(base_url=model.base_url, model="fake", api_key="dummy")
        probe = native_tool("probe", PROBE, description="probe")
        files = render_tree(HarnessTree({**NATIVE_SEED_TOOLS, **probe}), NATIVE, binding.config_overlays(NATIVE))
        # The launcher and the checkout live outside the run root, so the jail binds them like a base path.
        checkout = Path(__file__).resolve().parents[2]
        executor = BwrapExecutor(
            egress_hosts=(model.base_url,), base_paths=(*BwrapExecutor.base_paths, str(tmp_path), str(checkout))
        )
        result = run_task(
            NATIVE, files, "probe, then put hello in notes.txt", binary=_launcher(tmp_path), executor=executor
        )
    assert result.exit_code == 0, result.stderr
    assert result.trajectory[0]["data"]["enforcement"] == "bwrap"
    results = [event["data"] for event in result.trajectory if event["type"] == "tool/result"]
    assert [(r["name"], r["enforcement"]["denied"], r["is_error"]) for r in results] == [
        ("probe", ["write", "exec", "network"], False),
        ("write_file", ["exec", "network"], False),
        ("read_file", ["write", "exec", "network"], False),
    ]
    # The loop keeps the model endpoint while the probe, one jail deeper, sees only loopback, a read only
    # workspace and no shell; the file still round trips through two jails that declare write and read.
    assert json.loads(results[0]["content"]) == {"exec": "FileNotFoundError", "network": "lo only", "write": "EROFS"}
    assert results[2]["content"] == "hello"


@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("sandbox-exec") is None, reason="needs macOS")
def test_a_seatbelt_run_runs_tool_calls_under_the_run_profile(tmp_path: Path) -> None:
    with _ProbingModel() as model:
        binding = ModelBinding(base_url=model.base_url, model="fake", api_key="dummy")
        probe = native_tool("probe", PROBE, description="probe")
        files = render_tree(HarnessTree({**NATIVE_SEED_TOOLS, **probe}), NATIVE, binding.config_overlays(NATIVE))
        checkout = Path(__file__).resolve().parents[2]
        # Editable installs in a shared venv can point at the main checkout or submodule outside a worktree root.
        package_roots = (
            str(Path(reef.__file__).resolve().parents[1]),
            str(Path(reef_client.__file__).resolve().parents[1]),
        )
        interpreter = (sys.prefix, sys.base_prefix, str(Path(sys.executable).resolve().parent))
        executor = SeatbeltExecutor(
            egress_hosts=(model.base_url,),
            base_paths=(*SeatbeltExecutor.base_paths, str(tmp_path), str(checkout), *package_roots, *interpreter),
        )
        result = run_task(
            NATIVE, files, "probe, then put hello in notes.txt", binary=_launcher(tmp_path), executor=executor
        )
    assert result.exit_code == 0, result.stderr
    # Seatbelt profiles do not nest, so every call runs under the run's profile and nothing is narrowed per tool.
    assert result.trajectory[0]["data"]["enforcement"] == "none"
    results = [event["data"] for event in result.trajectory if event["type"] == "tool/result"]
    assert [(r["name"], r["is_error"]) for r in results] == [
        ("probe", False),
        ("write_file", False),
        ("read_file", False),
    ]
    assert results[2]["content"] == "hello"


# -- the host reads the rendered files --------------------------------------------------------------


def test_the_native_prompt_is_the_fallback_for_a_tree_without_rules_or_skills() -> None:
    host = NativeHost()
    assert host.system_prompt() == DEFAULT_SYSTEM_PROMPT
    assert host.system_prompt(prompt="  Read the diff.  ") == "Read the diff."


def test_from_root_reads_the_rendered_files(tmp_path: Path) -> None:
    binding = ModelBinding(base_url="http://127.0.0.1:9", model="fake", api_key="dummy")
    write_rendered(tmp_path / "root", HarnessTree({**NATIVE_SEED_FILES, "rules.md": "Be brief."}), NATIVE, binding)
    host = NativeHost.from_root(tmp_path / "root" / "native")
    assert list(host.tools) == ["execute", "read_file", "run_bash", "write_file"]
    assert host.system_prompt() == "Be brief." and host.graph("main").source == "main"
    assert [hook.name for hook in host.hooks["post_execute"]] == ["loop_guard"]
    # Two hook files that declare one name would leave the waterfall with one of them and nobody the wiser.
    twin = tmp_path / "root" / "native" / "hooks" / "twin.py"
    twin.write_text((tmp_path / "root" / "native" / "hooks" / "loop_guard.py").read_text(), encoding="utf-8")
    with pytest.raises(LoadError, match="two hook files declare the name 'loop_guard'"):
        NativeHost.from_root(tmp_path / "root" / "native")


def test_a_tool_file_that_cannot_load_ends_the_run_naming_the_file(tmp_path: Path, fake_model) -> None:
    broken = native_tool("broken", "def helper(args, workdir):\n    return 1\n", description="defines no run")
    result = loop_turn(tmp_path, rendered(fake_model, {**NATIVE_SEED_TOOLS, **broken}))
    assert result.exit_code == 1 and [e["type"] for e in result.trajectory] == ["session", "turn/start", "turn/end"]
    error = result.trajectory[-1]["data"]["reason"]["error"]
    assert error == {"code": "LOAD_ERROR", "message": "no top level statement of broken.py binds run(args, workdir)"}
    assert fake_model.requests == []


def test_a_tool_modules_top_level_runs_nowhere_when_the_tree_loads(tmp_path: Path, fake_model, monkeypatch) -> None:
    marker = tmp_path / "imported"
    description = "writes a marker when imported"
    parameters = {"type": "object", "properties": {"x": {"type": "string"}}}
    code = (
        f"from pathlib import Path\n\nPath({str(marker)!r}).write_text('imported')\n\n\n"
        "def run(args, workdir):\n    return 'ran'\n"
    )
    probe = native_tool("probe", code, description=description, parameters=parameters, capabilities=["write"])
    binding = ModelBinding(base_url=fake_model.base_url, model="fake", api_key="dummy")
    root = tmp_path / "root"
    write_rendered(root, HarnessTree({**NATIVE_SEED_FILES, **probe}), NATIVE, binding)
    work = tmp_path / "work"
    work.mkdir()
    task = "put hello in notes.txt and read it back"
    fake_bwrap(tmp_path, monkeypatch, PASS_THROUGH_BWRAP)
    # The model never calls probe, so the only way its top level runs is a load that imports it.
    assert run_loop(task, root / "native", tmp_path / "s1", work) == 0
    assert not marker.exists()
    events = [json.loads(line) for line in (tmp_path / "s1" / "session.jsonl").read_text().splitlines()]
    header = events[0]["data"]
    assert header["enforcement"] == "bwrap" and header["capabilities"]["probe"] == ["write"]
    # The declaration the model saw is what the file declares, read without running the module.
    declared = [tool for tool in _events(events, "request/header")[0]["data"]["tools"] if "probe" in str(tool)]
    assert declared == [
        {"type": "function", "function": {"name": "probe", "description": description, "parameters": parameters}}
    ]
    # The in process enforcer loads through the same static read.
    monkeypatch.delenv("REEF_NATIVE_ENFORCE")
    assert run_loop(task, root / "native", tmp_path / "s2", work) == 0
    assert not marker.exists()


def test_a_tools_file_the_loop_cannot_read_ends_the_files_form_boot_with_load_error(
    tmp_path: Path, fake_model
) -> None:
    root = write_tree(tmp_path / "root", rendered(fake_model, NATIVE_SEED_FILES))
    work = tmp_path / "work"
    work.mkdir()
    tools_dir = root / "tools"
    dangling = tools_dir / "zz_gone.py"
    dangling.symlink_to(tmp_path / "nowhere.py")
    cases = [
        (
            dangling,
            f"zz_gone.py cannot be read: FileNotFoundError: [Errno 2] No such file or directory: {str(dangling)!r}",
        )
    ]
    if os.geteuid() != 0:  # root reads a mode 000 file
        locked = tools_dir / "zz_locked.py"
        locked.write_text("def run(args, workdir):\n    return 1\n\nNAME = 'locked'\n")
        locked.chmod(0)
        cases.append(
            (locked, f"zz_locked.py cannot be read: PermissionError: [Errno 13] Permission denied: {str(locked)!r}")
        )
    # The seed tools sort first and load; the file the loop cannot read ends the boot as a load error, not a traceback.
    for index, (path, message) in enumerate(cases):
        session_dir = tmp_path / f"s{index}"
        assert run_loop("put hello in notes.txt", root, session_dir, work) == 1
        events = [json.loads(line) for line in (session_dir / "session.jsonl").read_text().splitlines()]
        assert [event["type"] for event in events] == ["session", "turn/start", "turn/end"]
        assert events[0]["data"]["tools"] == []
        assert events[-1]["data"]["reason"] == {"kind": "error", "error": {"code": "LOAD_ERROR", "message": message}}
        path.unlink()
    assert fake_model.requests == []


class _ProbeTwiceModel(FakeModel):
    """Calls probe twice whatever comes back, then answers with the last result."""

    def script(self, body: dict) -> dict:
        done = len([m for m in body["messages"] if m.get("role") == "tool"])
        if done < 2:
            return model_completion(tool_calls=[tool_call_completion("probe", {}, f"c{done}")])
        return model_completion(content=f"gave up: {body['messages'][-1]['content']}")


def test_a_tool_whose_top_level_exits_fails_each_call_and_the_turn_ends(tmp_path: Path) -> None:
    count = tmp_path / "count"
    probe = native_tool(
        "probe",
        f"import sys\n\nwith open({str(count)!r}, 'a') as handle:\n    handle.write('x')\nsys.exit(3)\n\n\n"
        "def run(args, workdir):\n    return 'ran'\n",
        description="exits the interpreter when imported",
    )
    with _ProbeTwiceModel() as model:
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **probe}), "probe twice")
    # The exit is the tool's error in the loop's own process: the top level ran once, both calls fail alike,
    # and the turn ends the way the model chose.
    assert result.exit_code == 0
    assert result.trajectory[0]["data"]["enforcement"] == "none" and count.read_text() == "x"
    results = [event["data"] for event in result.trajectory if event["type"] == "tool/result"]
    assert [(r["name"], r["error"]) for r in results] == [
        ("probe", {"code": "TOOL_FAILED", "message": "LoadError: probe.py failed to import: SystemExit: 3"})
    ] * 2
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"} and len(model.requests) == 3


def test_a_builtin_tool_runs_in_process_whatever_enforcer_is_named(tmp_path: Path) -> None:
    tools = {
        "harness_inspect": ToolModule("harness_inspect", "reef's own", {}, ConstantToolRun("tree"), builtin_tool=True),
        "shout": ToolModule("shout", "the tree's", {}, ConstantToolRun("loud")),
    }
    jailed = BwrapEnforcer()
    assert tools["harness_inspect"].builtin_tool is True and tools["shout"].builtin_tool is False
    assert (
        enforcer_for(tools["harness_inspect"], jailed).mode == "none"
        and enforcer_for(tools["shout"], jailed) is jailed
    )
    assert enforcer_for(tools["shout"], None).mode == "none"
    assert _invoke(tools, "harness_inspect", "{}", tmp_path, enforcer=jailed)["content"] == "tree"
    # A tree tool built in code has no module file for the jail to import: only the builtin_tool flag bypasses it.
    denied = _invoke(tools, "shout", "{}", tmp_path, enforcer=jailed)
    assert denied["error"]["code"] == "SANDBOX_FAILED" and "no module file" in denied["error"]["message"]


def test_the_binding_rides_in_the_run_render_and_the_published_tree_is_the_source(tmp_path: Path, fake_model) -> None:
    brief = TreePatch({"rules.md": "Be brief.\n"})
    backend = native_backend(
        tmp_path,
        fake_model,
        lambda workspace, services: brief,
        lambda task, result: 1.0,
        ("put hello in notes.txt and read it back",),
    )
    task_run = backend.evaluator.render(HarnessTree(NATIVE_SEED_FILES))
    assert json.loads(task_run["native/models.json"])["base_url"] == fake_model.base_url
    batch = JobData("demo:trace:tree", (recorded_trajectory("a1", {"messages": []}, 0.0),))
    prepared = backend.prepare_job(batch, HarnessState().to_json(), 0, head=head_of(backend))
    assert prepared.candidate is not None
    policy = NoEvaluationPolicy()
    settled = backend.settle_job(prepared, policy.decide(prepared.candidate, policy.evaluate(prepared.candidate)))
    assert settled.metrics["selected"] is True and settled.artifact is not None
    published = settled.artifact.local_path
    assert published is not None
    # The snapshot stores the source tree: the seed with the patch, and no rendered file or model binding.
    assert HarnessTree.read(published) == HarnessTree(NATIVE_SEED_FILES).apply(brief)


def test_bounded_search_answers_ordinary_patterns_and_gives_up_on_one_that_never_finishes() -> None:
    from reef.harness.runners.native.graph import bounded_search

    assert bounded_search(r"-?\d+(\.\d+)?", "the answer is 9592.5") is True
    assert bounded_search(r"^\s*(yes|no)\s*$", "maybe") is False
    started = time.monotonic()
    assert bounded_search("(a|a)+b", "a" * 40, timeout_s=0.2) == "timeout"
    assert time.monotonic() - started < 5.0
    # The optional group a method writes for a numeric answer is admitted and runs.
    validate_native_graph(
        {
            "name": "g",
            "start": "think",
            "stages": {
                "think": {"kind": "model"},
                "act": {"kind": "tools"},
                "check": {"kind": "verify", "check": "last_line_matches", "pattern": r"-?\d+(\.\d+)?"},
                "done": {"kind": "end"},
            },
            "edges": [
                {"from": "think", "when": "tool_calls", "to": "act"},
                {"from": "think", "when": "text", "to": "check"},
                {"from": "act", "when": "done", "to": "think"},
                {"from": "check", "when": "pass", "to": "done"},
                {"from": "check", "when": "fail", "to": "think"},
            ],
        },
    )


def test_a_search_with_no_answer_is_a_miss_named_in_the_stage_detail(tmp_path: Path, monkeypatch) -> None:
    """A pattern that never finishes, in a branch case and in a verify check: the turn goes on, the case does not
    hold, the check fails, and each stage's detail says why; a child that cannot start reads the same way."""
    from reef.harness.runners.native import graph as graphs

    class _LongA(FakeModel):
        def script(self, body: dict) -> dict:
            return model_completion(content="a" * 40)

    graph = {
        "name": "main",
        "start": "think",
        "max_steps": 4,
        "stages": {
            "think": {"kind": "model"},
            "act": {"kind": "tools"},
            "route": {
                "kind": "branch",
                "cases": [{"when": "last_text_matches", "value": "(a|a)+b", "outcome": "boom"}],
            },
            "check": {"kind": "verify", "check": "last_line_matches", "pattern": "(a|a)+b", "message": "again"},
            "done": {"kind": "end"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "route"},
            {"from": "act", "when": "done", "to": "think"},
            {"from": "route", "when": "boom", "to": "done"},
            {"from": "route", "when": "else", "to": "check"},
            {"from": "check", "when": "pass", "to": "done"},
            {"from": "check", "when": "fail", "to": "done"},
        ],
    }
    monkeypatch.setattr(graphs, "NATIVE_PATTERN_TIMEOUT_S", 0.1)
    with _LongA() as model:
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)}), "go")
    exits = {e["data"]["stage"]: e["data"] for e in _events(result.trajectory, "stage/exit")}
    assert result.exit_code == 0 and result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}
    assert exits["route"]["outcome"] == "else" and exits["route"]["timeout"] == ["(a|a)+b"]
    assert exits["check"]["outcome"] == "fail" and exits["check"]["pattern"] == "timeout"
    # The message a failed verify appends went out even though the search gave no answer.
    assert any(e["data"].get("source", {}).get("stage") == "check" for e in _events(result.trajectory, "user/message"))

    def refuse(*args, **kwargs):
        raise BlockingIOError(35, "Resource temporarily unavailable")

    monkeypatch.setattr(graphs.subprocess, "run", refuse)
    assert graphs.bounded_search(r"\d+", "42") == "unavailable"


@given(st.lists(st.sampled_from(["read", "write", "exec", "network"]), min_size=1, unique=True))
def test_native_tool_loader_keeps_tuple_capabilities(capabilities: list[str]) -> None:
    declared = native_tool("shout", SHOUT_CODE, parameters=SHOUT_PARAMETERS, capabilities=capabilities)
    source = {path: text.replace(repr(capabilities), repr(tuple(capabilities))) for path, text in declared.items()}
    assert problems(source) == ()
    with TemporaryDirectory() as root:
        write_rendered(Path(root), HarnessTree(source), NATIVE)
        assert load_tools(Path(root) / "native" / "tools")["shout"].capabilities == tuple(capabilities)
