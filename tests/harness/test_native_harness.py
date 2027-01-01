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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import pytest
import reef_client
from hypothesis import given
from hypothesis import strategies as st
from tests.support.harness_jobs import TEST_METHOD, HarnessJobs, build_harness_backend, harness_live, head_of
from tests.support.harness_render import (
    NATIVE_SEED_FILES,
    NATIVE_SEED_TOOLS,
    native_hook,
    native_json,
    native_tool,
    write_rendered,
)
from tests.support.native_harness import (
    CHECKER,
    CHECKER_AGENT,
    PROBE,
    ConstantToolRun,
    FakeModel,
    model_completion,
    require_nested_jail,
    tool_call_completion,
)
from tests.support.trajectories import recorded_trajectory

import reef
from reef.control.scenario.live_objects import LiveObjects
from reef.evaluation.harness.policy import ComparePolicy, NoEvaluationPolicy
from reef.evaluation.harness.settings import EvaluationSettings
from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.seatbelt import SeatbeltExecutor
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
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
from reef.harness.runners.native.graph import SEED_GRAPH
from reef.harness.runners.native.host import NativeHost
from reef.harness.runners.native.loader import HookModule, LoadError, ToolModule, ToolRunner, load_hooks, load_tools
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import run_task
from reef.harness.runs.trajectory import reader_for
from reef.harness.tree.checks import validate_native_agent, validate_native_graph
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.harness.tree.validate import validate_tree
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.training.job_data import JobData
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.settings import HarnessDeploymentSettings, HarnessJobSettings
from reef.train.harness_backend.state import HarnessState

NATIVE = get_adapter("native")
SHOUT_PARAMETERS = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
SHOUT_CODE = "def run(args, workdir):\n    return str(args.get('text', '')).upper()\n"
TOOL = native_tool("shout", SHOUT_CODE, description="Upper-case a string.", parameters=SHOUT_PARAMETERS)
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


@pytest.fixture
def fake_model():
    with FakeModel() as server:
        yield server


def _launcher(tmp_path: Path) -> str:
    """The run binary: this interpreter running the native loop, like an installed reef-native.

    The child gets no PYTHONPATH from the run engine, so the source
    checkout is put on sys.path the way pytest does for this process."""
    root = Path(__file__).resolve().parents[2]
    path = tmp_path / "reef-native"
    path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(root)!r})\n"
        "from reef.harness.runners.native import main\nsys.exit(main())\n"
    )
    path.chmod(0o755)
    return str(path)


def rendered(model, files: Mapping[str, str]) -> dict[str, str]:
    """The tree ``files`` hold, bound to ``model``, as the run engine renders it."""
    binding = ModelBinding(base_url=model.base_url, model="fake", api_key="dummy")
    return render_tree(HarnessTree(files), NATIVE, binding.config_overlays(NATIVE))


def write_tree(root: Path, files: Mapping[str, str]) -> Path:
    """Write ``files`` under ``root``; the native root inside."""
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    return root / "native"


def _run(tmp_path: Path, model, files, prompt="put hello in notes.txt and read it back"):
    """One run of the tree ``files`` hold, bound to ``model``."""
    return run_task(NATIVE, rendered(model, files), prompt, binary=_launcher(tmp_path))


@dataclass(frozen=True)
class LoopTurn:
    """One turn of the native loop in this process: its exit status and every session event, read as a run
    reads them."""

    exit_code: int
    trajectory: tuple[dict, ...]


def loop_turn(
    directory: Path, files: Mapping[str, str], prompt: str = "put hello in notes.txt and read it back"
) -> LoopTurn:
    """Run one turn in this process on ``files`` written under ``directory``, without a child interpreter."""
    root = write_tree(directory / "root", files)
    sessions, work = directory / "sessions", directory / "work"
    work.mkdir(parents=True)
    exit_code = run_loop(prompt, root, sessions, work)
    return LoopTurn(exit_code, reader_for("native-jsonl")(sessions))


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


def native_backend(tmp_path: Path, model, method, score, tasks: tuple[str, ...]) -> HarnessBackend:
    """A native backend over the launcher, bound to ``model``, whose head is the seed's native files."""
    jobs = HarnessJobs(
        HarnessJobSettings(TEST_METHOD, EvaluationSettings(tasks=tasks)), HarnessTree(NATIVE_SEED_FILES)
    )
    live = harness_live(
        jobs.settings,
        method,
        score=score,
        live=LiveObjects(runtime=InferenceProxyRuntime(model_path="fake", base_url=model.base_url, api_key="dummy")),
        deployment=HarnessDeploymentSettings(
            adapter="native", binary=_launcher(tmp_path), state_dir=str(tmp_path / "harness")
        ),
    )
    return build_harness_backend(jobs, live, "demo")


def _events(trajectory, type_):
    return [event for event in trajectory if event["type"] == type_]


def problems(files, descriptor=NATIVE) -> tuple[str, ...]:
    return validate_tree(HarnessTree(files), descriptor).problems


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


# -- native_graph: the loop's control flow as data --------------------------------------------------

VERIFY_GRAPH = {
    "name": "main",
    "start": "think",
    "max_steps": 12,
    "stages": {
        "think": {"kind": "model"},
        "act": {"kind": "tools"},
        "check": {
            "kind": "verify",
            "check": "last_line_integer",
            "message": "Reply with the final answer as a plain integer alone on the last line.",
        },
        "done": {"kind": "end", "reason": "completed"},
    },
    "edges": [
        {"from": "think", "when": "tool_calls", "to": "act"},
        {"from": "think", "when": "text", "to": "check"},
        {"from": "act", "when": "done", "to": "think"},
        {"from": "check", "when": "pass", "to": "done"},
        {"from": "check", "when": "fail", "to": "think"},
    ],
}


def _graph(**changes):
    import copy

    graph = copy.deepcopy(SEED_GRAPH)
    graph.update(changes)
    return graph


class _ProseThenIntegerModel(FakeModel):
    """The measured failure: a tool call, then the count in prose; a bare integer only after being asked again."""

    def script(self, body: dict) -> dict:
        messages = body["messages"]
        if not any(m.get("role") == "tool" for m in messages):
            return model_completion(
                tool_calls=[tool_call_completion("run_bash", {"command": "python3 -c 'print(9592)'"}, "c1")]
            )
        if messages[-1].get("role") == "user" and "plain integer" in messages[-1]["content"]:
            return model_completion(content="9592")
        return model_completion(content="The sieve finds 9592 primes below 100000.")


def test_native_graph_admission_names_the_rule_a_bad_graph_breaks() -> None:
    validate_native_graph(SEED_GRAPH)
    validate_native_graph(VERIFY_GRAPH)
    stages = SEED_GRAPH["stages"]
    edges = SEED_GRAPH["edges"]
    bad = [
        (_graph(stages={**stages, "x": {"kind": "loop"}}), "kind must be one of"),
        (_graph(stages={**stages, "think": {"kind": "model", "code": "x"}}), "does not take code"),
        (_graph(edges=[*edges, {"from": "act", "when": "done", "to": "done"}]), "two edges for outcome 'done'"),
        (_graph(edges=edges[:2]), "stage 'act' has no edge for outcome 'done'"),
        (
            _graph(
                stages={**stages, "trap": {"kind": "message", "text": "again"}},
                edges=[
                    *edges[:1],
                    {"from": "think", "when": "text", "to": "trap"},
                    {"from": "act", "when": "done", "to": "done"},
                    {"from": "trap", "when": "done", "to": "trap"},
                ],
            ),
            "stages trap cannot reach an end stage",
        ),
        (
            _graph(
                stages={**stages, "lonely": {"kind": "message", "text": "hi"}},
                edges=[*edges, {"from": "lonely", "when": "done", "to": "done"}],
            ),
            "not reachable from 'think'",
        ),
        (
            _graph(
                edges=[
                    {"from": "think", "when": "text", "to": "done"},
                    {"from": "think", "when": "tool_calls", "to": "done"},
                    {"from": "act", "when": "done", "to": "act"},
                ]
            ),
            "not reachable",
        ),
        (_graph(max_steps=0), "'max_steps' must be an integer from 1 to 32"),
        (_graph(max_steps=33), "'max_steps' must be an integer from 1 to 32"),
        (_graph(start="nowhere"), "'start' must name a stage"),
        (
            _graph(
                stages={**stages, "v": {"kind": "verify", "check": "last_line_matches"}},
                edges=[
                    *edges,
                    {"from": "v", "when": "pass", "to": "done"},
                    {"from": "v", "when": "fail", "to": "done"},
                ],
            ),
            "takes 'pattern' exactly when",
        ),
        (
            _graph(
                stages={**stages, "m": {"kind": "message", "text": "use sk-abcdef1234567890ABCDEFGH"}},
                edges=[*edges, {"from": "m", "when": "done", "to": "done"}],
            ),
            "inline credential",
        ),
    ]
    for graph, message in bad:
        with pytest.raises(ValueError, match=message):
            validate_native_graph(graph)
    # Two text stages that only feed each other never spend the budget.
    loop = _graph(
        stages={**stages, "a": {"kind": "message", "text": "a"}, "b": {"kind": "message", "text": "b"}},
        edges=[
            *edges[:1],
            {"from": "act", "when": "done", "to": "done"},
            {"from": "think", "when": "text", "to": "a"},
            {"from": "a", "when": "done", "to": "b"},
            {"from": "b", "when": "done", "to": "a"},
        ],
    )
    with pytest.raises(ValueError, match="stages a, b cannot reach an end stage"):
        validate_native_graph(loop)
    cycle = _graph(
        stages={**stages, "a": {"kind": "message", "text": "a"}, "b": {"kind": "verify", "check": "nonempty"}},
        edges=[
            *edges[:1],
            edges[2],
            {"from": "think", "when": "text", "to": "a"},
            {"from": "a", "when": "done", "to": "b"},
            {"from": "b", "when": "pass", "to": "done"},
            {"from": "b", "when": "fail", "to": "a"},
        ],
    )
    with pytest.raises(ValueError, match="cycle without a model stage"):
        validate_native_graph(cycle)


def test_a_native_graph_renders_as_written_and_validation_checks_its_allow_list() -> None:
    graph = native_json("graphs", VERIFY_GRAPH)
    files = render_tree(HarnessTree({**graph, **TOOL}), NATIVE)
    assert files["native/graphs/main.json"] == graph["native/graphs/main.json"]
    allowed = native_json(
        "graphs", _graph(stages={**SEED_GRAPH["stages"], "act": {"kind": "tools", "allow": ["shout"]}})
    )
    assert problems({**allowed, **TOOL}) == ()
    assert problems(allowed) == ("native graph 'main' stage 'act' allows missing tools: ['shout']",)
    with pytest.raises(RenderError, match="is not a path of the pi harness tree"):
        render_tree(HarnessTree(native_json("graphs", SEED_GRAPH)), get_adapter("pi"))


def test_a_tree_without_a_graph_runs_the_seed_graph_and_a_bad_graph_is_a_load_error(
    tmp_path: Path, fake_model
) -> None:
    files = rendered(fake_model, NATIVE_SEED_TOOLS)
    result = loop_turn(tmp_path / "seed", files)
    assert result.trajectory[0]["data"]["graph"] == "seed"
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}
    files["native/graphs/main.json"] = '{"name": "main", "start": "x", "stages": {}, "edges": []}\n'
    broken = loop_turn(tmp_path / "broken", files, "hi")
    assert broken.exit_code == 1 and [event["type"] for event in broken.trajectory] == [
        "session",
        "turn/start",
        "turn/end",
    ]
    assert broken.trajectory[-1]["data"]["reason"]["error"]["code"] == "LOAD_ERROR"


def test_a_verify_stage_asks_once_more_and_the_graph_wins_the_comparison(tmp_path: Path) -> None:
    """The measured sieve failure: prose after a tool call scores 0.0 on the seed; the verify graph asks once more and scores 1.0."""

    def final_line(task, result):
        answers = [e["data"].get("content") or "" for e in result.trajectory if e["type"] == "assistant/message"]
        lines = [line.strip() for line in (answers[-1] if answers else "").splitlines() if line.strip()]
        return 1.0 if lines and lines[-1] == "9592" else 0.0

    with _ProseThenIntegerModel() as model:
        backend = native_backend(
            tmp_path,
            model,
            lambda workspace, services: TreePatch(native_json("graphs", VERIFY_GRAPH)),
            final_line,
            (
                "[sieve] how many primes are below 100000? Reply with the count as a plain integer alone on the last line.",
            ),
        )
        batch = JobData("demo:trace:graph", (recorded_trajectory("a1", {"messages": []}, 0.0),))
        prepared = backend.prepare_job(batch, HarnessState().to_json(), 0, head=head_of(backend))
        candidate = prepared.candidate
        assert candidate is not None
        assert json.loads(candidate.current_tree.files["native/graphs/main.json"]) == SEED_GRAPH
        assert "check" in json.loads(candidate.candidate_tree.files["native/graphs/main.json"])["stages"]
        policy = ComparePolicy(backend)
        evaluation = policy.evaluate(candidate)
        (candidate_run,) = (run for run in backend.history.runs if run.tree == candidate.candidate_tree.checksum())
        events = reader_for("native-jsonl")(backend.history.run_dir(candidate_run.run_id))
        exits = [event["data"] for event in _events(events, "stage/exit") if event["data"]["stage"] == "check"]
        assert [(event["outcome"], event["to"], event["last_line"]) for event in exits] == [
            ("fail", "think", "The sieve finds 9592 primes below 100000."),
            ("pass", "done", "9592"),
        ]
        note = next(event["data"] for event in _events(events, "user/message"))
        assert note["source"] == {"kind": "stage", "stage": "check"} and note["content"].startswith("Reply with")
        assert candidate_run.score.value == 1.0 and events[-1]["data"]["reason"] == {"kind": "completed"}

        decision = policy.decide(candidate, evaluation)
        settled = backend.settle_job(prepared, decision)
        assert (settled.metrics["wins"], settled.metrics["losses"], settled.metrics["ties"]) == (1, 0, 0)
        assert settled.metrics["selected"] is True


def test_random_admitted_graphs_terminate_within_the_transition_bound(tmp_path: Path) -> None:
    """Property: any graph admission accepts ends within (max_steps + 1) * 16 transitions, whatever the model does."""
    import random

    from reef.harness.runners.native import graph as graphs

    rng = random.Random(7)
    texts = ("a", "b", "c")

    def random_graph() -> dict:
        extras = rng.randint(0, 3)
        stages = {"think": {"kind": "model"}, "act": {"kind": "tools"}, "done": {"kind": "end"}}
        names = ["think", "act", "done"]
        for i in range(extras):
            kind = rng.choice(("verify", "message", "branch", "compact"))
            name = f"s{i}"
            if kind == "message":
                stages[name] = {"kind": "message", "text": rng.choice(texts)}
            elif kind == "verify":
                stages[name] = {"kind": "verify", "check": rng.choice(("nonempty", "last_line_integer"))}
            elif kind == "branch":
                stages[name] = {
                    "kind": "branch",
                    "cases": [
                        {"when": "steps_used_at_least", "value": rng.randint(0, 3), "outcome": "many"},
                        {"when": "last_text_matches", "value": "9592", "outcome": "answered"},
                    ],
                }
            else:
                stages[name] = {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2}
            names.append(name)
        # Text stages only point forward (to a later text stage, think, or done), so no text cycle exists.
        text_names = [n for n in names if n.startswith("s")]

        def forward(index: int) -> str:
            later = text_names[index + 1 :]
            return rng.choice([*later, "think", "done"])

        edges = [
            {"from": "think", "when": "tool_calls", "to": rng.choice(["act", *text_names])},
            {"from": "think", "when": "text", "to": rng.choice(["done", *text_names])},
            {"from": "act", "when": "done", "to": rng.choice(["think", *text_names])},
        ]
        outcomes_of = {"verify": ("pass", "fail"), "branch": ("many", "answered", "else")}
        for index, name in enumerate(text_names):
            for outcome in outcomes_of.get(stages[name]["kind"], ("done",)):
                edges.append({"from": name, "when": outcome, "to": forward(index)})
        return {"name": "main", "start": "think", "max_steps": rng.randint(1, 4), "stages": stages, "edges": edges}

    class _Chaos(FakeModel):
        def script(self, body: dict) -> dict:
            if rng.random() < 0.5:
                return model_completion(
                    tool_calls=[tool_call_completion("read_file", {"path": "x"}, f"c{len(self.requests)}")]
                )
            return model_completion(content=rng.choice(("9592", "prose", "")))

    with _Chaos() as model:
        admitted = 0
        for _ in range(300):
            if admitted >= 20:
                break
            graph = random_graph()
            try:
                validate_native_graph(graph)
            except ValueError:
                continue  # an unreachable stage, say; the rule names it and the tree loses at admission
            admitted += 1
            turn = loop_turn(
                tmp_path / f"g{admitted}", rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)}), "t"
            )
            code, events = turn.exit_code, turn.trajectory
            reason = events[-1]["data"]["reason"]["kind"]
            transitions = sum(1 for e in events if e["type"] == "stage/enter")
            assert code == 0 and reason in ("completed", "gave_up", "max-steps"), (graph, reason)
            assert transitions <= (graph["max_steps"] + 1) * graphs.TRANSITIONS_PER_STEP
        assert admitted == 20


# -- branch and compact stages, and the execute seed tool ------------------------------------------


class _ChattyModel(FakeModel):
    """Answers in prose every time, so a graph that routes on the run's counters decides when to stop."""

    def script(self, body: dict) -> dict:
        if len(self.requests) == 3:
            return model_completion(content="the count is 9592")
        return model_completion(content="still working")


def _branch_graph(cases, route_edges):
    """think answers in text to route; the route's own edges are the test's."""
    return {
        "name": "main",
        "start": "think",
        "max_steps": 6,
        "stages": {
            "think": {"kind": "model"},
            "act": {"kind": "tools"},
            "route": {"kind": "branch", "cases": cases},
            "done": {"kind": "end", "reason": "completed"},
            "quit": {"kind": "end", "reason": "gave_up"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "route"},
            {"from": "act", "when": "done", "to": "think"},
            *route_edges,
        ],
    }


def test_branch_and_compact_admission_names_the_rule_a_bad_stage_breaks() -> None:
    cases = [
        {"when": "steps_used_at_least", "value": 2, "outcome": "enough"},
        {"when": "last_text_matches", "value": r"\d+", "outcome": "answered"},
    ]
    good = _branch_graph(
        cases,
        [
            {"from": "route", "when": "enough", "to": "quit"},
            {"from": "route", "when": "answered", "to": "done"},
            {"from": "route", "when": "else", "to": "think"},
        ],
    )
    validate_native_graph(good)
    route = good["stages"]["route"]
    bad = [
        ({**route, "cases": []}, "'cases' must be a list of 1 to 8"),
        ({**route, "cases": [{"when": "steps_used_at_least", "value": 2}]}, "objects with when, value and outcome"),
        ({**route, "cases": [{"when": "moon_phase", "value": 2, "outcome": "x"}]}, "'when' must be one of"),
        ({**route, "cases": [{"when": "steps_used_at_least", "value": "2", "outcome": "x"}]}, "integer from 0 to 32"),
        ({**route, "cases": [{"when": "last_text_matches", "value": "(", "outcome": "x"}]}, "regular expression"),
        # A method's pattern is bounded where it runs (bounded_search); admission keeps the length rule only.
        ({**route, "cases": [{"when": "last_text_matches", "value": "a" * 201, "outcome": "x"}]}, "at most 200"),
        ({"kind": "verify", "check": "last_line_matches", "pattern": "a" * 201}, "at most 200"),
        ({**route, "cases": [{"when": "steps_used_at_least", "value": 2, "outcome": "else"}]}, "other than else"),
        (
            {**route, "cases": [{"when": "steps_used_at_least", "value": 1, "outcome": "x"}] * 2},
            "names outcome 'x' twice",
        ),
        ({"kind": "compact", "fire_ratio": 0.5}, "'keep_ratio' must be a number"),
        ({"kind": "compact", "fire_ratio": 1.5, "keep_ratio": 0.2}, "'fire_ratio' must be a number above 0"),
        ({"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.5}, "'keep_ratio' must be below 'fire_ratio'"),
        ({"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2, "model": "x"}, "does not take model"),
    ]
    for stage, rule in bad:
        with pytest.raises(ValueError, match=rule):
            validate_native_graph({**good, "stages": {**good["stages"], "route": stage}})
    # A branch's outcomes are its cases plus else, and every one needs its edge.
    with pytest.raises(ValueError, match="stage 'route' has no edge for outcome 'else'"):
        validate_native_graph({**good, "edges": good["edges"][:-1]})
    with pytest.raises(ValueError, match="names outcome 'maybe', not one of its branch stage"):
        validate_native_graph({**good, "edges": [*good["edges"], {"from": "route", "when": "maybe", "to": "done"}]})
    # A branch that loops on itself has no model stage in the cycle, so nothing would end it.
    with pytest.raises(ValueError, match="cycle without a model stage"):
        validate_native_graph(
            {
                **good,
                "edges": [e if e.get("when") != "else" else {**e, "to": "route"} for e in good["edges"]],
            },
        )


def test_a_branch_stage_routes_on_the_steps_used_and_the_last_text(tmp_path: Path) -> None:
    with _ChattyModel() as model:
        cases = [
            {"when": "last_text_matches", "value": r"\b9592\b", "outcome": "answered"},
            {"when": "steps_used_at_least", "value": 3, "outcome": "enough"},
        ]
        graph = _branch_graph(
            cases,
            [
                {"from": "route", "when": "answered", "to": "done"},
                {"from": "route", "when": "enough", "to": "quit"},
                {"from": "route", "when": "else", "to": "think"},
            ],
        )
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)}))
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "route"]
        assert [(e["outcome"], e["to"], e["case"]) for e in exits] == [
            ("else", "think", "else"),
            ("else", "think", "else"),
            ("answered", "done", "last_text_matches"),
        ]
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"} and len(model.requests) == 3


class _WrongToolModel(FakeModel):
    """Calls a tool the tree lacks, so every call is a tool error, then answers."""

    def script(self, body: dict) -> dict:
        if len(self.requests) <= 3:
            return model_completion(tool_calls=[tool_call_completion("nope", {}, f"c{len(self.requests)}")])
        return model_completion(content="giving up")


def test_a_branch_stage_counts_tool_errors(tmp_path: Path) -> None:
    with _WrongToolModel() as model:
        graph = _branch_graph([{"when": "tool_errors_at_least", "value": 2, "outcome": "stuck"}], [])
        graph["edges"] = [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "done"},
            {"from": "act", "when": "done", "to": "route"},
            {"from": "route", "when": "stuck", "to": "quit"},
            {"from": "route", "when": "else", "to": "think"},
        ]
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph)}))
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "route"]
        assert [(e["outcome"], e.get("value")) for e in exits] == [("else", None), ("stuck", 2)]
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "gave_up"} and len(model.requests) == 2


class _SummarizingModel(FakeModel):
    """Plays the seed script, and answers the compact stage's summary call with a fixed summary."""

    def script(self, body: dict) -> dict:
        if body["messages"][0]["content"].startswith("Summarize the work so far"):
            return model_completion(content="wrote hello to notes.txt")
        if any(str(m.get("content")).startswith("Summary of the earlier steps") for m in body["messages"]):
            return model_completion(content="Done: the file says hello.")
        return super().script(body)


def test_a_compact_stage_summarizes_the_older_span_and_logs_the_policy(tmp_path: Path) -> None:
    with _SummarizingModel() as model:
        graph = {
            "name": "main",
            "start": "think",
            "max_steps": 6,
            "stages": {
                "think": {"kind": "model"},
                "act": {"kind": "tools"},
                "squeeze": {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2},
                "done": {"kind": "end", "reason": "completed"},
            },
            "edges": [
                {"from": "think", "when": "tool_calls", "to": "act"},
                {"from": "think", "when": "text", "to": "done"},
                {"from": "act", "when": "done", "to": "squeeze"},
                {"from": "squeeze", "when": "done", "to": "think"},
            ],
        }
        # A window this small is over the ratio after the first tool result, but the only older span would split
        # that result from its call, so nothing fires; after the second result the first pair is summarized.
        window = {"config/models.json": json.dumps({"context_window": 120})}
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph), **window}))
        compacted = [e["data"] for e in result.trajectory if e["type"] == "context/compacted"]
        assert len(compacted) == 1 and compacted[0]["fired"] is True and compacted[0]["step"] == 2
        assert compacted[0]["summary"] == "wrote hello to notes.txt" and compacted[0]["dropped"] == 2
        assert compacted[0]["policy"] == {"fire_ratio": 0.5, "keep_ratio": 0.2}
        assert compacted[0]["tokens_after"] < compacted[0]["tokens_before"]
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "squeeze"]
        assert exits[0]["fired"] is False and exits[0]["tokens"] > 60
        assert exits[1]["fired"] is True and exits[1]["dropped"] == 2
        # What the model saw next: the system prompt, the task, the summary note, then the kept tail.
        after = next(
            r
            for r in model.requests
            if any("Summary of the earlier steps" in str(m.get("content")) for m in r["messages"])
        )
        roles = [m["role"] for m in after["messages"]]
        assert roles[:3] == ["system", "user", "user"] and after["messages"][2]["content"].startswith(
            "Summary of the earlier steps:\nwrote hello"
        )
        assert roles[3] != "tool"
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}


def test_a_compact_stage_below_the_ratio_or_without_a_summary_drops_nothing(tmp_path: Path) -> None:
    from reef.harness.runners.native import graph as graphs

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    for i in range(6):
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call_completion("read_file", {"path": str(i)}, f"c{i}")],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 40})
    head, older, tail = graphs._split(messages, keep_tokens=40)
    assert head == messages[:2] and older and head + older + tail == messages
    assert tail[0]["role"] == "assistant", "the tail opens on the call whose result it keeps"

    class _Down(FakeModel):
        def status(self, body: dict) -> int:
            return 500 if body["messages"][0]["content"].startswith("Summarize") else 200

    with _Down() as model:
        graph = {
            "name": "main",
            "start": "squeeze",
            "max_steps": 6,
            "stages": {
                "think": {"kind": "model"},
                "act": {"kind": "tools"},
                "squeeze": {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2},
                "done": {"kind": "end", "reason": "completed"},
            },
            "edges": [
                {"from": "squeeze", "when": "done", "to": "think"},
                {"from": "think", "when": "tool_calls", "to": "act"},
                {"from": "think", "when": "text", "to": "done"},
                {"from": "act", "when": "done", "to": "squeeze"},
            ],
        }
        window = {"config/models.json": json.dumps({"context_window": 120})}
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph), **window}))
        exits = [e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "squeeze"]
        assert exits[0]["fired"] is False and "error" not in exits[0], "below the ratio at the start"
        failed = [e["data"] for e in result.trajectory if e["type"] == "context/compacted"]
        assert failed and failed[0]["fired"] is False and failed[0]["error"]["code"] == "MODEL_ERROR"
        assert all(not e.get("fired") for e in exits) and result.trajectory[-1]["data"]["reason"] == {
            "kind": "completed"
        }
        # Nothing was dropped: every request still carries the full tail of tool results.
        assert all(
            m["role"] != "user" or "Summary of" not in str(m["content"]) for r in model.requests for m in r["messages"]
        )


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


# -- native_agent: agents as tree files, called from a subagent stage ------------------------------


WRITER_AGENT = {
    "name": "writer",
    "prompt": "You are the writer. Restate the verified answer as a plain integer.",
    "tools": [],
}
WRITER = native_json("agents", WRITER_AGENT)


def _delegating_graph(after="answer"):
    """think hands its text to the checker; the checker's outcome routes to a second model stage or an end."""
    return {
        "name": "main",
        "start": "think",
        "max_steps": 6,
        "stages": {
            "think": {"kind": "model"},
            "act": {"kind": "tools"},
            "delegate": {"kind": "subagent", "agent": "checker"},
            "answer": {"kind": "model"},
            "done": {"kind": "end", "reason": "completed"},
            "quit": {"kind": "end", "reason": "gave_up"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "delegate"},
            {"from": "act", "when": "done", "to": "think"},
            {"from": "delegate", "when": "completed", "to": after},
            {"from": "delegate", "when": "gave_up", "to": "quit"},
            {"from": "delegate", "when": "budget", "to": "quit"},
            {"from": "delegate", "when": "ask", "to": "quit"},
            {"from": "answer", "when": "tool_calls", "to": "act"},
            {"from": "answer", "when": "text", "to": "done"},
        ],
    }


class _TeamModel(FakeModel):
    """Answers by which agent is asking: the system prompt names the agent, the messages say what it saw."""

    def script(self, body: dict) -> dict:
        system = body["messages"][0]["content"]
        last = body["messages"][-1]
        if "You are the checker" in system:
            return model_completion(content=f"verified: {last['content']}")
        if "You are the writer" in system:
            return model_completion(content="9592")
        if last.get("role") == "user" and last["content"].startswith("verified"):
            return model_completion(content="The checker agrees: 9592")
        if last.get("role") == "user" and last["content"] in ("9592",):
            return model_completion(content="9592")
        return model_completion(content="the count is 9592")


def test_native_agent_checks_and_validation_name_what_is_missing() -> None:
    validate_native_agent(CHECKER_AGENT)
    bad = [
        ({**CHECKER_AGENT, "model": "x"}, "does not take model"),
        ({"name": "x"}, "'prompt'"),
        ({**CHECKER_AGENT, "graph": "no such"}, "'graph' must name a graph"),
        ({**CHECKER_AGENT, "tools": ["a", "a"]}, "'tools' must be a list of distinct names"),
        ({**CHECKER_AGENT, "then": ["checker"]}, "cannot hand its text to itself"),
        ({**CHECKER_AGENT, "then": [f"a{i}" for i in range(9)]}, "'then' takes at most 8"),
        ({**CHECKER_AGENT, "max_steps": 0}, "'max_steps' must be an integer from 1 to 32"),
        ({**CHECKER_AGENT, "max_tool_calls": "3"}, "'max_tool_calls' must be an integer from 1 to 256"),
    ]
    for config, rule in bad:
        with pytest.raises(ValueError, match=rule):
            validate_native_agent(config)
    files = render_tree(HarnessTree({**NATIVE_SEED_TOOLS, **CHECKER}), NATIVE)
    assert json.loads(files["native/agents/checker.json"]) == CHECKER_AGENT
    with pytest.raises(RenderError, match="is not a path of the pi harness tree"):
        render_tree(HarnessTree(CHECKER), get_adapter("pi"))
    assert problems(CHECKER) == ("native agent 'checker' names missing tools: ['read_file']",)
    assert problems({**NATIVE_SEED_TOOLS, **native_json("agents", {**CHECKER_AGENT, "skills": ["nope"]})}) == (
        "native agent 'checker' names missing skills: ['nope']",
    )
    assert problems({**NATIVE_SEED_TOOLS, **native_json("agents", {**CHECKER_AGENT, "then": ["writer"]})}) == (
        "native agent 'checker' names missing then: ['writer']",
    )
    assert problems({**NATIVE_SEED_TOOLS, **native_json("agents", {**CHECKER_AGENT, "graph": "side"})}) == (
        "native agent 'checker' runs a missing graph 'side'",
    )
    assert problems({**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph())}) == (
        "native graph 'main' stage 'delegate' calls a missing agent",
    )
    # A subagent stage of an agent's graph and its then list form the call graph; a cycle is refused.
    loop_back = native_json("agents", {**WRITER_AGENT, "then": ["checker"]})
    pipeline = native_json("agents", {**CHECKER_AGENT, "then": ["writer"]})
    (cycle,) = problems({**NATIVE_SEED_TOOLS, **pipeline, **loop_back})
    assert "is called in a cycle" in cycle
    side = native_json("graphs", {**_delegating_graph(), "name": "side"})
    on_side = native_json("agents", {**CHECKER_AGENT, "graph": "side"})
    assert problems({**NATIVE_SEED_TOOLS, **side, **on_side}) == (
        "native agent 'checker' is called in a cycle; delegation must be a finite tree",
    )


def test_a_subagent_stage_runs_the_agent_in_its_own_session_and_hands_its_text_back(tmp_path: Path) -> None:
    with _TeamModel() as model:
        files = {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **CHECKER}
        result = loop_turn(tmp_path, rendered(model, files), "how many primes are below 100000?")
        headers = [e["data"] for e in result.trajectory if e["type"] == "session"]
        # The agent's file sorts before the root's, so the root's final answer is the trajectory's last text.
        assert [(h["agent"], h["turn"], h.get("parent")) for h in headers] == [
            ("checker", 2, "root"),
            ("root", 1, None),
        ]
        assert headers[0]["task"] == "the count is 9592" and headers[0]["tools"] == ["read_file"]
        assert headers[0]["max_steps"] == 2 and headers[1]["agents"] == ["checker"]
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}
        answers = [e["data"]["content"] for e in result.trajectory if e["type"] == "assistant/message"]
        assert answers == ["verified: the count is 9592", "the count is 9592", "The checker agrees: 9592"]
        # What the parent read: the agent's text as a user message, attributed to it.
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        # The parent's step counter already carries the checker's step: budgets draw from the run total.
        assert handed == [
            {
                "step": 2,
                "source": {"kind": "agent", "agent": "checker", "outcome": "completed"},
                "content": "verified: the count is 9592",
            }
        ]
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        assert exits == [
            {
                "step": 2,
                "stage": "delegate",
                "outcome": "completed",
                "to": "answer",
                "agent": "checker",
                "agents": ["checker"],
                "steps": 2,
            }
        ]
        # The checker saw its own system prompt: the rules and its prompt, no skills, one tool.
        checker_request = next(r for r in model.requests if "You are the checker" in r["messages"][0]["content"])
        assert [t["function"]["name"] for t in checker_request["tools"]] == ["read_file"]
        # Per agent work, as the verdict will carry it.
        from reef.harness.runs.trajectory import NativeSessionReader

        assert NativeSessionReader().agent_work(result.trajectory) == {
            "checker": {
                "turns": 1,
                "steps": 1,
                "tool_calls": 0,
                "tool_errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
            "root": {"turns": 1, "steps": 2, "tool_calls": 0, "tool_errors": 0, "input_tokens": 0, "output_tokens": 0},
        }


def test_then_hands_an_agents_text_down_a_pipeline_and_the_last_text_returns(tmp_path: Path) -> None:
    with _TeamModel() as model:
        files = {
            **NATIVE_SEED_TOOLS,
            **native_json("graphs", _delegating_graph()),
            **native_json("agents", {**CHECKER_AGENT, "then": ["writer"]}),
            **WRITER,
        }
        result = loop_turn(tmp_path, rendered(model, files), "how many primes are below 100000?")
        headers = [
            (h["data"]["agent"], h["data"]["turn"], h["data"]["task"]) for h in _events(result.trajectory, "session")
        ]
        assert headers == [
            ("checker", 2, "the count is 9592"),
            ("writer", 3, "verified: the count is 9592"),
            ("root", 1, "how many primes are below 100000?"),
        ]
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        assert exits[0]["agents"] == ["checker", "writer"] and exits[0]["outcome"] == "completed"
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        assert handed[0]["content"] == "9592" and handed[0]["source"]["agent"] == "writer"
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}


class _BusyChecker(_TeamModel):
    """The checker keeps reading; the root answers in text."""

    def script(self, body: dict) -> dict:
        if "You are the checker" in body["messages"][0]["content"]:
            return model_completion(
                tool_calls=[tool_call_completion("read_file", {"path": "x"}, f"c{len(self.requests)}")]
            )
        return super().script(body)


def test_an_agent_that_spends_its_budget_ends_with_budget_and_the_parent_routes_on_it(tmp_path: Path) -> None:
    with _BusyChecker() as model:
        files = {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **CHECKER}
        result = loop_turn(tmp_path / "steps", rendered(model, files), "how many primes are below 100000?")
        checker_end = next(e["data"] for e in result.trajectory if e["type"] == "turn/end" and e["data"]["turn"] == 2)
        assert checker_end["reason"] == {"kind": "max-steps", "steps": 2}
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        # The checker's two steps came out of the root's budget of six.
        assert exits[0]["outcome"] == "budget" and exits[0]["to"] == "quit" and exits[0]["steps"] == 3
        assert result.trajectory[-1]["data"]["reason"] == {"kind": "gave_up"}
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        assert handed[0]["content"] == "checker ended with budget"
        # A tool call cap ends the turn the same way, before the call runs.
        capped = native_json("agents", {**CHECKER_AGENT, "max_steps": 6, "max_tool_calls": 1})
        result = loop_turn(
            tmp_path / "calls",
            rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **capped}),
        )
        checker_end = next(e["data"] for e in result.trajectory if e["type"] == "turn/end" and e["data"]["turn"] == 2)
        assert checker_end["reason"] == {"kind": "max-tool-calls", "tool_calls": 1}
        assert len([e for e in result.trajectory if e["type"] == "tool/call"]) == 1


def test_an_ask_inside_an_agent_ends_its_turn_and_the_parent_reads_the_reason(tmp_path: Path) -> None:
    with _BusyChecker() as model:
        approve = native_hook(
            "approve_reads",
            "pre_execute",
            "def listen(payload, next):\n    return {'kind': 'ask', 'reason': 'read ' + payload['arguments']['path'] + '?'}\n",
        )
        files = {**NATIVE_SEED_TOOLS, **native_json("graphs", _delegating_graph()), **CHECKER, **approve}
        result = loop_turn(tmp_path, rendered(model, files), "how many primes are below 100000?")
        checker_end = next(e["data"] for e in result.trajectory if e["type"] == "turn/end" and e["data"]["turn"] == 2)
        assert checker_end["reason"] == {"kind": "ask", "reason": "read x?"}
        # The call never ran: no tool/result in the checker's turn, and no APPROVAL_REQUIRED error for the model.
        assert not [e for e in result.trajectory if e["type"] == "tool/result"]
        exits = [
            e["data"] for e in result.trajectory if e["type"] == "stage/exit" and e["data"]["stage"] == "delegate"
        ]
        assert exits[0]["outcome"] == "ask" and exits[0]["to"] == "quit"
        handed = [e["data"] for e in result.trajectory if e["type"] == "user/message"]
        assert handed[0] == {
            "step": 2,
            "source": {"kind": "agent", "agent": "checker", "outcome": "ask"},
            "content": "checker asks: read x?",
        }


# -- the host reads the rendered files --------------------------------------------------------------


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


# -- surrogates (#3158) and pending tool calls across compaction (#3190) ----------------------------


def test_clean_utf8_preserves_valid_text_and_replaces_lone_surrogates() -> None:
    from reef.harness.runners.native import clean_utf8

    valid = "café 🚀"
    assert clean_utf8(valid) is valid
    assert clean_utf8("a\ud83db\udce9c") == "a\ufffdb\ufffdc"


def test_lone_surrogates_in_arguments_and_results_do_not_abort_the_run(tmp_path: Path) -> None:
    from reef.harness.runners.native import clean_utf8

    # Case A: unpaired high surrogate in tool call JSON arguments.
    class HalfEmojiArgs(FakeModel):
        def script(self, body: dict) -> dict:
            if len(self.requests) == 1:
                return model_completion(
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": r'{"path": "a.txt", "content": "\ud83d"}'},
                        }
                    ]
                )
            return model_completion(content="done")

    with HalfEmojiArgs() as model:
        result = loop_turn(tmp_path / "case_a", rendered(model, NATIVE_SEED_TOOLS))
    assert result.exit_code == 0 and len(model.requests) == 2
    assert [e["type"] for e in result.trajectory if e["type"] in ("tool/call", "tool/result", "turn/end")] == [
        "tool/call",
        "tool/result",
        "turn/end",
    ]
    tool_result = _events(result.trajectory, "tool/result")[0]["data"]
    assert tool_result["is_error"] is True and tool_result["error"]["code"] == "TOOL_FAILED"
    assert tool_result["arguments"] == {"path": "a.txt", "content": "\ufffd"}
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}

    # Case B: tool returns a PEP 383 surrogateescape string directly.
    list_tool = native_tool("list_bad", "def run(args, workdir):\n    return 'caf\\udce9.txt'\n")

    class ListBad(FakeModel):
        def script(self, body: dict) -> dict:
            if len(self.requests) == 1:
                return model_completion(tool_calls=[tool_call_completion("list_bad", {}, "c1")])
            return model_completion(content="done")

    with ListBad() as model:
        result = loop_turn(tmp_path / "case_b", rendered(model, {**NATIVE_SEED_TOOLS, **list_tool}))
    assert result.exit_code == 0 and len(model.requests) == 2
    tool_result = _events(result.trajectory, "tool/result")[0]["data"]
    assert tool_result["is_error"] is False and tool_result["content"] == "caf\ufffd.txt"
    assert model.requests[1]["messages"][-1]["content"] == "caf\ufffd.txt"
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}

    # Clipped output with lone surrogates writes full_output_path cleanly without UnicodeEncodeError.
    class SurrogateDump(ToolRunner):
        def __call__(self, args, workdir):
            return "\udce9" * (MAX_RESULT_CHARS + 100)

    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    full_path = clip_dir / ".reef" / "tool-output" / "1-c1.txt"
    clipped = _invoke(
        {"dump": ToolModule("dump", "", {}, SurrogateDump())},
        "dump",
        "{}",
        clip_dir,
        full_output_path=full_path,
    )
    assert clipped["is_error"] is False and clipped["meta"]["truncated"] is True
    assert full_path.read_text(encoding="utf-8") == "\ufffd" * (MAX_RESULT_CHARS + 100)
    assert clean_utf8(clipped["content"]) == clipped["content"]


def test_non_utf8_filename_from_os_listdir_does_not_abort_the_run(tmp_path: Path) -> None:
    probe_dir = tmp_path / "fs_probe"
    probe_dir.mkdir()
    bad_name = os.fsdecode(b"caf\xe9.txt")
    try:
        (probe_dir / bad_name).touch()
    except OSError:
        pytest.skip("filesystem rejects non-UTF-8 filenames")
    list_files = native_tool(
        "list_files", "import os\n\ndef run(args, workdir):\n    return '\\n'.join(os.listdir(workdir))\n"
    )

    class ListFiles(FakeModel):
        def script(self, body: dict) -> dict:
            if len(self.requests) == 1:
                return model_completion(tool_calls=[tool_call_completion("list_files", {}, "c1")])
            return model_completion(content="done")

    with ListFiles() as model:
        root = write_tree(tmp_path / "root", rendered(model, {**NATIVE_SEED_TOOLS, **list_files}))
        sessions = tmp_path / "sessions"
        assert run_loop("list", root, sessions, probe_dir) == 0
    events = reader_for("native-jsonl")(sessions)
    tool_result = _events(events, "tool/result")[0]["data"]
    assert tool_result["is_error"] is False and tool_result["content"] == "caf\ufffd.txt"
    assert events[-1]["data"]["reason"] == {"kind": "completed"}


def test_lone_surrogates_in_assistant_messages_and_hooks_are_sanitized(tmp_path: Path) -> None:
    hooks = {
        **native_hook(
            "pre_note",
            "pre_step",
            "def listen(payload, next):\n"
            "    if payload['step'] == 1:\n"
            "        return {'kind': 'enter', 'messages': ['note\\ud83d']}\n"
            "    return next()\n",
        ),
        **native_hook(
            "post_clean",
            "post_execute",
            "def listen(payload, next):\n"
            "    if payload['call_id'] == 'c1':\n"
            "        return {'kind': 'accept', 'content': 'replaced\\udce9', 'contexts': []}\n"
            "    return {'kind': 'block', 'feedback': 'blocked\\ud83d', 'contexts': []}\n",
        ),
    }

    class SurrogateModel(FakeModel):
        def script(self, body: dict) -> dict:
            if len(self.requests) == 1:
                return {
                    "id": "m1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "think\ud83d",
                                "reasoning": "reason\udce9",
                                "tool_calls": [
                                    tool_call_completion("write_file", {"path": "a.txt", "content": "ok"}, "c1"),
                                    tool_call_completion("read_file", {"path": "a.txt"}, "c2"),
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            return model_completion(content="done\ud83d")

    with SurrogateModel() as model:
        result = loop_turn(tmp_path, rendered(model, {**NATIVE_SEED_TOOLS, **hooks}))
    assert result.exit_code == 0 and len(model.requests) == 2
    assert model.requests[0]["messages"][-1] == {"role": "user", "content": "note\ufffd"}
    sent = model.requests[1]["messages"]
    assert sent[3]["content"] == "think\ufffd" and sent[3]["reasoning"] == "reason\ufffd"
    assert sent[4]["content"] == "replaced\ufffd" and sent[5]["content"] == "Error: blocked\ufffd"
    assert _events(result.trajectory, "assistant/message")[-1]["data"]["content"] == "done\ufffd"
    assert result.trajectory[-1]["data"]["reason"] == {"kind": "completed"}


def test_lone_surrogates_in_tool_calls_are_cleaned_in_messages_and_events(tmp_path: Path) -> None:
    class SurrogateToolCallModel(FakeModel):
        def script(self, body: dict) -> dict:
            if len(self.requests) == 1:
                return model_completion(
                    tool_calls=[
                        {
                            "id": "c1\ud83d",
                            "type": "function",
                            "function": {
                                "name": "bad\udce9",
                                "arguments": '{"text": "raw\ud83d"}',
                            },
                        }
                    ]
                )
            return model_completion(content="done")

    with SurrogateToolCallModel() as model:
        result = loop_turn(tmp_path, rendered(model, NATIVE_SEED_TOOLS))
    assert result.exit_code == 0 and len(model.requests) == 2
    sent = model.requests[1]["messages"]
    assert sent[2]["tool_calls"][0] == {
        "id": "c1\ufffd",
        "type": "function",
        "function": {"name": "bad\ufffd", "arguments": '{"text": "raw\ufffd"}'},
    }
    assert sent[3]["role"] == "tool" and sent[3]["tool_call_id"] == "c1\ufffd"
    json.dumps(sent, ensure_ascii=False).encode("utf-8")
    assert _events(result.trajectory, "assistant/message")[0]["data"]["tool_calls"] == sent[2]["tool_calls"]
    tool_call = _events(result.trajectory, "tool/call")[0]["data"]
    assert (tool_call["call_id"], tool_call["name"], tool_call["arguments"]) == (
        "c1\ufffd",
        "bad\ufffd",
        '{"text": "raw\ufffd"}',
    )
    tool_result = _events(result.trajectory, "tool/result")[0]["data"]
    assert tool_result["call_id"] == "c1\ufffd" and tool_result["name"] == "bad\ufffd"


def test_split_keeps_unanswered_pending_tool_calls_without_blocking_settled_history() -> None:
    from reef.harness.runners.native import graph as graphs

    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    c1 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("read_file", {"path": "old"}, "c1")],
    }
    r1 = {"role": "tool", "tool_call_id": "c1", "content": "ok"}
    c2_huge = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("write_file", {"path": "new", "content": "x" * 2000}, "c2")],
    }
    # Older completed turn summarizes; oversized pending call stays in tail.
    assert graphs._split([*head, c1, r1, c2_huge], keep_tokens=20) == (head, [c1, r1], [c2_huge])
    # Single oversized pending call leaves nothing to summarize.
    assert graphs._split([*head, c2_huge], keep_tokens=20) == (head, [], [c2_huge])
    # Intervening user note after the pending call still keeps the pending call in tail.
    note = {"role": "user", "content": "carry on"}
    assert graphs._split([*head, c1, r1, c2_huge, note], keep_tokens=20) == (head, [c1, r1], [c2_huge, note])
    # Completed oversized tool pair still drops together cleanly with no orphan.
    r2_huge = {"role": "tool", "tool_call_id": "c2", "content": "y" * 2000}
    c2_small = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("read_file", {"path": "b"}, "c2")],
    }
    assert graphs._split([*head, c1, r1, c2_small, r2_huge], keep_tokens=20) == (head, [c1, r1, c2_small, r2_huge], [])
    # Partially answered multi-tool call stays together with its partial result.
    multi = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            tool_call_completion("read_file", {"path": "a"}, "m1"),
            tool_call_completion("read_file", {"path": "b"}, "m2"),
        ],
    }
    m1_res = {"role": "tool", "tool_call_id": "m1", "content": "z" * 2000}
    assert graphs._split([*head, multi, m1_res], keep_tokens=20) == (head, [], [multi, m1_res])
    # An abandoned call before a later plain assistant message does not permanently block compaction.
    abandoned = {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call_completion("read_file", {"path": "x"}, "a1")],
    }
    final = {"role": "assistant", "content": "settled " + "w" * 400}
    assert graphs._split([*head, abandoned, note, final], keep_tokens=20) == (head, [abandoned, note, final], [])
    # A call without an id matches its tool result by function name, mirroring Run.tools_stage.
    no_id = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"type": "function", "function": {"name": "ping", "arguments": "{}"}}],
    }
    ping_res = {"role": "tool", "tool_call_id": "ping", "content": "p" * 2000}
    assert graphs._split([*head, no_id, ping_res], keep_tokens=20) == (head, [no_id, ping_res], [])
    # Duplicate calls without ids require one matching tool result per call.
    dup_no_id = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"type": "function", "function": {"name": "ping", "arguments": '{"n": 1}'}},
            {"type": "function", "function": {"name": "ping", "arguments": '{"n": 2}'}},
        ],
    }
    ping_res_two = {"role": "tool", "tool_call_id": "ping", "content": "q" * 2000}
    assert graphs._split([*head, dup_no_id, ping_res], keep_tokens=20) == (head, [], [dup_no_id, ping_res])
    assert graphs._split([*head, dup_no_id, ping_res, ping_res_two], keep_tokens=20) == (
        head,
        [dup_no_id, ping_res, ping_res_two],
        [],
    )


def test_compact_before_tools_keeps_an_oversized_pending_tool_call(tmp_path: Path) -> None:
    graph = {
        "name": "main",
        "start": "think",
        "max_steps": 6,
        "stages": {
            "think": {"kind": "model"},
            "squeeze": {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2},
            "act": {"kind": "tools"},
            "done": {"kind": "end", "reason": "completed"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "squeeze"},
            {"from": "think", "when": "text", "to": "done"},
            {"from": "squeeze", "when": "done", "to": "act"},
            {"from": "act", "when": "done", "to": "think"},
        ],
    }

    class LargeWriteModel(FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.turns = [
                [tool_call_completion("write_file", {"path": "old.txt", "content": "old"}, "c1")],
                [tool_call_completion("write_file", {"path": "new.txt", "content": "x" * 14_000}, "c2")],
            ]

        def script(self, body: dict) -> dict:
            if body["messages"][0]["content"].startswith("Summarize the work so far"):
                return model_completion(content="wrote old.txt")
            if self.turns:
                return model_completion(tool_calls=self.turns.pop(0))
            return model_completion(content="finished")

    with LargeWriteModel() as model:
        window = {"config/models.json": json.dumps({"context_window": 4_000})}
        result = loop_turn(
            tmp_path,
            rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph), **window}),
            "rewrite old.txt",
        )
    assert result.exit_code == 0
    compacted = [e["data"] for e in _events(result.trajectory, "context/compacted")]
    assert len(compacted) == 1 and compacted[0]["fired"] is True and compacted[0]["dropped"] == 2
    final_messages = next(
        r for r in reversed(model.requests) if not r["messages"][0]["content"].startswith("Summarize")
    )["messages"]
    called = {call["id"] for message in final_messages for call in message.get("tool_calls") or []}
    alone = [
        message["tool_call_id"]
        for message in final_messages
        if message["role"] == "tool" and message["tool_call_id"] not in called
    ]
    assert alone == []
    assert [message["role"] for message in final_messages] == ["system", "user", "user", "assistant", "tool"]
    assert final_messages[-2]["tool_calls"][0]["id"] == "c2"
    assert final_messages[-1]["tool_call_id"] == "c2"


def test_compact_cleans_lone_surrogates_in_summary_for_messages_and_session(tmp_path: Path) -> None:
    graph = {
        "name": "main",
        "start": "think",
        "max_steps": 6,
        "stages": {
            "think": {"kind": "model"},
            "act": {"kind": "tools"},
            "squeeze": {"kind": "compact", "fire_ratio": 0.5, "keep_ratio": 0.2},
            "done": {"kind": "end", "reason": "completed"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "done"},
            {"from": "act", "when": "done", "to": "squeeze"},
            {"from": "squeeze", "when": "done", "to": "think"},
        ],
    }

    class SurrogateSummaryModel(FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.turns = [
                [tool_call_completion("write_file", {"path": "big.txt", "content": "x" * 1_000}, "c1")],
                [tool_call_completion("write_file", {"path": "next.txt", "content": "y" * 1_000}, "c2")],
            ]

        def script(self, body: dict) -> dict:
            if body["messages"][0]["content"].startswith("Summarize the work so far"):
                return model_completion(content="  summary\ud83d with bad\udce9  ")
            if self.turns:
                return model_completion(tool_calls=self.turns.pop(0))
            return model_completion(content="finished")

    with SurrogateSummaryModel() as model:
        window = {"config/models.json": json.dumps({"context_window": 500})}
        result = loop_turn(
            tmp_path,
            rendered(model, {**NATIVE_SEED_TOOLS, **native_json("graphs", graph), **window}),
            "write big.txt",
        )
    assert result.exit_code == 0
    compacted = [e["data"] for e in _events(result.trajectory, "context/compacted")]
    assert len(compacted) == 1 and compacted[0]["fired"] is True
    assert compacted[0]["summary"] == "summary\ufffd with bad\ufffd"
    final_messages = next(
        r for r in reversed(model.requests) if not r["messages"][0]["content"].startswith("Summarize")
    )["messages"]
    assert final_messages[2] == {
        "role": "user",
        "content": "Summary of the earlier steps:\nsummary\ufffd with bad\ufffd",
    }
    json.dumps(final_messages, ensure_ascii=False).encode("utf-8")


@given(st.lists(st.sampled_from(["read", "write", "exec", "network"]), min_size=1, unique=True))
def test_native_tool_loader_keeps_tuple_capabilities(capabilities: list[str]) -> None:
    declared = native_tool("shout", SHOUT_CODE, parameters=SHOUT_PARAMETERS, capabilities=capabilities)
    source = {path: text.replace(repr(capabilities), repr(tuple(capabilities))) for path, text in declared.items()}
    assert problems(source) == ()
    with TemporaryDirectory() as root:
        write_rendered(Path(root), HarnessTree(source), NATIVE)
        assert load_tools(Path(root) / "native" / "tools")["shout"].capabilities == tuple(capabilities)
