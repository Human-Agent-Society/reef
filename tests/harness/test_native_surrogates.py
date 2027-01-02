"""The native harness cleans text that is not valid UTF-8 before it stores or sends it."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from reef.harness.runners.native import (
    MAX_RESULT_CHARS,
    _invoke,
    run_loop,
)
from reef.harness.runners.native.loader import ToolModule, ToolRunner
from reef.harness.runners.native.text import clean_utf8
from reef.harness.runs.trajectory import reader_for
from tests.support.harness_render import (
    NATIVE_SEED_TOOLS,
    native_hook,
    native_json,
    native_tool,
)
from tests.support.native_harness import (
    FakeModel,
    model_completion,
    tool_call_completion,
)
from tests.support.native_harness_runs import _events, loop_turn, rendered, write_tree

# -- surrogates (#3158) and pending tool calls across compaction (#3190) ----------------------------


def test_clean_utf8_preserves_valid_text_and_replaces_lone_surrogates() -> None:
    valid = "café 🚀"
    assert clean_utf8(valid) is valid
    assert clean_utf8("a\ud83db\udce9c") == "a\ufffdb\ufffdc"


def test_lone_surrogates_in_arguments_and_results_do_not_abort_the_run(tmp_path: Path) -> None:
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
