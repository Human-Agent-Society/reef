"""Which replies the round script of the SAO recipe takes: the same as Reef's training trains.

The script runs without Reef, so ``recipe/src/replies.py`` holds the rule again. These tests give both the same call
records: buffered replies, replies that an engine of Reef streamed, and streams that Reef relayed, of each API.
"""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
from tests.support.example_entrypoints import load_harness
from tests.support.records import inference

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.atif_calls import ABNORMAL_FINISH_REASONS, response_finish_reason
from reef.core.trajectory.rendering import trained_turns

SAO = Path(__file__).resolve().parents[3] / "recipes" / "sao"


def load_file(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"sao_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replies = load_file(SAO / "recipe" / "src" / "replies.py")


def chat(reason: str | None, **fields: object) -> dict:
    message = {"role": "assistant", "content": "It is 4."}
    return {"choices": [{"index": 0, "message": message, "finish_reason": reason, **fields}]}


def message(reason: str) -> dict:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "It is 4."}],
        "stop_reason": reason,
    }


def answer(status: str, reason: str | None = None) -> dict:
    item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "It is 4."}]}
    details = None if reason is None else {"reason": reason}
    return {"object": "response", "status": status, "incomplete_details": details, "output": [item]}


def relayed(*events: dict, complete: bool = True, binary: bool = False) -> dict:
    """The record of a stream that Reef relayed without reading it."""
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    held = {"body_base64": base64.b64encode(body.encode()).decode()} if binary else {"body": body}
    return {"stream": True, "status": 200, "headers": {}, "complete": complete, **held}


def chat_events(reason: str | None) -> tuple[dict, ...]:
    text = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "It is 4."}, "finish_reason": None}]}
    return text, {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def message_events(reason: str) -> tuple[dict, ...]:
    return (
        {"type": "message_start", "message": {"type": "message", "role": "assistant", "content": []}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "It is 4."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": reason}},
        {"type": "message_stop"},
    )


CASES = {
    "chat stop": (chat("stop"), True),
    "chat sglang eos token id": (chat("stop", meta_info={"finish_reason": {"type": "stop", "matched": 151645}}), True),
    "chat sglang stop string": (
        chat("stop", meta_info={"finish_reason": {"type": "stop", "matched": "\nObservation:"}}),
        False,
    ),
    "chat vllm eos none": (chat("stop", meta_info={"finish_reason": "stop", "stop_reason": None}), True),
    "chat vllm stop token id": (chat("stop", meta_info={"finish_reason": "stop", "stop_reason": 151645}), True),
    "chat vllm meta stop string": (
        chat("stop", meta_info={"finish_reason": "stop", "stop_reason": "\nObservation:"}),
        False,
    ),
    "chat vllm direct stop string": (chat("stop", stop_reason="\nObservation:"), False),
    "chat tool calls": (chat("tool_calls"), True),
    "chat tool calls with matched stop": (
        chat("tool_calls", meta_info={"finish_reason": {"type": "stop", "matched": "END"}}),
        False,
    ),
    "chat tool calls with direct stop string": (chat("tool_calls", stop_reason="\nObservation:"), False),
    "chat tool calls with eos token id": (
        chat("tool_calls", meta_info={"finish_reason": {"type": "stop", "matched": 151645}}),
        True,
    ),
    "chat without a reason": (chat(None), True),
    "chat length": (chat("length"), False),
    "chat filter": (chat("content_filter"), False),
    "chat abort": (chat("stop", meta_info={"finish_reason": {"type": "abort"}}), False),
    "chat abort with stop reason": (
        chat("stop", meta_info={"finish_reason": {"type": "abort", "matched": "END"}}, stop_reason="END"),
        False,
    ),
    "message end": (message("end_turn"), True),
    "message stop sequence": (message("stop_sequence"), False),
    "message tool use with stop sequence": ({**message("tool_use"), "stop_sequence": "\nObservation:"}, False),
    "message tool use": ({**message("tool_use"), "stop_sequence": None}, True),
    "message limit": (message("max_tokens"), False),
    "message limit with stop sequence": ({**message("max_tokens"), "stop_sequence": "\nObservation:"}, False),
    "message window": (message("model_context_window_exceeded"), False),
    "message refusal": (message("refusal"), False),
    "message abort": ({**message("end_turn"), "meta_info": {"finish_reason": "abort"}}, False),
    "response completed": (answer("completed"), True),
    "response limit": (answer("incomplete", "max_output_tokens"), False),
    "response failed": (answer("failed"), False),
}


def reef_trains(response: dict) -> bool:
    record = inference("i1", scenario="s", messages=[{"role": "user", "content": "2 + 2?"}], response=response)
    try:
        trained_turns(make_trajectory([record]).trajectory)
    except ValueError:
        return False
    return True


@pytest.mark.property
@pytest.mark.parametrize(("response", "trains"), CASES.values(), ids=CASES.keys())
def test_the_script_takes_a_reply_exactly_when_reef_trains_it(response: dict, trains: bool) -> None:
    assert reef_trains(response) == trains
    assert replies.ended_normally(response) == trains


@pytest.mark.property
@pytest.mark.parametrize(
    ("events", "trains"),
    [
        (chat_events("stop"), True),
        (chat_events("length"), False),
        (message_events("end_turn"), True),
        (message_events("stop_sequence"), False),
        (message_events("max_tokens"), False),
        (({"type": "response.completed", "response": answer("completed")},), True),
        (({"type": "response.incomplete", "response": answer("incomplete", "max_output_tokens")},), False),
    ],
)
def test_text_and_binary_relays_agree_on_trainable_replies(events, trains) -> None:
    for binary in (False, True):
        response = relayed(*events, binary=binary)
        assert replies.ended_normally(response) == reef_trains(response) == trains


@pytest.mark.property
def test_unfinished_delivery_never_trains_even_with_a_normal_stop() -> None:
    assert not replies.ended_normally(None)
    for reason in ("stop", "length"):
        for complete in (False, True):
            response = {**chat(reason), "stream_delivery": {"complete": complete}}
            assert replies.ended_normally(response) == reef_trains(response) == (complete and reason == "stop")
    for reason in (None, "stop", "length"):
        response = relayed(*chat_events(reason), complete=False)
        assert not replies.ended_normally(response) and not reef_trains(response)


@pytest.mark.property
def test_anthropic_stop_sequence_does_not_override_max_tokens() -> None:
    for stop in ("", "END", "\nObservation:", "✓"):
        reply = {**message("max_tokens"), "stop_sequence": stop}
        assert replies.finish_reason(reply) == response_finish_reason(reply) == "max_tokens"
        assert not replies.ended_normally(reply)
        assert not reef_trains(reply)


@pytest.mark.property
def test_the_finish_reasons_are_those_of_reef(monkeypatch: pytest.MonkeyPatch) -> None:
    assert replies.ABNORMAL_FINISH_REASONS == ABNORMAL_FINISH_REASONS
    # The drivers call chat completions, so their harnesses name the reasons that this API has.
    finish = load_file(SAO / "examples" / "imo_answerbench" / "harness" / "finish.py")
    _, report = load_harness(monkeypatch, "ceobench")
    assert finish.UNTRAINED_FINISH_REASONS == report.UNTRAINED_FINISH_REASONS < ABNORMAL_FINISH_REASONS
