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

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.atif_calls import ABNORMAL_FINISH_REASONS, response_finish_reason
from reef.core.trajectory.rendering import trained_turns
from tests.support.example_entrypoints import load_harness
from tests.support.records import inference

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
    "chat without a reason": (chat(None), True),
    "chat length": (chat("length"), False),
    "chat filter": (chat("content_filter"), False),
    "chat abort": (chat("stop", meta_info={"finish_reason": {"type": "abort"}}), False),
    "chat abort with stop reason": (
        chat("stop", meta_info={"finish_reason": {"type": "abort", "matched": "END"}}, stop_reason="END"),
        False,
    ),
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
def test_the_recipe_recognizes_provider_failures_and_response_statuses(response: dict, trains: bool) -> None:
    assert reef_trains(response) == trains
    assert replies.ended_normally(response) == trains
    restored = json.loads(json.dumps(response))
    for complete in (False, True):
        delivered = {**restored, "stream_delivery": {"complete": complete}}
        assert replies.ended_normally(delivered) == reef_trains(delivered) == (trains and complete)


@pytest.mark.property
def test_a_matched_stop_string_alone_disqualifies_a_normal_chat_completion() -> None:
    from itertools import product

    for reason, matched in product(("stop", "tool_calls"), (None, "", 151645, "END", "\nObservation:")):
        expected = matched in (None, "", 151645)
        # Equivalent direct, vLLM and SGLang encodings must agree, including parsed tool calls.
        for response in (
            chat(reason, stop_reason=matched),
            chat(reason, meta_info={"finish_reason": "stop", "stop_reason": matched}),
            chat(reason, meta_info={"finish_reason": {"type": "stop", "matched": matched}}),
        ):
            assert replies.ended_normally(response) == reef_trains(response) == expected, response


@pytest.mark.property
def test_message_stop_sequences_do_not_make_abnormal_endings_trainable() -> None:
    for reason in ("end_turn", "tool_use", "stop_sequence", "max_tokens", "model_context_window_exceeded", "refusal"):
        for stop in (None, "", "END", "\nObservation:"):
            response = {**message(reason), "stop_sequence": stop}
            expected = reason in ("end_turn", "tool_use") and not stop
            assert replies.ended_normally(response) == reef_trains(response) == expected, response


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

    # Compare the actual driver and reporting decisions with the trajectory Reef builds.
    for reason in ("stop", "tool_calls", "length", "abort", "content_filter", "error"):
        response = chat(reason)
        expected = reason in ("stop", "tool_calls")
        assert finish.reply_trains(response) == replies.ended_normally(response) == reef_trains(response) == expected
        observed = report.turn_finish_reason({"response": response})
        assert observed == reason
        for decision in (None, "next_week"):
            for budget in (0, 9, 10, 11):
                turn = {"finish_reason": observed, "decision": decision, "tokens": 10}
                assert report.turn_trains(turn, budget) == (expected and decision is not None and budget != 9)
