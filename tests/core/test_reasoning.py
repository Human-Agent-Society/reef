"""The split of a thinking model's sampled reply into its reasoning and its answer."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import permutations

import pytest

from reef.core.reasoning import ClosingTagWarning, ReasoningStreamSplitter, is_reasoning_pre_opened, split_reasoning

# The ends of prompts that the chat templates of these Hugging Face models render for one user message with the
# generation prompt, and whether each opens reasoning for the reply.
PRE_OPENED, CLOSED, NEUTRAL = "pre-opened", "closed", "neutral"
TEMPLATE_TAILS = {
    "Qwen3.5-9B": ("<|im_end|>\n<|im_start|>assistant\n<think>\n", PRE_OPENED),
    "Kimi-K2.5": ("hi<|im_end|><|im_assistant|>assistant<|im_middle|><think>", PRE_OPENED),
    "GLM-4.7": ("[gMASK]<sop><|user|>hi<|assistant|><think>", PRE_OPENED),
    "DeepSeek-V3.1 thinking=True": ("<\uff5cUser\uff5c>hi<\uff5cAssistant\uff5c><think>", PRE_OPENED),
    "MiniMax-M2": ("[e~[\n]~b]user\nhi[e~[\n]~b]ai\n<think>\n", PRE_OPENED),
    "Qwen3.5-9B enable_thinking=False": ("<|im_start|>assistant\n<think>\n\n</think>\n\n", CLOSED),
    "GLM-4.7 enable_thinking=False": ("[gMASK]<sop><|user|>hi<|assistant|></think>", CLOSED),
    "DeepSeek-V3.1": ("<\uff5cUser\uff5c>hi<\uff5cAssistant\uff5c></think>", CLOSED),
    "Qwen3-8B": ("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", NEUTRAL),
    "GLM-4.5": ("[gMASK]<sop><|user|>\nhi<|assistant|>", NEUTRAL),
}


@pytest.mark.property
@pytest.mark.parametrize("model", list(TEMPLATE_TAILS))
def test_the_end_of_the_prompt_decides_whether_the_reply_starts_in_reasoning(model: str) -> None:
    tail, state = TEMPLATE_TAILS[model]
    for prefix in ("", "Some text", "☀</think>"):
        opened = is_reasoning_pre_opened(prefix + tail)
        assert opened is (state == PRE_OPENED)
        assert streamed_split(["plan", " and reply"], pre_opened=opened) == (
            ("plan and reply", "") if state == PRE_OPENED else ("", "plan and reply")
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("prefill", "tail", "pre_opened"),
    [
        # Qwen3's template renders an open or a plain prefill after an empty think block, so the prompt's end cannot
        # show whether the prefill left <think> open.
        ("<think>\nLet me check the", "assistant\n<think>\n\n</think>\n\n<think>\nLet me check the", True),
        ("Sure", "assistant\n<think>\n\n</think>\n\nSure", False),
        # GLM-4.7 keeps a closed prefill's reasoning as it is.
        ("<think>a</think>The", "<|user|>hi<|assistant|><think>a</think>The", False),
        ("<think>", "assistant\n<think>", True),
        ("</think>", "assistant\n</think>", False),
        ("<think>a</think>b<think>c", "c", True),
        ("Sure", "assistant\n<think>\nSure", False),
        ("", "assistant\n<think>\n", True),
    ],
)
def test_an_assistant_prefill_with_a_think_tag_decides_whether_the_reply_starts_in_reasoning(
    prefill, tail, pre_opened
) -> None:
    opened = is_reasoning_pre_opened(tail, prefill=prefill)
    assert opened is pre_opened
    reply = "next</think>answer" if pre_opened else "answer"
    assert streamed_split(reply, pre_opened=opened) == (("next", "answer") if pre_opened else ("", "answer"))


def streamed_split(deltas: Iterable[str], *, pre_opened: bool) -> tuple[str, str]:
    """The reasoning and the answer that a stream of ``deltas`` gives."""
    splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=pre_opened)
    parts = [*(part for delta in deltas for part in splitter.feed(delta)), *splitter.finish()]
    reasoning = "".join(value for kind, value in parts if kind == "thinking").strip()
    return reasoning, "".join(value for kind, value in parts if kind == "text")


@pytest.mark.property
@pytest.mark.parametrize("pre_opened", [False, True])
@pytest.mark.parametrize(
    ("reply", "split"),
    [
        ("<think>plan</think>answer", ("plan", "answer")),
        ("<think><think> plan\n</think>answer", ("plan", "answer")),
        ("\n<think>plan</think>\n\nanswer", ("plan", "answer")),
        (" \t<think> \n<think>plan</think>\n   answer", ("plan", "   answer")),
        ("\n<think></think>\nanswer", ("", "answer")),
        ("\n<think>unfinished", ("unfinished", "")),
        ("<think>plan<tool_call>args</think>end", ("plan", "<tool_call>args</think>end")),
        ("", ("", "")),
        # Without an opening tag, a reply that did not start in reasoning is all answer, as SGLang's Qwen3 parser
        # reads it. The split here is the one of a reply that started in reasoning.
        ("plan</think>answer", ("plan", "answer")),
        ("\nplan </think>\n\nanswer", ("plan", "answer")),
        ("plan<tool_call>{}", ("plan", "<tool_call>{}")),
        ("answer", ("answer", "")),
        ("Use <think> literally.", ("Use <think> literally.", "")),
        ("\n   ordinary answer", ("ordinary answer", "")),
        ("\n  ", ("", "")),
        ("\n <thi", ("<thi", "")),
        ("\n <thing>literal", ("<thing>literal", "")),
    ],
)
def test_a_reply_splits_the_same_whole_and_in_any_chunks(reply: str, split: tuple[str, str], pre_opened: bool) -> None:
    expected = split if pre_opened or reply.lstrip().startswith("<think>") else ("", reply)
    assert split_reasoning(reply, pre_opened=pre_opened) == expected
    assert streamed_split(reply, pre_opened=pre_opened) == expected, "one character at a time"
    # A delimiter can straddle both cuts, including when an empty delta occurs inside it.
    for start in range(len(reply) + 1):
        for end in range(start, len(reply) + 1):
            pieces = (reply[:start], reply[start:end], reply[end:])
            assert streamed_split(pieces, pre_opened=pre_opened) == expected, pieces


@pytest.mark.property
@pytest.mark.parametrize(
    ("pre_opened", "deltas"),
    [
        (False, [("Hello", ("text", "Hello")), (" world", ("text", " world"))]),
        (True, [("still thin", ("thinking", "still thin")), ("king</th", ("thinking", "king"))]),
        (True, [("a", ("thinking", "a")), ("<tool_", None), ("call>x", ("text", "<tool_call>x"))]),
        (
            False,
            [
                ("\n ", None),
                ("<thi", None),
                ("nk>", None),
                ("\t<think>b", ("thinking", "b")),
                ("</think>answer", ("text", "answer")),
            ],
        ),
    ],
)
def test_a_piece_streams_as_soon_as_its_kind_is_known(
    pre_opened: bool, deltas: list[tuple[str, tuple[str, str] | None]]
) -> None:
    splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=pre_opened)
    for delta, piece in deltas:
        assert splitter.feed(delta) == ([] if piece is None else [piece]), delta
    chunks = [delta for delta, _ in deltas]
    assert streamed_split(chunks, pre_opened=pre_opened) == split_reasoning("".join(chunks), pre_opened=pre_opened)


@pytest.mark.property
def test_the_first_unmatched_close_per_handler_is_logged_regardless_of_reply_order(caplog) -> None:
    replies = [
        ("plan</think>answer", True, "pre-opened"),
        ("<think>plan</think>answer", False, "opened"),
        ("answer", False, "plain"),
        ("plan</think>answer", False, "rid-1"),
        ("</think>", False, "rid-2"),
    ]
    with caplog.at_level("WARNING", logger="reef.core.reasoning"):
        for order in permutations(replies):
            caplog.clear()
            warning = ClosingTagWarning()
            first = None
            for text, pre_opened, request_id in order:
                _, answer = split_reasoning(text, pre_opened=pre_opened)
                if first is None and request_id in ("rid-1", "rid-2"):
                    first = request_id
                    assert answer == text
                warning.check(text, pre_opened=pre_opened, request_id=request_id)
                assert len(caplog.records) == int(first is not None)
                if first is not None:
                    assert first in caplog.records[0].getMessage()
