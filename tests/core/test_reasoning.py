"""The split of a thinking model's sampled reply into its reasoning and its answer."""

from __future__ import annotations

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
# The split of each reply case in a reply that starts in reasoning (True) and in one that does not (False).
REPLY_SPLITS = {
    "plan</think>answer": {True: ("plan", "answer"), False: ("", "plan</think>answer")},
    "<think>plan</think>answer": {True: ("plan", "answer"), False: ("plan", "answer")},
    "answer": {True: ("answer", ""), False: ("", "answer")},
    "<think>plan": {True: ("plan", ""), False: ("plan", "")},
}


def streamed_split(reply: str, offset: int, *, pre_opened: bool) -> tuple[str, str]:
    """The reasoning and the answer that a stream of ``reply`` in two chunks, divided at ``offset``, gives."""
    splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=pre_opened)
    parts = splitter.feed(reply[:offset]) + splitter.feed(reply[offset:]) + splitter.finish()
    reasoning = "".join(value for kind, value in parts if kind == "thinking").strip()
    return reasoning, "".join(value for kind, value in parts if kind == "text")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "pre_opened", "split"),
    [
        ("plan</think>\n\nanswer", True, ("plan", "answer")),
        ("<think>plan</think>answer", False, ("plan", "answer")),
        ("<think><think> plan\n</think>answer", False, ("plan", "answer")),
        # Without an opening tag or a pre-opened prompt, a closing tag is answer text, as SGLang's Qwen3 parser reads it.
        ("plan</think>answer", False, ("", "plan</think>answer")),
        ("plan<tool_call>{}", True, ("plan", "<tool_call>{}")),
        ("cut off while thinking", True, ("cut off while thinking", "")),
        ("answer", False, ("", "answer")),
    ],
)
def test_the_reasoning_split_follows_sglangs_qwen3_parser(text, pre_opened, split) -> None:
    assert split_reasoning(text, pre_opened=pre_opened) == split


@pytest.mark.unit
def test_a_prompt_that_ends_with_an_open_think_tag_pre_opens_the_reasoning() -> None:
    assert is_reasoning_pre_opened("<|im_start|>assistant\n<think>\n")
    assert not is_reasoning_pre_opened("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("deltas", "force_reasoning", "parts"),
    [
        (["<thi", "nk>a", "</th", "ink>\n\nb"], False, [("thinking", "a"), ("text", "b")]),
        (["<think>a</think>b"], True, [("thinking", "a"), ("text", "b")]),
        (["<think><think>a</think>b"], False, [("thinking", "a"), ("text", "b")]),
        (["<think><thi", "nk>a", "</think>b"], True, [("thinking", "a"), ("text", "b")]),
        (["a", "<tool_", "call>x"], True, [("thinking", "a"), ("text", "<tool_call>x")]),
        (["still thin", "king"], True, [("thinking", "still thin"), ("thinking", "king")]),
        (["plain ", "text"], False, [("text", "plain "), ("text", "text")]),
    ],
)
def test_reasoning_stream_split_follows_sglang_qwen3_parser(deltas, force_reasoning, parts) -> None:
    splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=force_reasoning)
    streamed = [part for delta in deltas for part in splitter.feed(delta)]
    assert [*streamed, *splitter.finish()] == parts


@pytest.mark.unit
@pytest.mark.parametrize("force_reasoning", [False, True])
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("\n<think>work</think>answer", ("work", "answer")),
        (" \t<think> \n<think>work</think>\n   answer", ("work", "   answer")),
        ("\n<think></think>\nanswer", ("", "answer")),
        ("\n<think>unfinished", ("unfinished", "")),
        ("", ("", "")),
        ("\n  ", None),
        ("\n <thi", None),
        ("\n <thing>literal", None),
        ("\n   ordinary answer", None),
    ],
)
def test_leading_whitespace_preserves_reasoning_and_literal_answer_text(reply, expected, force_reasoning) -> None:
    if expected is None:
        expected = (reply.strip(), "") if force_reasoning else ("", reply)
    assert split_reasoning(reply, pre_opened=force_reasoning) == expected
    for offset in range(len(reply) + 1):
        splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=force_reasoning)
        parts = splitter.feed(reply[:offset]) + splitter.feed(reply[offset:]) + splitter.finish()
        reasoning = "".join(value for kind, value in parts if kind == "thinking").strip()
        answer = "".join(value for kind, value in parts if kind == "text")
        assert (reasoning, answer) == expected, offset


@pytest.mark.unit
@pytest.mark.parametrize("pre_opened", [False, True])
@pytest.mark.parametrize("reply", ["plan</think>answer", "\nplan </think>\n\nanswer", "plan<tool_call>{}", "answer"])
def test_a_reply_without_an_opening_tag_splits_the_same_buffered_and_streamed(reply, pre_opened):
    expected = split_reasoning(reply, pre_opened=pre_opened)
    for offset in range(len(reply) + 1):
        splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=pre_opened)
        parts = splitter.feed(reply[:offset]) + splitter.feed(reply[offset:]) + splitter.finish()
        reasoning = "".join(value for kind, value in parts if kind == "thinking").strip()
        answer = "".join(value for kind, value in parts if kind == "text")
        assert (reasoning, answer) == expected, offset


def test_a_plain_answer_streams_before_it_finishes():
    splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=False)
    assert splitter.feed("Hello") == [("text", "Hello")]
    assert splitter.feed(" world") == [("text", " world")]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Use <think> literally.", ("", "Use <think> literally.")),
        ("<think>plan<tool_call>args</think>end", ("plan", "<tool_call>args</think>end")),
        ("answer<tool_call>{}", ("", "answer<tool_call>{}")),
    ],
)
def test_reasoning_boundaries_agree_for_every_chunk_split(reply, expected):
    assert split_reasoning(reply, pre_opened=False) == expected
    for offset in range(len(reply) + 1):
        splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=False)
        parts = splitter.feed(reply[:offset]) + splitter.feed(reply[offset:]) + splitter.finish()
        reasoning = "".join(value for kind, value in parts if kind == "thinking").strip()
        answer = "".join(value for kind, value in parts if kind == "text")
        assert (reasoning, answer) == expected, offset


@pytest.mark.unit
def test_an_opening_reasoning_tag_split_after_whitespace_leaks_no_answer_text() -> None:
    splitter = ReasoningStreamSplitter(enabled=True, force_reasoning=False)
    for fragment in ["\n "] * 32:
        assert splitter.feed(fragment) == []
    assert splitter.feed("<thi") == []
    assert splitter.feed("nk>") == []
    for fragment in ["\t"] * 32:
        assert splitter.feed(fragment) == []
    assert splitter.feed("<thi") == []
    assert splitter.feed("nk>work") == [("thinking", "work")]
    assert splitter.feed("</think>answer") == [("text", "answer")]


@pytest.mark.unit
@pytest.mark.parametrize("reply", list(REPLY_SPLITS))
@pytest.mark.parametrize("model", list(TEMPLATE_TAILS))
def test_each_template_state_splits_each_reply_the_same_buffered_and_streamed(model, reply) -> None:
    tail, state = TEMPLATE_TAILS[model]
    pre_opened = is_reasoning_pre_opened(tail)
    assert pre_opened is (state == PRE_OPENED)
    expected = REPLY_SPLITS[reply][pre_opened]
    assert split_reasoning(reply, pre_opened=pre_opened) == expected
    for offset in range(len(reply) + 1):
        assert streamed_split(reply, offset, pre_opened=pre_opened) == expected, offset


# Prompt ends rendered with ``continue_final_message``. Qwen3's template renders an open or a plain prefill after an
# empty think block, so the prompt's end cannot show whether the prefill left <think> open. Qwen3 moves a closed
# prefill's reasoning out of the message, which transformers refuses; GLM-4.7 keeps it as it is.
PREFILL_RENDERS = {
    "<think>\nLet me check the": "assistant\n<think>\n\n</think>\n\n<think>\nLet me check the",
    "<think>a</think>The": "<|user|>hi<|assistant|><think>a</think>The",
    "Sure": "assistant\n<think>\n\n</think>\n\nSure",
}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("prefill", "tail", "pre_opened"),
    [
        *[(prefill, tail, prefill.startswith("<think>\n")) for prefill, tail in PREFILL_RENDERS.items()],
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
    assert is_reasoning_pre_opened(tail, prefill=prefill) is pre_opened


@pytest.mark.unit
@pytest.mark.parametrize("reply", [" x</think>answer", " x", "plan<tool_call>{}", "<think>plan</think>answer"])
@pytest.mark.parametrize("prefill", list(PREFILL_RENDERS))
def test_chunk_boundaries_agree_after_each_prefill(prefill, reply) -> None:
    pre_opened = is_reasoning_pre_opened(PREFILL_RENDERS[prefill], prefill=prefill)
    assert pre_opened is (prefill == "<think>\nLet me check the"), "only the open prefill starts in reasoning"
    expected = split_reasoning(reply, pre_opened=pre_opened)
    if pre_opened:
        assert (
            expected
            == {
                " x</think>answer": ("x", "answer"),
                " x": ("x", ""),
                "plan<tool_call>{}": ("plan", "<tool_call>{}"),
                "<think>plan</think>answer": ("plan", "answer"),
            }[reply]
        )
    elif reply != "<think>plan</think>answer":
        assert expected == ("", reply)
    for offset in range(len(reply) + 1):
        assert streamed_split(reply, offset, pre_opened=pre_opened) == expected, offset


@pytest.mark.unit
def test_a_closing_tag_that_opened_no_reasoning_is_logged_once_with_its_request_id(caplog) -> None:
    warning = ClosingTagWarning()
    with caplog.at_level("WARNING", logger="reef.core.reasoning"):
        warning.check("plan</think>answer", pre_opened=True, request_id="pre-opened")
        warning.check("<think>plan</think>answer", pre_opened=False, request_id="opened")
        warning.check("answer", pre_opened=False, request_id="plain")
        assert not caplog.records
        warning.check("plan</think>answer", pre_opened=False, request_id="rid-1")
        warning.check("plan</think>answer", pre_opened=False, request_id="rid-2")
    assert len(caplog.records) == 1 and "rid-1" in caplog.text
