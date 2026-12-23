"""The split of a thinking model's sampled reply into its reasoning and its answer.

A thinking chat template has the model write its reasoning between ``<think>`` and ``</think>``, before its answer.
``split_reasoning`` splits a whole reply, and ``ReasoningStreamSplitter`` splits a reply while it streams, by the same
rule, so that an OpenAI chat answer carries the reasoning in ``reasoning_content`` and not in ``content``. The
token-native chat handlers (``reef.inference.chat``) and Tinker's chat (``reef.integration.tinker.sampling``) both
split with this module. It is in ``reef.core`` because ``reef.integration.tinker`` serves training too, and training
never imports ``reef.inference``.

Whether a reply starts in reasoning is decided from what the model saw (``is_reasoning_pre_opened``): the end of the
rendered prompt, or the text of an assistant prefill that the reply continues. The template's default for a request
is not read. SGLang's and vLLM's own chat endpoints differ here: for a hybrid template whose default is to think
(Qwen3, GLM-4.5), they start every reply in reasoning unless the request turns thinking off. Reef starts such a reply
in its answer, because the prompt opened no ``<think>``. An older model that then writes reasoning and ``</think>``
without ``<think>`` keeps that text in the answer, and ``ClosingTagWarning`` logs it.
"""

from __future__ import annotations

import logging
import re
import threading

logger = logging.getLogger(__name__)

#: The tokens at the end of a rendered prompt that hold an open ``<think>``: the tag and the newline after it can be
#: several tokens.
PROMPT_TAIL_TOKEN_COUNT = 8
#: The tag that starts reasoning.
THINK_START = "<think>"
#: The tag that ends reasoning.
THINK_END = "</think>"
#: The start of a tool call, which ends reasoning that has no ``</think>``.
TOOL_CALL_START = "<tool_call>"


def is_reasoning_pre_opened(prompt_tail: str, *, prefill: str = "") -> bool:
    """Whether the reply to a prompt starts in reasoning, from what the model saw.

    ``prefill`` is the content of the final assistant message that the reply continues, or "" for a prompt that ends
    with the generation prompt. ``prompt_tail`` is the last ``PROMPT_TAIL_TOKEN_COUNT`` tokens of the rendered prompt,
    decoded with their special tokens.

    - A ``prefill`` that holds ``<think>`` or ``</think>`` decides: the result is true if and only if its last
      ``<think>`` comes after its last ``</think>``. The tail cannot show this: Qwen3, Qwen3.5 and GLM-4.5 render a
      prefill after an empty think block, so the prefill's own open tag is outside the tail.
    - Otherwise the result is true if and only if ``prompt_tail`` ends with ``<think>``, after trailing whitespace.
    """
    if THINK_START in prefill or THINK_END in prefill:
        return prefill.rfind(THINK_START) > prefill.rfind(THINK_END)
    return prompt_tail.rstrip().endswith(THINK_START)


REASONING_BOUNDARY = re.compile(f"{re.escape(THINK_END)}|{re.escape(TOOL_CALL_START)}")
LEADING_THINK_TAG = re.compile(rf"\s*{re.escape(THINK_START)}")


def leading_think_tags_end(text: str) -> int:
    """Return the end of the leading opening tags and any whitespace before them."""
    end = 0
    while match := LEADING_THINK_TAG.match(text, end):
        end = match.end()
    return end


def split_reasoning(text: str, *, pre_opened: bool) -> tuple[str, str]:
    """The reasoning and the answer of the sampled reply ``text``; the reasoning is "" when the reply has none.

    ``pre_opened`` is whether the reply starts in reasoning (``is_reasoning_pre_opened``). Let ``lead`` be the end of
    the opening tags at the start of ``text``, with any whitespace before them (``leading_think_tags_end``).

    - When ``pre_opened`` is false and ``lead`` is 0, the result is ``("", text)``. A ``</think>`` in such a reply
      stays answer text: a live stream has sent the text before it as answer when it arrives.
    - Otherwise the reasoning is ``text[lead:]`` up to the first ``</think>`` or ``<tool_call>``, without its outer
      whitespace. The answer is the text after that ``</think>``, without its leading newlines, or the text from that
      ``<tool_call>`` on. With neither tag, the reply was cut in its reasoning: all of it is reasoning.

    ``ReasoningStreamSplitter`` gives the same split for each division of ``text`` into chunks. Opening tags after
    the start are literal text.
    """
    start = leading_think_tags_end(text)
    if not pre_opened and not start:
        return "", text
    body = text[start:]
    boundary = REASONING_BOUNDARY.search(body)
    if boundary is None:
        return body.strip(), ""
    if boundary.group() == THINK_END:
        return body[: boundary.start()].strip(), body[boundary.end() :].lstrip("\n")
    return body[: boundary.start()].strip(), body[boundary.start() :]


class ClosingTagWarning:
    """The warning, once for each value, about a reply whose answer holds a ``</think>`` that opened no reasoning.

    Values: ``logged`` is false until ``check`` logs the warning, and true after it. One value belongs to one chat
    handler, which calls ``check`` for each reply that it splits. The warning lets an operator see that a model writes
    reasoning without ``<think>`` after a prompt that opened none; the split does not change.
    """

    def __init__(self) -> None:
        self.logged = False
        self.lock = threading.Lock()

    def check(self, text: str, *, pre_opened: bool, request_id: str) -> None:
        """Log a warning that names ``request_id``, and set ``logged``, when ``logged`` is false and the reply ``text``
        keeps a ``</think>`` in its answer because it did not start in reasoning: ``pre_opened`` is false, ``text`` has
        no leading opening tag, and ``text`` holds ``</think>``. Otherwise do nothing."""
        if self.logged or pre_opened or leading_think_tags_end(text) or THINK_END not in text:
            return
        with self.lock:
            if self.logged:
                return
            self.logged = True
        logger.warning(
            "the reply to request %s holds </think> without <think>, after a prompt that opened no reasoning: "
            "the text stays in the answer. The model may need a template that opens <think>, or force_reasoning. "
            "This warning is logged once for each handler.",
            request_id,
        )


class ReasoningStreamSplitter:
    """The split of one streamed reply into reasoning and answer pieces, without waiting for the whole reply.

    A value holds the text it has read but not given out (``buffer``) and its position in the reply: whether it reads
    reasoning (``in_reasoning``) and whether only leading tags have appeared (``at_start``). A splitter with
    ``enabled`` false gives every delta out as answer. Otherwise leading ``<think>`` tags start reasoning and drop.
    With ``force_reasoning`` the reply starts in reasoning. The first ``</think>`` ends the reasoning.
    ``strip_answer_newlines`` drops the newlines after that tag when the answer starts in a later chunk.
    A ``<tool_call>`` before the closing tag ends the reasoning too. A reply that ends in reasoning is all reasoning.
    While ``at_start`` is true, ``leading_whitespace`` holds nonempty whitespace fragments in their input order.
    ``buffer`` can hold a partial opening tag after those fragments. A complete opening tag discards them.
    Other text or the end of the reply releases them in order. After ``at_start``, ``buffer`` holds only a tag suffix.
    Unmarked answer text streams immediately. A later closing tag cannot reclassify text already sent.
    For each division of a reply into deltas, the joined pieces of each kind are ``split_reasoning``'s split of the
    reply with ``pre_opened`` equal to ``force_reasoning``, up to the outer whitespace of the reasoning.
    One splitter reads one reply; the streaming chat handlers make it and read its pieces.
    """

    def __init__(self, *, enabled: bool, force_reasoning: bool) -> None:
        self.enabled = enabled
        self.in_reasoning = enabled and force_reasoning
        self.at_start = True
        self.strip_answer_newlines = False
        self.leading_whitespace: list[str] = []
        self.buffer = ""

    @staticmethod
    def held_suffix_length(value: str, tag: str) -> int:
        """The length of the longest end of ``value`` that is a proper start of ``tag``; 0 when there is none."""
        for size in range(min(len(value), len(tag) - 1), 0, -1):
            if tag.startswith(value[-size:]):
                return size
        return 0

    def restore_leading_whitespace(self) -> None:
        """Put pending whitespace back in the buffer before it is emitted."""
        if self.leading_whitespace:
            self.leading_whitespace.append(self.buffer)
            self.buffer = "".join(self.leading_whitespace)
            self.leading_whitespace.clear()

    def feed(self, delta: str) -> list[tuple[str, str]]:
        """The pieces that ``delta`` completes, in reply order, as ``("thinking", text)`` for reasoning and
        ``("text", text)`` for the answer; a part of a tag that is still open stays in ``buffer``."""
        if not delta:
            return []
        if not self.enabled:
            return [("text", delta)]
        self.buffer += delta
        if self.at_start:
            start = leading_think_tags_end(self.buffer)
            if start:
                self.buffer = self.buffer[start:]
                self.in_reasoning = True
                self.leading_whitespace.clear()
            possible_tag = self.buffer.lstrip()
            if THINK_START.startswith(possible_tag):
                whitespace = len(self.buffer) - len(possible_tag)
                if whitespace:
                    self.leading_whitespace.append(self.buffer[:whitespace])
                self.buffer = possible_tag
                return []
            self.at_start = False
            self.restore_leading_whitespace()
        if not self.in_reasoning:
            value, self.buffer = self.buffer, ""
            if self.strip_answer_newlines:
                value = value.lstrip("\n")
                self.strip_answer_newlines = not value
            return [("text", value)] if value else []

        boundary = REASONING_BOUNDARY.search(self.buffer)
        if boundary is not None:
            before = self.buffer[: boundary.start()]
            if boundary.group() == THINK_END:
                parts = [("thinking", before)] if before else []
                visible = self.buffer[boundary.end() :].lstrip("\n")
                self.strip_answer_newlines = not visible
            else:
                parts = [("thinking", before)] if before else []
                visible = self.buffer[boundary.start() :]
            self.buffer = ""
            self.in_reasoning = False
            if visible:
                parts.append(("text", visible))
            return parts
        held = max(self.held_suffix_length(self.buffer, tag) for tag in (THINK_END, TOOL_CALL_START))
        if held:
            value = self.buffer[:-held]
            self.buffer = self.buffer[-held:]
        else:
            value, self.buffer = self.buffer, ""
        return [("thinking", value)] if value else []

    def finish(self) -> list[tuple[str, str]]:
        """Emit any pending whitespace and text in the reply's last channel."""
        self.restore_leading_whitespace()
        if not self.buffer:
            return []
        value, self.buffer = self.buffer, ""
        return [("thinking" if self.in_reasoning else "text", value)]


__all__ = [
    "PROMPT_TAIL_TOKEN_COUNT",
    "ClosingTagWarning",
    "ReasoningStreamSplitter",
    "is_reasoning_pre_opened",
    "split_reasoning",
]
