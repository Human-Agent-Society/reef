"""Keep the control tokens of a chat prompt for the chat template alone.

A chat template writes control tokens, such as ``<|im_start|>``, around the messages. A tokenizer reads the same
characters in a message as the control token too. ``ControlTokens`` changes the strings of a request before the render, so
that the prompt spells such characters with ordinary tokens, and only the template's own control tokens stay.

Whose text it is decides which tokens break:

- A tool result and a tool definition come from outside the conversation, so they get no control token at all.
- The caller writes the system and user messages, and a prompt often names a markup tag that the model knows, such as
  ``<think>``. So these messages keep the tags that the tokenizer does not call special.
- An assistant message repeats what the model wrote. The text of a reply has no special tokens, but it keeps the others,
  such as the tool call tokens of a model without a tool call parser. They stay, so that the prompt of the next turn
  repeats the tokens of the reply.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

from reef.core.prompt_encoding import TEXT_MARK, longest_match_pattern

#: A markup tag, such as ``<think>`` or ``</tool_call>``, in contrast to ``<|user|>``.
MARKUP_TAG = re.compile(r"</?\w+>")
#: The roles of the messages whose content comes from a tool.
TOOL_ROLES = frozenset({"tool", "function", "ipython"})
#: The roles of the messages that the model wrote.
MODEL_ROLES = frozenset({"assistant", "model"})
#: The template arguments that hold content from outside the conversation.
OUTSIDE_ARGUMENTS = frozenset({"tools", "documents"})


def template_text(chat_template: object) -> str:
    """The source of ``chat_template``: a string, a mapping of names to sources, or None for no template."""
    if isinstance(chat_template, Mapping):
        return "\n".join(str(source) for source in chat_template.values())
    return chat_template if isinstance(chat_template, str) else ""


@lru_cache(maxsize=64)
def token_pattern(tokens: frozenset[str]) -> re.Pattern[str] | None:
    """The expression that matches the longest of ``tokens`` at a position, or None without a token."""
    if not tokens:
        return None
    return re.compile(longest_match_pattern(sorted(tokens)))


def marked_text(text: str, pattern: re.Pattern[str]) -> str:
    """``text`` with ``TEXT_MARK`` after the first character of each match of ``pattern``. No token of ``pattern`` is
    left in the result, also where one token holds another."""
    while True:
        text, count = pattern.subn(lambda match: f"{match[0][0]}{TEXT_MARK}{match[0][1:]}", text)
        if not count:
            return text


def marked_strings(value: object, pattern: re.Pattern[str] | None) -> object:
    """``value`` with ``marked_text`` of each string in its mappings and sequences, keys included. Each ``TEXT_MARK``
    that a string holds already is dropped."""
    if isinstance(value, str):
        text = value.replace(TEXT_MARK, "")
        return text if pattern is None else marked_text(text, pattern)
    if isinstance(value, Mapping):
        return {marked_strings(key, pattern): marked_strings(item, pattern) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [marked_strings(item, pattern) for item in value]
    return value


def text_ids(tokenizer: object, text: str) -> list[int]:
    """The token IDs of ``text`` by the ``encode`` of a ``transformers`` ``tokenizer``, without the special tokens that
    it adds."""
    from transformers import PreTrainedTokenizerBase

    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(f"{type(tokenizer).__name__} is not a transformers tokenizer")
    return [int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False)]


class ControlTokens:
    """The control tokens of one tokenizer, and the change that turns them into text in the strings of a request.

    Values: ``special`` holds the added tokens that the tokenizer calls special, and ``others`` its other added tokens
    without whitespace ones. Tokens of one character cannot break, so neither holds them. ``template`` is the source of
    the tokenizer's own chat template. An added token of ``others`` is a control token when the template in use names
    it: some models do not call ``<|User|>`` special. Only a tokenizer of ``transformers`` has these. For
    another one, and for one that renders without a template source (Mistral's own, which takes messages apart itself),
    nothing changes.
    Purpose: each place that renders a chat template passes its messages and arguments through ``as_text`` first, so
    that serving, rollouts and training give the same prompt.
    """

    def __init__(self, tokenizer: object) -> None:
        contents: dict[str, bool] = {}
        self.template = ""
        self.tokenizer = tokenizer
        # An instance of a ``transformers`` tokenizer exists only after that import, which a fake tokenizer does not need.
        if "transformers" in sys.modules:
            from transformers import PreTrainedTokenizerBase

            if isinstance(tokenizer, PreTrainedTokenizerBase):
                contents = {
                    str(token.content): bool(token.special) for token in tokenizer.added_tokens_decoder.values()
                }
                self.template = template_text(vars(tokenizer).get("chat_template"))
        names = {content for content in contents if len(content) > 1 and content.strip()}
        self.special = frozenset(name for name in names if contents[name])
        self.others = frozenset(name for name in names if not contents[name])

    def patterns(
        self, chat_template: object
    ) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None, re.Pattern[str] | None]:
        """The patterns for the messages that the caller writes, for content from outside and for the model's replies.
        ``chat_template`` is the source of a template, or None or a name for the tokenizer's own."""
        # A text without Jinja code is the name of one of the tokenizer's own templates.
        source = template_text(chat_template)
        if "{" not in source:
            source = self.template
        if not source:
            return None, None, None
        named = {token for token in self.others if token in source}
        written = self.special | {token for token in named if MARKUP_TAG.fullmatch(token) is None}
        return token_pattern(written), token_pattern(self.special | named), token_pattern(self.special)

    def as_text(
        self, messages: Sequence[Mapping[str, Any]], arguments: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """``messages`` and the template ``arguments`` with a ``TEXT_MARK`` in each control token that they hold. The
        render of them goes to ``PromptEncoder.encode``, which drops the marks. The ``chat_template`` of ``arguments``
        stays as it is."""
        written, outside, by_model = self.patterns(arguments.get("chat_template"))

        def mapped(value: Mapping[str, Any], pattern: re.Pattern[str] | None) -> dict[str, Any]:
            return {str(marked_strings(name, pattern)): marked_strings(item, pattern) for name, item in value.items()}

        by_role = dict.fromkeys(TOOL_ROLES, outside) | dict.fromkeys(MODEL_ROLES, by_model)
        return (
            [mapped(message, by_role.get(str(message.get("role")), written)) for message in messages],
            {
                name: value
                if name == "chat_template"
                else marked_strings(value, outside if name in OUTSIDE_ARGUMENTS else written)
                for name, value in arguments.items()
            },
        )

    def full_encode(
        self,
        apply_chat_template: Callable[..., list[int]],
        messages: Sequence[Mapping[str, Any]],
        arguments: Mapping[str, Any],
    ) -> list[int]:
        """The prompt of ``messages`` for a tokenizer without a ``PromptEncoder``: what its method
        ``apply_chat_template`` returns with ``arguments``, or the token IDs of the marked text when a message or an
        argument holds a control token. The IDs equal those of a ``PromptEncoder``, so a process with one and a process
        without one agree."""
        marked, marked_arguments = self.as_text(messages, arguments)
        unchanged = marked == list(messages) and marked_arguments == arguments
        if unchanged or not (self.special or self.others):
            return apply_chat_template(list(messages), tokenize=True, **arguments)
        text = str(apply_chat_template(marked, tokenize=False, **marked_arguments))
        return [token_id for piece in text.split(TEXT_MARK) for token_id in text_ids(self.tokenizer, piece)]
