"""A tokenizer fake for the chat handlers that render a prompt and decode sampled tokens."""


class FakeTokenizer:
    """A tokenizer with one fixed prompt: the text ``<user></user><assistant>`` or the token IDs ``[10, 11]``.

    ``rendered_messages`` is the (messages, template arguments) pair of the last call that asked for token IDs,
    or None before the first one. ``decode`` writes each token ID ``n`` as ``<n>``.
    """

    def __init__(self) -> None:
        self.rendered_messages = None

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert add_generation_prompt is True
        if not tokenize:
            return "<user></user><assistant>"
        self.rendered_messages = (messages, kwargs)
        return [10, 11]

    def decode(self, token_ids, *, skip_special_tokens=False):
        return "".join(f"<{token_id}>" for token_id in token_ids)


class TemplateTokenizer:
    """A tokenizer that renders the text of a real chat template's prompt and keeps think tags as single tokens.

    ``prompts`` maps the request's ``enable_thinking`` (True when the request omits it) to the rendered prompt text.
    ``encode`` makes each of ``SPECIAL_TOKENS`` one token ``SPECIAL_BASE + index``, and each other character the token
    ``ord(character)``; ``decode`` is its inverse, with or without special tokens.
    """

    SPECIAL_TOKENS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|im_end|>")
    SPECIAL_BASE = 1_000_000

    def __init__(self, prompts) -> None:
        self.prompts = dict(prompts)

    def encode(self, text):
        tokens = []
        index = 0
        while index < len(text):
            special = next((tag for tag in self.SPECIAL_TOKENS if text.startswith(tag, index)), None)
            if special is None:
                tokens.append(ord(text[index]))
                index += 1
            else:
                tokens.append(self.SPECIAL_BASE + self.SPECIAL_TOKENS.index(special))
                index += len(special)
        return tokens

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is True and add_generation_prompt is True
        return self.encode(self.prompts[kwargs.get("enable_thinking", True)])

    def decode(self, token_ids, *, skip_special_tokens=False):
        return "".join(
            self.SPECIAL_TOKENS[token - self.SPECIAL_BASE] if token >= self.SPECIAL_BASE else chr(token)
            for token in token_ids
        )


class SizedTokenizer(FakeTokenizer):
    """A ``FakeTokenizer`` with a vocabulary of 100 tokens."""

    def __len__(self) -> int:
        return 100


class NoTemplateTokenizer(FakeTokenizer):
    """A tokenizer without a chat template of its own, which looks for one as ``transformers`` does."""

    def get_chat_template(self, chat_template=None, tools=None):
        if chat_template is None:
            raise ValueError("tokenizer.chat_template is not set")
        return chat_template

    def apply_chat_template(self, messages, *, chat_template=None, tools=None, **kwargs):
        self.get_chat_template(chat_template, tools)
        if "documents" in kwargs:
            raise ValueError("a document needs a text")
        return super().apply_chat_template(messages, **kwargs)
