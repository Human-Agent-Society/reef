"""Small tokenizers for each kind of pipeline that the prompt encoder accepts, and text that is hard to cut."""

from __future__ import annotations

import pytest

from reef.core.trajectory.rendering import TemplateEncoder, TokenizerChatTemplate

tokenizers = pytest.importorskip("tokenizers")

from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers, processors, trainers

#: The word pattern of Llama 3 and GLM.
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
CHAT_TOKENS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>")
#: Text whose encode depends on its neighbours: parts of added tokens, spaces, combining marks and word ends.
FRAGMENTS = (
    *("<", "<|", "|>", "<|im_", "im_start|>", "think>", "</", " ", "  ", "\n", "\n\n", "\r\n", "\t", "\u00a0"),
    *("e", "\u0301", "\u00e9", "\ufb01", "\u4f60\u597d", "\u200d", "\U0001f469", "'s", "'S", "12", "3456", "!", "?!"),
    *("the", " the", "user\n", "assistant\n", "tokens of the prompt", "\u2581", "\x00"),
)


def trained(normalizer=None, pre_tokenizer=None, post_processor=None, tokens=CHAT_TOKENS) -> Tokenizer:
    """A small BPE tokenizer with the added ``tokens``. A string is an ``AddedToken`` with ``normalized=False``."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    if normalizer is not None:
        tokenizer.normalizer = normalizer
    if pre_tokenizer is not None:
        tokenizer.pre_tokenizer = pre_tokenizer
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(["the user reads the tokens of the prompt\n" * 5, *FRAGMENTS], trainer)
    tokenizer.add_tokens(
        [AddedToken(token, normalized=False) if isinstance(token, str) else token for token in tokens]
    )
    if post_processor is not None:
        tokenizer.post_processor = post_processor
    return tokenizer


def split_words() -> pre_tokenizers.PreTokenizer:
    words = pre_tokenizers.Split(Regex(SPLIT_PATTERN), "isolated")
    return pre_tokenizers.Sequence([words, pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])


def template_processing(single: str) -> processors.TemplateProcessing:
    return processors.TemplateProcessing(single=single, special_tokens=[("<unk>", 0)])


PIPELINES = {
    "qwen": lambda: trained(
        normalizers.NFC(),
        split_words(),
        processors.ByteLevel(trim_offsets=False),
    ),
    "llama3": lambda: trained(
        None,
        split_words(),
        processors.Sequence([processors.ByteLevel(trim_offsets=True), template_processing("<unk> $A")]),
    ),
    # Each text between two added tokens gets a prefix of its own.
    "llama2": lambda: trained(normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])),
    "prefix-space": lambda: trained(None, pre_tokenizers.ByteLevel(add_prefix_space=True)),
    # Added tokens that hold each other: the longest match wins.
    "gemma": lambda: trained(
        normalizers.Replace(" ", "▁"),
        pre_tokenizers.Split(" ", "merged_with_previous"),
        tokens=(*CHAT_TOKENS, "\n", "\n\n", "  ", "<", "<|", "<|im_start|>user\n"),
    ),
    # The library matches normalized tokens inside one text, so their flags do not matter.
    "normalized-tokens": lambda: trained(
        normalizers.NFKC(),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
        tokens=(
            *CHAT_TOKENS,
            AddedToken("fi", normalized=True, lstrip=True, rstrip=True),
            AddedToken("the", normalized=True, single_word=True),
        ),
    ),
}


def full_encode(tokenizer) -> TokenizerChatTemplate:
    """The template of ``tokenizer`` without a prompt encoder."""
    shared_encoder = TemplateEncoder(tokenizer)
    shared_encoder.encoder = None
    return TokenizerChatTemplate(tokenizer, shared_encoder=shared_encoder)
