"""The prompt encoder gives the token IDs of one full encode, and encodes repeated text once."""

from __future__ import annotations

import itertools
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from reef.core import prompt_encoding
from reef.core.prompt_encoding import DICTIONARY_ENTRY_BYTES, PromptEncoder, pipeline_encoder
from reef.inference.engines.sglang.chat import SGLangInferenceHandler

tokenizers = pytest.importorskip("tokenizers")

from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)

pytestmark = pytest.mark.integration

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


@pytest.mark.parametrize("name", PIPELINES)
def test_a_text_has_the_ids_of_its_full_encode_when_its_parts_are_new_or_cached(name) -> None:
    tokenizer = PIPELINES[name]()
    added_tokens = [token.content for token in tokenizer.get_added_tokens_decoder().values()]
    encoder = pipeline_encoder(Tokenizer.from_str(tokenizer.to_str()))
    assert encoder is not None
    source = random.Random(7)
    texts = [
        "".join(source.choice(added_tokens if source.random() < 0.3 else FRAGMENTS) for _ in range(length))
        for length in range(120)
    ]
    expected = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    assert [encoder.encode(text) for text in texts] == expected
    assert [encoder.encode(text) for text in texts] == expected
    with ThreadPoolExecutor(4) as threads:
        shared = pipeline_encoder(Tokenizer.from_str(tokenizer.to_str()))
        assert list(threads.map(shared.encode, texts * 3)) == expected * 3


@pytest.mark.parametrize(
    "tokenizer",
    [
        *(
            pytest.param(
                lambda flags=flags: trained(tokens=(AddedToken("<a>", normalized=False, **flags),)),
                id="-".join(flags),
            )
            for size in (1, 2, 3)
            for names in itertools.combinations(("lstrip", "rstrip", "single_word"), size)
            for flags in [dict.fromkeys(names, True)]
        ),
        pytest.param(lambda: Tokenizer(models.BPE()), id="no-added-token"),
        pytest.param(
            lambda: trained(pre_tokenizer=pre_tokenizers.Metaspace(prepend_scheme="first")), id="prefix-of-the-prompt"
        ),
        pytest.param(
            lambda: trained(
                pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.Digits(), pre_tokenizers.Metaspace()])
            ),
            id="nested",
        ),
        pytest.param(lambda: trained(post_processor=template_processing("$A $A")), id="repeats-the-text"),
        pytest.param(lambda: trained(normalizer=normalizers.Nmt()), id="unknown-normalizer"),
    ],
)
def test_a_pipeline_whose_parts_can_have_other_ids_gets_no_encoder(tokenizer) -> None:
    original = tokenizer()
    assert pipeline_encoder(original) is None
    assert pipeline_encoder(Tokenizer.from_str(original.to_str())) is None


def test_an_encoder_cuts_at_the_added_tokens_of_its_tokenizer_with_normalized_false() -> None:
    tokenizer = trained(tokens=(*CHAT_TOKENS, AddedToken("fi", normalized=True)))
    serialized = json.loads(tokenizer.to_str())["added_tokens"]
    assert PromptEncoder(tokenizer).added_token_ids == {
        token["content"]: token["id"] for token in serialized if not token["normalized"]
    }
    only_normalized = Tokenizer(models.BPE())
    only_normalized.add_tokens([AddedToken("fi", normalized=True)])
    with pytest.raises(ValueError, match="normalized=False"):
        PromptEncoder(only_normalized)


def test_a_model_that_is_not_a_fixed_function_or_an_unserializable_step_gets_no_encoder() -> None:
    dropout = trained()
    dropout.model.dropout = 0.5
    assert pipeline_encoder(dropout) is None
    unigram = Tokenizer(models.Unigram([("a", 0.0), ("b", -1.0)], 0, False))
    unigram.add_tokens([AddedToken("<a>", normalized=False)])
    assert pipeline_encoder(unigram) is None

    class PythonStep:
        def pre_tokenize(self, text):
            text.split(lambda index, part: [part])

        def normalize(self, text):
            pass

    custom = trained()
    custom.pre_tokenizer = pre_tokenizers.PreTokenizer.custom(PythonStep())
    assert pipeline_encoder(custom) is None
    nested = trained()
    nested.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Digits(), pre_tokenizers.Sequence([pre_tokenizers.PreTokenizer.custom(PythonStep())])]
    )
    assert pipeline_encoder(nested) is None
    normalized = trained(normalizers.Sequence([normalizers.NFC(), normalizers.Normalizer.custom(PythonStep())]))
    assert pipeline_encoder(normalized) is None


def test_a_decoder_written_in_python_keeps_the_encoder_and_still_decodes() -> None:
    class PythonDecoder:
        def decode_chain(self, tokens):
            return [token.upper() for token in tokens]

    tokenizer = trained()
    tokenizer.decoder = decoders.Decoder.custom(PythonDecoder())
    ids = tokenizer.encode("the user", add_special_tokens=False).ids
    decoded = tokenizer.decode(ids)
    encoder = pipeline_encoder(tokenizer)
    assert encoder is not None and encoder.encode("the user") == ids
    assert tokenizer.decode(ids) == decoded and decoded.isupper()


class OtherFlagBackend:
    """A ``tokenizers.Tokenizer`` that serializes its added tokens with ``normalized=False`` and matches ``<think>``
    after it normalizes the text. ``tokenizers`` 0.22 does so when the token was added first with ``normalized=True``.
    """

    pre_tokenizer = None
    decoder = None

    def __init__(self) -> None:
        self.tokenizer = trained(
            normalizers.Prepend("▁"),
            tokens=("<|im_end|>", AddedToken("<think>", normalized=True)),
        )
        self.no_truncation = self.tokenizer.no_truncation
        self.no_padding = self.tokenizer.no_padding
        self.encode_batch_fast = self.tokenizer.encode_batch_fast

    @property
    def normalizer(self):
        return self.tokenizer.normalizer

    @normalizer.setter
    def normalizer(self, normalizer) -> None:
        self.tokenizer.normalizer = normalizer

    def to_str(self) -> str:
        return self.tokenizer.to_str().replace('"normalized":true', '"normalized":false')


def test_a_tokenizer_that_matches_a_token_by_another_flag_than_it_serializes_gets_no_encoder(monkeypatch) -> None:
    monkeypatch.setattr(tokenizers, "__version__", "0.22.2")
    assert pipeline_encoder(OtherFlagBackend()) is None
    assert pipeline_encoder(PIPELINES["normalized-tokens"]()) is not None


@pytest.mark.parametrize("first_flag", [True, False])
def test_a_token_that_was_added_again_with_another_flag_keeps_its_ids_and_its_text(first_flag) -> None:
    def added_twice() -> Tokenizer:
        tokenizer = trained(normalizers.Prepend("▁"), tokens=("<|im_end|>",))
        for normalized in (first_flag, not first_flag):
            tokenizer.add_special_tokens([AddedToken("<think>", normalized=normalized, special=True)])
        return tokenizer

    text = "the user<think>the prompt<|im_end|>"
    original, tokenizer = added_twice(), added_twice()
    expected = original.encode(text, add_special_tokens=False).ids
    encoder = pipeline_encoder(tokenizer)
    assert (encoder.encode(text) if encoder else tokenizer.encode(text, add_special_tokens=False).ids) == expected
    decoded = [each.decode(expected, skip_special_tokens=False) for each in (original, tokenizer)]
    assert decoded[0] == decoded[1]


class RecordingBackend:
    """A ``tokenizers.Tokenizer`` whose ``encoded`` lists each text that it encoded."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.encoded: list[str] = []

    def encode_batch_fast(self, texts, *, add_special_tokens):
        self.encoded += texts
        return self.tokenizer.encode_batch_fast(texts, add_special_tokens=add_special_tokens)


def test_the_next_turn_encodes_only_its_new_text() -> None:
    tokenizer = PIPELINES["qwen"]()
    encoder = pipeline_encoder(Tokenizer.from_str(tokenizer.to_str()))
    encoder.backend = backend = RecordingBackend(encoder.backend)
    turn = "<|im_start|>user\nthe prompt<|im_end|>\n<|im_start|>assistant\n"
    assert encoder.encode(turn) == tokenizer.encode(turn, add_special_tokens=False).ids
    assert backend.encoded == ["", "user\nthe prompt", "\n", "assistant\n"]
    seen: set[int] = set()
    for index in (0, 1, 0, 2, 1):
        backend.encoded.clear()
        reply, question = f"the tokens {index}", f"the user {index}"
        turn += f"{reply}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        assert encoder.encode(turn) == tokenizer.encode(turn, add_special_tokens=False).ids
        new = [f"assistant\n{reply}", f"user\n{question}"]
        assert backend.encoded == (new if index not in seen else [])
        seen.add(index)


def test_the_cache_stays_below_its_byte_bound_and_drops_the_text_that_was_used_least_recently(monkeypatch) -> None:
    encoder = pipeline_encoder(PIPELINES["qwen"]())
    encoder.encode("shared")
    entry_bytes = encoder.cached_bytes
    assert entry_bytes > DICTIONARY_ENTRY_BYTES
    monkeypatch.setattr(prompt_encoding, "CACHE_BYTES", 4 * entry_bytes)
    monkeypatch.setattr(prompt_encoding, "CACHE_ENTRY_BYTES", 2 * entry_bytes)
    encoder.backend = backend = RecordingBackend(encoder.backend)
    for number in range(20):
        encoder.encode(f"text {number}")
        encoder.encode("shared")
        assert encoder.cached_bytes <= 4 * entry_bytes
    assert backend.encoded == [f"text {number}" for number in range(20)], "the text in use stays"
    held = list(encoder.cached_ids)
    long_text = "the prompt " * 100
    expected = PIPELINES["qwen"]().encode(long_text, add_special_tokens=False).ids
    for _ in range(2):
        assert encoder.encode(long_text) == expected
    assert backend.encoded[-2:] == [long_text, long_text]
    assert list(encoder.cached_ids) == held, "a text above the entry bound removes no other"


def test_a_handler_renders_the_ids_of_the_tokenizer_s_own_template_call(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    template = (
        "{% if tools %}<|im_start|>system\n{{ tools | tojson }}<|im_end|>\n{% endif %}"
        "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
        "<|im_start|>assistant\n{% if not thinking %}<think>\n\n</think>\n\n{% endif %}"
    )
    saved = trained(
        normalizers.NFC(), pre_tokenizers.ByteLevel(add_prefix_space=False), processors.ByteLevel(trim_offsets=False)
    )
    # A tokenizer file can keep the truncation of its last use; a chat render does not truncate.
    saved.enable_truncation(4)
    transformers.PreTrainedTokenizerFast(tokenizer_object=saved, chat_template=template).save_pretrained(tmp_path)
    tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path)
    handler = SGLangInferenceHandler("http://unused", model_path=str(tmp_path))
    messages = []
    for content in ("the <|im_end|> e", "\u0301 <think> user", "  the prompt\n", "the tokens"):
        messages.append({"role": "user", "content": content})
        for arguments in ({}, {"thinking": True}, {"truncation": True, "max_length": 5}):
            for tools in (None, [{"type": "function", "function": {"name": "read"}}]):
                request = {"messages": messages, "chat_template_kwargs": arguments}
                if tools is not None:
                    request["tools"] = tools
                expected = tokenizer.apply_chat_template(
                    messages, tools=tools, add_generation_prompt=True, return_dict=False, **arguments
                )
                assert handler._render_prompt(request) == expected, json.dumps(request)
    assert handler.prompt_encoder is not None
    # A supplied tokenizer keeps the full encode, and the handler never copies it: this one refuses a copy.
    tokenizer.connection_lock = threading.Lock()
    supplied = SGLangInferenceHandler("http://unused", model_path="", tokenizer=tokenizer)
    assert supplied._render_prompt({"messages": messages}) == handler._render_prompt({"messages": messages})
    supplied.load_tokenizers()
    assert supplied.prompt_encoder is None and supplied.decoding_tokenizer is tokenizer

    class OtherCall(transformers.PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    # CodeLlamaTokenizerFast of transformers 4 changes the text in encode_plus, which 5 does not have.
    class OtherEncode(transformers.PreTrainedTokenizerFast):
        def encode_plus(self, *args, **kwargs):
            return self(*args, **kwargs)

    for other in (OtherCall, OtherEncode):
        assert prompt_encoding.prompt_encoder(other.from_pretrained(tmp_path)) is None
    assert prompt_encoding.prompt_encoder(transformers.AutoTokenizer.from_pretrained(tmp_path)) is not None
    split = transformers.AutoTokenizer.from_pretrained(tmp_path, split_special_tokens=True)
    assert prompt_encoding.prompt_encoder(split) is None


def test_a_handler_refuses_a_prompt_without_a_token_with_the_error_of_the_full_encode(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    # The template renders the contents only, so an empty content gives a prompt without a token.
    template = "{% for message in messages %}{{ message.content }}{% endfor %}"
    transformers.PreTrainedTokenizerFast(tokenizer_object=trained(), chat_template=template).save_pretrained(tmp_path)
    with_encoder = SGLangInferenceHandler("http://unused", model_path=str(tmp_path))
    supplied = transformers.AutoTokenizer.from_pretrained(tmp_path)
    full_encode = SGLangInferenceHandler("http://unused", model_path="", tokenizer=supplied)
    request = {"messages": [{"role": "user", "content": ""}]}
    for handler in (with_encoder, full_encode):
        with pytest.raises(ValueError) as refusal:
            handler._render_prompt(request)
        assert str(refusal.value) == "chat template input_ids must be a non-empty integer list"
    assert with_encoder.prompt_encoder is not None and full_encode.prompt_encoder is None
    # The refusal comes from the prompt, not from the handler: the next prompt renders.
    request = {"messages": [{"role": "user", "content": "the prompt"}]}
    assert with_encoder._render_prompt(request) == full_encode._render_prompt(request) != []


def test_a_handler_whose_second_tokenizer_load_fails_makes_both_again_at_the_next_request(
    tmp_path, monkeypatch
) -> None:
    transformers = pytest.importorskip("transformers")
    template = "{% for message in messages %}{{ message.content }}<|im_end|>{% endfor %}"
    transformers.PreTrainedTokenizerFast(tokenizer_object=trained(), chat_template=template).save_pretrained(tmp_path)
    load = transformers.AutoTokenizer.from_pretrained
    loads = []

    def load_with_one_failure(*args, **kwargs):
        loads.append(args)
        if len(loads) == 2:
            raise OSError("the model storage does not answer")
        return load(*args, **kwargs)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_with_one_failure)
    handler = SGLangInferenceHandler("http://unused", model_path=str(tmp_path))
    request = {"messages": [{"role": "user", "content": "the prompt"}]}
    with pytest.raises(OSError, match="does not answer"):
        handler._render_prompt(request)
    assert handler._render_prompt(request)
    assert len(loads) == 4 and handler.prompt_encoder is not None
