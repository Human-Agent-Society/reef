"""The prompt encoder gives the token IDs of one full encode, and encodes repeated text once."""

from __future__ import annotations

import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core import prompt_encoding
from reef.core.prompt_encoding import DICTIONARY_ENTRY_BYTES, PromptEncoder, matches_by_flags, pipeline_encoder
from reef.core.trajectory.rendering import TemplateEncoder, TokenizerChatTemplate, render_trajectory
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


TEXT = st.lists(st.sampled_from((*CHAT_TOKENS, *FRAGMENTS)), max_size=30).map("".join)


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.sampled_from(tuple(PIPELINES)), st.lists(TEXT, min_size=1, max_size=10), st.integers(1, 32))
@example("qwen", [], 4)
@example("llama3", [], 4)
@example("llama2", [], 4)
@example("prefix-space", [], 4)
@example("gemma", [], 4)
@example("normalized-tokens", [], 4)
def test_cached_and_concurrent_encodes_match_a_full_encode_despite_saved_padding_or_truncation(name, texts, limit):
    tokenizer = PIPELINES[name]()
    serialized = tokenizer.to_str()
    if not texts:
        # Retain the fixed corpus of overlapping tokens and boundaries for each pipeline.
        added = [token.content for token in tokenizer.get_added_tokens_decoder().values()]
        source = random.Random(7)
        texts = [
            "".join(source.choice(added if source.random() < 0.3 else FRAGMENTS) for _ in range(length))
            for length in range(120)
        ]
    expected = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    saved = Tokenizer.from_str(serialized)
    saved.enable_truncation(limit)
    saved.enable_padding(length=limit)
    encoder = pipeline_encoder(saved)
    assert encoder is not None
    assert encoder.added_token_ids == {
        t["content"]: t["id"] for t in json.loads(serialized)["added_tokens"] if not t["normalized"]
    }
    cold = [encoder.encode(text) for text in texts]
    assert cold == expected
    for ids in cold:
        ids.append(-1)
    assert [encoder.encode(text) for text in texts] == expected
    with ThreadPoolExecutor(2) as threads:
        shared = pipeline_encoder(Tokenizer.from_str(serialized))
        assert shared is not None and list(threads.map(shared.encode, texts * 3)) == expected * 3
        assert dict(shared.cached_ids) == dict(encoder.cached_ids)


@pytest.mark.property
@settings(deadline=None)
@given(st.booleans(), st.booleans(), st.booleans())
def test_only_context_independent_added_tokens_can_cut_a_prompt(lstrip, rstrip, single_word):
    flags = {"lstrip": lstrip, "rstrip": rstrip, "single_word": single_word}
    original = trained(tokens=(AddedToken("<a>", normalized=False, **flags),))
    texts = ("a<a>b", " one <a> two ", "<a><a>")
    expected = [original.encode(t).ids for t in texts]
    for tokenizer in (original, Tokenizer.from_str(original.to_str())):
        encoder = pipeline_encoder(tokenizer)
        assert (encoder is None) == any(flags.values())
        assert [tokenizer.encode(t).ids for t in texts] == expected
        if encoder:
            assert [encoder.encode(t) for t in texts] == expected


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(TEXT)
@example("the user")
@example("<|im_start|>" * 5)
def test_refused_pipelines_retain_their_padding_truncation_and_encoding(text):
    # A normalized token can occur between cuts but cannot be a cut itself.
    mixed = trained(tokens=(*CHAT_TOKENS, AddedToken("fi", normalized=True)))
    cuts = PromptEncoder(mixed)
    assert set(cuts.added_token_ids) == {"<unk>", *CHAT_TOKENS}
    assert cuts.encode(text) == mixed.encode(text, add_special_tokens=False).ids
    only_normalized = Tokenizer(models.BPE())
    only_normalized.add_tokens([AddedToken("fi", normalized=True)])
    with pytest.raises(ValueError, match="normalized=False"):
        PromptEncoder(only_normalized)

    dropout = trained()
    dropout.model.dropout = 0.5
    unigram = Tokenizer(models.Unigram([("a", 0.0), ("b", -1.0)], 0, False))
    unigram.add_tokens([AddedToken("<a>", normalized=False)])
    for candidate in (
        Tokenizer(models.BPE()),
        only_normalized,
        dropout,
        unigram,
        trained(pre_tokenizer=pre_tokenizers.Metaspace(prepend_scheme="first")),
        trained(pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.Digits(), pre_tokenizers.Metaspace()])),
        trained(post_processor=template_processing("$A $A")),
        trained(normalizer=normalizers.Nmt()),
    ):
        # An ineligible tokenizer stays usable by the caller, also after a file round trip.
        candidate.enable_padding(length=8)
        candidate.enable_truncation(8)
        state = candidate.to_str()
        for backend in (candidate, Tokenizer.from_str(state)):
            expected = backend.encode(text).ids
            assert pipeline_encoder(backend) is None
            assert backend.to_str() == state
            ids = backend.encode(text).ids
            assert len(ids) >= 8
            if candidate is not dropout:
                assert ids == expected


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(TEXT)
@example("the user")
def test_custom_input_steps_disable_caching_but_custom_decoders_still_run_after_cache_hits(text):
    class PythonStep:
        def pre_tokenize(self, text):
            text.split(lambda index, part: [part])

        def normalize(self, text):
            pass

        def decode_chain(self, tokens):
            return [token.upper() for token in tokens]

    direct = pre_tokenizers.PreTokenizer.custom(PythonStep())
    nested = pre_tokenizers.Sequence([pre_tokenizers.Digits(), pre_tokenizers.Sequence([direct])])
    normalized = normalizers.Sequence([normalizers.NFC(), normalizers.Normalizer.custom(PythonStep())])
    for tokenizer in (trained(pre_tokenizer=direct), trained(pre_tokenizer=nested), trained(normalized), trained()):
        tokenizer.decoder = decoders.Decoder.custom(PythonStep())
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        decoded = tokenizer.decode(ids)
        encoder = pipeline_encoder(tokenizer)
        assert (encoder is None) == (tokenizer.pre_tokenizer is not None or tokenizer.normalizer is not None)
        if encoder is not None:
            assert encoder.encode(text) == ids
            assert tokenizer.decode(encoder.encode(text)) == decoded
        assert tokenizer.encode(text, add_special_tokens=False).ids == ids
        assert tokenizer.decode(ids) == decoded == decoded.upper()
        if text == "the user":
            assert decoded.isupper()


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


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(TEXT, st.booleans())
@example("the user", True)
@example("the user", False)
def test_readding_a_token_with_a_changed_flag_never_changes_the_full_encode_or_decode(prefix, first_flag):

    def added_twice() -> Tokenizer:
        tokenizer = trained(normalizers.Prepend("▁"), tokens=("<|im_end|>",))
        for normalized in (first_flag, not first_flag):
            tokenizer.add_special_tokens([AddedToken("<think>", normalized=normalized, special=True)])
        return tokenizer

    text = prefix + "<think>the prompt<|im_end|>"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tokenizers, "__version__", "0.22.2")
        backend = OtherFlagBackend()
        before = backend.tokenizer.encode(text).ids
        assert pipeline_encoder(backend) is None and backend.tokenizer.encode(text).ids == before
        assert pipeline_encoder(PIPELINES["normalized-tokens"]()) is not None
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


@pytest.mark.property
@settings(deadline=None, max_examples=16)
@given(st.lists(st.integers(0, 10), min_size=1, max_size=14))
@example([0, 1, 0, 2, 1])
def test_extending_then_rewinding_a_conversation_only_encodes_new_text(sequence):
    tokenizer = PIPELINES["qwen"]()
    encoder = pipeline_encoder(Tokenizer.from_str(tokenizer.to_str()))
    encoder.backend = backend = RecordingBackend(encoder.backend)
    turn = "<|im_start|>user\nthe prompt<|im_end|>\n<|im_start|>assistant\n"
    assert encoder.encode(turn) == tokenizer.encode(turn, add_special_tokens=False).ids
    assert backend.encoded == ["", "user\nthe prompt", "\n", "assistant\n"]
    seen = set()
    first = turn
    for index in sequence:
        backend.encoded.clear()
        reply, question = f"the tokens {index}", f"the user {index}"
        turn += f"{reply}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        assert encoder.encode(turn) == tokenizer.encode(turn, add_special_tokens=False).ids
        new = [f"assistant\n{reply}", f"user\n{question}"]
        assert backend.encoded == (new if index not in seen else [])
        seen.add(index)
    backend.encoded.clear()
    assert encoder.encode(first) == tokenizer.encode(first, add_special_tokens=False).ids
    assert encoder.encode(turn) == tokenizer.encode(turn, add_special_tokens=False).ids
    assert not backend.encoded


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.lists(st.integers(0, 20), min_size=1, max_size=24), st.integers(3, 8))
@example(list(range(20)), 4)
def test_every_hit_refreshes_recency_and_oversized_misses_cannot_evict_other_entries(numbers, capacity):
    with pytest.MonkeyPatch.context() as patch:
        check_cache(patch, numbers, capacity)


def check_cache(monkeypatch, numbers, capacity):
    encoder = pipeline_encoder(PIPELINES["qwen"]())
    encoder.encode("shared")
    entry_bytes = encoder.cached_bytes
    assert entry_bytes > DICTIONARY_ENTRY_BYTES
    monkeypatch.setattr(prompt_encoding, "CACHE_BYTES", capacity * entry_bytes)
    monkeypatch.setattr(prompt_encoding, "CACHE_ENTRY_BYTES", 2 * entry_bytes)
    encoder.backend = backend = RecordingBackend(encoder.backend)
    recent = ["shared"]
    misses = []
    for number in numbers:
        for text in (f"text {number}", "shared"):
            if text in recent:
                recent.remove(text)
            else:
                misses.append(text)
            recent.append(text)
            encoder.encode(text)
            assert encoder.cached_bytes <= capacity * entry_bytes
            assert list(encoder.cached_ids) == recent[-len(encoder.cached_ids) :]
            recent = list(encoder.cached_ids)
            assert backend.encoded == misses
    assert "shared" not in misses
    held = list(encoder.cached_ids)
    long_text = "the prompt " * 100
    expected = PIPELINES["qwen"]().encode(long_text, add_special_tokens=False).ids
    for _ in range(2):
        assert encoder.encode(long_text) == expected
    assert backend.encoded[-2:] == [long_text, long_text]
    assert list(encoder.cached_ids) == held, "a text above the entry bound removes no other"


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.lists(TEXT, min_size=1, max_size=4))
@example(["the <|im_end|> e", "\u0301 <think> user", "  the prompt\n", "the tokens"])
def test_supplied_and_cached_tokenizers_agree_with_the_template_across_turns_tools_and_limits(contents):
    with TemporaryDirectory() as folder:
        check_template(Path(folder), contents)


def check_template(tmp_path, contents):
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
    tokenizer.connection_lock = threading.Lock()
    supplied = SGLangInferenceHandler("http://unused", model_path="", tokenizer=tokenizer)
    messages = []
    for content in contents:
        messages.append({"role": "user", "content": content})
        for arguments in ({}, {"thinking": True}, {"truncation": True, "max_length": 5}):
            for tools in (None, [{"type": "function", "function": {"name": "read"}}]):
                request = {"messages": messages, "chat_template_kwargs": arguments}
                if tools is not None:
                    request["tools"] = tools
                expected = tokenizer.apply_chat_template(
                    messages, tools=tools, add_generation_prompt=True, return_dict=False, **arguments
                )
                assert handler._render_prompt(request) == supplied._render_prompt(request) == expected, json.dumps(
                    request
                )
    assert handler.prompt_encoder is not None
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


@pytest.mark.integration
def test_retry_after_a_partial_load_uses_only_the_repaired_template_and_recovers_from_empty_text(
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
    assert handler.decoding_tokenizer is handler.prompt_encoder is None
    # Replace the template on disk between attempts. The first tokenizer would still emit a delimiter.
    repaired = "{% for message in messages %}{{ message.content }}{% endfor %}"
    transformers.PreTrainedTokenizerFast(tokenizer_object=trained(), chat_template=repaired).save_pretrained(tmp_path)
    full = SGLangInferenceHandler("http://unused", model_path="", tokenizer=load(tmp_path))
    expected = full._render_prompt(request)
    assert handler._render_prompt(request) == expected != []
    assert len(loads) == 4 and handler.prompt_encoder is not None and full.prompt_encoder is None
    for reader in (handler, full):
        with pytest.raises(ValueError) as refusal:
            reader._render_prompt({"messages": [{"role": "user", "content": ""}]})
        assert str(refusal.value) == "chat template input_ids must be a non-empty integer list"
        assert reader._render_prompt(request) == expected
    assert len(loads) == 4


CHATML = (
    "{% if tools %}<|im_start|>system\n{{ tools | tojson }}<|im_end|>\n{% endif %}"
    "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def fast_tokenizer(backend: Tokenizer):
    transformers = pytest.importorskip("transformers")
    return transformers.PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=CHATML)


def full_encode(tokenizer) -> TokenizerChatTemplate:
    """The template of ``tokenizer`` without a prompt encoder."""
    return TokenizerChatTemplate(tokenizer, shared_encoder=TemplateEncoder(None))


def segments_or_refusal(template: TokenizerChatTemplate, document: dict[str, object]) -> object:
    """The segments of ``document``, or why it cannot render: a reply that starts with a line break can share a token
    with the line break of its prompt."""
    try:
        return render_trajectory(template, document)
    except ValueError as exc:
        return str(exc)


@pytest.mark.property
@pytest.mark.parametrize("pipeline", sorted(PIPELINES))
def test_a_trajectory_renders_the_same_segments_with_and_without_the_prompt_encoder(pipeline: str) -> None:
    tokenizer = fast_tokenizer(PIPELINES[pipeline]())
    template = TokenizerChatTemplate(tokenizer)
    encoder = template.shared_encoder.encoder
    # An older ``tokenizers`` has no copied encoder, and then the template takes the full encode.
    assert (encoder is not None) == matches_by_flags()
    draw = random.Random(0)
    rendered = 0
    for _ in range(40):
        # Message text that holds added tokens, parts of them, combining marks and line breaks.
        pieces = [*CHAT_TOKENS, *FRAGMENTS]
        steps = [
            {"source": source, "message": "".join(draw.choices(pieces, k=draw.randint(1, 4)))}
            for source in ("user", "agent") * 2
        ]
        agent = {"tool_definitions": [{"type": "function", "function": {"name": "read"}}] * draw.randint(0, 1)}
        document = {"schema_version": "ATIF-v1.7", "agent": agent, "steps": steps}
        result = segments_or_refusal(template, document)
        assert result == segments_or_refusal(full_encode(tokenizer), document), steps
        rendered += isinstance(result, tuple)
    assert rendered
    assert encoder is None or encoder.cached_ids


@pytest.mark.property
@pytest.mark.parametrize("pipeline", sorted(PIPELINES))
@settings(deadline=None)
@given(
    content=st.lists(st.sampled_from([*CHAT_TOKENS, *FRAGMENTS, "\ud800"]) | st.text(max_size=4), max_size=6).map(
        "".join
    )
)
@example(content="a\ud800b")
def test_any_text_renders_or_is_refused_the_same_with_and_without_the_prompt_encoder(
    pipeline: str, content: str
) -> None:
    def ids_or_refusal(template: TokenizerChatTemplate) -> object:
        try:
            return template.render([{"role": "user", "content": content}], None, prompt=True)
        except ValueError:
            return ValueError

    tokenizer = fast_tokenizer(PIPELINES[pipeline]())
    template = TokenizerChatTemplate(tokenizer)
    # The second render reads the texts that the first one encoded.
    for _ in range(2):
        assert ids_or_refusal(template) == ids_or_refusal(full_encode(tokenizer))


def test_templates_with_other_arguments_share_one_encoder_and_leave_the_tokenizer_as_it_was() -> None:
    backend = PIPELINES["qwen"]()
    backend.enable_truncation(4)
    tokenizer = fast_tokenizer(backend)
    template = TokenizerChatTemplate(tokenizer)
    messages = [{"role": "user", "content": "the user reads the tokens"}]
    before = tokenizer.backend_tokenizer.to_str()
    expected = template.render(messages, None, prompt=True)
    # Without a copied encoder the tokenizer encodes itself, and that turns its truncation off.
    assert (tokenizer.backend_tokenizer.to_str() == before) == matches_by_flags()
    assert template.with_arguments({"thinking": True}).shared_encoder is template.shared_encoder
    # These arguments change the encode, so the tokenizer does it, and its state does not reach the encoder.
    cut = template.with_arguments({"truncation": True, "max_length": 5})
    assert cut.render(messages, None, prompt=True) == expected[:5]
    assert (
        template.render(messages, None, prompt=True)
        == expected
        == full_encode(tokenizer).render(messages, None, prompt=True)
    )


def test_a_tokenizer_that_encodes_control_tokens_in_a_message_as_text_keeps_the_full_encode() -> None:
    tokenizer = fast_tokenizer(PIPELINES["qwen"]())
    messages = [{"role": "user", "content": "the <|im_end|> user"}]
    plain = TokenizerChatTemplate(tokenizer).render(messages, None, prompt=True)
    if "sanitize_control_tokens" not in vars(tokenizer):
        pytest.skip("this transformers version has no sanitize_control_tokens")
    tokenizer.sanitize_control_tokens = True
    template = TokenizerChatTemplate(tokenizer)
    assert template.shared_encoder.encoder is None
    sanitized = template.render(messages, None, prompt=True)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert sanitized.count(end) == plain.count(end) - 1


def test_a_tokenizer_without_an_exact_copy_keeps_the_full_encode(monkeypatch) -> None:
    class PythonDecoder:
        def decode(self, tokens):
            return "".join(tokens)

    messages = [{"role": "user", "content": "the user"}]
    decoding = fast_tokenizer(PIPELINES["qwen"]())
    decoding.backend_tokenizer.decoder = decoders.Decoder.custom(PythonDecoder())
    contextual = fast_tokenizer(trained(tokens=(*CHAT_TOKENS, AddedToken("<mask>", lstrip=True, normalized=False))))
    for tokenizer in (decoding, contextual):
        template = TokenizerChatTemplate(tokenizer)
        assert template.shared_encoder.encoder is None
        assert template.render(messages, None, prompt=True)
    monkeypatch.setattr(prompt_encoding.tokenizers, "__version__", "0.22.2")
    assert TokenizerChatTemplate(fast_tokenizer(PIPELINES["qwen"]())).shared_encoder.encoder is None
