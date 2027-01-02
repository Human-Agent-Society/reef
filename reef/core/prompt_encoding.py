"""Encode rendered chat prompts, and reuse the token IDs of text that an earlier prompt held too.

An agent sends its full history on each turn, so most of a prompt was in the prompt of the turn before it.
``PromptEncoder`` cuts a prompt at the tokenizer's added tokens, such as ``<|im_start|>``, and keeps the IDs of
each text between two cuts.

The IDs equal those of one encode of the full prompt, because the ``tokenizers`` library makes the same cuts. It
encodes a text in these steps (``AddedVocabulary::extract_and_normalize`` and
``TokenizerImpl::encode_single_sequence`` of version 0.23.3):

1. It cuts the text at each added token with ``normalized=False``, at the leftmost and then the longest match. The
   token becomes its ID.
2. It handles each text between two cuts alone: it normalizes the text, cuts it at the added tokens with
   ``normalized=True``, splits it into words and gives each word to the model.
3. It joins the IDs in order and runs the post-processor.

So the IDs of a text between two cuts depend on that text alone, except in the cases that ``cuts_keep_ids`` finds.
Versions before 0.23 can match a token in another step than its flag says, which ``cuts_follow_flags`` finds.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
import threading
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count, groupby
from typing import Any, NamedTuple, overload

import orjson
import tokenizers
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers

#: The mark inside a control token that is text (``reef.core.control_tokens``). An encoder cuts the prompt there and
#: drops the mark. Unicode reserves this character for the use inside one program.
TEXT_MARK = "\ufdd0"
#: The memory that one encoder keeps for texts and their token IDs. English text takes about 10 bytes per token.
CACHE_BYTES = 64 * 1024 * 1024
#: The largest entry that the cache keeps, so that one long text cannot remove all others.
CACHE_ENTRY_BYTES = CACHE_BYTES // 8
#: The measured size of one ``OrderedDict`` entry without its key and value.
DICTIONARY_ENTRY_BYTES = 92

#: The fields of a serialized ``tokenizers`` pipeline whose steps the module docstring describes.
PIPELINE_FIELDS = {
    "version",
    "truncation",
    "padding",
    "added_tokens",
    "normalizer",
    "pre_tokenizer",
    "post_processor",
    "decoder",
    "model",
}
#: Normalizers and pre-tokenizers that read only the text that they get. ``Metaspace`` is not one: its
#: ``prepend_scheme="first"`` reads the position of the text in the prompt.
TEXT_NORMALIZERS = {"NFC", "NFD", "NFKC", "NFKD", "Prepend", "Replace"}
TEXT_PRE_TOKENIZERS = {"ByteLevel", "Digits", "Punctuation", "Split"}

#: The declared arguments of ``apply_chat_template`` that change only the rendered text.
TEXT_ARGUMENTS = {"tools", "documents", "chat_template", "continue_final_message"}
#: The methods that ``apply_chat_template`` runs to encode its text, in ``transformers`` 4 and 5. A version has some
#: of them only.
ENCODE_METHODS = ("apply_chat_template", "__call__", "_call_one", "encode_plus", "_encode_plus", "_batch_encode_plus")


def pipeline_steps(step: Mapping[str, Any] | None, sequence_field: str) -> list[Mapping[str, Any]]:
    """The steps that a serialized pipeline ``step`` runs, in order: none for None, and for a ``Sequence`` the steps
    of each member of its ``sequence_field``."""
    if step is None:
        return []
    if step["type"] != "Sequence":
        return [step]
    return [inner for member in step[sequence_field] for inner in pipeline_steps(member, sequence_field)]


def keeps_encoded_ids(post_processor: Mapping[str, Any]) -> bool:
    """Whether a serialized ``post_processor`` step returns the IDs that it gets when it adds no special tokens."""
    if post_processor["type"] == "TemplateProcessing":
        return sum("Sequence" in piece for piece in post_processor["single"]) == 1
    return post_processor["type"] == "ByteLevel"


def cuts_keep_ids(pipeline: Mapping[str, Any]) -> bool:
    """Whether a text's IDs are those of its parts, cut at the added tokens with ``normalized=False``.

    ``pipeline`` is a serialized ``tokenizers`` pipeline. The result is False when one of these is true:

    - An added token at a cut has ``lstrip``, ``rstrip`` or ``single_word``: its match depends on the text beside it.
    - A normalizer or pre-tokenizer is not known to read only the text that it gets.
    - The model is not BPE, or it has a dropout, which gives other IDs on each call.
    - The post-processor can change the IDs without adding special tokens.
    - The pipeline has another format version or field than the ones that the module docstring describes.
    """
    if set(pipeline) != PIPELINE_FIELDS or pipeline["version"] != "1.0":
        return False
    model = pipeline["model"]
    normalizers = pipeline_steps(pipeline["normalizer"], "normalizers")
    pre_tokenizers = pipeline_steps(pipeline["pre_tokenizer"], "pretokenizers")
    post_processors = pipeline_steps(pipeline["post_processor"], "processors")
    return (
        not any(
            token["lstrip"] or token["rstrip"] or token["single_word"]
            for token in pipeline["added_tokens"]
            if not token["normalized"]
        )
        and all(step["type"] in TEXT_NORMALIZERS for step in normalizers)
        and all(step["type"] in TEXT_PRE_TOKENIZERS for step in pre_tokenizers)
        and all(keeps_encoded_ids(step) for step in post_processors)
        and model["type"] == "BPE"
        and model["dropout"] is None
    )


def longest_match_pattern(contents: Sequence[str]) -> str:
    """The regular expression that matches the longest of ``contents`` at a position.

    ``contents`` holds distinct, non-empty strings in sorted order. The expression branches on one character at a
    time, so its cost does not grow with the thousands of reserved tokens that some vocabularies have.
    """
    first, last = contents[0], contents[-1]
    # The order makes the prefix that these two share the prefix of all contents.
    prefix_length = next(
        (index for index, (left, right) in enumerate(zip(first, last, strict=False)) if left != right),
        len(first),
    )
    prefix = first[:prefix_length]
    endings = [content[prefix_length:] for content in contents if len(content) > prefix_length]
    if not endings:
        return re.escape(prefix)
    branches = "|".join(
        longest_match_pattern(list(branch)) for _, branch in groupby(endings, key=lambda ending: ending[0])
    )
    # The prefix is one of the contents itself when it has no ending.
    return f"{re.escape(prefix)}(?:{branches}){'?' if len(endings) < len(contents) else ''}"


def shared_length(left: str, right: str) -> int:
    """The number of characters at the start of ``left`` and ``right`` that are the same."""
    if right.startswith(left):
        return len(left)
    limit = min(len(left), len(right))
    shared = 0
    # Each step adds one binary digit of the length, the largest first, so all steps together read each text once.
    size = 1 << limit.bit_length()
    while size := size // 2:
        end = shared + size
        if end <= limit and left[shared:end] == right[shared:end]:
            shared = end
    return shared


class PromptCut(NamedTuple):
    """An added token in a prompt: its offsets ``start`` < ``end`` in the text, and the number of token IDs up to and
    with it, at least 1."""

    start: int
    end: int
    id_count: int


class TokenRun(NamedTuple):
    """The ``id_count`` token IDs of a text. ``json`` holds them in decimal with a comma between two, and is empty for
    none."""

    json: bytes
    id_count: int


def joined_json(runs: Iterable[TokenRun]) -> bytes:
    """The JSON array of the IDs of ``runs``, in order."""
    return b"[" + b",".join([run.json for run in runs if run.id_count]) + b"]"


class PromptIds(Sequence[int]):
    """The token IDs of one prompt, which hold their JSON array.

    Values: ``json`` is the array, such as ``b"[1,2]"``, and ``id_count`` the number of its IDs.
    Purpose: a model call sends the IDs to the engine as JSON, and reads only their number and the last few. So
    ``PromptEncoder.encode_prompt`` joins the JSON of the prompt's texts and makes no Python integers, which cost most of
    the time for a long prompt. ``tail`` reads the last IDs alone. Each other access to an ID reads all of them.
    """

    __slots__ = ("id_count", "json")

    def __init__(self, json: bytes, id_count: int) -> None:
        self.json = json
        self.id_count = id_count

    @classmethod
    def of(cls, ids: Sequence[int]) -> PromptIds:
        return cls(orjson.dumps(list(ids)), len(ids))

    def __len__(self) -> int:
        return self.id_count

    def ids(self) -> list[int]:
        """A new list of the IDs."""
        ids: list[int] = orjson.loads(self.json)
        return ids

    def tail(self, count: int) -> list[int]:
        """The last ``count`` IDs, or all of them when there are fewer."""
        if count >= self.id_count:
            return self.ids()
        end = len(self.json)
        for _ in range(count):
            end = self.json.rindex(b",", 0, end)
        ids: list[int] = orjson.loads(b"[" + self.json[end + 1 :]) if count else []
        return ids

    def __iter__(self) -> Iterator[int]:
        return iter(self.ids())

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> list[int]: ...

    def __getitem__(self, index: int | slice) -> int | list[int]:
        return self.ids()[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PromptIds):
            return self.json == other.json
        return self.ids() == other

    def __hash__(self) -> int:
        return hash(self.json)

    def __repr__(self) -> str:
        return f"PromptIds({self.ids()!r})"


@dataclass
class PromptTokens:
    """The token IDs of the latest of several prompts, each most often a longer form of the one before it.

    Values: ``ids`` are the IDs of the latest prompt, empty before the first. ``text`` is its text and ``cuts`` are its
    added tokens in order; both are empty when only its IDs are known (``replace`` from 0).
    Purpose: one trajectory has one. ``PromptEncoder.encode_next`` changes only the end that differs, so that all
    prompts of a conversation together cost one encode of the last one.
    """

    ids: list[int] = field(default_factory=list)
    text: str = ""
    cuts: list[PromptCut] = field(default_factory=list)

    def replace(
        self, start: int, end_ids: list[int], text: str = "", cuts: Iterable[PromptCut] = ()
    ) -> list[int] | None:
        """Make the IDs from position ``start`` on ``end_ids``, for the prompt ``text``, whose added tokens from there
        on are ``cuts``. Returns the IDs of the prompt before when the new ones do not start with them, else None."""
        ended = self.ids[start:]
        earlier = None if end_ids[: len(ended)] == ended else [*self.ids[:start], *ended]
        self.ids[start:] = end_ids
        self.text = text
        self.cuts[bisect_right(self.cuts, start, key=lambda cut: cut.id_count) :] = cuts
        return earlier


class PromptEncoder:
    """Encode texts with the IDs of one full encode, and encode a part that is in the cache only once.

    Values: ``backend`` is a ``tokenizers.Tokenizer`` that ``cuts_keep_ids`` and ``cuts_follow_flags`` accept. No
    other code changes it, so threads encode with it at the same time without a lock. ``added_token_ids`` maps the
    content of each added token of ``backend`` with ``normalized=False`` to its ID. The constructor reads it from
    ``backend``, and raises ``ValueError`` when it has no entry. ``cached_ids`` maps
    a text between two added tokens to its ``TokenRun``, the least recently used first. ``cached_bytes`` is the memory
    of its entries, at most ``CACHE_BYTES`` between two calls. ``lock`` guards both.

    ``encode(text)`` equals ``backend.encode(text, add_special_tokens=False).ids`` for a text without ``TEXT_MARK``.
    At each mark it cuts the text too, and the mark gives no ID. So a control token with a mark inside encodes as text
    (``reef.core.control_tokens``).
    Purpose: ``TokenNativeChatHandler`` and a task job's ``EngineChat`` each keep one for their tokenizer, and encode
    each rendered prompt with it.
    """

    def __init__(self, backend: Tokenizer) -> None:
        self.backend = backend
        self.added_token_ids: dict[str, int] = {
            token.content: token_id
            for token_id, token in backend.get_added_tokens_decoder().items()
            if not token.normalized
        }
        if not self.added_token_ids:
            raise ValueError("A prompt encoder needs an added token with normalized=False to cut the prompt at")
        self.longest_added_token = max(map(len, self.added_token_ids))
        self.added_token_pattern = re.compile(f"({longest_match_pattern(sorted(self.added_token_ids))})")
        # For a prompt with a mark only: it has no common first characters, so its search is six times slower.
        self.marked_pattern = re.compile(f"({longest_match_pattern(sorted({*self.added_token_ids, TEXT_MARK}))})")
        # A mark gives no ID.
        self.added_token_runs = {
            TEXT_MARK: TokenRun(b"", 0),
            **{content: TokenRun(b"%d" % token_id, 1) for content, token_id in self.added_token_ids.items()},
        }
        self.cached_ids: OrderedDict[str, TokenRun] = OrderedDict()
        self.cached_bytes = 0
        self.lock = threading.Lock()

    def encode(self, text: str) -> list[int]:
        """The token IDs of ``text``, without the special tokens that a post-processor adds."""
        return self.encode_prompt(text).ids()

    def encode_prompt(self, text: str) -> PromptIds:
        """``encode(text)`` as the JSON that an engine reads."""
        runs = self.token_runs(self.cut(text))
        return PromptIds(joined_json(runs), sum([run.id_count for run in runs]))

    def cut(self, text: str) -> list[str]:
        """The parts of ``text``: the added tokens and the marks are at the odd indices, and the texts between them,
        which can be empty, at the even ones."""
        return (self.marked_pattern if TEXT_MARK in text else self.added_token_pattern).split(text)

    def token_runs(self, parts: Sequence[str]) -> list[TokenRun]:
        """The IDs of each of ``parts``, a result of ``cut``."""
        text_runs = self.text_runs(parts[::2])
        added_runs = self.added_token_runs
        runs: list[TokenRun] = [TokenRun(b"", 0)] * len(parts)
        runs[::2] = [text_runs[part] for part in parts[::2]]
        runs[1::2] = [added_runs[part] for part in parts[1::2]]
        return runs

    def encode_next(self, tokens: PromptTokens, text: str) -> list[int] | None:
        """Make ``tokens`` those of ``text``. Returns the IDs that it had when the new ones do not start with them.

        It encodes ``text`` from the last added token before the first difference to ``tokens.text``. The match of an
        added token depends only on the text from its start, for the length of the longest added token. So when two
        texts agree up to there, they have the same matches up to that token, and the same IDs."""
        known = shared_length(tokens.text, text) - self.longest_added_token
        kept = bisect_right(tokens.cuts, known, key=lambda cut: cut.start)
        _, offset, id_count = tokens.cuts[kept - 1] if kept else PromptCut(0, 0, 0)
        parts = self.cut(text[offset:])
        runs = self.token_runs(parts)
        cuts = []
        end_count = id_count
        for index, (part, run) in enumerate(zip(parts, runs, strict=True)):
            end_count += run.id_count
            if index % 2 == 1 and part != TEXT_MARK:
                cuts.append(PromptCut(offset, offset + len(part), end_count))
            offset += len(part)
        end_ids: list[int] = orjson.loads(joined_json(runs))
        return tokens.replace(id_count, end_ids, text, cuts)

    def text_runs(self, parts: Iterable[str]) -> dict[str, TokenRun]:
        """The IDs of each of ``parts``, texts without an added token to cut at."""
        text_runs: dict[str, TokenRun] = {}
        missing = []
        with self.lock:
            for part in dict.fromkeys(parts):
                if part in self.cached_ids:
                    self.cached_ids.move_to_end(part)
                    text_runs[part] = self.cached_ids[part]
                else:
                    missing.append(part)
        encoded = {}
        for part in missing:
            # ``encode`` holds the GIL, and ``encode_batch_fast`` releases it. One batch of all parts takes more CPU
            # time than one encode of the full prompt, because each thread of the library fills a word cache.
            (encoding,) = self.backend.encode_batch_fast([part], add_special_tokens=False)
            ids = encoding.ids
            encoded[part] = TokenRun(orjson.dumps(ids)[1:-1], len(ids))
        text_runs.update(encoded)
        self.keep(encoded)
        return text_runs

    def keep(self, encoded: Mapping[str, TokenRun]) -> None:
        """Add the IDs of each text in ``encoded`` to the cache, then remove the least recently used entries above
        ``CACHE_BYTES``. An entry above ``CACHE_ENTRY_BYTES`` is not added."""
        with self.lock:
            for text, run in encoded.items():
                entry_bytes = self.entry_bytes(text, run)
                if text not in self.cached_ids and entry_bytes <= CACHE_ENTRY_BYTES:
                    self.cached_ids[text] = run
                    self.cached_bytes += entry_bytes
            while self.cached_bytes > CACHE_BYTES:
                self.cached_bytes -= self.entry_bytes(*self.cached_ids.popitem(last=False))

    @staticmethod
    def entry_bytes(text: str, run: TokenRun) -> int:
        """The memory of one cache entry."""
        return sys.getsizeof(text) + sys.getsizeof(run) + sys.getsizeof(run.json) + DICTIONARY_ENTRY_BYTES


def matches_by_flags() -> bool:
    """Whether the installed ``tokenizers`` matches each added token by the flags that it serializes, as it does since
    version 0.23."""
    return tuple(int(number) for number in tokenizers.__version__.split(".")[:2]) >= (0, 23)


def cuts_follow_flags(backend: Tokenizer, added_tokens: Sequence[Mapping[str, Any]]) -> bool:
    """Whether step 1 of the module docstring matches each of ``added_tokens`` with ``normalized=False``, and no other.

    ``backend`` is a ``tokenizers.Tokenizer``, and ``added_tokens`` are the added tokens that it serializes. Since
    version 0.23 the library matches by the flags that it serializes. Before, a token that is added again with another
    flag keeps the match of its first flag, and the library serializes the second one. ``transformers`` adds a token
    again when ``tokenizer.json`` and ``tokenizer_config.json`` disagree."""
    if matches_by_flags():
        # The check below would change the text that these versions decode for some added tokens.
        return True
    normalizer = backend.normalizer
    # This normalizer removes all text, so only a token that is matched before the normalizer runs gives its ID.
    backend.normalizer = tokenizers.normalizers.Replace(tokenizers.Regex(r"[\s\S]"), "")
    encodings = backend.encode_batch_fast([token["content"] for token in added_tokens], add_special_tokens=False)
    backend.normalizer = normalizer
    return all(
        (encoding.ids == [token["id"]]) != token["normalized"]
        for token, encoding in zip(added_tokens, encodings, strict=True)
    )


def is_python_step(step: normalizers.Normalizer | pre_tokenizers.PreTokenizer | None) -> bool:
    """Whether the normalizer or pre-tokenizer ``step`` is, or holds, a step written in Python (``custom``). The library
    cannot serialize such a step, and gives it the type of the base class."""
    if isinstance(step, (normalizers.Sequence, pre_tokenizers.Sequence)):
        members = []
        for index in count():
            try:
                members.append(step[index])
            except IndexError:
                return any(is_python_step(member) for member in members)
    return type(step) in (normalizers.Normalizer, pre_tokenizers.PreTokenizer)


def pipeline_encoder(backend: Tokenizer) -> PromptEncoder | None:
    """The encoder of ``backend``, or None when it has a normalizer or pre-tokenizer written in Python, when
    ``cuts_keep_ids`` or ``cuts_follow_flags`` refuses it, or when it has no added token to cut at. The encoder takes
    ``backend`` over: it turns off truncation and padding, which a tokenizer file can set and a chat render does not
    use."""
    if is_python_step(backend.normalizer) or is_python_step(backend.pre_tokenizer):
        return None
    # An encode does not use the decoder, and the library cannot serialize a decoder that is written in Python.
    decoder = backend.decoder
    backend.decoder = None
    pipeline = json.loads(backend.to_str())
    backend.decoder = decoder
    added_tokens = pipeline["added_tokens"]
    if all(token["normalized"] for token in added_tokens) or not cuts_keep_ids(pipeline):
        return None
    backend.no_truncation()
    backend.no_padding()
    if not cuts_follow_flags(backend, added_tokens):
        return None
    return PromptEncoder(backend)


def encode_method_owners(tokenizer_type: type) -> list[type | None]:
    """The class that defines each of ``ENCODE_METHODS`` for ``tokenizer_type``, or None for a method that it lacks."""
    return [next((owner for owner in tokenizer_type.__mro__ if name in vars(owner)), None) for name in ENCODE_METHODS]


def encoding_backend(tokenizer: object) -> Tokenizer | None:
    """The ``tokenizers`` backend with which ``tokenizer.apply_chat_template`` encodes its text, or None when it does
    more than that: for a tokenizer that is not a ``transformers`` fast one, one whose class defines a method of
    ``ENCODE_METHODS`` itself (``CodeLlamaTokenizerFast`` changes ``encode_plus``), one that splits special tokens, or
    one that encodes control tokens in a message as text (``sanitize_control_tokens``, which only newer versions of
    ``transformers`` set)."""
    from transformers import PreTrainedTokenizerFast

    if (
        not isinstance(tokenizer, PreTrainedTokenizerFast)
        or encode_method_owners(type(tokenizer)) != encode_method_owners(PreTrainedTokenizerFast)
        or tokenizer.split_special_tokens
        or vars(tokenizer).get("sanitize_control_tokens")
    ):
        return None
    backend: Tokenizer = tokenizer.backend_tokenizer
    return backend


def prompt_encoder(tokenizer: object) -> PromptEncoder | None:
    """The encoder for the prompts that ``tokenizer.apply_chat_template`` renders, or None for a tokenizer that needs
    the full encode: one that ``encoding_backend`` or ``pipeline_encoder`` refuses. The encoder takes ``tokenizer``
    over, which may then only decode."""
    backend = encoding_backend(tokenizer)
    return None if backend is None else pipeline_encoder(backend)


def copied_prompt_encoder(tokenizer: object) -> PromptEncoder | None:
    """``prompt_encoder`` with a copy of the backend, for a ``tokenizer`` that other code still encodes with.

    None also for a backend with a step written in Python, which has no copy, and with a version of ``tokenizers``
    whose copy can match an added token by another flag than the original does (``matches_by_flags``)."""
    # An instance of a ``transformers`` tokenizer exists only after that import, which a fake tokenizer does not need.
    if "transformers" not in sys.modules or not matches_by_flags():
        return None
    backend = encoding_backend(tokenizer)
    if (
        backend is None
        or is_python_step(backend.normalizer)
        or is_python_step(backend.pre_tokenizer)
        # A decoder written in Python has the type of the base class, and no sequence of decoders can hold one.
        or type(backend.decoder) is decoders.Decoder
    ):
        return None
    return pipeline_encoder(Tokenizer.from_str(backend.to_str()))


def shapes_only_text(apply_chat_template: Callable[..., object], template_arguments: Mapping[str, Any]) -> bool:
    """Whether ``template_arguments`` of the method ``apply_chat_template`` of a tokenizer change only the text that it
    renders.

    An argument that the method declares itself, such as ``truncation``, can change the encode too. Each other
    argument is a variable of the template."""
    declared = inspect.signature(apply_chat_template).parameters.keys()
    return (declared - TEXT_ARGUMENTS).isdisjoint(template_arguments)
