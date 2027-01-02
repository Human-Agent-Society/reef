"""The token IDs of the calls in trajectory nodes, each ID stored once.

An engine returns the IDs of the whole prompt with each call, and the prompt of a call is mostly the prompt and the
completion of the call before it. So a trajectory node stores the IDs apart from its call (``detach_token_ids``): of its
prompt only the part that its parent node does not hold, and its completion. ``attach_token_ids`` puts them back.

The *sequence* of a node is its prompt IDs followed by its completion IDs, and it is empty for a node without IDs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from array import array
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TypeGuard

from reef.protocol.base import JsonValue, ReefError

#: The names under which engines and Reef give the IDs of a prompt and of a completion.
PROMPT_KEYS = frozenset({"prompt_token_ids"})
COMPLETION_KEYS = frozenset({"token_ids", "completion_token_ids", "response_token_ids"})
#: A template can end a prompt with a few tokens that the next prompt does not repeat, such as an open thinking block.
#: A node marks its sequence this many tokens before the end of its prompt too.
PROMPT_TAIL = 16

#: The keys and list indexes that lead to a value in a JSON value.
JsonPath = tuple[str | int, ...]


@dataclass(frozen=True)
class CallTokenIds:
    """The token IDs of one call and the places that they have in it.

    Values: ``prompt`` and ``completion`` are lists of ints, and one of them at least is not empty. ``prompt_at`` and
    ``completion_at`` are the paths of the places that hold each list in the object of a node's ``call_json``.
    """

    prompt: list[int]
    completion: list[int]
    prompt_at: tuple[JsonPath, ...]
    completion_at: tuple[JsonPath, ...]

    @property
    def sequence(self) -> list[int]:
        return [*self.prompt, *self.completion]


@dataclass(frozen=True)
class StoredTokenIds:
    """What a node stores of its ``CallTokenIds``.

    Values: the prompt is the first ``shared`` IDs of the parent's sequence, then ``prompt``. ``marks`` holds pairs of
    a positive length and the SHA-256 of that many first IDs of the node's own sequence, the whole one first.
    """

    shared: int
    prompt: list[int]
    completion: list[int]
    prompt_at: tuple[JsonPath, ...]
    completion_at: tuple[JsonPath, ...]
    marks: tuple[tuple[int, str], ...]

    def to_json(self) -> str:
        """The ``tokens_json`` of the node."""
        fields = {
            "shared": self.shared,
            "prompt": self.prompt,
            "completion": self.completion,
            "prompt_at": self.prompt_at,
            "completion_at": self.completion_at,
        }
        return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))

    def marks_json(self) -> str:
        """The ``token_marks`` of the node."""
        return json.dumps(self.marks, separators=(",", ":"))

    @classmethod
    def from_json(cls, tokens_json: str, marks_json: str) -> StoredTokenIds:
        fields = json.loads(tokens_json)
        return cls(
            fields["shared"],
            fields["prompt"],
            fields["completion"],
            tuple(tuple(path) for path in fields["prompt_at"]),
            tuple(tuple(path) for path in fields["completion_at"]),
            read_marks(marks_json),
        )

    def resolved(self, shared_ids: Sequence[int]) -> CallTokenIds:
        """The IDs of the call, where ``shared_ids`` are its first ``shared`` ones. ``ReefError``: they are not the IDs
        that the call had."""
        found = CallTokenIds([*shared_ids, *self.prompt], self.completion, self.prompt_at, self.completion_at)
        sequence = found.sequence
        if self.marks[0] != (len(sequence), prefix_sha256(sequence, [len(sequence)])[len(sequence)]):
            raise ReefError("the stored token IDs of a call are damaged")
        return found


def read_marks(marks_json: str) -> tuple[tuple[int, str], ...]:
    """The ``marks`` of a node's ``token_marks``."""
    return tuple((int(length), str(digest)) for length, digest in json.loads(marks_json))


def prefix_sha256(ids: Sequence[int], lengths: Iterable[int]) -> dict[int, str]:
    """The SHA-256 of the first ``length`` of ``ids``, as little-endian 64-bit integers, for each of ``lengths`` that
    ``ids`` has. It reads ``ids`` once."""
    packed = array("q", ids)
    if sys.byteorder == "big":
        packed.byteswap()
    content = memoryview(packed)
    digest = hashlib.sha256()
    found: dict[int, str] = {}
    start = 0
    for length in sorted(set(lengths)):
        if length <= len(ids):
            digest.update(content[start:length])
            found[length] = digest.hexdigest()
            start = length
    return found


def is_token_ids(value: object) -> TypeGuard[list[int]]:
    """Whether ``value`` is a non-empty list of ints, none a bool, that fit 64 bits."""
    if not isinstance(value, list) or not value or set(map(type, value)) != {int}:
        return False
    return min(value) >= -(2**63) and max(value) < 2**63


def id_lists(value: JsonValue, path: JsonPath = ()) -> Iterator[tuple[JsonPath, list[int]]]:
    """The path and the value of each list of token IDs in ``value`` whose key is one of the names above."""
    items: Iterator[tuple[str | int, JsonValue]]
    if isinstance(value, dict):
        items = iter(value.items())
    elif isinstance(value, list):
        items = iter(enumerate(value))
    else:
        return
    for key, child in items:
        # A patch of a response keeps a new value under "=" (``reef.core.trajectory.payloads.patch_of``).
        name = path[-1] if key == "=" and path else key
        if (name in PROMPT_KEYS or name in COMPLETION_KEYS) and is_token_ids(child):
            yield (*path, key), child
        elif isinstance(child, (dict, list)):
            yield from id_lists(child, (*path, key))


def name_of(path: JsonPath) -> str | int:
    """The name of the value at ``path``, without the "=" of a patch."""
    return path[-2] if path[-1] == "=" else path[-1]


def detach_token_ids(call: JsonValue) -> tuple[JsonValue, CallTokenIds] | None:
    """A copy of ``call``, the object of a node's ``call_json``, without its token IDs, and the IDs; or None when it
    has none. Each place that held them holds None in the copy, so the copy keeps the order of the keys. ``call`` does
    not change, and the copy shares its other values.

    The prompt IDs are the first list with the name of prompt IDs, and the completion IDs likewise. Another list stays
    in the call when it is not equal to them, as the IDs of a second choice do."""
    prompts: list[tuple[JsonPath, list[int]]] = []
    completions: list[tuple[JsonPath, list[int]]] = []
    for path, ids in id_lists(call):
        (prompts if name_of(path) in PROMPT_KEYS else completions).append((path, ids))
    if not prompts and not completions:
        return None
    prompt = prompts[0][1] if prompts else []
    completion = completions[0][1] if completions else []
    found = CallTokenIds(
        prompt,
        completion,
        tuple(path for path, ids in prompts if ids == prompt),
        tuple(path for path, ids in completions if ids == completion),
    )
    for path in (*found.prompt_at, *found.completion_at):
        call = with_value(call, path, None)
    return call, found


def attach_token_ids(call: JsonValue, found: CallTokenIds) -> JsonValue:
    """The call from which ``detach_token_ids`` took the IDs ``found``. Each place gets its own list."""
    for paths, ids in ((found.prompt_at, found.prompt), (found.completion_at, found.completion)):
        for path in paths:
            call = with_value(call, path, list(ids))
    return call


def with_value(value: JsonValue, path: JsonPath, new: JsonValue) -> JsonValue:
    """``value`` with ``new`` at ``path``. It copies only the objects and lists on the path. ``ReefError``: ``value`` has
    no such place."""
    if not path:
        return new
    key, rest = path[0], path[1:]
    if isinstance(value, dict) and isinstance(key, str) and key in value:
        return {**value, key: with_value(value[key], rest, new)}
    if isinstance(value, list) and isinstance(key, int) and key < len(value):
        return [*value[:key], with_value(value[key], rest, new), *value[key + 1 :]]
    raise ReefError("the stored token IDs of a call have no place in it")


def stored_token_ids(
    found: CallTokenIds, parent_marks: Sequence[tuple[int, str]] = (), parent_sequence: Sequence[int] | None = None
) -> StoredTokenIds | None:
    """What a node stores for ``found``. ``parent_marks`` are the marks of its parent, longest first, and
    ``parent_sequence`` is the sequence of its parent or None; without a parent that has IDs, neither is given.

    The marks tell without the sequence that the prompt continues the parent's IDs. Any other prompt, such as one after
    a compaction, is compared with the sequence, so the result is None when the marks do not match and it is None."""
    sequence = found.sequence
    prompt_length = len(found.prompt)
    lengths = [length for length in (len(sequence), prompt_length, prompt_length - PROMPT_TAIL) if length > 0]
    digests = prefix_sha256(sequence, [*lengths, *(length for length, _ in parent_marks)])
    shared = next(
        (length for length, digest in parent_marks if length <= prompt_length and digests.get(length) == digest), 0
    )
    if not shared and parent_marks and parent_sequence is None:
        return None
    if not shared and parent_sequence is not None:
        shared = shared_length(found.prompt, parent_sequence)
    return StoredTokenIds(
        shared,
        found.prompt[shared:],
        found.completion,
        found.prompt_at,
        found.completion_at,
        tuple((length, digests[length]) for length in dict.fromkeys(lengths)),
    )


def shared_length(left: Sequence[int], right: Sequence[int]) -> int:
    """The number of IDs at the start of ``left`` and ``right`` that are the same."""
    limit = min(len(left), len(right))
    shared = 0
    # Each step adds one binary digit of the length, the largest first, so all steps together read each list once.
    size = 1 << limit.bit_length()
    while size := size // 2:
        end = shared + size
        if end <= limit and left[shared:end] == right[shared:end]:
            shared = end
    return shared


__all__ = [
    "CallTokenIds",
    "StoredTokenIds",
    "attach_token_ids",
    "detach_token_ids",
    "read_marks",
    "shared_length",
    "stored_token_ids",
]
