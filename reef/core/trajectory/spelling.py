"""What a client writes into a request for one call only: cache marks and the billing header.

An agent sends its whole conversation again in each call, and Claude Code moves its ``cache_control`` marks to the
newest messages and writes another billing header each time. ``split_spelling`` takes these out of a request value, so
that the value is the same in each call, and ``joined_spelling`` puts them back.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

from reef.core.chat_requests import is_billing_header
from reef.protocol.base import JsonValue

CACHE_MARK = "cache_control"


@dataclass(frozen=True)
class SplitValue:
    """One request value, a message or the system field, without the parts that belong to one call.

    Values: ``value`` is the rest. ``marks`` holds ``(path, mark)`` for each ``cache_control`` that was in a block: the
    keys and indexes that lead from ``value`` to the block. ``headers`` holds ``(index, block)`` for each billing header
    of a system list, by its place in the original list.
    """

    value: JsonValue
    marks: list[tuple[list[str | int], JsonValue]] = field(default_factory=list)
    headers: list[tuple[int, JsonValue]] = field(default_factory=list)


def split_blocks(blocks: list[JsonValue], path: list[str | int], *, is_nested: bool) -> SplitValue:
    """The content ``blocks`` at ``path`` without their marks. A block can hold blocks in turn, as a tool result does."""
    kept: list[JsonValue] = []
    marks: list[tuple[list[str | int], JsonValue]] = []
    for index, block in enumerate(blocks):
        if isinstance(block, dict):
            place = [*path, index]
            inner = block.get("content")
            if isinstance(inner, list) and not is_nested:
                split = split_blocks(inner, [*place, "content"], is_nested=True)
                if split.marks:
                    block = {**block, "content": split.value}
                    marks += split.marks
            if CACHE_MARK in block:
                marks.append((place, block[CACHE_MARK]))
                block = {key: value for key, value in block.items() if key != CACHE_MARK}
        kept.append(block)
    return SplitValue(kept, marks) if marks else SplitValue(blocks)


def split_spelling(value: JsonValue, *, is_system: bool) -> SplitValue:
    """``value`` and what only its call wrote into it. ``is_system`` is true for a ``system`` or ``instructions``
    field."""
    if is_system:
        if not isinstance(value, list):
            return SplitValue(value)
        headers = [(index, block) for index, block in enumerate(value) if is_billing_header(block)]
        split = split_blocks([block for block in value if not is_billing_header(block)], [], is_nested=False)
        return SplitValue(split.value, split.marks, headers)
    if not isinstance(value, dict) or not may_hold_spelling(value):
        return SplitValue(value)
    split = split_blocks(cast(list[JsonValue], value["content"]), ["content"], is_nested=False)
    return SplitValue({**value, "content": split.value}, split.marks) if split.marks else SplitValue(value)


def may_hold_spelling(message: JsonValue) -> bool:
    """Whether ``split_spelling`` can find something in the request ``message``: a mark is in a block of its content."""
    return isinstance(message, dict) and isinstance(message.get("content"), list)


def with_mark(value: JsonValue, path: Sequence[str | int], mark: JsonValue) -> JsonValue:
    """``value`` with ``mark`` in the block at ``path``, in new containers along the path."""
    if isinstance(value, dict):
        if not path:
            return {**value, CACHE_MARK: mark}
        key = str(path[0])
        return {**value, key: with_mark(value[key], path[1:], mark)}
    if not isinstance(value, list) or not path:
        raise ValueError("a cache mark belongs to a block")
    index = int(path[0])
    return [*value[:index], with_mark(value[index], path[1:], mark), *value[index + 1 :]]


def joined_spelling(split: SplitValue) -> JsonValue:
    """The request value that ``split_spelling`` split."""
    value = split.value
    for path, mark in split.marks:
        value = with_mark(value, path, mark)
    if split.headers:
        value = list(value) if isinstance(value, list) else []
        for index, block in split.headers:
            value.insert(index, block)
    return value


__all__ = ["SplitValue", "joined_spelling", "may_hold_spelling", "split_spelling"]
