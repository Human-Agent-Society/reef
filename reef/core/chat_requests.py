"""Prompt conversion shared by serving and recorded training calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

#: Claude Code starts its system prompt with a block of this prefix. Its value changes with each request, so it would
#: end the shared prefix of a conversation's turns, and with it the engine's prefix cache.
BILLING_HEADER = "x-anthropic-billing-header:"


def strip_billing_header_blocks[BlockT](blocks: Sequence[BlockT]) -> list[BlockT]:
    """Return ``blocks`` without mapping entries whose ``text`` starts with ``BILLING_HEADER``.

    Input: ``blocks`` is any sequence of block values; it is not mutated. Output: a new list containing the kept
    elements in their original order. Matching checks ``str(block.get("text")).startswith(BILLING_HEADER)`` with exact
    case and no whitespace trimming.
    """
    return [
        block
        for block in blocks
        if not (isinstance(block, Mapping) and str(block.get("text")).startswith(BILLING_HEADER))
    ]
