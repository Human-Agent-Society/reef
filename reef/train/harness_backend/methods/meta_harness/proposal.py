"""The proposer's reply in a Meta-Harness job: its fields, and the files of a parent that a proposal must keep."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from reef.harness.adapters.parts import TreeLayout
from reef.harness.tree.tree import HarnessTree

#: The fields of a proposer reply.
REPLY_FIELDS = ("parent_id", "hypothesis", "changes", "files")


def parse_proposal(reply: str) -> dict[str, Any]:
    """The proposal object in the reply: ``parent_id``, ``hypothesis``, ``changes`` and ``files``.

    The object is the text from the first ``{`` to the last ``}``, so a
    Markdown fence or words around it do not matter. ``ValueError`` when the
    reply holds no such object.
    """
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("proposer response contains no JSON object")
    try:
        value = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"proposer response is not valid JSON: {exc.msg}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("proposer response must be a JSON object")
    unknown = set(value) - set(REPLY_FIELDS)
    if unknown:
        raise ValueError(f"proposer response contains unknown fields: {sorted(unknown)}")
    parent = value.get("parent_id")
    files = value.get("files")
    if not isinstance(parent, str) or not parent:
        raise ValueError("proposer response requires a non-empty parent_id")
    if not isinstance(files, Mapping):
        raise ValueError("proposer response requires a files object")
    return {
        "parent_id": parent,
        "hypothesis": str(value.get("hypothesis", "")),
        "changes": str(value.get("changes", "")),
        "files": files,
    }


def fixed_files(tree: HarnessTree, layout: TreeLayout, parts: Sequence[str]) -> dict[str, str]:
    """The files of ``tree`` that a proposal must keep: every file whose part is not in ``parts``."""
    return {
        path: text
        for path, text in tree.files.items()
        if (location := layout.locate(path)) is None or location.part.name not in parts
    }


__all__ = ["REPLY_FIELDS", "fixed_files", "parse_proposal"]
