"""The proposer's reply: its fields, and the checks of its tree that need no Reef.

``parse_proposal`` and the checks are those of Reef's earlier built-in method ``meta_harness``, with the same messages.
Reef checks the rest when the tree is imported.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

#: The fields of a proposer reply.
REPLY_FIELDS = ("parent_id", "hypothesis", "changes", "files")
#: What ``{name}`` stands for in the path of a part.
NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"


def parse_proposal(reply: str) -> dict[str, Any]:
    """The proposal object in the reply: ``parent_id``, ``hypothesis``, ``changes`` and ``files``.

    The object is the text from the first ``{`` to the last ``}`` of the answer, the text after the last ``</think>``, so
    a Markdown fence or words around it do not matter. ``ValueError`` when the answer holds no such object.
    """
    reply = reply.rpartition("</think>")[2]
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("proposer response contains no JSON object")
    try:
        value = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"proposer response is not valid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise ValueError("proposer response is not valid JSON: it is nested too deeply") from exc
    if not isinstance(value, Mapping):
        raise ValueError("proposer response must be a JSON object")
    unknown = set(value) - set(REPLY_FIELDS)
    if unknown:
        raise ValueError(f"proposer response contains unknown fields: {sorted(unknown)}")
    parent, files = value.get("parent_id"), value.get("files")
    if not isinstance(parent, str) or not parent:
        raise ValueError("proposer response requires a non-empty parent_id")
    if not isinstance(files, Mapping):
        raise ValueError("proposer response requires a files object")
    return {
        "parent_id": parent,
        "hypothesis": str(value.get("hypothesis", "")),
        "changes": str(value.get("changes", "")),
        "files": dict(files),
    }


def checksum(files: Mapping[str, str]) -> str:
    """The checksum that Reef gives a tree (``HarnessTree.checksum``): the SHA-256 of its paths and texts, each after its
    length. It is the ID of a candidate."""
    digest = hashlib.sha256()
    for path, text in sorted(files.items()):
        for part in (path, text):
            encoded = part.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def fixed_files(
    files: Mapping[str, str], parts: Mapping[str, Mapping[str, Any]], names: Sequence[str]
) -> dict[str, str]:
    """The files of a tree that a proposal must keep: every file that is none of the parts ``names``. ``parts`` are the
    parts of the adapter's tree (``ArtifactTree.parts``)."""
    patterns = [
        re.compile(NAME_PATTERN.join(re.escape(text) for text in str(parts[name]["path"]).split("{name}")))
        for name in names
    ]
    return {path: text for path, text in files.items() if not any(pattern.fullmatch(path) for pattern in patterns)}


def check_files(
    files: Mapping[str, Any],
    parent: Mapping[str, str],
    parts: Mapping[str, Mapping[str, Any]],
    names: Sequence[str],
    max_files: int,
) -> None:
    """``ValueError`` when a proposal of ``files`` has a file that is no text, has more than ``max_files``, or changes a
    file of ``parent`` that is none of the parts ``names``."""
    for path, text in files.items():
        if not isinstance(text, str):
            raise ValueError(f"tree file {path!r} must hold text, got {type(text).__name__}")
    if len(files) > max_files:
        raise ValueError(f"the tree holds {len(files)} files; max_files is {max_files}")
    if fixed_files(files, parts, names) != fixed_files(parent, parts, names):
        raise ValueError(f"a proposal may change only the files of the parts {list(names)}")
