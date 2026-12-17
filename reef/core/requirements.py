"""What a snapshot needs from the person: the ``requires`` items a training request carries.

A request posted to ``POST /reef/train`` may name what its change needs
from the person's machine, as ``{name, kind, check, prompt}`` items (the
``prompt`` is one sentence telling the person what to enter or grant); the
proposer may add items its extension needs, and the commit that answered the
request carries the merged list under ``training_request.requires``. A snapshot's
items are per step, so the manifest and the snapshot pages read the union over
the snapshot's chain with :func:`required_by`. Nothing here runs a check: a
client runs the checks where the harness runs, after the person read them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from reef.protocol.training.requirements import MAX_REQUIRE_PROMPT, MAX_REQUIRES, REQUIRE_KINDS, parse_requires


def merge_requires(base: Sequence[Mapping[str, Any]], added: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``base`` then every ``added`` item whose name is new: the person's items stand, a proposer only adds."""
    merged = [dict(item) for item in base]
    names = {str(item.get("name")) for item in merged}
    for item in added:
        if str(item.get("name")) not in names:
            merged.append(dict(item))
            names.add(str(item.get("name")))
    return merged


def row_requires(metrics: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The ``training_request.requires`` items of one snapshot's gate metrics; empty when the step read no request."""
    request = metrics.get("training_request") if isinstance(metrics, Mapping) else None
    requires = request.get("requires") if isinstance(request, Mapping) else None
    if not isinstance(requires, Sequence) or isinstance(requires, str):
        return []
    return [dict(item) for item in requires if isinstance(item, Mapping) and isinstance(item.get("name"), str)]


def artifact_chain(rows: Sequence[Mapping[str, Any]], artifact_id: str | None) -> list[Mapping[str, Any]]:
    """The content chain of ``artifact_id`` through the catalog ``rows``, newest first.

    ``rows`` come oldest first, as ``GET /reef/harness/artifacts`` lists
    them, and the row that published an id is its oldest row; the chain
    continues at each row's parent."""
    published: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("artifact_id"), str):
            published.setdefault(row["artifact_id"], row)
    chain: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    current = artifact_id
    while isinstance(current, str) and current in published and current not in seen:
        seen.add(current)
        chain.append(published[current])
        current = published[current].get("parent_artifact_id")
    return chain


def required_by(rows: Sequence[Mapping[str, Any]], artifact_id: str | None) -> list[dict[str, Any]]:
    """What a snapshot needs from the person: every ``training_request.requires`` item over its chain, by name.

    A request's items are per snapshot, so a later snapshot whose request
    named nothing still carries the extension an earlier one added. The
    walk starts at ``artifact_id`` and follows its chain through the
    catalog ``rows``. Names keep the order of their oldest definition and
    the newest definition of a name wins. The one rule for the manifest and
    the snapshot pages."""
    merged: dict[str, dict[str, Any]] = {}
    for row in reversed(artifact_chain(rows, artifact_id)):
        for item in row_requires(row.get("metrics")):
            merged[item["name"]] = item
    return list(merged.values())


__all__ = [
    "MAX_REQUIRES",
    "MAX_REQUIRE_PROMPT",
    "REQUIRE_KINDS",
    "merge_requires",
    "parse_requires",
    "required_by",
]
