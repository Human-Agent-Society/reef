"""Counts the JSON documents that a test's own code parses."""

from __future__ import annotations

import json
import threading

import pytest


def count_json_reads(monkeypatch: pytest.MonkeyPatch) -> list[str | bytes | bytearray]:
    """From now on, append each document that the calling thread gives ``json.loads`` to the returned list.

    ``json.loads`` is one function for the whole process, so another thread, such as one that an earlier test left,
    calls the replacement too. Its documents do not count.
    """
    read: list[str | bytes | bytearray] = []
    reader = threading.get_ident()
    loads = json.loads

    def counting_loads(document: str | bytes | bytearray, **options: object) -> object:
        if threading.get_ident() == reader:
            read.append(document)
        return loads(document, **options)

    monkeypatch.setattr(json, "loads", counting_loads)
    return read
