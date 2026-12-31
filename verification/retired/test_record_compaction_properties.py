"""The standalone SQLite RecordStore used compaction receipts before records moved into data items."""

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import NamedTuple
from weakref import WeakValueDictionary

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions

# The final fix in this group includes both earlier conflict checks.
REVISION = "8aba120c75ae14823dcc615573f12282ae8a0128"
records = functions(
    REVISION,
    "reef/core/records_types.py",
    ("AgentRecord", "RequestType"),
    Enum=Enum,
    dataclass=dataclass,
)
storage = functions(
    REVISION,
    "reef/records.py",
    ("EncodedRecord", "RecordConflict", "AppendResult", "RecordStore"),
    AgentRecord=records.AgentRecord,
    RequestType=records.RequestType,
    NamedTuple=NamedTuple,
    ReefError=Exception,
    Path=Path,
    dataclass=dataclass,
    RLock=RLock,
    WeakValueDictionary=WeakValueDictionary,
    sqlite3=sqlite3,
    hashlib=hashlib,
    json=json,
    time=time,
)


# Fixes: 8aba120c7
@given(st.sets(st.integers(0, 8), max_size=6), st.integers(0, 100))
@example({0, 2}, 1)
def test_receipt_identity_includes_the_id_set_and_scenario_but_metadata_must_match(indices, step):
    ids = frozenset(str(index) for index in indices)
    with storage.RecordStore() as store:

        def compact(scenario, ids, step):
            store.compact(scenario, ids, receipt_id="receipt", receipt_metadata={"step": step})

        compact("a", ids, step)
        compact("a", ids, step)
        compact("b", ids, step + 1)
        compact("a", ids | {"other"}, step + 1)
        with pytest.raises(storage.RecordConflict, match="receipt"):
            compact("a", ids, step + 1)
        for scenario, expected in (("a", {ids: step, ids | {"other"}: step + 1}), ("b", {ids: step + 1})):
            rows = store.compaction_receipts(scenario)
            assert len(rows) == len(expected)
            assert {frozenset(row["compacted_ids"]): row["metadata"]["step"] for row in rows} == expected


# Fixes: b017e2513, a5536d0eb
@settings(max_examples=20, deadline=None)
@given(st.text(max_size=20), st.booleans(), st.booleans())
@example("stored", True, True)
@example("", False, False)
def test_discarded_reports_and_compacted_records_keep_conflicts_across_reopen(value, stored, divergent_first):
    call = records.AgentRecord("call", "s", records.RequestType.INFERENCE, {"text": value}, 1.0)
    report = records.AgentRecord("report", "s", records.RequestType.REPORT, {"score": value}, 2.0, ("call",))
    with TemporaryDirectory() as directory:
        database = Path(directory) / "records.db"
        with storage.RecordStore(database) as store:
            store.append(call)
            if stored:
                store.append(report)
            store.compact("s", frozenset({"call"}))
        for _ in range(2):
            with storage.RecordStore(database) as store:
                assert store.get("s", "call") is None
                for item in (call, report):
                    conflict = replace(item, payload={"other": value})
                    if divergent_first and (stored or item is call):
                        with pytest.raises(storage.RecordConflict):
                            store.append(conflict)
                    assert not store.append_result(replace(item, created_at=3.0)).inserted
                    with pytest.raises(storage.RecordConflict):
                        store.append(conflict)
                assert store.get("s", "report") == (report if stored else None)
                assert store.count("s") == int(stored)
