"""Properties at the file and HTTP decoding boundaries."""

import asyncio
import json
from calendar import monthrange
from dataclasses import replace
from datetime import date
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.loading import load_config
from reef.core.errors import DeployConfigError
from reef.core.http.payload import read_object
from reef.core.http.wire import ReportPayload
from reef.protocol.base import finite_float, is_finite_number


pytestmark = pytest.mark.property


# Fixes: 6f1dcc352
@example(2027, 2, 0, 2, 1)
@example(2027, 2, 0, 2, 2)
@example(2000, 2, 2, 4, 1)
@given(st.integers(1000, 9999), st.integers(1, 12), st.integers(0, 15), st.integers(1, 12), st.integers(1, 2))
def test_only_out_of_calendar_dates_fail_at_the_scalar_location(year, month, blanks, indent, offset):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "stack.yaml"
        prefix = " " * indent + "when: "
        last = monthrange(year, month)[1]
        path.write_text("\n" * blanks + f"reef:\n{prefix}{year}-{month:02}-{last + offset:02}\n")
        with pytest.raises(DeployConfigError, match="day is out of range for month") as error:
            load_config(path)
        assert str(path) in str(error.value)
        assert f"line {blanks + 2}, column {len(prefix) + 1}" in str(error.value)
        valid = date(year, month, last)
        path.write_text("\n" * blanks + f"reef:\n{prefix}{valid}\n")
        assert load_config(path) == {"reef": {"when": valid}}


# Fixes: ad08ac471
@given(st.integers(0, 8), st.integers(0, 8), st.from_regex("[a-z]{1,14}", fullmatch=True))
def test_repeated_keys_conflict_in_one_service_but_not_in_siblings(index, gap, key):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "stack.yaml"
        path.write_text("services:\n" + "  - {}\n" * index + f"  - '{key}': 1\n" + "\n" * gap + f"    '{key}': 2\n")
        with pytest.raises(DeployConfigError) as error:
            load_config(path)
        assert f"services[{index}].{key} (lines {index + 2} and {index + 3 + gap})" in str(error.value)
        path.write_text(path.read_text().replace(f"    '{key}': 2", f"  - '{key}': 2"))
        assert load_config(path)["services"] == [{}] * index + [{key: 1}, {key: 2}]


# Fixes: 8b362d225, 8f88b7471
@given(
    st.one_of(st.none(), st.booleans(), st.integers(), st.text(), st.lists(st.integers())),
    st.sampled_from([LookupError, RecursionError]),
    st.text(),
)
def test_refused_shapes_and_decoder_failures_consume_the_upload_once_without_exposing_the_error(value, error, reason):
    request = Mock(app={}, read=AsyncMock(return_value=json.dumps(value).encode()), json=AsyncMock(return_value=value))
    for strict in (False, True):
        request.reset_mock()
        with pytest.raises(web.HTTPBadRequest) as refused:
            asyncio.run(read_object(request, strict=strict))
        request.read.assert_awaited_once()
        assert request.json.await_count == int(not strict)
        assert "object" in refused.value.text
    request.reset_mock()
    request.read.return_value = b"{}"
    request.json.side_effect = error(reason)
    with pytest.raises(web.HTTPBadRequest) as failed:
        asyncio.run(read_object(request))
    assert failed.value.text == "request body must be valid JSON"
    request.read.assert_awaited_once()


@settings(deadline=None)
@given(st.text(), st.sampled_from(["Infinity", "NaN", "-Infinity", "1e999", "duplicate"]), st.integers(0, 8))
def test_strict_http_route_recovers_after_a_nested_duplicate_or_nonfinite_field(name, bad, depth):
    key = json.dumps(name)
    pair = f"{key}:1,{key}:2" if bad == "duplicate" else f"{key}:{bad}"
    value = "[" * depth + "{" + pair + "}" + "]" * depth
    original = {name: 2}
    for _ in range(depth):
        original = [original]

    async def echo(request):
        return web.json_response(await read_object(request, strict=True))

    async def run():
        app = web.Application()
        app.router.add_post("/", echo)
        async with TestClient(TestServer(app)) as client:
            refused = await client.post("/", data=('{"records":' + value + "}").encode())
            assert refused.status == 400 and "repeated keys or non-finite numbers" in await refused.text()
            accepted = await client.post("/", json={"records": original})
            assert accepted.status == 200 and await accepted.json() == {"records": original}

    asyncio.run(run())


@example(1.5, 2)
@example(True, True)
@example(1, float("inf"))
@given(
    st.one_of(st.integers(), st.booleans(), st.floats(), st.none(), st.text(max_size=5)),
    st.one_of(st.integers(), st.booleans(), st.floats(), st.none(), st.text(max_size=5)),
)
def test_queue_sequence_bounds_survive_replacement_and_follow_the_original_creation(created, changed):
    from reef.core.work.queue import WorkItem

    fields = {"created_sequence": created, "changed_sequence": changed}
    if type(created) is int and type(changed) is int and 1 <= created <= changed:
        item = WorkItem("jobs", "j", "math", "train", {}, **fields)
        assert (item.created_sequence, item.changed_sequence) == (created, changed)
        newer = replace(item, changed_sequence=changed + 1)
        assert newer.created_sequence == item.created_sequence and newer.changed_sequence > item.changed_sequence
        with pytest.raises(ValueError, match="changed_sequence"):
            replace(newer, changed_sequence=created - 1)
    else:
        with pytest.raises(ValueError, match="sequence"):
            WorkItem("jobs", "j", "math", "train", {}, **fields)
        with pytest.raises(ValueError, match="sequence"):
            replace(WorkItem("jobs", "j", "math", "train", {}), **fields)


@example(offset=0, sign=1)
@example(offset=-1, sign=-1)
@given(offset=st.integers(-(1 << 971), 1 << 971), sign=st.sampled_from((-1, 1)))
def test_report_scores_and_protocol_numbers_share_the_binary64_rounding_boundary(offset, sign):
    # Halfway between the largest binary64 value and 2**1024, ties round up.
    value = sign * ((1 << 1024) - (1 << 970) + offset)
    assert (finite_float(value) is not None) == (offset < 0)
    assert is_finite_number(value) == (offset < 0)
    assert is_finite_number(Fraction(value)) == (offset < 0)
    assert finite_float(Fraction(value)) is None
    assert not is_finite_number(sign > 0)
    if offset < 0:
        score = ReportPayload.from_dict({"score": value})
        assert score.score == finite_float(value)
        assert ReportPayload.from_dict(json.loads(json.dumps(score.to_dict()))) == score
    else:
        with pytest.raises(ValueError, match="score must be finite"):
            ReportPayload.from_dict({"score": value})
