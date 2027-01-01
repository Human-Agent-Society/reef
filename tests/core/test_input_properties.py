"""Properties at the file and HTTP decoding boundaries."""

import asyncio
import json
from calendar import monthrange
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.loading import load_config
from reef.core.errors import DeployConfigError
from reef.core.http.payload import read_object
from reef.protocol.base import finite_float, is_finite_number


# Fixes: 6f1dcc352
@pytest.mark.unit
@example(2027, 2, 0, 2)
@given(st.integers(1000, 9999), st.integers(1, 12), st.integers(0, 15), st.integers(1, 12))
def test_out_of_calendar_dates_identify_the_source_location(year, month, blanks, indent):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "stack.yaml"
        prefix = " " * indent + "when: "
        last = monthrange(year, month)[1]
        path.write_text("\n" * blanks + f"reef:\n{prefix}{year}-{month:02}-{last + 1:02}\n")
        with pytest.raises(DeployConfigError) as error:
            load_config(path)
        assert str(path) in str(error.value)
        assert f"line {blanks + 2}, column {len(prefix) + 1}" in str(error.value)


# Fixes: ad08ac471
@pytest.mark.unit
@given(st.integers(0, 8), st.integers(0, 8), st.from_regex("[a-z]{1,14}", fullmatch=True))
def test_repeated_config_keys_locate_both_occurrences_even_inside_lists(index, gap, key):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "stack.yaml"
        path.write_text("services:\n" + "  - {}\n" * index + f"  - '{key}': 1\n" + "\n" * gap + f"    '{key}': 2\n")
        with pytest.raises(DeployConfigError) as error:
            load_config(path)
        assert f"services[{index}].{key} (lines {index + 2} and {index + 3 + gap})" in str(error.value)


# Fixes: 8b362d225, 8f88b7471
@pytest.mark.unit
@given(st.one_of(st.none(), st.booleans(), st.integers(), st.text(), st.lists(st.integers())), st.booleans())
def test_json_object_routes_reject_every_other_json_shape(value, strict):
    request = Mock(app={}, read=AsyncMock(return_value=json.dumps(value).encode()), json=AsyncMock(return_value=value))
    with pytest.raises(web.HTTPBadRequest):
        asyncio.run(read_object(request, strict=strict))
    request.read.assert_awaited_once()


# Fixes: 8f88b7471
@pytest.mark.unit
@given(st.sampled_from([LookupError, RecursionError]), st.text())
def test_request_decoder_failures_stay_client_errors(error, reason):
    request = Mock(app={}, read=AsyncMock(return_value=b"{}"), json=AsyncMock(side_effect=error(reason)))
    with pytest.raises(web.HTTPBadRequest):
        asyncio.run(read_object(request))


@pytest.mark.unit
@settings(deadline=None)
@given(st.text(), st.sampled_from(["Infinity", "NaN", "-Infinity", "1e999", "duplicate"]), st.integers(0, 8))
def test_strict_route_refuses_nested_nonfinite_or_duplicate_fields(name, bad, depth):
    key = json.dumps(name)
    pair = f"{key}:1,{key}:2" if bad == "duplicate" else f"{key}:{bad}"
    value = "[" * depth + "{" + pair + "}" + "]" * depth
    request = Mock(app={}, read=AsyncMock(return_value=('{"records":' + value + "}").encode()))
    with pytest.raises(web.HTTPBadRequest):
        asyncio.run(read_object(request, strict=True))


@pytest.mark.unit
@example(1.5, 2)
@example(True, True)
@example(1, float("inf"))
@given(
    st.one_of(st.integers(), st.booleans(), st.floats(), st.none(), st.text(max_size=5)),
    st.one_of(st.integers(), st.booleans(), st.floats(), st.none(), st.text(max_size=5)),
)
def test_queue_sequences_are_ordered_positive_integers(created, changed):
    from reef.core.work.queue import WorkItem

    fields = {"created_sequence": created, "changed_sequence": changed}
    if type(created) is int and type(changed) is int and 1 <= created <= changed:
        item = WorkItem("jobs", "j", "math", "train", {}, **fields)
        assert (item.created_sequence, item.changed_sequence) == (created, changed)
    else:
        with pytest.raises(ValueError, match="sequence"):
            WorkItem("jobs", "j", "math", "train", {}, **fields)


@pytest.mark.unit
@example(offset=0, sign=1)
@example(offset=-1, sign=-1)
@given(offset=st.integers(-(1 << 971), 1 << 971), sign=st.sampled_from((-1, 1)))
def test_integer_validation_agrees_on_the_binary64_rounding_boundary(offset, sign):
    # Halfway between the largest binary64 value and 2**1024, ties round up.
    value = sign * ((1 << 1024) - (1 << 970) + offset)
    assert (finite_float(value) is not None) == (offset < 0)
    assert is_finite_number(value) == (offset < 0)
    assert is_finite_number(Fraction(value)) == (offset < 0)
    assert finite_float(Fraction(value)) is None
    assert not is_finite_number(sign > 0)
