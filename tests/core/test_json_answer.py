"""The JSON answers of the routes: what a client reads is what ``json.dumps`` would have sent."""

import asyncio
import json
import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.http.json_answer import json_body, json_response, page_body, page_response

SCALARS = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.integers(2**63 - 2, 2**64 + 2)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(st.characters(codec=None, categories=None))
)
VALUES = st.recursive(
    SCALARS,
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=4) | st.integers(), inner, max_size=4)
    ),
    max_leaves=12,
)


@given(value=VALUES)
@example(value=2**64)
@example(value="\ud800")
@example(value={1: "integer key", "text": [1e16, 5e-324, -0.0, "\u2028\x00"]})
def test_a_client_reads_the_value_that_json_would_have_sent(value: object) -> None:
    received = json.loads(json_body(value))
    expected = json.loads(json.dumps(value))
    # repr also tells 1 from 1.0 and 0.0 from -0.0.
    assert repr(received) == repr(expected)


@pytest.mark.parametrize("depth", [200, 300, 900])
def test_a_deep_value_is_written(depth: int) -> None:
    value: object = 1
    for _ in range(depth):
        value = [value]
    assert json.loads(json_body(value)) == value


@given(number=st.sampled_from([math.nan, math.inf, -math.inf]), beside=VALUES)
@example(number=math.inf, beside=2**64)
@example(number=math.nan, beside="\ud800")
@example(number=-math.inf, beside="NaN")
def test_a_number_that_is_not_finite_becomes_null_beside_any_value(number: float, beside: object) -> None:
    received = json.loads(json_body({"score": [number], "beside": beside}))
    assert repr(received) == repr({"score": [None], "beside": json.loads(json.dumps(beside))})


def test_a_value_that_json_refuses_is_refused() -> None:
    with pytest.raises(TypeError):
        json_body({"path": object()})


def test_the_answer_has_the_type_and_the_status_of_the_call() -> None:
    answer = json_response({"item": "é"}, status=201, headers={"ETag": '"1"'})
    assert (answer.status, answer.headers["ETag"]) == (201, '"1"')
    assert answer.headers["Content-Type"] == "application/json; charset=utf-8"
    assert json.loads(answer.body if isinstance(answer.body, bytes) else b"") == {"item": "é"}


@given(page=st.dictionaries(st.text(max_size=4), VALUES | st.lists(VALUES, max_size=4), max_size=4))
@example(page={})
@example(page={"items": [{"content": "\ud800"}, 2**64], "missing": []})
def test_a_page_has_the_bytes_of_its_entries_and_the_value_of_the_whole(page: dict[str, object]) -> None:
    assert repr(json.loads(page_body(page))) == repr(json.loads(json.dumps(page)))


def test_a_page_answers_as_json_with_its_headers() -> None:
    answer = asyncio.run(page_response({"items": [1]}, headers={"Cache-Control": "no-store"}))
    assert (answer.status, answer.body, answer.headers["Cache-Control"]) == (200, b'{"items":[1]}', "no-store")
    assert answer.headers["Content-Type"] == "application/json; charset=utf-8"
