from __future__ import annotations

from email.message import Message

import pytest

from reef.core.http.wire import (
    HeaderError,
    ReportPayload,
    RequestHeaders,
    parse_content_length,
    parse_request_headers,
    with_request_tags,
)
from reef.execution.sandbox.relay import parse_content_length as relay_parse_content_length
from reef.protocol.records import RequestType


@pytest.mark.unit
def test_parse_request_headers_requires_scenario() -> None:
    with pytest.raises(HeaderError, match="x-reef-scenario"):
        parse_request_headers({}, RequestType.INFERENCE)


@pytest.mark.unit
def test_parse_request_headers_is_case_insensitive_and_preserves_scenario() -> None:
    parsed = parse_request_headers(
        {
            "X-reef-Scenario": "code-repair",
            "X-reef-Release-Id": "checkpoint-v42",
        },
        RequestType.REPORT,
    )

    # A request's x-reef-release-id names nothing that Reef reads: only an inference answer carries it.
    assert parsed == RequestHeaders(scenario="code-repair", request_type=RequestType.REPORT)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "stored"),
    [
        ({"score": 3, "feedback": "good"}, {"score": 3.0, "feedback": "good"}),
        ({"feedback": {"rubric": {"correctness": 1, "style": 0.5}}}, None),
    ],
    ids=["integral-score", "no-score-and-structured-feedback"],
)
def test_report_payload_round_trips(body: dict, stored: dict | None) -> None:
    body = {**body, "references": ["req-1"]}
    report = ReportPayload.from_dict(body)
    assert report.to_dict() == {**(stored or body), "references": ["req-1"]}
    assert report.score is None or isinstance(report.score, float)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"score": 1.0, "references": [3]}, "references"),
        ({"score": "high"}, "score must be a number"),
        ({"score": float("nan")}, "score must be finite"),
        ({"score": float("-inf")}, "score must be finite"),
        ({"score": 10**400}, "score must be finite"),
        ({"feedback": ["not", "valid"]}, "feedback must be a string or an object"),
        ({"feedback": 42}, "feedback must be a string or an object"),
    ],
)
def test_report_payload_refuses_invalid_fields(body: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ReportPayload.from_dict(body)


def test_x_reef_parent_names_the_call_that_an_inference_follows() -> None:
    headers = {"x-reef-scenario": "math", "X-Reef-Parent": " call-1 ", "x-reef-tag-trial": "t"}
    parsed = parse_request_headers(headers, RequestType.INFERENCE)
    assert parsed.parent == "call-1"
    recorded = with_request_tags({"messages": [], "metadata": {"user": "u"}}, parsed)
    assert recorded["metadata"] == {"user": "u", "tags": {"trial": "t"}, "parent": "call-1"}
    # A report keeps neither: both are context about a served call.
    report = parse_request_headers(headers, RequestType.REPORT)
    assert with_request_tags({"score": 1.0}, report) == {"score": 1.0}
    # An empty header names nothing.
    assert (
        parse_request_headers({"x-reef-scenario": "math", "x-reef-parent": " "}, RequestType.INFERENCE).parent is None
    )


@pytest.mark.unit
@pytest.mark.parametrize("parser", [parse_content_length, relay_parse_content_length], ids=["wire", "relay"])
@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, 0),
        ({"Content-Length": "0"}, 0),
        ({"Content-Length": "42"}, 42),
        ({"Content-Length": " 12 "}, 12),
        ({"Content-Length": "\t12\t"}, 12),
        ({"content-length": "7"}, 7),
    ],
)
def test_parse_content_length_accepts_absent_or_non_negative_integers(
    parser, headers: dict[str, str], expected: int
) -> None:
    assert parser(headers) == expected


@pytest.mark.unit
@pytest.mark.parametrize("parser", [parse_content_length, relay_parse_content_length], ids=["wire", "relay"])
@pytest.mark.parametrize("value", ["", "-1", "+5", "abc", "1_000", "²", "5, 5", "\xa05", "\x0b5"])
def test_parse_content_length_rejects_invalid_values(parser, value: str) -> None:
    with pytest.raises(ValueError, match="invalid Content-Length"):
        parser({"Content-Length": value})


@pytest.mark.unit
@pytest.mark.parametrize("parser", [parse_content_length, relay_parse_content_length], ids=["wire", "relay"])
def test_parse_content_length_rejects_duplicate_headers(parser) -> None:
    message = Message()
    message["Content-Length"] = "2"
    message["Content-Length"] = "2"
    with pytest.raises(ValueError, match="multiple Content-Length"):
        parser(message)
    with pytest.raises(ValueError, match="multiple Content-Length"):
        parser({"Content-Length": "2", "content-length": "2"})


def test_only_the_header_sets_the_recorded_session_digest() -> None:
    body = {"metadata": {"session_key_sha256": "forged", "tags": {"trajectory-scope": "fake"}}}
    headers = {"x-reef-scenario": "a", "x-reef-tag-trajectory-scope": "verified"}
    parsed = parse_request_headers(headers, RequestType.INFERENCE)
    assert with_request_tags(body, parsed) == {"metadata": {"tags": {"trajectory-scope": "verified"}}}
    assert with_request_tags(body, RequestHeaders("a", RequestType.INFERENCE)) == {
        "metadata": {"tags": {"trajectory-scope": "fake"}}
    }
    assert body["metadata"]["session_key_sha256"] == "forged"
