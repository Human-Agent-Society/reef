from __future__ import annotations

from email.message import Message
from itertools import product

import pytest

from reef.core.http.routes import PublicRoute
from reef.core.http.wire import (
    HeaderError,
    ReportPayload,
    RequestHeaders,
    decode_header_value,
    parse_content_length,
    parse_request_headers,
    with_request_tags,
)
from reef.execution.sandbox.relay import parse_content_length as relay_parse_content_length
from reef.protocol.records import RequestType, inference_references, parse_references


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
def test_content_length_is_independent_of_header_case_padding_and_representation(parser) -> None:
    assert parser({}) == parser(Message()) == 0
    for name, padding, value in product(
        ("Content-Length", "content-length", "CONTENT-LENGTH"), ("", " ", "\t", " \t"), (0, 7, 12, 42, 2**32)
    ):
        for digits in (str(value), f"{value:012d}"):
            raw = padding + digits + padding
            message = Message()
            message[name] = raw
            assert parser({name: raw}) == parser(message) == value, (name, raw)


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


@pytest.mark.unit
def test_wire_and_route_agree_on_utf8_and_latin1_headers() -> None:
    route = PublicRoute("POST", "/v1/chat/completions", access="use", scenario_header=True)
    names = ("x-reef-scenario", "x-reef-tag-user", "x-reef-parent", "x-reef-session-key")
    for codepoint in range(256):
        text = f"a{chr(codepoint)}b"
        raw = text.encode("latin-1").decode("utf-8", "surrogateescape")
        assert decode_header_value(raw) == decode_header_value(text) == text
        # The same value reaches routing, the record and the session digest under either encoding.
        parsed = parse_request_headers(dict.fromkeys(names, raw), RequestType.INFERENCE)
        assert parsed == parse_request_headers(dict.fromkeys(names, text), RequestType.INFERENCE)
        assert parsed.scenario == parsed.parent == text
        assert route.target({}, {"x-reef-scenario": raw}, {}).scenario == text
        assert parsed.tags == {"user": text} and parsed.session_digest is not None
    assert decode_header_value("a\ud800b") == "a?b"


@pytest.mark.unit
@pytest.mark.parametrize(
    "metadata",
    [
        "prod",
        ["ab", "cd"],
        42,
        {"tags": "prod"},
        {"tags": ["prod", "eu"]},
        {"tags": 123},
    ],
    ids=["str-meta", "list-pairs-meta", "int-meta", "str-tags", "list-tags", "int-tags"],
)
def test_with_request_tags_guards_non_mapping_metadata_and_tags(metadata: object) -> None:
    parsed = RequestHeaders("math", RequestType.INFERENCE, tags={"env": "staging"})
    recorded = with_request_tags({"messages": [], "metadata": metadata}, parsed)
    assert recorded["metadata"] == {"tags": {"env": "staging"}}


@pytest.mark.unit
def test_inference_references_tolerates_malformed_values_while_parse_references_stays_strict() -> None:
    assert inference_references({"references": ["r1", "r2"]}) == ("r1", "r2")
    assert inference_references({}) == ()
    for bad in ("x", 42, [1, "r2"], {"a": "b"}):
        assert inference_references({"references": bad}) == ()
        with pytest.raises(ValueError, match="references"):
            parse_references({"references": bad})
