from __future__ import annotations

import hashlib
import json
from email.message import Message
from functools import partial
from http.client import parse_headers
from io import BytesIO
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
from reef.execution.sandbox.relay import SizedReplyReader
from reef.execution.sandbox.relay import parse_content_length as relay_parse_content_length
from reef.protocol.records import RequestType, inference_references, parse_references


@pytest.mark.property
def test_only_a_scenario_header_identifies_the_scenario_regardless_of_case() -> None:
    for kind in (RequestType.INFERENCE, RequestType.REPORT):
        headers = {"X-reef-Release-Id": "checkpoint-v42"}
        with pytest.raises(HeaderError, match="x-reef-scenario"):
            parse_request_headers(headers, kind)
        for name in ("x-reef-scenario", "X-reef-Scenario", "X-REEF-SCENARIO"):
            assert parse_request_headers({**headers, name: " code-repair "}, kind) == RequestHeaders(
                scenario="code-repair", request_type=kind
            )


@pytest.mark.property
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
    for references in (["r1"], ["r2", "r1"], ["r1", "r2", "r3"]):
        encoded = {**report.to_dict(), "references": references}
        assert ReportPayload.from_dict(encoded).to_dict() == encoded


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


@pytest.mark.property
@pytest.mark.parametrize("parser", [parse_content_length, relay_parse_content_length], ids=["wire", "relay"])
def test_content_length_is_independent_of_header_case_padding_and_representation(parser) -> None:
    assert parser({}) == parser(Message()) == 0
    for name, padding, value in product(
        ("Content-Length", "content-length", "CONTENT-LENGTH", "CoNtEnT-LeNgTh"),
        ("", " ", "\t", " \t"),
        (0, 7, 12, 42, 2**32),
    ):
        for digits in (str(value), f"{value:012d}"):
            raw = padding + digits + padding
            message = Message()
            message[name] = raw
            body = bytes(range(min(value, 42)))
            stream = BytesIO(f"{name}: {raw}\r\n\r\n".encode() + body + b"next")
            length = parser(parse_headers(stream))
            assert parser({name: raw}) == parser(message) == length == value, (name, raw)
            reader = SizedReplyReader(stream, length)
            if value > len(body):
                with pytest.raises(EOFError, match="truncated"):
                    reader.finish()
            else:
                assert b"".join(iter(partial(reader.read_some, 5), b"")) == body
                assert reader.done and stream.read() == b"next"


@pytest.mark.property
@pytest.mark.parametrize("parser", [parse_content_length, relay_parse_content_length], ids=["wire", "relay"])
def test_content_length_rejects_non_decimal_characters_in_both_header_forms(parser) -> None:
    # A sign, separator or non-ASCII digit must never change the size a peer reads.
    invalid = {"", "abc", "5, 5", "1_000", "²", "-1", "+5"}
    for char in map(chr, range(256)):
        if char not in "0123456789":
            invalid.add(f"1{char}5")
            if char not in " \t":
                invalid.update((f"{char}5", f"5{char}"))
    for value in sorted(invalid):
        message = Message()
        message["Content-Length"] = value
        for headers in (message, {"Content-Length": value}):
            with pytest.raises(ValueError, match="invalid Content-Length"):
                parser(headers)


@pytest.mark.property
@pytest.mark.parametrize("parser", [parse_content_length, relay_parse_content_length], ids=["wire", "relay"])
def test_parse_content_length_rejects_duplicate_headers(parser) -> None:
    # Repeated names are ambiguous even when both decimal representations agree.
    for first, second in product(("0", "2", "02", "1234"), repeat=2):
        message = Message()
        message["Content-Length"] = first
        message["Content-Length"] = second
        for headers in (message, {"Content-Length": first, "content-length": second}):
            with pytest.raises(ValueError, match="multiple Content-Length"):
                parser(headers)


def test_only_the_header_sets_the_recorded_session_digest() -> None:
    body = {"metadata": {"session_key_sha256": "forged", "tags": {"trajectory-scope": "fake"}}}
    headers = {"x-reef-scenario": "a", "x-reef-tag-trajectory-scope": "verified"}
    parsed = parse_request_headers(headers, RequestType.INFERENCE)
    assert with_request_tags(body, parsed) == {"metadata": {"tags": {"trajectory-scope": "verified"}}}
    assert with_request_tags(body, RequestHeaders("a", RequestType.INFERENCE)) == {
        "metadata": {"tags": {"trajectory-scope": "fake"}}
    }
    assert body["metadata"]["session_key_sha256"] == "forged"


@pytest.mark.property
def test_wire_and_route_agree_on_utf8_and_latin1_headers() -> None:
    route = PublicRoute("POST", "/v1/chat/completions", access="use", scenario_header=True)
    names = ("x-reef-scenario", "x-reef-tag-user", "x-reef-parent", "x-reef-session-key")
    # A valid multibyte sequence uses UTF-8. A truncated or mixed sequence falls back as a whole.
    octets = [bytes([codepoint]) for codepoint in range(256)]
    octets.extend([b"\xc3\xa9", b"\xc3\xa9\xff", "雪🚀".encode(), "雪🚀".encode()[:-1]])
    for middle in octets:
        value = b"a" + middle + b"b"
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError:
            text = value.decode("latin-1")
        raw = value.decode("utf-8", "surrogateescape")
        assert decode_header_value(raw) == decode_header_value(text) == text
        # The same value reaches routing, the record and the session digest under either encoding.
        parsed = parse_request_headers(dict.fromkeys(names, raw), RequestType.INFERENCE)
        assert parsed == parse_request_headers(dict.fromkeys(names, text), RequestType.INFERENCE)
        assert parsed.scenario == parsed.parent == text
        assert route.target({}, {"x-reef-scenario": raw}, {}).scenario == text
        assert parsed.tags == {"user": text}
        body = with_request_tags({"metadata": {"session_key_sha256": "forged"}}, parsed)
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        assert json.loads(encoded)["metadata"] == {
            "tags": {"user": text},
            "parent": text,
            "session_key_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    assert decode_header_value("a\ud800b") == "a?b"


@pytest.mark.integration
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
    parsed = parse_request_headers({"X-Reef-Scenario": "math", "X-Reef-Tag-env": "staging"}, RequestType.INFERENCE)
    recorded = with_request_tags({"messages": [], "metadata": metadata}, parsed)
    assert recorded["metadata"] == {"tags": {"env": "staging"}}


@pytest.mark.property
def test_inference_references_tolerates_malformed_values_while_parse_references_stays_strict() -> None:
    for size in range(1, 6):
        values = [f"r{n}" for n in range(1, size + 1)]
        assert inference_references({"references": values}) == tuple(values)
        for index in range(size):
            bad = {"references": [*values[:index], 1, *values[index + 1 :]]}
            assert inference_references(bad) == ()
            with pytest.raises(ValueError, match="references"):
                parse_references(bad)
    assert inference_references({}) == ()
    for bad in ("x", 42, {"a": "b"}):
        assert inference_references({"references": bad}) == ()
        with pytest.raises(ValueError, match="references"):
            parse_references({"references": bad})
