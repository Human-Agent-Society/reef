"""Compatibility imports for the values defined in reef.protocol.http.headers."""

from reef.protocol.http.headers import (
    PARENT_HEADER,
    SCENARIO_HEADER,
    TAG_HEADER_PREFIX,
    HeaderError,
    ReportPayload,
    RequestHeaders,
    RequestType,
    parse_references,
    parse_request_headers,
    scenario_header,
    with_request_tags,
)

__all__ = [
    "PARENT_HEADER",
    "SCENARIO_HEADER",
    "TAG_HEADER_PREFIX",
    "HeaderError",
    "ReportPayload",
    "RequestHeaders",
    "RequestType",
    "parse_references",
    "parse_request_headers",
    "scenario_header",
    "with_request_tags",
]
