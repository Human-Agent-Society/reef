"""A declared message: one ``message_field`` per field gives its checks, its JSON and its service reference (#2169)."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.message_fields import (
    BOOLEAN,
    INTEGER,
    NAME,
    NUMBER,
    OBJECT,
    POSITIVE_INTEGER,
    STRING,
    TEXT,
    TEXT_MAP,
    TextCodec,
    TextSetCodec,
    choice,
    listed,
    nullable,
)
from reef.core.messages import DeclarativeMessage, message_field, nested
from reef.core.work.catalog import QUEUES
from reef.protocol.base import JsonValue, MessageError

TEXT_SET = TextSetCodec()


class Part(DeclarativeMessage, constants={"type": "part", "stored": True}):
    """A test message with constants."""

    name: str = message_field("name", NAME, "The name.")


class Sample(DeclarativeMessage):
    """A test message with each codec and each rule for a missing key."""

    name: str = message_field("name", TEXT, "A required key.")
    parent: str | None = message_field("parent", nullable(TEXT), "A required key that can be null.")
    seen: str | None = message_field("seen", nullable(TEXT), "Missing reads as null.", missing=None)
    label: str = message_field("label", STRING, "Left out when default.", default="default", omit_default=True)
    enabled: bool = message_field("enabled", BOOLEAN, "A flag.", default=False)
    count: int = message_field("count", POSITIVE_INTEGER, "From 1.", default=1)
    limit: int | None = message_field("limit", INTEGER, "Null is refused.", default=None, omit_default=True)
    weight: float = message_field("weight", NUMBER, "A number.", default=1.0)
    config: Mapping[str, JsonValue] = message_field(
        "config", OBJECT, "Null is missing.", default={"k": []}, null_is_missing=True
    )
    labels: Mapping[str, str] = message_field("labels", TEXT_MAP, "Texts.", default={})
    tags: tuple[str, ...] = message_field("tags", listed(TEXT), "A list.", default=())
    parts: tuple[Part, ...] = message_field("parts", listed(nested(Part)), "Nested.", default=())
    names: frozenset[str] = message_field("names", TEXT_SET, "Sorted.", default=frozenset())
    mode: str = message_field("mode", choice(("a", "b")), "a or b.", default="a")
    kept: str | None = message_field("kept", nullable(TEXT), "Required in JSON.", default=None, key_required=True)


MINIMAL = {"name": "n", "parent": None, "kept": None}


@pytest.mark.property
@given(
    tags=st.lists(st.text(min_size=1, max_size=6), max_size=4),
    count=st.integers(1, 2**70),
    weight=st.one_of(st.integers(-5, 5), st.floats(allow_nan=False, allow_infinity=False)),
    label=st.sampled_from(["default", "", "x"]),
    limit=st.sampled_from([None, 0, 3]),
)
@example(tags=["b", "a", "b"], count=3, weight=2, label="default", limit=None)
def test_a_declared_message_reads_what_it_writes_and_omits_only_defaults(tags, count, weight, label, limit) -> None:
    wire = {
        **MINIMAL,
        "seen": "s",
        "label": label,
        "enabled": True,
        "count": count,
        "limit": limit,
        "weight": weight,
        "config": {"k": 1},
        "labels": {"team": "ml"},
        "tags": tags,
        "parts": [{"type": "part", "stored": True, "name": tag} for tag in ("x", "y")],
        "names": sorted(set(tags)),
        "mode": "b",
    }
    if limit is None:
        del wire["limit"]
    message = Sample.from_json({**wire, "unknown": 1})
    assert message.tags == tuple(tags) and message.names == frozenset(tags)
    assert message.parts == (Part("x"), Part("y"))
    assert type(message.weight) is float
    if label == "default":
        del wire["label"]
    encoded = message.to_json()
    assert encoded == wire
    assert Sample.from_json(json.loads(json.dumps(encoded))) == message


@pytest.mark.property
def test_a_missing_key_a_null_and_a_default_stay_apart() -> None:
    first, second = Sample.from_json(MINIMAL), Sample("n", None, None)
    assert first == second
    assert first.config == {"k": []} and first.config["k"] is not second.config["k"]
    assert "label" not in first.to_json() and "limit" not in first.to_json()
    assert Sample.from_json({**MINIMAL, "config": None}) == first
    for key in MINIMAL:
        with pytest.raises(MessageError) as missing:
            Sample.from_json({name: value for name, value in MINIMAL.items() if name != key})
        assert missing.value.key == key
    for key in ("label", "enabled", "count", "limit", "weight", "labels", "tags", "parts", "names", "mode"):
        with pytest.raises(MessageError) as null:
            Sample.from_json({**MINIMAL, key: None})
        assert null.value.key == key


class StrippedCodec(TextCodec):
    """Text that a message holds without surrounding spaces."""

    def settle(self, value: str) -> str:
        return value.strip()


class Settled(DeclarativeMessage):
    title: str | None = message_field("title", StrippedCodec(), "A title.", default=None, omit_default=True)


@pytest.mark.property
def test_a_message_holds_the_settled_value_and_leaves_an_omitted_none_alone() -> None:
    assert Settled(" a ") == Settled.from_json({"title": "a "}) == Settled("a")
    assert Settled() == Settled.from_json({}) and Settled().to_json() == {}
    with pytest.raises(MessageError):
        Settled.from_json({"title": None})


@pytest.mark.property
@given(st.dictionaries(st.text(max_size=3), st.integers(), max_size=3), st.text(max_size=3), st.booleans())
def test_a_declared_default_is_checked_and_outlives_changes_to_the_callers_object(default, added, required) -> None:
    given_default, given_missing = dict(default), dict(default)

    class Configured(DeclarativeMessage):
        needed: dict[str, JsonValue] = message_field("needed", OBJECT, "Needed.", missing=given_missing)
        config: dict[str, JsonValue] = message_field("config", OBJECT, "A config.", default=given_default)

    message = Configured({})
    for changed in (given_default, given_missing):
        changed[added] = "changed"
    assert message == Configured({}) and message.config == default
    assert Configured.from_json({}) == Configured(dict(default), dict(default))
    with pytest.raises(MessageError):
        message_field("name", TEXT, "A name.", default="", key_required=required)


@pytest.mark.property
def test_the_constructor_and_the_reader_refuse_a_value_at_the_same_key() -> None:
    invalid: dict[str, tuple[object, ...]] = {
        "name": ("", None, 1),
        "parent": ("", 0),
        "count": (0, True, 1.5),
        "limit": (-1, False, "1"),
        "enabled": (0, "false"),
        "config": ([], "x"),
        "labels": ({"x": 1}, []),
        "weight": (True, "1", math.inf, math.nan, 10**400),
        "mode": ("c", 1, ""),
    }
    for key, values in invalid.items():
        for value in values:
            with pytest.raises(MessageError) as built:
                Sample(**{"name": "n", "parent": None, "seen": None, key: value})
            with pytest.raises(MessageError) as read:
                Sample.from_json({**MINIMAL, key: value})
            assert built.value.key == read.value.key == key, (key, value)
    for key, value in (
        ("tags", ["a"]),
        ("tags", ("",)),
        ("names", {"a"}),
        ("names", frozenset({""})),
        ("parts", (1,)),
    ):
        with pytest.raises(MessageError) as built:
            Sample(**{"name": "n", "parent": None, "seen": None, key: value})
        assert built.value.key == key
    with pytest.raises(MessageError, match="Sample must be a JSON object"):
        Sample.from_json([])
    for stored in ({}, {"type": "part", "stored": 1}, {"type": "other", "stored": True}):
        with pytest.raises(MessageError) as constant:
            Part.from_json({"name": "x", **stored})
        assert constant.value.key in Part.constants


@pytest.mark.property
def test_a_wrong_declaration_fails_in_the_class_statement() -> None:
    with pytest.raises(TypeError, match="plain is not a message_field"):

        class Undeclared(DeclarativeMessage):
            plain: str

    with pytest.raises(TypeError, match="declares the JSON key name twice"):

        class Repeated(DeclarativeMessage):
            first: str = message_field("name", TEXT, "One.")
            second: str = message_field("name", TEXT, "Two.")

    with pytest.raises(TypeError, match="declares the JSON key type twice"):

        class RepeatedConstant(DeclarativeMessage, constants={"type": "x"}):
            kind: str = message_field("type", TEXT, "One.")

    with pytest.raises(TypeError, match="overrides check_values, not __post_init__"):

        class SkipsChecks(DeclarativeMessage):
            def __post_init__(self) -> None:
                return

    for codec, default in ((TEXT, ""), (POSITIVE_INTEGER, 0), (INTEGER, None), (listed(TEXT), ["a"])):
        with pytest.raises(MessageError):
            message_field("x", codec, "A default that the codec refuses.", default=default)
    for options in ({"omit_default": True}, {"null_is_missing": True}):
        with pytest.raises(ValueError, match="need the value of a missing key"):
            message_field("x", TEXT, "No default.", **options)
    for key, text in (("", "x"), ("x", "")):
        with pytest.raises(ValueError, match="a JSON key and a description"):
            message_field(key, TEXT, text)


@pytest.mark.property
def test_the_reference_lists_the_constants_and_then_each_declared_key() -> None:
    assert Part.reference_keys() == (
        ("type", "string", 'always ``"part"``.'),
        ("stored", "boolean", "always ``true``."),
        ("name", "string", "The name."),
    )
    types = {key: json_type for key, json_type, _ in Sample.reference_keys()}
    assert types["parent"] == "string or null"
    assert types["parts"] == "list of object, a ``Part``"
    declared = [
        message
        for queue, part in itertools.product(QUEUES, ("payload", "result", "progress"))
        for message in (getattr(kind, part) for kind in queue.kinds)
        if issubclass(message, DeclarativeMessage)
    ]
    for message in declared:
        keys = [key for key, _, _ in message.reference_keys()]
        assert keys and len(keys) == len(set(keys)), message
