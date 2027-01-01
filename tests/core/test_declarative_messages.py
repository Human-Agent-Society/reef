"""Tests for declarative message field codecs and service-reference derivation (Part of #2169)."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.messages import (
    MESSAGE_FIELD_METADATA,
    DeclarativeMessage,
    MessageFieldSpec,
    message_field,
    message_field_specs,
)
from reef.protocol.base import MessageError


@dataclass(frozen=True)
class SampleDeclarative(DeclarativeMessage):
    name: str = message_field("name", kind="text", doc_type="string", description="Required name.")
    note: str | None = message_field("note", kind="optional_text", default=None, omit_none=True)
    label: str = message_field("label", kind="string", default="default", omit_default=True)
    alias: str | None = message_field("alias", kind="optional_string", default=None)
    enabled: bool = message_field("enabled", kind="bool", default=False)
    count: int = message_field("count", kind="int", minimum=1, default=1)
    limit: int | None = message_field("limit", kind="optional_int", minimum=0, default=None)
    weight: float = message_field("weight", kind="number", default=1.0)
    ratio: float | None = message_field("ratio", kind="optional_number", default=None)
    config: dict[str, Any] = message_field("config", kind="object", default_factory=dict)  # noqa: RUF009
    extra: Any = message_field("extra", kind="optional_object", default=None, omit_none=True)  # noqa: RUF009
    tags: tuple[str, ...] = message_field("tags", kind="texts", default_factory=tuple)
    labels: dict[str, str] = message_field("labels", kind="text_map", default_factory=dict)  # noqa: RUF009


@pytest.mark.property
@given(
    tags=st.lists(st.text(alphabet="abc123海", min_size=1, max_size=6), max_size=6),
    count=st.integers(1, 2**31),
    ratio=st.floats(min_value=0, max_value=1),
)
@example(tags=["alpha", "beta"], count=3, ratio=0.5)
def test_declarative_message_round_trip_and_omission_flags(tags, count, ratio) -> None:
    minimal = SampleDeclarative.from_json({"name": "job-1", "labels": {"env": "test"}})
    assert minimal.to_json() == {
        "name": "job-1",
        "alias": None,
        "enabled": False,
        "count": 1,
        "limit": None,
        "weight": 1.0,
        "ratio": None,
        "config": {},
        "tags": [],
        "labels": {"env": "test"},
    }
    full = {
        "name": "job-2",
        "note": "hello",
        "label": "custom",
        "alias": "",
        "enabled": True,
        "count": count,
        "limit": 0,
        "weight": 2,
        "ratio": ratio,
        "config": {"k": 1},
        "extra": {"a": True},
        "tags": tags,
        "labels": {"team": "ml"},
    }
    # Omission flags must work independently of one another.
    for note, label, extra in itertools.product((None, "hello"), ("default", "custom"), (None, {"a": True})):
        values = {**full, "note": note, "label": label, "extra": extra}
        message = SampleDeclarative.from_json(values)
        assert message.tags == tuple(tags)
        assert message.weight == 2.0 and isinstance(message.weight, float)
        expected = {key: value for key, value in values.items() if value not in (None, "default")}
        encoded = json.loads(json.dumps(message.to_json()))
        assert encoded == expected
        restored = SampleDeclarative.from_json(encoded)
        assert restored == message

        assert restored.to_json() == encoded


@pytest.mark.property
def test_invalid_fields_fail_at_the_same_key_in_the_constructor_and_decoder() -> None:
    invalid = {
        "name": ("", None, 1),
        "count": (0, -1, True, 1.5),
        "limit": (-1, False, "1"),
        "enabled": (0, 1, "false"),
        "config": (None, [], "x"),
        "labels": ({"x": 1}, [], None),
        "weight": (True, "1", None),
    }
    for key, values in invalid.items():
        for value in values:
            fields = {"name": "ok", key: value}
            with pytest.raises(MessageError) as direct:
                SampleDeclarative(**fields)
            with pytest.raises(MessageError) as decoded:
                SampleDeclarative.from_json(json.loads(json.dumps(fields)))
            assert direct.value.key == decoded.value.key == key, fields

    with pytest.raises(MessageError, match="SampleDeclarative must be a JSON object"):
        SampleDeclarative.from_json("not-an-object")  # type: ignore[arg-type]

    with pytest.raises(MessageError) as exc_info:
        SampleDeclarative(name="ok", tags=["list-not-tuple"], labels={})  # type: ignore[arg-type]
    assert exc_info.value.key == "tags"

    with pytest.raises(ValueError, match="both default and default_factory"):
        message_field("x", kind="object", default={}, default_factory=dict)
    with pytest.raises(TypeError, match="default_factory must be callable"):
        message_field("x", kind="text", default_factory=None)


@pytest.mark.property
def test_message_field_spec_invariants_checked_at_construction() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        MessageFieldSpec(attr="x", json_key="", kind="text")
    with pytest.raises(ValueError, match="kind must be one of"):
        MessageFieldSpec(attr="x", json_key="x", kind="unknown")
    with pytest.raises(ValueError, match="minimum must be an integer"):
        MessageFieldSpec(attr="x", json_key="x", kind="int", minimum=True)
    with pytest.raises(ValueError, match="minimum applies only"):
        MessageFieldSpec(attr="x", json_key="x", kind="text", minimum=1)
    with pytest.raises(ValueError, match="default_mode must be one of"):
        MessageFieldSpec(attr="x", json_key="x", kind="text", default_mode="other")  # type: ignore[arg-type]
    # The only legal omission policies depend on the declared default.
    # Cross each policy with both optional and required fields.
    for kind, minimum, value in (("text", 0, "a"), ("int", 2, 2), ("optional_int", 2, 2)):
        allowed = {
            "none": [(False, False)],
            "factory": [(False, False)],
            "value": [(False, False), (False, True)],
        }
        if kind == "optional_int":
            allowed["none"].append((True, False))
        for mode, omit_none, omit_default in itertools.product(allowed, (False, True), (False, True)):
            options = {
                "kind": kind,
                "minimum": minimum,
                "default_mode": mode,
                "omit_none": omit_none,
                "omit_default": omit_default,
            }
            default = value if mode == "value" else None
            if (omit_none, omit_default) not in allowed[mode]:
                with pytest.raises(ValueError, match=r"omit_none|omit_default"):
                    MessageFieldSpec("x", "x", default=default, **options)
                continue
            spec = MessageFieldSpec("x", "x", default=default, **options)
            assert spec.has_default == (mode != "none")
            if mode == "value":
                assert spec.default_value() == value
            else:
                with pytest.raises(ValueError, match="has no static default value"):
                    spec.default_value()
                with pytest.raises(ValueError, match="default must be None"):
                    MessageFieldSpec("x", "x", default=value, **options)

    for kind, minimum, invalid in (("text", 0, ""), ("int", 2, 1), ("optional_int", 2, 1)):
        with pytest.raises(ValueError, match="invalid default"):
            MessageFieldSpec("x", "x", kind, minimum=minimum, default_mode="value", default=invalid)

    @dataclass(frozen=True)
    class MismatchedFactory(DeclarativeMessage):
        config: dict[str, Any] = field(
            metadata={
                MESSAGE_FIELD_METADATA: MessageFieldSpec(
                    attr="", json_key="config", kind="object", default_mode="factory"
                )
            }
        )

    with pytest.raises(ValueError, match="without a dataclass factory"):
        message_field_specs(MismatchedFactory)

    @dataclass(frozen=True)
    class BaseDuplicate(DeclarativeMessage):
        first: str = message_field("name", kind="text")

    @dataclass(frozen=True)
    class ChildDuplicate(BaseDuplicate):
        second: str = message_field("name", kind="text")

    with pytest.raises(ValueError, match="duplicate json_key 'name'"):
        ChildDuplicate(first="a", second="b")
    with pytest.raises(ValueError, match="duplicate json_key 'name'"):
        message_field_specs(ChildDuplicate)


@pytest.mark.property
def test_declared_defaults_apply_only_for_missing_keys() -> None:
    def default_labels() -> dict[str, str]:
        return {"env": "test"}

    @dataclass(frozen=True)
    class DefaultsMessage(DeclarativeMessage):
        role: str = message_field("role", kind="text", default="team", omit_default=True)
        limit: int | None = message_field("limit", kind="optional_int", minimum=0, default=10)
        labels: dict[str, str] = message_field(  # noqa: RUF009
            "labels", kind="text_map", default_factory=default_labels
        )
        config: dict[str, Any] = message_field("config", kind="object", default_factory=dict)  # noqa: RUF009

    defaults = {"role": "team", "limit": 10, "labels": {"env": "test"}, "config": {}}
    missing = object()
    for values in itertools.product((missing, "team", "user"), (missing, None, 0), (missing, {}), (missing, {"x": 1})):
        supplied = {k: v for k, v in zip(defaults, values, strict=True) if v is not missing}
        decoded = DefaultsMessage.from_json(supplied)
        expected = defaults | supplied
        assert decoded == DefaultsMessage(**expected)
        if expected["role"] == "team":
            del expected["role"]
        assert decoded.to_json() == expected
        assert DefaultsMessage.from_json(json.loads(json.dumps(expected))) == decoded
        for key in ("role", "labels", "config"):
            with pytest.raises(MessageError) as exc_info:
                DefaultsMessage.from_json({**supplied, key: None})
            assert exc_info.value.key == key


@pytest.mark.property
def test_default_factory_runs_per_decoded_instance() -> None:
    counter = itertools.count(1)

    @dataclass(frozen=True)
    class SequenceMessage(DeclarativeMessage):
        seq: int = message_field("seq", kind="int", minimum=1, default_factory=lambda: next(counter))

    expected = 1
    for supplied in itertools.product((True, False), repeat=3):
        for explicit in supplied:
            instance = SequenceMessage.from_json({"seq": 99} if explicit else {})
            assert instance.seq == (99 if explicit else expected)
            expected += not explicit
            assert SequenceMessage.from_json(instance.to_json()) == instance
        assert SequenceMessage().seq == expected
        expected += 1


@pytest.mark.property
def test_static_mapping_default_is_isolated_per_instance() -> None:
    class HashableDict(dict[str, Any]):
        def __hash__(self) -> int:  # type: ignore[override]
            return id(self)

    original = HashableDict({"k": 1})

    @dataclass(frozen=True)
    class MappingDefaultMessage(DeclarativeMessage):
        config: dict[str, Any] = message_field("config", kind="object", default=original)  # noqa: RUF009

    original["k"] = 2
    for value in (None, False, 3, {"x": []}):
        first = MappingDefaultMessage()
        first.config["k"] = value
        assert MappingDefaultMessage.from_json(first.to_json()).config == {"k": value}
        assert MappingDefaultMessage().config == {"k": 1}
        assert MappingDefaultMessage.from_json({}).config == {"k": 1}
