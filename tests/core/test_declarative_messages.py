"""Tests for declarative message field codecs and service-reference derivation (Part of #2169)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import pytest

from reef.core.messages import (
    MESSAGE_FIELD_METADATA,
    DeclarativeMessage,
    MessageFieldSpec,
    message_field,
    message_field_specs,
)
from reef.core.work.data import DataSyncRequest, ItemCount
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


@pytest.mark.unit
def test_declarative_message_round_trip_and_omission_flags() -> None:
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
    full = SampleDeclarative.from_json(
        {
            "name": "job-2",
            "note": "hello",
            "label": "custom",
            "alias": "",
            "enabled": True,
            "count": 3,
            "limit": 0,
            "weight": 2,
            "ratio": 0.5,
            "config": {"k": 1},
            "extra": {"a": True},
            "tags": ["alpha", "beta"],
            "labels": {"team": "ml"},
        }
    )
    assert full.tags == ("alpha", "beta")
    assert full.weight == 2.0
    assert full.to_json() == {
        "name": "job-2",
        "note": "hello",
        "label": "custom",
        "alias": "",
        "enabled": True,
        "count": 3,
        "limit": 0,
        "weight": 2.0,
        "ratio": 0.5,
        "config": {"k": 1},
        "extra": {"a": True},
        "tags": ["alpha", "beta"],
        "labels": {"team": "ml"},
    }


@pytest.mark.unit
def test_declarative_message_validation_and_specs() -> None:
    specs = {spec.attr: spec for spec in message_field_specs(SampleDeclarative)}
    assert specs["name"].json_key == "name"
    assert specs["count"].minimum == 1
    assert specs["note"].omit_none is True
    assert specs["label"].omit_default is True

    with pytest.raises(MessageError) as exc_info:
        SampleDeclarative.from_json({"name": "", "labels": {}})
    assert exc_info.value.key == "name"

    with pytest.raises(MessageError) as exc_info:
        SampleDeclarative(name="ok", count=0, labels={})
    assert exc_info.value.key == "count"

    with pytest.raises(MessageError, match="SampleDeclarative must be a JSON object"):
        SampleDeclarative.from_json("not-an-object")  # type: ignore[arg-type]

    with pytest.raises(MessageError) as exc_info:
        SampleDeclarative(name="ok", tags=["list-not-tuple"], labels={})  # type: ignore[arg-type]
    assert exc_info.value.key == "tags"

    with pytest.raises(ValueError, match="non-empty string"):
        message_field("", kind="text")
    with pytest.raises(ValueError, match="kind must be one of"):
        message_field("x", kind="unknown")
    with pytest.raises(ValueError, match="both default and default_factory"):
        message_field("x", kind="object", default={}, default_factory=dict)
    with pytest.raises(TypeError, match="default_factory must be callable"):
        message_field("x", kind="text", default_factory=None)

    with pytest.raises(MessageError) as exc_info:
        SampleDeclarative(name="ok", config=None)  # type: ignore[arg-type]
    assert exc_info.value.key == "config"


@pytest.mark.unit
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
    with pytest.raises(ValueError, match="omit_none applies only"):
        MessageFieldSpec(attr="x", json_key="x", kind="text", omit_none=True)
    with pytest.raises(ValueError, match="non-None default or default_factory"):
        MessageFieldSpec(
            attr="x",
            json_key="x",
            kind="optional_int",
            default_mode="value",
            default=10,
            omit_none=True,
        )
    with pytest.raises(ValueError, match="non-None default or default_factory"):
        MessageFieldSpec(
            attr="x",
            json_key="x",
            kind="optional_int",
            default_mode="factory",
            omit_none=True,
        )
    with pytest.raises(ValueError, match="static default value"):
        MessageFieldSpec(attr="x", json_key="x", kind="text", omit_default=True)
    with pytest.raises(ValueError, match="static default value"):
        MessageFieldSpec(
            attr="x",
            json_key="x",
            kind="int",
            default_mode="factory",
            omit_default=True,
        )
    with pytest.raises(ValueError, match="default must be None unless default_mode is 'value'"):
        MessageFieldSpec(attr="x", json_key="x", kind="text", default_mode="none", default="a")
    with pytest.raises(ValueError, match="default must be None unless default_mode is 'value'"):
        MessageFieldSpec(attr="x", json_key="x", kind="object", default_mode="factory", default={})
    with pytest.raises(ValueError, match="invalid default"):
        MessageFieldSpec(attr="x", json_key="x", kind="text", default_mode="value", default="")
    with pytest.raises(ValueError, match="invalid default"):
        MessageFieldSpec(attr="x", json_key="x", kind="int", minimum=2, default_mode="value", default=1)
    with pytest.raises(ValueError, match="has no static default value"):
        MessageFieldSpec(attr="x", json_key="x", kind="text").default_value()
    with pytest.raises(ValueError, match="has no static default value"):
        MessageFieldSpec(attr="x", json_key="x", kind="object", default_mode="factory").default_value()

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


@pytest.mark.unit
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

    defaulted = DefaultsMessage.from_json({})
    assert defaulted.role == "team"
    assert defaulted.limit == 10
    assert defaulted.labels == {"env": "test"}
    assert defaulted.config == {}
    assert DefaultsMessage.from_json(defaulted.to_json()) == defaulted

    explicit_null_optional = DefaultsMessage.from_json({"limit": None})
    assert explicit_null_optional.limit is None
    assert explicit_null_optional.to_json()["limit"] is None
    assert DefaultsMessage.from_json(explicit_null_optional.to_json()).limit is None

    for key in ("role", "labels", "config"):
        with pytest.raises(MessageError) as exc_info:
            DefaultsMessage.from_json({key: None})
        assert exc_info.value.key == key


@pytest.mark.unit
def test_default_factory_runs_per_decoded_instance() -> None:
    counter = itertools.count(1)

    @dataclass(frozen=True)
    class SequenceMessage(DeclarativeMessage):
        seq: int = message_field("seq", kind="int", minimum=1, default_factory=lambda: next(counter))

    assert SequenceMessage().seq == 1
    assert SequenceMessage.from_json({}).seq == 2
    assert SequenceMessage.from_json({}).seq == 3
    assert SequenceMessage.from_json({"seq": 99}).seq == 99
    assert SequenceMessage.from_json({}).seq == 4


@pytest.mark.unit
def test_static_mapping_default_is_isolated_per_instance() -> None:
    class HashableDict(dict[str, Any]):
        def __hash__(self) -> int:  # type: ignore[override]
            return id(self)

    original = HashableDict({"k": 1})

    @dataclass(frozen=True)
    class MappingDefaultMessage(DeclarativeMessage):
        config: dict[str, Any] = message_field("config", kind="object", default=original)  # noqa: RUF009

    original["k"] = 2
    first = MappingDefaultMessage()
    first.config["k"] = 3
    second = MappingDefaultMessage()
    assert second.config == {"k": 1}
    assert MappingDefaultMessage.from_json({}).config == {"k": 1}


@pytest.mark.unit
def test_pilot_messages_preserve_wire_format_and_errors() -> None:
    count = ItemCount.from_json({"items": 7})
    assert count.items == 7
    assert count.to_json() == {"items": 7}
    with pytest.raises(MessageError, match="items must be an integer from 0") as exc_info:
        ItemCount(-1)
    assert exc_info.value.key == "items"

    sync = DataSyncRequest.from_json({"owner": "team-a"})
    assert sync.owner == "team-a"
    assert sync.to_json() == {"owner": "team-a"}
    with pytest.raises(MessageError, match="owner must be a non-empty string") as exc_info:
        DataSyncRequest("")
    assert exc_info.value.key == "owner"
