"""Messages read the keys of stored JSON objects with one set of checks."""

from dataclasses import dataclass
from typing import Self

import pytest

from reef.core.messages import (
    EmptyMessage,
    Message,
    MessageError,
    read_bool,
    read_int,
    read_number,
    read_object,
    read_optional_text,
    read_string,
    read_text,
    read_text_map,
    read_texts,
    stored_object,
)
from reef.core.values import JsonValue


@dataclass(frozen=True)
class Ask(Message):
    """A test message: ``name`` (non-empty string) and ``count`` (integer from 0, default 1 when missing)."""

    name: str
    count: int = 1

    def to_json(self) -> dict[str, JsonValue]:
        return {"name": self.name, "count": self.count}

    @classmethod
    def from_json(cls, value) -> Self:
        return cls(read_text(value, "name"), read_int(value, "count", default=1))


@pytest.mark.unit
def test_a_message_round_trips_and_reads_a_legacy_default() -> None:
    assert Ask.from_json(Ask("a", 3).to_json()) == Ask("a", 3)
    assert Ask.from_json({"name": "a"}) == Ask("a", 1)
    assert EmptyMessage.from_json({"old": 1}).to_json() == {}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("read", "value"),
    [
        (lambda v: read_text(v, "k"), {"k": ""}),
        (lambda v: read_int(v, "k"), {"k": True}),
        (lambda v: read_number(v, "k"), {"k": float("nan")}),
        (lambda v: read_bool(v, "k"), {"k": 1}),
        (lambda v: read_object(v, "k"), {"k": []}),
        (lambda v: read_texts(v, "k"), {"k": ["a", ""]}),
        (lambda v: read_texts(v, "k"), {"k": "a"}),
        (lambda v: read_text_map(v, "k"), {"k": {"a": 1}}),
        (lambda v: read_string(v, "k"), {}),
    ],
)
def test_a_reader_names_the_key_that_is_wrong(read, value) -> None:
    """The error's ``key`` is the contract; its text is for a person and may change (RFC #2188)."""
    with pytest.raises(MessageError) as error:
        read(value)
    assert error.value.key == "k"
    assert "k" in str(error.value)


@pytest.mark.unit
def test_an_error_of_a_whole_object_names_no_key() -> None:
    with pytest.raises(MessageError) as error:
        stored_object([], "payload")
    assert error.value.key is None


@pytest.mark.unit
def test_optional_readers_take_a_missing_or_null_key_as_none() -> None:
    assert read_optional_text({}, "k") is None
    assert read_optional_text({"k": None}, "k") is None
    assert read_object({}, "k", default={}) == {}
    assert read_string({}, "k", default="") == ""
    assert isinstance(MessageError("x"), ValueError)
