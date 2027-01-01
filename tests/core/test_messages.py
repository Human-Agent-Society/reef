"""Messages read the keys of stored JSON objects with one set of checks."""

import json
from dataclasses import dataclass
from itertools import product
from typing import Self

import pytest

from reef.core.messages import (
    EmptyMessage,
    Message,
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
from reef.protocol.base import JsonValue, MessageError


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


@pytest.mark.property
def test_stored_messages_preserve_explicit_counts_and_default_only_when_missing():
    for name, count in product(("a", "☀", "two words"), (0, 1, 3, 2**54)):
        wire = json.loads(json.dumps(Ask(name, count).to_json()))
        assert Ask.from_json(wire) == Ask(name, count)
        del wire["count"]
        assert Ask.from_json(wire) == Ask(name, 1)
        assert EmptyMessage.from_json(wire).to_json() == {}


@pytest.mark.property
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
    with pytest.raises(MessageError) as extra:
        read({**value, "unrelated": {"k": 1}})
    assert extra.value.key == error.value.key


@pytest.mark.property
def test_an_error_of_a_whole_object_names_no_key() -> None:
    for value in (None, 0, False, "x", [], [1]):
        with pytest.raises(MessageError) as error:
            stored_object(value, "payload")
        assert error.value.key is None


@pytest.mark.property
def test_optional_readers_take_a_missing_or_null_key_as_none() -> None:
    for key in ("k", "field-name", "☀"):
        assert read_optional_text({}, key) is None
        assert read_optional_text({key: None}, key) is None
        assert read_object({}, key, default={}) == {}
        assert read_string({}, key, default="") == ""
    assert isinstance(MessageError("x"), ValueError)
