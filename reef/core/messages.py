"""Compatibility imports for the queue message API in reef.protocol.message."""

from reef.core.work.queue import EmptyMessage
from reef.protocol.message import (
    Message,
    MessageError,
    read_bool,
    read_int,
    read_number,
    read_object,
    read_optional_int,
    read_optional_number,
    read_optional_object,
    read_optional_string,
    read_optional_text,
    read_string,
    read_text,
    read_text_map,
    read_texts,
    stored_object,
)

__all__ = [
    "EmptyMessage",
    "Message",
    "MessageError",
    "read_bool",
    "read_int",
    "read_number",
    "read_object",
    "read_optional_int",
    "read_optional_number",
    "read_optional_object",
    "read_optional_string",
    "read_optional_text",
    "read_string",
    "read_text",
    "read_text_map",
    "read_texts",
    "stored_object",
]
