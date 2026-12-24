"""Error answers of a provider without the key that Reef called it with.

A provider can repeat the key in an error, literally or in an escaped form that a reader can decode. So a filter reads
the decoded values of an error and builds the text or the JSON again from them. A text that it cannot decide on is left
out.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any
from urllib.parse import unquote

from reef_client.provider_protocol import SSE_DONE, frame_data

from reef.inference.chat_streaming import sse_failure

#: What a text shows in place of the key.
HIDDEN_KEY = "***"
#: What stands in place of a text that can hold the key in a form that Reef does not replace.
LEFT_OUT = "[Reef left out the provider's text]"
#: The most characters of a provider's message that an error of Reef repeats.
MESSAGE_CHARACTERS = 400
#: How many escapes inside one another a filter decodes before it leaves the text out.
DECODED_LEVELS = 5
ESCAPE = re.compile(r"\\+(?:u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|(.))", re.DOTALL)


def unescaped(text: str) -> str:
    """``text`` with one level of its backslash, percent and HTML escapes decoded."""

    def character(match: re.Match[str]) -> str:
        code = match[1] or match[2]
        return chr(int(code, 16)) if code else match[3]

    return html.unescape(unquote(ESCAPE.sub(character, text)))


class KeyRedaction:
    """Keep one key out of a provider's errors.

    Values: ``api_key`` is the provider's non-empty key, or None for a provider that takes none, whose texts stay as
    they are.
    Purpose: ``NamedModelHandler`` makes one for its model, and the inference service uses it for the errors of a call.
    """

    def __init__(self, api_key: str | None) -> None:
        self.api_key = api_key

    def text(self, text: str) -> str:
        """``text``, a decoded text, with ``HIDDEN_KEY`` for the key; ``LEFT_OUT`` when an escaped form of the key is in
        it, or escapes too deep to read."""
        if self.api_key is None:
            return text
        shown = text.replace(self.api_key, HIDDEN_KEY)
        level = shown
        for _ in range(DECODED_LEVELS):
            decoded = unescaped(level)
            if self.api_key in decoded:
                return LEFT_OUT
            if decoded == level:
                return shown
            level = decoded
        return LEFT_OUT

    def value(self, value: Any) -> Any:
        """The decoded JSON ``value`` with each of its texts, also the names of its fields, as ``text`` gives it, and
        ``HIDDEN_KEY`` for a number that holds the key."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(entry) for entry in value]
        if isinstance(value, dict):
            return {self.text(name): self.value(entry) for name, entry in value.items()}
        # A key of digits can come back as a number.
        return HIDDEN_KEY if self.api_key is not None and self.api_key in json.dumps(value) else value

    def message(self, body: str) -> str:
        """The message of the error ``body``, at most ``MESSAGE_CHARACTERS`` long: the text in the place where a
        provider puts it, or the whole body when a JSON object has none there. ``LEFT_OUT`` for a body that is no JSON
        object, unless there is no key."""
        try:
            reply = json.loads(body)
        except (ValueError, RecursionError):
            reply = None
        if not isinstance(reply, dict):
            return LEFT_OUT if self.api_key is not None else body[:MESSAGE_CHARACTERS]
        error = reply.get("error")
        places = (
            error.get("message") if isinstance(error, dict) else error,
            reply.get("message"),
            reply.get("detail"),
        )
        found = next((place for place in places if isinstance(place, str) and place), None)
        shown = self.text(found) if found is not None else json.dumps(self.value(reply), ensure_ascii=False)
        return shown[:MESSAGE_CHARACTERS]

    def event(self, frame: bytes) -> bytes:
        """One event ``frame`` of a stream. An event that reports a failure is built again from its decoded values, and
        one whose data is no JSON becomes an error event. Any other event stays as it is, and so does each event without
        a key."""
        if self.api_key is None:
            return frame
        data = frame_data(frame)
        try:
            value = json.loads(data) if data and data != SSE_DONE else None
        except (ValueError, RecursionError):
            value = {"error": {"message": LEFT_OUT}}
        else:
            if sse_failure(frame, payload=value) is None:
                return frame
        lines = frame.decode(errors="replace").splitlines()
        named = [line for line in lines if line.startswith("event:")]
        name = "".join(f"event: {self.text(line[6:].strip())}\n" for line in named[-1:])
        return f"{name}data: {json.dumps(self.value(value), ensure_ascii=False)}\n\n".encode()


__all__ = ["HIDDEN_KEY", "LEFT_OUT", "KeyRedaction"]
