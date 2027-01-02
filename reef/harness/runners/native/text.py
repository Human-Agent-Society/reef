"""Default prompt and UTF-8 handling shared by native turns, graphs and session logs."""

import re

DEFAULT_SYSTEM_PROMPT = "You are a coding agent. Use the tools to complete the task, then answer."

#: Matches any unpaired UTF-16 surrogate code point (U+D800..U+DFFF).
SURROGATES = re.compile(r"[\ud800-\udfff]")


def clean_utf8(text: str) -> str:
    """Return ``text`` with any unpaired UTF-16 surrogate replaced by U+FFFD, unchanged when already valid UTF-8."""
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return SURROGATES.sub("\ufffd", text)
