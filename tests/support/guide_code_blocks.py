"""The code blocks of an RST guide, and the check that a block is code of the repository."""

from __future__ import annotations

import re


def code_blocks(source: str, language: str) -> list[str]:
    """The text of each ``.. code:: <language>`` block of an RST page, at any indent, without the block's indent."""
    blocks = []
    for match in re.finditer(rf"^( *)\.\. code:: {language}\n\n", source, re.MULTILINE):
        indent = match.group(1) + "   "
        lines = []
        for line in source[match.end() :].split("\n"):
            if line and not line.startswith(indent):
                break
            lines.append(line.removeprefix(indent))
        blocks.append("\n".join(lines).strip("\n") + "\n")
    return blocks


def stripped_lines(text: str) -> list[str]:
    """The lines of ``text`` without their indent, leaving out empty lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def holds(lines: list[str], excerpt: list[str]) -> bool:
    """Whether ``excerpt`` is a run of consecutive lines of ``lines``."""
    return not excerpt or any(
        lines[start] == excerpt[0] and lines[start : start + len(excerpt)] == excerpt
        for start in range(len(lines) - len(excerpt) + 1)
    )
