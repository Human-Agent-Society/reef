"""Read what the scripts of one round printed from the files of its Harbor trial (RFC #2370).

Harbor writes the standard output and the standard error of a script together into one file: ``SRC_OUTPUT_FILE`` for
``src`` and ``TESTS_OUTPUT_FILE`` for the tests, below the directory of the trial. A file can be larger than memory,
so ``read_output_end`` reads its end alone. A script holds a token of the round, and ``src`` the secrets that the
recipe names, and it can print them: ``HiddenValues`` replaces them before Reef stores a text.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from reef.core.work.recipe_rounds import MAX_OUTPUT_BYTES, RoundOutput, ScriptOutput

SRC_OUTPUT_FILE = Path("agent", "oracle.txt")
TESTS_OUTPUT_FILE = Path("verifier", "test-stdout.txt")
#: What a stored text holds in the place of a token of the round. A secret has ``[secret NAME]``.
TOKEN_MARK = "[round token]"
#: The shortest value that ``HiddenValues`` replaces, in bytes. A shorter one, such as ``1`` or ``true``, is a part of
#: much other text, which its mark would spoil.
MIN_HIDDEN_BYTES = 8


@dataclass(frozen=True)
class HiddenValues:
    """The values of one round that no stored text may hold.

    Values: ``marks`` maps each value, at least ``MIN_HIDDEN_BYTES`` bytes, to the text that takes its place, a
    non-empty string. Purpose: the round worker makes one of the round's tokens and secrets (``of_round``), and passes
    each output and each error of the round through it.
    """

    marks: Mapping[bytes, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all(len(value) >= MIN_HIDDEN_BYTES and mark for value, mark in self.marks.items()):
            raise ValueError(f"a hidden value has at least {MIN_HIDDEN_BYTES} bytes, and a mark")

    @classmethod
    def of_round(cls, tokens: Iterable[str], secrets: Mapping[str, str]) -> HiddenValues:
        """The ``tokens`` of a round and the values of its ``secrets``, a map from the name of each variable. Each
        value counts as it is and without the white space around it, and a text of the two that is shorter than
        ``MIN_HIDDEN_BYTES`` is left out."""
        named = [(value, f"[secret {name}]") for name, value in secrets.items()]
        named += [(token, TOKEN_MARK) for token in tokens]
        marks = {os.fsencode(text): mark for value, mark in named for text in (value, value.strip())}
        return cls({value: mark for value, mark in marks.items() if len(value) >= MIN_HIDDEN_BYTES})

    def longest(self) -> int:
        """The number of bytes of the longest value, or 0 without one."""
        return max(map(len, self.marks), default=0)

    def hide(self, data: bytes, start: int = 0) -> bytes:
        """``data`` from the byte ``start``, with its mark in the place of each value. A value that begins before
        ``start`` and ends after it also becomes its mark. Two values that overlap become their two marks, or one when
        the marks are equal; a value inside another one counts as a part of it."""
        if not self.marks:
            return data[start:]
        parts, position, last_mark = [], start, ""
        longest_first = sorted(self.marks, key=len, reverse=True)
        # The lookahead consumes nothing, so it also finds a value that begins inside another one.
        for match in re.finditer(b"(?=(" + b"|".join(map(re.escape, longest_first)) + b"))", data):
            begin, end = match.span(1)
            if end <= position:
                continue
            mark = self.marks[match[1]]
            parts.append(data[position:begin])
            if begin >= position or mark != last_mark:
                parts.append(mark.encode())
            position, last_mark = end, mark
        return b"".join((*parts, data[position:]))

    def hide_in_error(self, error: str) -> str:
        """``error`` with its mark in the place of each value, and of each end of a value with at least
        ``MIN_HIDDEN_BYTES``: an error can quote the end of a line, whose cut can fall inside a value."""
        data = self.hide(error.encode("utf-8", "replace"))
        for value, mark in self.marks.items():
            for length in range(min(len(value) - 1, len(data)), MIN_HIDDEN_BYTES - 1, -1):
                if value[-MIN_HIDDEN_BYTES:] not in data:
                    break
                data = data.replace(value[-length:], mark.encode())
        return data.decode("utf-8", "replace")


def read_output_end(path: Path, hidden: HiddenValues) -> ScriptOutput | None:
    """The last ``MAX_OUTPUT_BYTES`` of the file ``path`` as text without the values of ``hidden``, or None when
    ``path`` is no regular file that this process can read, such as a link. A byte that is not UTF-8 becomes U+FFFD."""
    try:
        # Without O_NONBLOCK, the open of a named pipe would wait for a writer.
        with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
            status = os.fstat(file.fileno())
            if not stat.S_ISREG(status.st_mode):
                return None
            start = max(0, status.st_size - MAX_OUTPUT_BYTES)
            # The bytes before ``start`` show a value that ``start`` cuts.
            before = min(start, hidden.longest())
            file.seek(start - before)
            data = hidden.hide(file.read(before + MAX_OUTPUT_BYTES), before)
    except OSError:
        return None
    if start:
        # The text can begin inside a character: its last bytes, at most three, start with the bits 10.
        rest = next((index for index, byte in enumerate(data[:3]) if byte & 0xC0 != 0x80), 3)
        data = data[rest:]
    return ScriptOutput.end_of(data.decode("utf-8", "replace"), truncated=start > 0)


def read_round_output(jobs_path: Path, hidden: HiddenValues) -> RoundOutput | None:
    """What the scripts of the one trial in ``jobs_path``, the jobs directory of a Harbor run that ended, printed,
    without the values of ``hidden``. None when it holds no trial, or no output of a script. The trial can have failed:
    this needs no readable result."""
    for trial_directory in sorted(jobs_path.glob("*/*/")):
        src = read_output_end(trial_directory / SRC_OUTPUT_FILE, hidden)
        tests = read_output_end(trial_directory / TESTS_OUTPUT_FILE, hidden)
        if src is not None or tests is not None:
            return RoundOutput(src, tests)
    return None


__all__ = [
    "MIN_HIDDEN_BYTES",
    "SRC_OUTPUT_FILE",
    "TESTS_OUTPUT_FILE",
    "TOKEN_MARK",
    "HiddenValues",
    "read_output_end",
    "read_round_output",
]
