"""Read what the scripts of one round printed from the files of its Harbor trial (RFC #2370).

Harbor writes the standard output and the standard error of a script together into one file: ``SRC_OUTPUT_FILE`` for
``src`` and ``TESTS_OUTPUT_FILE`` for the tests, below the directory of the trial. A file can be larger than memory,
so ``read_output_end`` reads its end alone. A script holds a token of the round and can print it, so ``hide_tokens``
replaces the tokens before Reef stores a text.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from pathlib import Path

from reef.core.work.recipe_rounds import MAX_OUTPUT_BYTES, RoundOutput, ScriptOutput

SRC_OUTPUT_FILE = Path("agent", "oracle.txt")
TESTS_OUTPUT_FILE = Path("verifier", "test-stdout.txt")
#: What a stored text holds in the place of a token of the round.
TOKEN_MARK = "[round token]"
#: The shortest end of a token that ``hide_tokens`` also replaces: a text that lost its start can begin inside a token.
MIN_TOKEN_END_CHARACTERS = 8


def hide_tokens(text: str, tokens: Iterable[str]) -> str:
    """``text`` with ``TOKEN_MARK`` in the place of each of ``tokens``, non-empty strings, and of each end of one with at
    least ``MIN_TOKEN_END_CHARACTERS``."""
    for token in tokens:
        if token[-MIN_TOKEN_END_CHARACTERS:] not in text:
            continue
        for start in range(max(1, len(token) - MIN_TOKEN_END_CHARACTERS + 1)):
            text = text.replace(token[start:], TOKEN_MARK)
    return text


def read_output_end(path: Path) -> ScriptOutput | None:
    """The last ``MAX_OUTPUT_BYTES`` of the file ``path`` as text, or None when ``path`` is no regular file that this
    process can read, such as a link. A byte that is not UTF-8 becomes U+FFFD."""
    try:
        # Without O_NONBLOCK, the open of a named pipe would wait for a writer.
        with open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
            status = os.fstat(file.fileno())
            if not stat.S_ISREG(status.st_mode):
                return None
            start = max(0, status.st_size - MAX_OUTPUT_BYTES)
            file.seek(start)
            data = file.read(MAX_OUTPUT_BYTES)
    except OSError:
        return None
    if start:
        # The read can begin inside a character: its last bytes, at most three, start with the bits 10.
        rest = next((index for index, byte in enumerate(data[:3]) if byte & 0xC0 != 0x80), 3)
        data = data[rest:]
    return ScriptOutput.end_of(data.decode("utf-8", "replace"), truncated=start > 0)


def read_round_output(jobs_path: Path, tokens: Iterable[str]) -> RoundOutput | None:
    """What the scripts of the one trial in ``jobs_path``, the jobs directory of a Harbor run that ended, printed, without
    ``tokens``. None when it holds no trial, or no output of a script. The trial can have failed: this needs no
    readable result."""
    tokens = tuple(tokens)
    for trial_directory in sorted(jobs_path.glob("*/*/")):
        src, tests = (
            (
                None
                if output is None
                else ScriptOutput.end_of(hide_tokens(output.text, tokens), truncated=output.truncated)
            )
            for output in (
                read_output_end(trial_directory / SRC_OUTPUT_FILE),
                read_output_end(trial_directory / TESTS_OUTPUT_FILE),
            )
        )
        if src is not None or tests is not None:
            return RoundOutput(src, tests)
    return None


__all__ = [
    "SRC_OUTPUT_FILE",
    "TESTS_OUTPUT_FILE",
    "TOKEN_MARK",
    "hide_tokens",
    "read_output_end",
    "read_round_output",
]
