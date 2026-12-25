"""What the scripts of a round printed, read from the files of its Harbor trial (RFC #2370)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.work.recipe_rounds import MAX_OUTPUT_BYTES, RoundOutput, ScriptOutput
from reef.execution.sandbox.round_output import (
    SRC_OUTPUT_FILE,
    TESTS_OUTPUT_FILE,
    TOKEN_MARK,
    hide_tokens,
    read_output_end,
    read_round_output,
)

SRC, TESTS = (
    round_token_for("service-token", RoundCredential("s", "a" * 32, 1, 2, phase, 2_000_000_000))
    for phase in ("src", "tests")
)


def write(jobs: Path, name: Path, data: bytes) -> Path:
    """Write ``data`` as the output file ``name`` of the one trial of ``jobs``."""
    path = jobs / "job" / "trial" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.unit
def test_the_output_of_a_trial_without_a_result_reads_without_its_tokens(tmp_path: Path) -> None:
    write(tmp_path, SRC_OUTPUT_FILE, f"token={SRC}\nother={TESTS}.\n".encode())
    assert read_round_output(tmp_path, (SRC, TESTS)) == RoundOutput(
        ScriptOutput(f"token={TOKEN_MARK}\nother={TOKEN_MARK}.\n"), None
    )
    write(tmp_path, TESTS_OUTPUT_FILE, b"")
    output = read_round_output(tmp_path, (SRC, TESTS))
    assert output is not None and output.tests == ScriptOutput("")


@pytest.mark.unit
def test_no_trial_or_no_output_file_reads_as_none(tmp_path: Path) -> None:
    assert read_round_output(tmp_path / "missing", ()) is None
    (tmp_path / "job" / "trial").mkdir(parents=True)
    assert read_round_output(tmp_path, ()) is None


@pytest.mark.unit
def test_a_long_output_keeps_its_end_and_says_that_its_start_is_missing(tmp_path: Path) -> None:
    path = write(tmp_path, SRC_OUTPUT_FILE, b"x" * MAX_OUTPUT_BYTES)
    assert read_output_end(path) == ScriptOutput("x" * MAX_OUTPUT_BYTES, False)
    # The file is larger than any memory; the disk holds its last bytes alone.
    with path.open("r+b") as file:
        file.seek(1 << 42)
        file.write(b"y" * MAX_OUTPUT_BYTES + b"the end\n")
    output = read_output_end(path)
    assert output is not None and output.truncated
    assert output.text == "y" * (MAX_OUTPUT_BYTES - 8) + "the end\n"


@pytest.mark.unit
def test_a_cut_inside_a_character_or_a_token_leaves_no_part_of_it(tmp_path: Path) -> None:
    path = write(tmp_path, SRC_OUTPUT_FILE, "é".encode() * MAX_OUTPUT_BYTES + b"!")
    output = read_output_end(path)
    assert output is not None and output.text == "é" * (MAX_OUTPUT_BYTES // 2 - 1) + "!"

    half = len(SRC) // 2
    write(tmp_path, SRC_OUTPUT_FILE, SRC.encode() + b"z" * (MAX_OUTPUT_BYTES - half))
    cut = read_round_output(tmp_path, (SRC, TESTS))
    assert cut is not None and cut.src is not None and cut.src.truncated
    assert cut.src.text == TOKEN_MARK + "z" * (MAX_OUTPUT_BYTES - half)


@pytest.mark.unit
def test_an_output_that_is_not_utf_8_stays_within_the_limit(tmp_path: Path) -> None:
    write(tmp_path, SRC_OUTPUT_FILE, b"\xff" * MAX_OUTPUT_BYTES)
    output = read_round_output(tmp_path, ())
    assert output is not None and output.src is not None and output.src.truncated
    assert set(output.src.text) == {"\ufffd"} and len(output.src.text.encode()) <= MAX_OUTPUT_BYTES


@pytest.mark.unit
def test_only_a_regular_file_is_an_output(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("a file of the host")
    trial = tmp_path / "job" / "trial"
    for name in (SRC_OUTPUT_FILE, TESTS_OUTPUT_FILE):
        (trial / name).parent.mkdir(parents=True)
    (trial / SRC_OUTPUT_FILE).symlink_to(secret)
    # A pipe without a writer would make a plain open wait.
    os.mkfifo(trial / TESTS_OUTPUT_FILE)
    assert read_round_output(tmp_path, ()) is None


@pytest.mark.unit
def test_the_end_of_a_token_is_hidden_and_other_text_stays() -> None:
    assert hide_tokens(f"src exited 1: {SRC[-40:]}", (SRC, TESTS)) == f"src exited 1: {TOKEN_MARK}"
    assert hide_tokens("nothing to hide", (SRC, TESTS)) == "nothing to hide"
