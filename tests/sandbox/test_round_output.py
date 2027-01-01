"""What the scripts of a round printed, read from the files of its Harbor trial (RFC #2370)."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.work.recipe_rounds import MAX_OUTPUT_BYTES, RoundOutput, ScriptOutput
from reef.execution.sandbox.round_output import (
    SRC_OUTPUT_FILE,
    TESTS_OUTPUT_FILE,
    TOKEN_MARK,
    HiddenValues,
    read_output_end,
    read_round_output,
)

src, tests = (
    round_token_for("service-token", RoundCredential("s", "a" * 32, 1, 2, phase, 2_000_000_000))
    for phase in ("src", "tests")
)
assert src is not None and tests is not None
SRC, TESTS = src, tests
HIDDEN = HiddenValues.of_round((SRC, TESTS), {})


def write(jobs: Path, name: Path, data: bytes) -> Path:
    """Write ``data`` as the output file ``name`` of the one trial of ``jobs``."""
    path = jobs / "job" / "trial" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.integration
def test_the_output_of_a_trial_without_a_result_reads_without_its_tokens(tmp_path: Path) -> None:
    assert read_round_output(tmp_path / "missing", HIDDEN) is None
    (tmp_path / "job" / "trial").mkdir(parents=True)
    assert read_round_output(tmp_path, HIDDEN) is None
    write(tmp_path, SRC_OUTPUT_FILE, f"token={SRC}\nother={TESTS}.\n".encode())
    assert read_round_output(tmp_path, HIDDEN) == RoundOutput(
        ScriptOutput(f"token={TOKEN_MARK}\nother={TOKEN_MARK}.\n"), None
    )
    write(tmp_path, TESTS_OUTPUT_FILE, b"")
    output = read_round_output(tmp_path, HIDDEN)
    assert output is not None and output.tests == ScriptOutput("")


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.text("abé🎯 \n", min_size=1, max_size=64))
@example("the end\n")
def test_round_reads_the_exact_suffix_of_a_sparse_output_and_keeps_its_sibling(tail):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = write(root, SRC_OUTPUT_FILE, b"x" * MAX_OUTPUT_BYTES)
        assert read_output_end(path, HIDDEN) == ScriptOutput("x" * MAX_OUTPUT_BYTES, False)
        write(root, TESTS_OUTPUT_FILE, b"other")
        with path.open("r+b") as file:
            file.seek(1 << 42)
            file.write(b"y" * MAX_OUTPUT_BYTES + tail.encode())
        expected = ScriptOutput("y" * (MAX_OUTPUT_BYTES - len(tail.encode())) + tail, True)
        assert read_output_end(path, HIDDEN) == expected
        assert read_round_output(root, HIDDEN) == RoundOutput(expected, ScriptOutput("other"))
        path.write_bytes(b"again")
        assert read_round_output(root, HIDDEN) == RoundOutput(ScriptOutput("again"), ScriptOutput("other"))


@pytest.mark.property
def test_a_cut_inside_a_character_or_a_token_leaves_no_part_of_it(tmp_path: Path) -> None:
    path = write(tmp_path, SRC_OUTPUT_FILE, "é".encode() * MAX_OUTPUT_BYTES + b"!")
    output = read_output_end(path, HIDDEN)
    assert output is not None and output.text == "é" * (MAX_OUTPUT_BYTES // 2 - 1) + "!"

    # A token that the cut splits shows no part, however short its rest is.
    for rest in range(1, len(SRC)):
        write(tmp_path, SRC_OUTPUT_FILE, SRC.encode() + b"z" * (MAX_OUTPUT_BYTES - rest))
        cut = read_round_output(tmp_path, HIDDEN)
        assert cut is not None and cut.src is not None and cut.src.truncated
        shown = (TOKEN_MARK + "z" * (MAX_OUTPUT_BYTES - rest))[-MAX_OUTPUT_BYTES:]
        assert cut.src.text == shown
    # A token that ends right at the cut leaves nothing.
    write(tmp_path, SRC_OUTPUT_FILE, SRC.encode() + b"z" * MAX_OUTPUT_BYTES)
    after = read_round_output(tmp_path, HIDDEN)
    assert after is not None and after.src == ScriptOutput("z" * MAX_OUTPUT_BYTES, True)


@pytest.mark.integration
def test_replacement_bytes_keep_the_longest_utf8_suffix_that_fits(tmp_path: Path) -> None:
    for suffix in ("", "a", "ab", "é", "🎯"):
        tail = suffix.encode()
        write(tmp_path, SRC_OUTPUT_FILE, b"\xff" * (MAX_OUTPUT_BYTES - len(tail)) + tail)
        output = read_round_output(tmp_path, HIDDEN)
        assert output is not None and output.src is not None
        expected = "�" * ((MAX_OUTPUT_BYTES - len(tail)) // 3) + suffix
        assert output.src == ScriptOutput(expected, True)
        assert ScriptOutput.from_document(output.src.document()) == output.src


@pytest.mark.integration
def test_replacing_non_regular_outputs_recovers_each_stream_independently(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("a file of the host")
    trial = tmp_path / "job" / "trial"
    for name in (SRC_OUTPUT_FILE, TESTS_OUTPUT_FILE):
        (trial / name).parent.mkdir(parents=True)
    (trial / SRC_OUTPUT_FILE).symlink_to(secret)
    # A pipe without a writer would make a plain open wait.
    os.mkfifo(trial / TESTS_OUTPUT_FILE)
    assert read_round_output(tmp_path, HIDDEN) is None
    (trial / SRC_OUTPUT_FILE).unlink()
    write(tmp_path, SRC_OUTPUT_FILE, SRC.encode())
    assert read_round_output(tmp_path, HIDDEN) == RoundOutput(ScriptOutput(TOKEN_MARK), None)
    (trial / TESTS_OUTPUT_FILE).unlink()
    write(tmp_path, TESTS_OUTPUT_FILE, b"ok")
    assert read_round_output(tmp_path, HIDDEN) == RoundOutput(ScriptOutput(TOKEN_MARK), ScriptOutput("ok"))
    assert secret.read_text() == "a file of the host"


@pytest.mark.property
def test_the_values_of_secrets_are_hidden_and_a_short_one_stays() -> None:
    key = "-----BEGIN KEY-----\nabc+/=\n-----END KEY-----\n"
    hidden = HiddenValues.of_round(
        (SRC, TESTS),
        {"HF_TOKEN": "hf_0123456789", "LONGER": "hf_0123456789ab", "PEM": key, "FLAG": "true", "EMPTY": ""},
    )
    printed = f"{SRC} hf_0123456789 hf_0123456789ab {key.strip()} true"
    shown = f"{TOKEN_MARK} [secret HF_TOKEN] [secret LONGER] [secret PEM] true"
    assert hidden.hide(printed.encode()).decode() == shown
    assert hidden.hide_in_error(printed) == shown
    for length in range(1, 17):
        value = "x" * length
        expected = "[secret VALUE]" if length >= 8 else value
        mask = HiddenValues.of_round((), {"VALUE": value})
        assert mask.hide(value.encode()).decode() == mask.hide_in_error(value) == expected
    assert HiddenValues().hide(b"nothing to hide") == b"nothing to hide"
    with pytest.raises(ValueError, match="at least 8 bytes"):
        HiddenValues({b"true": "[secret FLAG]"})


@pytest.mark.property
def test_overlapping_values_and_a_value_with_white_space_leave_no_part() -> None:
    hidden = HiddenValues.of_round((), {"A": "abcdefgh", "B": "fghijklmnopqrstu", "SPACED": " 1234567 "})
    printed = b"abcdefghijklmnopqrstu!"
    assert hidden.hide(printed) == b"[secret A][secret B]!"
    # The cut may fall before, inside or after either overlapping value.
    for offset in range(len(printed)):
        expected = (b"[secret A]" if offset < 8 else b"") + (b"[secret B]" if offset < 21 else b"")
        assert hidden.hide(printed, offset) == expected + b"!"
    assert hidden.hide(b"abcdefghabcdefgh") == b"[secret A][secret A]"
    assert hidden.hide(b"key= 1234567 ;1234567;") == b"key=[secret SPACED];1234567;"
    # A value that repeats itself overlaps itself.
    assert HiddenValues.of_round((), {"R": "ababababab"}).hide(b"x" + b"ab" * 7 + b"y") == b"x[secret R]y"


@pytest.mark.property
def test_an_error_shows_no_end_of_a_value() -> None:
    for token in (SRC, TESTS):
        for length in range(8, len(token) + 1):
            assert HIDDEN.hide_in_error(f"src exited 1: {token[-length:]}") == f"src exited 1: {TOKEN_MARK}"
    assert HIDDEN.hide_in_error("nothing to hide") == "nothing to hide"
    # A cut inside a value that overlaps another one.
    overlapping = HiddenValues.of_round((), {"A": "0123abcdefgh", "B": "fghijklmnopqrstu"})
    assert overlapping.hide_in_error("exited 1: abcdefghijklmnopqrstu") == "exited 1: [secret A][secret B]"
    assert overlapping.hide_in_error("exited 1: ijklmnopqrstu.") == "exited 1: [secret B]."
