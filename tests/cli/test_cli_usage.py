"""``reef`` CLI usage errors print to stderr and exit with status 2."""

import subprocess
import sys

import reef


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "reef.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_flags_and_usage_errors_show_the_same_usage_text() -> None:
    help_text = _run_cli("--help")
    assert help_text.returncode == 0 and help_text.stderr == ""
    assert help_text.stdout.startswith("usage: reef")

    short = _run_cli("-h")
    assert short.returncode == 0 and short.stderr == ""
    assert short.stdout == help_text.stdout

    missing = _run_cli()
    assert missing.returncode == 2 and missing.stdout == ""
    assert missing.stderr == help_text.stdout

    unknown = _run_cli("bogus")
    assert unknown.returncode == 2 and unknown.stdout == ""
    assert unknown.stderr.startswith("reef: unknown command 'bogus'")
    assert unknown.stderr.endswith(help_text.stdout)


def test_version_flags_are_unchanged() -> None:
    """``reef -V`` and ``reef --version`` still print to stdout and exit 0."""
    for flag in ("-V", "--version"):
        result = _run_cli(flag)

        assert result.returncode == 0
        assert result.stdout.strip() == f"reef {reef.__version__}"
        assert result.stderr == ""
