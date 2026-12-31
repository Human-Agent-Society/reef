"""Exit statuses and output streams of Reef's command dispatcher."""

import os
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.cli import main
from reef.core.errors import DeployConfigError
from reef.deploy import orchestrator


def invoke(arguments):
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr), pytest.raises(SystemExit) as caught:
        main(arguments)
    return caught.value.code, stdout.getvalue(), stderr.getvalue()


WORDS = st.text(alphabet="abcxyz-019_", min_size=1, max_size=20)


# Fixes: c9ea7ceb9
@pytest.mark.unit
@given(argv=st.lists(WORDS, max_size=5))
@example(argv=[])
def test_missing_and_unknown_commands_only_print_to_stderr(argv):
    """Every unknown command has the same usage status as an empty invocation."""
    status, out, error = invoke(argv)
    assert status == 2 and out == ""
    assert "usage: reef" in error
    if argv:
        assert error.startswith(f"reef: unknown command '{argv[0]}'")


# Fixes: c9ea7ceb9
@pytest.mark.unit
@given(flag=st.sampled_from(["-h", "--help", "-V", "--version"]), tail=st.lists(WORDS, max_size=3))
def test_explicit_help_and_version_always_use_stdout(flag, tail):
    """An explicit informational request cannot be mistaken for a usage error."""
    status, out, error = invoke([flag, *tail])
    assert status == 0 and error == ""
    assert out.startswith("usage: reef" if flag in ("-h", "--help") else "reef ")


# Fixes: 2fae340b7
@pytest.mark.unit
@settings(max_examples=25, deadline=None)
@given(word=WORDS, port=st.integers(1, 65535), prefix=st.sampled_from(["bad", "-z", "--="]))
@example(word="", port=1, prefix="--")
def test_malformed_arguments_cannot_disappear_before_a_valid_override(word, port, prefix):
    """Name the orphan positional, short option or nameless flag before launching."""
    token = prefix + word
    with patch.object(orchestrator, "_run_orchestrator", side_effect=AssertionError("launch attempted")):
        status, out, error = invoke(["serve", token, "--reef.port", str(port)])
    assert status == 2 and out == ""
    assert token in error


# Fixes: 8b2a8622e
@pytest.mark.unit
@settings(max_examples=20, deadline=None)
@given(key=st.sampled_from(["port", "host", "tokens"]), suffix=st.lists(WORDS, min_size=1, max_size=3))
def test_nested_override_cannot_turn_a_scalar_or_list_into_a_section(key, suffix):
    """Reject the first non-section prefix with its full name."""
    with TemporaryDirectory() as folder, patch.dict(os.environ):
        path = Path(folder) / "serve.yaml"
        path.write_text("reef: {host: '127.0.0.1', port: 9000, tokens: [demo]}\n")
        status, out, error = invoke(["serve", "--print-config", "-c", str(path), f"--reef.{key}.{'.'.join(suffix)}=1"])
    assert status == 2 and out == ""
    assert f"path 'reef.{key}' is not a section" in error


# Fixes: 42859f141
@pytest.mark.unit
@given(reason=WORDS, startup=st.booleans())
def test_startup_and_config_failures_have_distinct_statuses(reason, startup):
    """Typed launch failures remain distinguishable from invalid arguments for scripts."""
    failure = orchestrator.DeployStartupError if startup else DeployConfigError
    with patch.object(orchestrator, "main", side_effect=failure(reason)):
        status, out, error = invoke(["serve"])
    assert status == (1 if startup else 2)
    assert out == "" and error == f"[reef] ERROR: {reason}\n"
