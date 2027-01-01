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
from reef.core.version import __version__
from reef.deploy import orchestrator


def invoke(arguments):
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr), pytest.raises(SystemExit) as caught:
        main(arguments)
    return caught.value.code, stdout.getvalue(), stderr.getvalue()


WORDS = st.text(alphabet="abcxyz-019_", min_size=1, max_size=20)


# Fixes: c9ea7ceb9
@pytest.mark.property
@given(argv=st.lists(WORDS, max_size=5))
@example(argv=[])
def test_help_and_version_ignore_a_tail_that_by_itself_would_be_a_usage_error(argv):
    usage = invoke(["--help"])
    assert usage[0] == 0 and usage[1].startswith("usage: reef") and not usage[2]
    assert invoke(["-h", *argv]) == invoke(["--help", *argv]) == usage
    assert invoke(["-V", *argv]) == invoke(["--version", *argv]) == (0, f"reef {__version__}\n", "")
    prefix = f"reef: unknown command '{argv[0]}'\n\n" if argv else ""
    assert invoke(argv) == (2, "", prefix + usage[1])


# Fixes: 2fae340b7, 8b2a8622e
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    WORDS,
    st.integers(1, 65535),
    st.sampled_from(["bad", "-z", "--="]),
    st.sampled_from(["port", "host", "tokens"]),
    st.lists(WORDS, min_size=1, max_size=3),
)
@example("", 1, "--", "port", ["nested"])
def test_bad_arguments_or_invalid_sections_fail_before_a_valid_override_and_leave_the_file_usable(
    word, port, prefix, key, suffix
):
    token = prefix + word
    with TemporaryDirectory() as folder, patch.dict(os.environ):
        path = Path(folder) / "serve.yaml"
        source = "reef: {host: '127.0.0.1', port: 9000, tokens: [demo]}\ninference: {upstream-url: 'http://localhost:8000'}\n"
        path.write_text(source)
        base = ["serve", "--print-config", "-c", str(path)]
        override = ["--reef.port", str(port)]
        with patch.object(orchestrator, "_run_orchestrator", side_effect=AssertionError("launch attempted")):
            status, out, error = invoke(["serve", token, *override])
        assert status == 2 and out == "" and token in error
        status, out, error = invoke([*base, f"--reef.{key}.{'.'.join(suffix)}=1", *override])
        assert status == 2 and out == "" and f"path 'reef.{key}' is not a section" in error
        status, out, error = invoke([*base, *override])
        assert status == 0 and f"reef.port = {port} " in out and not error
        assert path.read_text() == source


# Fixes: 42859f141
@pytest.mark.property
@given(reason=WORDS, port=st.integers(1, 65535))
@settings(max_examples=50, deadline=None)
def test_typed_launch_failures_keep_distinct_statuses_and_do_not_poison_a_retry(reason, port):
    command = ["serve", "--reef.port", str(port)]
    errors = [orchestrator.DeployStartupError(reason), DeployConfigError(reason), 0]
    with patch.object(orchestrator, "_run_orchestrator", side_effect=errors) as launch:
        message = f"[reef] ERROR: {reason}\n"
        assert invoke(command) == (1, "", message)
        assert invoke(command) == (2, "", message)
        assert invoke(command) == (0, "", "")
        assert [args[1] for args, _ in launch.call_args_list] == [{"reef.port": str(port)}] * 3
