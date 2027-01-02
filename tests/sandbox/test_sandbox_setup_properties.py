"""Configuration survives the translations to the remote executor and Harbor."""

import asyncio
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch
from urllib.parse import urlsplit

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.bwrap import TOOL_ISOLATION
from reef.execution.sandbox.e2b.trial import dockerfile_with_copy_modes
from reef.execution.sandbox.remote import probe_command, protected_command
from reef.execution.sandbox.tunnel import loopback_url
from tests.support.e2b_trials import harbor_e2b_environments


# Fixes: 3606ce47d
@given(st.integers(1, 65535), st.text("abc234/?=+-", max_size=60))
def test_only_paths_are_relayed_and_keep_the_selected_port(port, component):
    for target in (None, 1, "relative/" + component):
        with pytest.raises(ValueError):
            loopback_url(port, target)
    url = loopback_url(port, "/" + component)
    assert urlsplit(url).netloc == f"127.0.0.1:{port}"
    assert url.endswith("/" + component)


# Fixes: 96cf68ac3
@given(st.text("ab cd_", max_size=24))
def test_startup_probe_exercises_the_same_nested_tool_jail_for_every_binary(binary):
    root = Path("/work")
    run = shlex.split(protected_command("tool", {}, root, root, (), ()))
    probe = shlex.split(probe_command(binary))
    inner = probe.index("--") + 1
    assert probe[: inner - 4] == run[1 : run.index("--bind")]
    expected = ["bwrap", "--ro-bind", "/", "/", *TOOL_ISOLATION, "--unshare-net", "--", "/bin/true"]
    assert probe[inner:] == expected + (["&&", "command", "-v", binary, ">/dev/null"] if binary else [])
    assert probe.count("--proc") == 1


# Fixes: 1514a0159
@settings(max_examples=30, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from(["COPY", "ADD"]), st.integers(0, 0o7777), st.booleans()), min_size=1, max_size=6
    )
)
def test_each_copy_mode_applies_to_its_own_target_and_restores_the_user(steps):
    pytest.importorskip("dockerfile_parse")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "input").touch()
        original = expected = "FROM ubuntu:24.04\n"
        for i, (op, mode, as_root) in enumerate(steps):
            user = "root" if as_root else f"user{i}"
            original += f"USER {user}\n{op} --chmod={mode:04o} input /out/{i}\n"
            expected += f"USER {user}\n{op} input /out/{i}\n"
            change = f"RUN chmod {mode:04o} /out/{i}\n"
            expected += change if as_root else f"USER root\n{change}USER {user}\n"
        assert dockerfile_with_copy_modes(original, root) == expected
        assert dockerfile_with_copy_modes(expected, root) == expected


# Fixes: b01b75b69
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 90000), st.integers(1, 900))
@example(1, 1)
def test_reef_preserves_harbors_trial_options_and_deletes_at_the_overridden_deadline(agent, setup):
    e2b = pytest.importorskip("e2b")
    with TemporaryDirectory() as directory:
        envs = harbor_e2b_environments(
            Path(directory), {"override_timeout_sec": agent, "override_setup_timeout_sec": setup}
        )
        options = {}
        for name, env in envs.items():
            with patch.object(e2b.AsyncSandbox, "create", AsyncMock()) as create:
                asyncio.run(env._create_sandbox())
                options[name] = create.await_args.kwargs
        for key in ("envs", "network", "timeout", "allow_internet_access"):
            assert options["reef"][key] == options["harbor"][key]
        assert options["reef"]["timeout"] == min(86400, 120 + agent + setup + 300 + 3600)
        assert options["reef"]["lifecycle"] == {"on_timeout": "kill"}
