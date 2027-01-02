"""Harbor run outcomes, task clocks and configuration using local stand-ins for the container."""

import asyncio
import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import MCPServerConfig
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.process import ProgramLaunchError
from reef.execution.sandbox.task_environment import environment_config
from reef.harness.adapters import get_adapter
from reef.harness.harbor.agent import (
    CONTAINER_INSTRUCTION,
    NO_SESSIONS,
    AdapterAgent,
    TreeAgent,
    retry_bridge,
    task_mcp_overlays,
)
from reef.harness.harbor.rollouts import COMMAND_FILE, agent_command_exit
from reef.harness.harbor.runner import adapter_agent_kwargs
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree


# Fixes: cfea7644e, bbf8fa161, 0dc1eb455
@pytest.mark.property
@settings(max_examples=32, deadline=None)
@given(
    st.one_of(st.none(), st.integers(-9, 255)),
    st.text(max_size=50),
    st.text(max_size=50),
    st.booleans(),
)
@example(None, "old", "success", True)
@example(None, "", "", False)
@example(1, "output", "error " * 100, False)
def test_trial_command_history_replaces_stale_output_across_cancellation_collection_errors_and_retry(
    code, stdout, stderr, collection_error
):
    with TemporaryDirectory() as directory:
        trial = Path(directory)
        logs = trial / "agent"
        logs.mkdir()
        record = logs / COMMAND_FILE
        record.write_text(json.dumps({"exit_code": 0, "stdout": "previous", "stderr": ""}))
        pi = get_adapter("pi")
        agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, trial / "files", 60.0))

        async def execute(command, **kwargs):
            if '"$agent"' in command:
                if retry:
                    return SimpleNamespace(return_code=0, stdout="recovered", stderr="")
                if code is None:
                    raise asyncio.CancelledError
                return SimpleNamespace(return_code=code, stdout=stdout, stderr=stderr)
            if command.startswith("rm -f"):
                found = await env.is_dir()
                return SimpleNamespace(return_code=0 if found else NO_SESSIONS, stdout="", stderr="")
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        uploads = {}

        async def upload_file(source, target):
            uploads[target] = Path(source).read_text(encoding="utf-8")

        env = SimpleNamespace(
            exec=execute, upload_dir=AsyncMock(), upload_file=upload_file, is_dir=AsyncMock(return_value=False)
        )
        if collection_error:
            env.is_dir.side_effect = OSError("cannot collect")
        retry = False
        run = agent.run("task", env, AgentContext())
        if code is None or collection_error:
            with pytest.raises(asyncio.CancelledError if code is None else OSError):
                asyncio.run(run)
        else:
            asyncio.run(run)
        assert uploads == {CONTAINER_INSTRUCTION: "task"}
        env.is_dir.assert_awaited_once()
        stored = json.loads(record.read_text())
        diagnostic = agent_command_exit(trial.as_uri())
        retry = True
        env.is_dir.side_effect = None
        asyncio.run(agent.run("next", env, AgentContext()))
        assert uploads == {CONTAINER_INSTRUCTION: "next"}
        assert json.loads(record.read_text()) == {"exit_code": 0, "stdout": "recovered", "stderr": ""}
        assert agent_command_exit(trial.as_uri()) == "its command exited 0: recovered"
    if code is None:
        assert stored == {"exit_code": None, "stdout": "", "stderr": ""}
        assert diagnostic == ""
    else:
        assert stored == {"exit_code": code, "stdout": stdout, "stderr": stderr}
        tail = (stderr or stdout).strip()[-500:] or "no output"
        assert diagnostic == f"its command exited {code}: {tail}"


# Fixes: 08e04ef6a, 630853196
@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(
    st.one_of(st.none(), st.integers(1, 90000)),
    st.one_of(st.none(), st.integers(0, 90000)),
    st.integers(1, 10000),
    st.integers(1, 10000),
    st.integers(1, 10000),
)
@example(None, 0, 1000, 1000, 1000)
@example(1, 85000, 1, 1, 1)
def test_removing_the_agent_override_restores_the_task_budget_and_provider_lifetime_cap(
    task_limit, override, setup, build, verify
):
    with TemporaryDirectory() as directory:
        task = Path(directory)
        text = f"[environment]\nbuild_timeout_sec={build}\n[verifier]\ntimeout_sec={verify}\n"
        if task_limit is not None:
            text += f"[agent]\ntimeout_sec={task_limit}\n"
        (task / "task.toml").write_text(text)
        agent = {"override_timeout_sec": override, "override_setup_timeout_sec": setup}
        for selected in (override, None):
            agent["override_timeout_sec"] = selected
            limit = selected or task_limit
            for provider in ("modal", "e2b"):
                config = environment_config(provider, task, agent)
                seconds = config.get("kwargs", {}).get("sandbox_timeout_secs")
                if limit is None:
                    assert seconds == (7200 if provider == "modal" else None)
                else:
                    assert seconds == min(86400, limit + setup + build + verify + 3600)


# Fixes: 5efda3cc0, aa1f0ee75
@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.integers(0, 6), st.text(max_size=30), st.text(alphabet="abc", min_size=1, max_size=20), st.booleans())
def test_bridge_survives_transient_errors_timeout_and_recovery_on_one_poll_signal(
    failures, reply, action, failed_first
):
    polls = asyncio.Event()
    attempt = AsyncMock(side_effect=[OSError("retry") for _ in range(failures)] + [reply])
    with patch("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0):
        assert asyncio.run(retry_bridge(attempt, "poll", polls)) == reply
    assert attempt.await_count == failures + 1
    assert polls.is_set() == bool(failures)

    async def stall():
        if failed_first:
            raise OSError("offline")
        await asyncio.Event().wait()

    with (
        patch("reef.harness.harbor.agent.BRIDGE_FAILURE_SECONDS", 0),
        pytest.raises(OSError if failed_first else ProgramLaunchError, match="offline" if failed_first else action),
    ):
        asyncio.run(asyncio.wait_for(retry_bridge(stall, action, polls), 1.0))
    assert polls.is_set() == (bool(failures) or failed_first)
    idle = AsyncMock(return_value="")
    assert asyncio.run(retry_bridge(idle, action, polls)) == ""
    idle.assert_awaited_once()


# Fixes: f5e9cb566, 00f8d0e65, a136bfd86
@pytest.mark.property
@settings(deadline=None, max_examples=25)
@given(st.lists(st.lists(st.text(alphabet="ab -_", min_size=1, max_size=8), max_size=4), min_size=1, max_size=5))
def test_task_servers_round_trip_through_each_adapters_native_configuration(arguments):
    assert TreeAgent.capabilities.mcp_servers
    assert "mcp" in get_adapter("hermes").install.extras
    servers = [
        MCPServerConfig(name=f"s{i}", transport="stdio", command="tool", args=args) for i, args in enumerate(arguments)
    ]
    for name, key, path, parse in (
        ("hermes", "mcp_servers", "hermes/config.yaml", yaml.safe_load),
        ("codex", "mcp_servers", "codex/config.toml", tomllib.loads),
        ("claude", "mcpServers", "claude/.claude.json", json.loads),
        ("pi", "mcpServers", "pi-agent/mcp.json", json.loads),
        ("opencode", "mcp", "opencode/opencode.json", json.loads),
    ):
        adapter = get_adapter(name)
        overlays = task_mcp_overlays(adapter, servers)
        ((_, config),) = overlays
        files = render_tree(HarnessTree({}), adapter, task_overlays=overlays)
        rows = parse(files[path])[key]
        assert rows == config[key]
        assert set(rows) == {server.name for server in servers}
        for i, args in enumerate(arguments):
            row = rows[f"s{i}"]
            actual = row["command"] if name == "opencode" else [row["command"], *row.get("args", [])]
            assert actual == ["tool", *args]
