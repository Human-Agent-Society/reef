"""A prompt adapter's agent plays a Harbor task directory in the task's container, scored by the task's verifier."""

from __future__ import annotations

import asyncio
import json
import shlex
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import MCPServerConfig
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
from reef.harness.harbor.agent import (
    CONTAINER_INSTRUCTION,
    CONTAINER_ROOT,
    SESSIONS_DIR,
    TRAJECTORY_FILES,
    AdapterAgent,
    TreeAgent,
    can_run_in_task_container,
    task_mcp_overlays,
)
from reef.harness.harbor.deps import DEP_PATH
from reef.harness.harbor.node_runtime import (
    PLATFORM_COMMAND,
)
from reef.harness.harbor.rollouts import COMMAND_FILE, agent_command_exit
from reef.harness.harbor.runner import adapter_agent_kwargs, task_agent_tools, tree_agent
from reef.harness.runs.run import headless_argv, headless_env
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from tests.support.harbor_task_run import RecordingEnvironment


def harbor_task(root: Path) -> Path:
    task = root / "multiply"
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text('version = "1.0"\n')
    (task / "instruction.md").write_text("Write 17 times 23 to /app/answer.txt.\n")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    return task


def test_only_an_adapter_with_an_npm_uv_or_git_install_and_a_text_prompt_plays_a_task_in_a_container() -> None:
    assert all(
        can_run_in_task_container(get_adapter(name))
        for name in ("claude", "pi", "opencode", "codex", "python", "hermes")
    )
    # An adapter whose own command takes the task directory runs it itself; native declares no install.
    assert not can_run_in_task_container(replace(get_adapter("pi"), task_on_stdin=False, takes_task_directory=True))
    assert not can_run_in_task_container(get_adapter("native"))


def test_an_instruction_that_starts_with_a_dash_reaches_the_agent_after_the_end_of_its_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A Markdown list item is a common first line of a task. Without "--", codex reads it as an option and prints
    # its usage.
    monkeypatch.setattr("reef.harness.harbor.agent.node_archive", lambda name, cache: tmp_path / "node.tar.gz")
    (tmp_path / "node.tar.gz").write_text("node")
    adapter = get_adapter("codex")
    (tmp_path / "logs").mkdir()
    agent = AdapterAgent(tmp_path / "logs", **adapter_agent_kwargs(adapter, adapter.install, tmp_path / "files", 60.0))
    environment = RecordingEnvironment()
    asyncio.run(agent.run("- You are given a state dictionary.", environment, AgentContext()))
    assert " -- '- You are given a state dictionary.' </dev/null" in environment.commands[-2]


@pytest.mark.parametrize("adapter_name", ["claude", "pi", "codex", "opencode"])
@pytest.mark.parametrize(
    "instruction",
    [
        "Fix the failing test.",
        "- Fix the failing test.\n- Keep the API.",
        "@alice reported a crash in app.py.",
    ],
)
def test_leading_dash_and_at_instructions_reach_the_agent_as_its_prompt(
    tmp_path: Path, adapter_name: str, instruction: str
) -> None:
    adapter = get_adapter(adapter_name)
    logs = tmp_path / "logs"
    logs.mkdir()
    agent = AdapterAgent(logs, **adapter_agent_kwargs(adapter, adapter.install, tmp_path / "files", 60.0))
    environment = RecordingEnvironment()
    asyncio.run(agent.run(instruction, environment, AgentContext()))
    (command,) = [cmd for cmd in environment.commands if '"$agent" ' in cmd]
    redirection = f" <{CONTAINER_INSTRUCTION}" if adapter.task_on_stdin else " </dev/null"
    assert command.endswith(redirection)
    arguments = shlex.split(command[command.index('"$agent" ') : -len(redirection)])[1:]
    if adapter.task_on_stdin:
        assert environment.uploads[CONTAINER_INSTRUCTION] == instruction
        assert instruction not in arguments
        if adapter_name == "pi":
            assert arguments == ["--mode", "json", "-p", "-e", f"{CONTAINER_ROOT}/plugin"]
    else:
        assert arguments[-2:] == ["--", instruction]


def test_an_agent_that_reads_its_task_from_stdin_gets_an_instruction_longer_than_an_argument_may_be(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The decompilation tasks of a benchmark carry a contract's assembly: 135 KB, over Linux's 128 KiB argument limit.
    monkeypatch.setattr("reef.harness.harbor.agent.node_archive", lambda name, cache: tmp_path / "node.tar.gz")
    (tmp_path / "node.tar.gz").write_text("node")
    opencode = get_adapter("opencode")
    (tmp_path / "logs").mkdir()
    agent = AdapterAgent(
        tmp_path / "logs", **adapter_agent_kwargs(opencode, opencode.install, tmp_path / "files", 60.0)
    )
    environment = RecordingEnvironment()
    instruction = "- Decompile this.\n" + "PUSH1 0x80\n" * 15000
    asyncio.run(agent.run(instruction, environment, AgentContext()))
    command = next(command for command in environment.commands if '"$agent" run' in command)
    assert DEP_PATH in command
    assert environment.uploads[CONTAINER_INSTRUCTION] == instruction
    assert command.endswith(f'"$agent" run --format json --auto -- <{CONTAINER_INSTRUCTION}') and len(command) < 4096
    position = environment.commands.index(command)
    # Harbor may probe the shell for pipefail support before running the requested command.
    assert any(cmd.endswith(f"chmod a+r {CONTAINER_INSTRUCTION}") for cmd in environment.commands[:position])
    assert environment.commands[position + 1].startswith(f"rm -f {CONTAINER_INSTRUCTION} ")


class TimedOutContainer(RecordingEnvironment):
    """A task container whose agent command never returns, so Harbor cancels the run at its time limit.

    The agent's own ``trajectory.json`` waits in the container's log directory, and its session files wait
    under ``CONTAINER_ROOT``. The download of the sessions lands in the staging directory that the agent
    names, and the container's log directory is a link to the host's log directory, as with Docker.
    """

    def __init__(self, logs_dir: Path) -> None:
        super().__init__()
        self.logs_dir = logs_dir
        self.downloads: list[tuple[str, Path]] = []

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        if "mkdir -p" in command or "chmod -R" in command or "chmod a+r" in command:
            self.commands.append(command)
            self.events.append(command)
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        if command.startswith(("for manager in ", "rm -f")) or command == PLATFORM_COMMAND or command == "uname -m":
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
        # The agent's command: wait until Harbor cancels the run.
        self.commands.append(command)
        self.events.append(command)
        await asyncio.Event().wait()
        return None

    async def is_dir(self, path) -> bool:
        return path == f"{CONTAINER_ROOT}/{get_adapter('pi').trajectory_path}"

    async def download_dir(self, source, target) -> None:
        self.downloads.append((source, Path(target)))
        Path(target).mkdir(parents=True, exist_ok=True)
        (Path(target) / "session.jsonl").write_text('{"type": "message"}\n', encoding="utf-8")


def test_a_run_cancelled_at_the_time_limit_still_collects_its_files_and_removes_the_agent_trajectory(
    tmp_path: Path,
) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "trajectory.json").write_text('{"steps": []}', encoding="utf-8")
    (logs / COMMAND_FILE).write_text('{"exit_code": 0, "stdout": "", "stderr": ""}\n', encoding="utf-8")
    environment = TimedOutContainer(logs)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    async def run() -> None:
        task = asyncio.create_task(agent.run("Play.", environment, AgentContext()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    # The sessions came back even though the command never returned, and the agent's own trajectory file was
    # removed from the container's log directory, so Harbor's upload cannot bring it back.
    assert [source for source, _ in environment.downloads] == [f"{CONTAINER_ROOT}/{pi.trajectory_path}"]
    assert (logs / SESSIONS_DIR / "session.jsonl").is_file()
    assert any(
        f"rm -f {CONTAINER_INSTRUCTION} /logs/agent/{TRAJECTORY_FILES}" in command for command in environment.commands
    )
    # The record says that the command did not end, also when the agent left a record of its own.
    assert json.loads((logs / COMMAND_FILE).read_text(encoding="utf-8"))["exit_code"] is None


def test_a_run_cancelled_at_the_time_limit_keeps_the_cancellation_when_the_collection_fails(
    tmp_path: Path,
) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()

    class FailingContainer(TimedOutContainer):
        async def is_dir(self, path) -> bool:
            raise RuntimeError("the sandbox stopped answering")

    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    failing = FailingContainer(logs)

    async def run() -> None:
        task = asyncio.create_task(agent.run("Play.", failing, AgentContext()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_a_run_cancelled_at_the_time_limit_does_not_follow_a_link_left_for_the_sessions(
    tmp_path: Path,
) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (logs / SESSIONS_DIR).symlink_to(outside, target_is_directory=True)
    environment = TimedOutContainer(logs)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    async def run() -> None:
        task = asyncio.create_task(agent.run("Play.", environment, AgentContext()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    # The download went beside the log directory and took the link's place, so the container's sessions did
    # not land in the directory that the link named.
    assert not (outside / "session.jsonl").exists()
    assert (logs / SESSIONS_DIR / "session.jsonl").is_file()
    assert not (logs / SESSIONS_DIR).is_symlink()


def test_the_agent_writes_the_atif_of_its_sessions_for_the_verifier_and_drops_a_planted_one(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    shutil.copytree(Path(__file__).parent / "data" / "pi_session_real", logs / "sessions")
    (logs / "trajectory.cont-3.json").write_text('{"steps": []}')
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    agent.populate_context_post_run(AgentContext())
    assert sorted(path.name for path in logs.glob("trajectory*.json")) == ["trajectory.json"]
    document = json.loads((logs / "trajectory.json").read_text())
    assert document["steps"][-1]["message"] == "READY"
    assert "continued_trajectory_ref" not in document


def test_a_run_in_segments_writes_one_file_for_each_segment_with_its_continuation(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    agent = AdapterAgent(tmp_path, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    agent.reader = SimpleNamespace(to_atif=lambda path: ({"steps": [1]}, {"steps": [2]}, {"steps": [3]}))
    agent.populate_context_post_run(AgentContext())
    first, second, third = (
        json.loads((tmp_path / name).read_text())
        for name in ["trajectory.json", "trajectory.cont-1.json", "trajectory.cont-2.json"]
    )
    assert first == {"steps": [1], "continued_trajectory_ref": "trajectory.cont-1.json"}
    assert second == {"steps": [2], "continued_trajectory_ref": "trajectory.cont-2.json"}
    assert third == {"steps": [3]}


def test_dsh_turns_its_own_sandbox_off_in_a_tasks_container_and_not_on_the_reef_host(tmp_path: Path) -> None:
    dsh = get_adapter("dsh")
    (tmp_path / "tree").mkdir()
    spec = tree_agent(dsh, api="openai", tree_dir=tmp_path / "tree", files_dir=tmp_path / "files", timeout=60.0)
    assert spec["kwargs"]["env"]["DSH_PERMISSION_MODE"] == "danger-full-access"
    assert "DSH_PERMISSION_MODE" not in headless_env(dsh, tmp_path)


def test_codex_turns_its_own_sandbox_off_in_a_tasks_container_and_not_on_the_reef_host(tmp_path: Path) -> None:
    codex = get_adapter("codex")
    (tmp_path / "tree").mkdir()
    spec = tree_agent(codex, api="responses", tree_dir=tmp_path / "tree", files_dir=tmp_path / "files", timeout=60.0)
    argv = list(codex.argv)
    mode = argv.index("--sandbox") + 1
    assert argv[mode] == "workspace-write"
    # The two commands differ only in the sandbox.
    assert spec["kwargs"]["argv"] == [*argv[:mode], "danger-full-access", *argv[mode + 1 :]]


def test_the_tools_that_a_task_gives_its_agent_are_found_in_its_config(tmp_path: Path) -> None:
    task = harbor_task(tmp_path)
    pi, python = get_adapter("pi"), get_adapter("python")
    assert task_agent_tools(python, task) == ()

    config = (task / "task.toml").read_text()
    server = '[[environment.mcp_servers]]\nname = "search"\ntransport = "sse"\nurl = "http://search:8000/sse"\n'
    (task / "task.toml").write_text(f'{config}\n[environment]\nskills_dir = "/skills"\n\n{server}')
    # pi reads the skills and the SSE server. The python adapter reads neither.
    assert task_agent_tools(pi, task) == ()
    assert task_agent_tools(python, task) == ("mcp_servers", "skills_dir")
    # opencode reads a task's MCP servers, but no adapter gives its agent a server's HTTP headers; Codex reads no
    # SSE server.
    assert task_agent_tools(get_adapter("opencode"), task) == ()
    assert task_agent_tools(get_adapter("codex"), task) == ("mcp_servers",)
    (task / "task.toml").write_text(f'{config}\n{server}headers = {{ Authorization = "Bearer ${{TOKEN}}" }}\n')
    assert task_agent_tools(get_adapter("opencode"), task) == ("mcp_servers headers",)
    assert task_agent_tools(pi, task) == ("mcp_servers headers",)


MCP_SERVERS = [
    MCPServerConfig(name="search", transport="streamable-http", url="http://search:8000/mcp"),
    MCPServerConfig(name="files", transport="stdio", command="files-server", args=["--root", "/app"]),
]


def test_the_agents_declare_to_harbor_the_task_settings_that_reef_gives_an_adapter() -> None:
    # Harbor ends a trial before the container starts when its task has skills or MCP servers and the agent does
    # not declare them. Reef refuses HTTP headers itself, so the agents do not declare them.
    assert AdapterAgent.capabilities.skills and not AdapterAgent.capabilities.mcp_servers
    assert TreeAgent.capabilities.skills and TreeAgent.capabilities.mcp_servers
    assert not TreeAgent.capabilities.mcp_http_headers


def test_each_adapter_writes_the_mcp_servers_of_a_task_as_its_agent_reads_them() -> None:
    def overlay(adapter: str) -> tuple[str, dict]:
        ((target, data),) = task_mcp_overlays(get_adapter(adapter), MCP_SERVERS)
        return target, data

    assert overlay("opencode") == (
        "agent",
        {
            "mcp": {
                "search": {"type": "remote", "url": "http://search:8000/mcp", "oauth": False},
                "files": {"type": "local", "command": ["files-server", "--root", "/app"]},
            }
        },
    )
    assert overlay("claude") == (
        "mcp",
        {
            "mcpServers": {
                "search": {"type": "http", "url": "http://search:8000/mcp"},
                "files": {"type": "stdio", "command": "files-server", "args": ["--root", "/app"]},
            }
        },
    )
    expected = {
        "search": {"url": "http://search:8000/mcp"},
        "files": {"command": "files-server", "args": ["--root", "/app"]},
    }
    # A run has no person to approve a call, and Codex refuses a call that it would ask about.
    approved = {name: {**entry, "default_tools_approval_mode": "approve"} for name, entry in expected.items()}
    assert overlay("codex") == ("primary", {"mcp_servers": approved})
    target, data = overlay("dsh")
    assert target == "primary" and {name: row["transport"] for name, row in data["task-mcp-servers"].items()} == {
        "search": "streamable-http",
        "files": "stdio",
    }
    assert overlay("hermes") == ("primary", {"mcp_servers": expected})
    assert get_adapter("hermes").install.extras == ("mcp",)

    assert task_mcp_overlays(get_adapter("pi"), []) == ()
    assert overlay("pi") == overlay("claude")
    with pytest.raises(ValueError, match="'python' does not give its agent the MCP servers"):
        task_mcp_overlays(get_adapter("python"), MCP_SERVERS)
    sse = [MCPServerConfig(name="events", transport="sse", url="http://events:8000/sse")]
    with pytest.raises(ValueError, match="'codex' cannot use the sse MCP server 'events'"):
        task_mcp_overlays(get_adapter("codex"), sse)


def test_a_tree_agent_renders_the_mcp_servers_of_its_task_and_a_tree_cannot_write_them(tmp_path: Path) -> None:
    (tmp_path / "tree").mkdir()
    binding = {"model": "m", "base_url": "http://127.0.0.1:8901", "api_key": "reef"}

    def rendered(adapter: str, api: str, **task: object) -> Path:
        files = tmp_path / f"{adapter}-{len(task)}"
        spec = tree_agent(get_adapter(adapter), api=api, tree_dir=tmp_path / "tree", files_dir=files, timeout=60.0)
        TreeAgent(tmp_path / "logs", **{**spec["kwargs"], **binding}, **task)
        return files

    codex = (rendered("codex", "responses", mcp_servers=MCP_SERVERS) / "codex" / "config.toml").read_text()
    assert '[mcp_servers.search]\nurl = "http://search:8000/mcp"' in codex
    state = rendered("claude", "anthropic", mcp_servers=MCP_SERVERS) / "claude" / ".claude.json"
    assert set(json.loads(state.read_text())["mcpServers"]) == {"search", "files"}
    # A run without MCP servers leaves Claude Code's state file to Claude Code.
    assert not (rendered("claude", "anthropic") / "claude" / ".claude.json").exists()

    pi = rendered("pi", "openai", mcp_servers=MCP_SERVERS) / "pi-agent"
    extension = "extensions/reef-mcp/index.ts"
    assert (pi / extension).is_file()
    assert json.loads((pi / "mcp.json").read_text())["mcpServers"]["files"]["args"] == ["--root", "/app"]
    plain = rendered("pi", "openai") / "pi-agent"
    assert not (plain / "mcp.json").exists() and not (plain / extension).exists()

    # The checks of a config target hold on the tree: only Reef writes these keys, for a task.
    servers = json.dumps({"mcpServers": {"own": {"type": "http", "url": "http://own"}}})
    with pytest.raises(RenderError, match="Reef writes the MCP servers of a task"):
        render_tree(HarnessTree({"config/mcp.json": servers}), get_adapter("claude"))
    with pytest.raises(RenderError, match="Reef writes the MCP servers of a task"):
        render_tree(HarnessTree({"config/mcp.json": servers}), get_adapter("pi"))
    with pytest.raises(RenderError, match="a Codex plugin carries no config keys"):
        render_tree(HarnessTree({"config/primary.json": '{"mcp_servers": {}}'}), get_adapter("codex"))


def test_the_agent_copies_the_skills_of_the_task_into_its_skills_directory_before_the_tree(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    assert pi.task_skills_path == "pi-agent/skills"
    kwargs = adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0)

    class OrderedEnvironment(RecordingEnvironment):
        async def upload_dir(self, source, target) -> None:
            self.events.append(f"upload {target}")

    def run_events(logs: Path, **task: str) -> list[str]:
        logs.mkdir()
        environment = OrderedEnvironment()
        asyncio.run(AdapterAgent(logs, **kwargs, **task).run("Play.", environment, AgentContext()))
        return environment.events

    copy = f"mkdir -p {CONTAINER_ROOT}/pi-agent/skills && cp -R /skills/. {CONTAINER_ROOT}/pi-agent/skills/"
    events = run_events(tmp_path / "with", skills_dir="/skills")
    copied = next(index for index, event in enumerate(events) if copy in event)
    assert copied < events.index(f"upload {CONTAINER_ROOT}")
    assert not any("cp -R" in event for event in run_events(tmp_path / "without"))


def test_merge_mcp_servers_keeps_task_order_and_refuses_shadowing() -> None:
    from reef.plugins.harness import merge_mcp_servers

    task = [{"name": "catalog", "transport": "stdio", "command": "catalog"}]
    extra = {"name": "notes", "transport": "http", "url": "https://example.org/mcp"}
    merged = merge_mcp_servers(task, [[extra], [{"name": "agenda", "url": "https://example.org/sse"}]])
    assert [row["name"] for row in merged] == ["catalog", "notes", "agenda"]
    assert [row["transport"] for row in merged] == ["stdio", "streamable-http", "sse"]
    assert len(task) == 1 and extra["transport"] == "http"
    for bundles in (
        [task],
        [[extra], [extra]],
        [[]],
        [[{"name": "bad", "transport": "stdio"}]],
        [[{**extra, "name": " "}]],
        [[{**extra, "headers": {"X-Client": "example"}}]],
        [[{**extra, "unknown": True}]],
    ):
        with pytest.raises(ValueError):
            merge_mcp_servers(task, bundles)


def test_collect_run_files_removes_trajectories_when_session_download_fails(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    class FailingDownloadEnvironment(RecordingEnvironment):
        async def is_dir(self, path: str) -> bool:
            return True

        async def download_dir(self, source: str, destination: Path) -> None:
            raise OSError("download failed")

    environment = FailingDownloadEnvironment()
    with pytest.raises(OSError, match="download failed"):
        asyncio.run(agent.collect_run_files(environment))

    assert any("rm -f" in command and "trajectory*.json" in command for command in environment.commands)


class DownloadingEnvironment(RecordingEnvironment):
    """A task container whose session directory holds a regular file and a link to a host file.

    ``download_dir`` copies the container's session directory into the host path it is given, the way Harbor's
    ``docker cp`` does, so a link in the container lands in the log directory as a link.
    """

    def __init__(self, tmp_path: Path) -> None:
        super().__init__()
        self.session_source = tmp_path / "container-sessions"
        self.session_source.mkdir()
        (self.session_source / "session.jsonl").write_text('{"type": "session"}\n', encoding="utf-8")
        self.outside = tmp_path / "outside.jsonl"
        self.outside.write_text('{"type": "pulled"}\n', encoding="utf-8")
        (self.session_source / "pulled.jsonl").symlink_to(self.outside)

    async def is_dir(self, path) -> bool:
        return path == f"{CONTAINER_ROOT}/sessions"

    async def download_dir(self, source, target) -> None:
        shutil.copytree(self.session_source, target, symlinks=True)


def test_a_run_writes_command_json_as_a_new_file_and_downloads_sessions_beside_the_log_directory(
    tmp_path: Path,
) -> None:
    # The container can write the log directory, so a link left there must not redirect Reef's writes or reads.
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("keep me", encoding="utf-8")
    (logs / "command.json").symlink_to(outside)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    environment = DownloadingEnvironment(tmp_path)
    asyncio.run(agent.run("Play the scene.", environment, AgentContext()))

    assert outside.read_text(encoding="utf-8") == "keep me"
    assert not (logs / "command.json").is_symlink()
    command = json.loads((logs / "command.json").read_text(encoding="utf-8"))
    assert command["exit_code"] == 0
    sessions = logs / SESSIONS_DIR
    assert sessions.is_dir() and not sessions.is_symlink()
    assert (sessions / "session.jsonl").read_text(encoding="utf-8") == '{"type": "session"}\n'
    assert (sessions / "pulled.jsonl").is_symlink()


def test_a_run_that_ends_still_collects_its_sessions(tmp_path: Path) -> None:
    # Harbor cancels the run at the task's time limit and still lets the verifier score it, so the sessions come
    # back even when the command raises.
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    class FailingEnvironment(DownloadingEnvironment):
        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if '"$agent"' in command:
                raise TimeoutError
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    environment = FailingEnvironment(tmp_path)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(agent.run("Play the scene.", environment, AgentContext()))
    assert (logs / SESSIONS_DIR / "session.jsonl").read_text(encoding="utf-8") == '{"type": "session"}\n'


def test_agent_command_exit_does_not_follow_a_link_left_in_the_trial_directory(tmp_path: Path) -> None:
    # The container can write the trial directory, so a link at agent/command.json can point at a host file.
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"exit_code": 2, "stdout": "pulled", "stderr": ""}))
    (trial / "agent" / "command.json").symlink_to(outside)
    assert agent_command_exit(trial.as_uri()) == ""


def test_agent_command_exit_names_no_exit_for_a_command_that_did_not_end(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / COMMAND_FILE).write_text(
        json.dumps({"exit_code": None, "stdout": "", "stderr": ""}), encoding="utf-8"
    )
    assert agent_command_exit(trial.as_uri()) == ""


def test_agent_command_exit_reads_a_regular_command_file(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "command.json").write_text(
        json.dumps({"exit_code": 2, "stdout": "boom", "stderr": ""}), encoding="utf-8"
    )
    assert agent_command_exit(trial.as_uri()) == "its command exited 2: boom"


def test_populate_context_post_run_does_not_follow_a_link_left_in_the_sessions(tmp_path: Path) -> None:
    # A link in the session directory can point at a host file; the reader gets a private copy that holds only
    # regular files, so the outside file never enters the ATIF document.
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    shutil.copytree(Path(__file__).parent / "data" / "pi_session_real", logs / "sessions")
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"type": "pulled"}\n', encoding="utf-8")
    (logs / "sessions" / "pulled.jsonl").symlink_to(outside)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    agent.populate_context_post_run(AgentContext())
    document = json.loads((logs / "trajectory.json").read_text())
    assert document["steps"][-1]["message"] == "READY"
    assert "pulled" not in json.dumps(document)


# Fixes: 2bd077d79
@settings(max_examples=16, deadline=None)
@given(st.sampled_from(["-", "--", "@", "@team "]), st.text(alphabet="ab 012é雪'-@\n\t", max_size=65))
def test_claude_and_pi_preserve_leading_prompt_characters(prefix: str, body: str) -> None:
    instruction = prefix + body + "\nAnswer 'ready'."
    with TemporaryDirectory() as temp:
        for name in ("claude", "pi"):
            root = Path(temp) / name
            logs = root / "logs"
            logs.mkdir(parents=True)
            adapter = get_adapter(name)
            environment = RecordingEnvironment()
            agent = AdapterAgent(logs, **adapter_agent_kwargs(adapter, adapter.install, root / "files", 60.0))
            asyncio.run(agent.run(instruction, environment, AgentContext()))
            (command,) = [cmd for cmd in environment.commands if '"$agent" ' in cmd]
            argv = shlex.split(command[command.index('"$agent" ') :])
            if name == "pi":
                # Pi interprets a positional @name as a file and has no end-of-options marker.
                assert argv == [
                    "$agent",
                    "--mode",
                    "json",
                    "-p",
                    "-e",
                    f"{CONTAINER_ROOT}/plugin",
                    f"<{CONTAINER_INSTRUCTION}",
                ]
                assert environment.uploads[CONTAINER_INSTRUCTION] == instruction
            else:
                assert argv[-3:] == ["--", instruction, "</dev/null"]
                assert argv.count(instruction) == 1
                for resume in (True, False):
                    local = headless_argv(adapter, name, instruction, root, resume=resume)
                    assert local[-2:] == ["--", instruction]
                    assert local.count(instruction) == 1


@pytest.mark.parametrize("has_sessions", [True, False])
@pytest.mark.parametrize("removable", [True, False])
def test_one_shell_command_removes_the_run_files_and_finds_the_sessions(
    tmp_path: Path, has_sessions: bool, removable: bool
) -> None:
    pi = get_adapter("pi")
    logs, container = tmp_path / "logs", tmp_path / "container"
    logs.mkdir()
    sessions = container / CONTAINER_ROOT.strip("/") / pi.trajectory_path
    planted = container / "logs/agent"
    planted.mkdir(parents=True)
    (container / "tmp").mkdir()
    (container / CONTAINER_INSTRUCTION.strip("/")).write_text("Play.")
    (planted / "trajectory.cont-1.json").write_text("{}")
    (planted / "other.json").write_text("{}")
    if not removable:
        (planted / "trajectory.json").mkdir()  # rm -f removes no directory
    if has_sessions:
        sessions.mkdir(parents=True)
        (sessions / "session.jsonl").write_text("{}\n")

    class LocalShell(RecordingEnvironment):
        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            self.commands.append(command)
            for name in (CONTAINER_ROOT, CONTAINER_INSTRUCTION, "/logs/agent"):
                command = command.replace(name, f"{container}{name}")
            ran = subprocess.run(["sh", "-c", command], capture_output=True, text=True)
            return SimpleNamespace(return_code=ran.returncode, stdout=ran.stdout, stderr=ran.stderr)

        async def is_dir(self, path) -> bool:
            return Path(f"{container}{path}").is_dir()

        async def download_dir(self, source, target) -> None:
            shutil.copytree(f"{container}{source}", target)

    environment = LocalShell()
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    if removable:
        asyncio.run(agent.collect_run_files(environment))
    else:
        with pytest.raises(RuntimeError, match="were not removed"):
            asyncio.run(agent.collect_run_files(environment))
    assert len(environment.commands) == 1
    assert not (container / CONTAINER_INSTRUCTION.strip("/")).exists()
    assert {path.name for path in planted.iterdir()} == {"other.json"} | (set() if removable else {"trajectory.json"})
    assert (logs / SESSIONS_DIR / "session.jsonl").is_file() == has_sessions
