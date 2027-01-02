"""Hosted runs use the ordinary factory and preserve the runner's contracts."""

import json
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.bwrap import TOOL_ISOLATION
from reef.execution.sandbox.config import build_executor
from reef.execution.sandbox.e2b.executor import DELETE_TIMEOUT_S, E2BExecutor, E2BSession, ensure_template
from reef.execution.sandbox.process import (
    ProgramLaunchError,
    ProgramOutputError,
    SandboxCapacityError,
    SandboxCreateError,
    SandboxRequestError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.remote import (
    PROCESS_ID,
    TREE_COPY_S,
    TUNNEL_PORT_BASE,
    probe_command,
    protected_command,
    remote_root,
    unpack,
)
from reef.execution.sandbox.untrusted_archive import UntrustedArchiveError
from reef.harness.adapters import get_adapter
from reef.harness.runs.run import run_task
from reef.harness.runs.vendor_install import AdapterProgram


def test_factory_reads_only_explicit_environment_and_binds_the_remote_binary(monkeypatch):
    checked = []
    monkeypatch.setattr(E2BExecutor, "preflight", lambda self: checked.append(self))
    executor = build_executor(
        {
            "provider": "e2b",
            "e2b_api_key_env": "TEST_SANDBOX_KEY",
            "env_from": ["MODEL_SETTING"],
            "forward_ports": [9000],
        },
        environ={"TEST_SANDBOX_KEY": "test-key", "MODEL_SETTING": "enabled", "PRIVATE_HOST_VALUE": "hidden"},
    )
    assert isinstance(executor, E2BExecutor)
    assert executor.env == {"MODEL_SETTING": "enabled"} and executor.forward_ports == (9000,)
    assert checked == [executor]
    assert "test-key" not in repr(executor)
    bound, binary = executor.for_program(AdapterProgram(get_adapter("pi")), binary="/opt/agent/pi")
    assert isinstance(bound, E2BExecutor)
    assert binary == bound.binary == "/opt/agent/pi" and bound.npm_package.endswith("@0.84.2")


@pytest.mark.parametrize(
    "section",
    [
        {"limits": {"processes": 10}},
        {"egress_hosts": ["example.org"]},
        {"forward_ports": [True]},
        {"forward_ports": [65536]},
        {"env_from": ["MISSING"]},
        {"e2b_api_key_env": False},
        {"unexpected": 1},
    ],
)
def test_unsupported_or_invalid_settings_fail_before_allocation(section):
    with pytest.raises(SandboxUnavailableError):
        E2BExecutor.from_config(section, {"E2B_API_KEY": "test-key"})


def test_non_npm_agents_need_a_template_and_container_agents_keep_their_own_execution():
    with pytest.raises(SandboxUnavailableError, match="explicit e2b_template"):
        E2BExecutor(api_key="test-key").for_program(AdapterProgram(get_adapter("native")))
    _, binary = E2BExecutor(api_key="test-key", template="custom").for_program(AdapterProgram(get_adapter("native")))
    assert binary == "reef-native"
    # An adapter whose runner starts its own containers, as the Terminal-Bench campaign's terminus does.
    container_agent = replace(get_adapter("native"), self_isolating=True)
    with pytest.raises(SandboxUnavailableError, match="own containers"):
        E2BExecutor(api_key="test-key", template="custom").for_program(AdapterProgram(container_agent))


def test_preflight_checks_remote_readiness_once_and_always_closes(monkeypatch):
    pytest.importorskip("e2b")
    session = Mock()
    opened = []

    def open_session(executor):
        opened.append(executor)
        return session

    monkeypatch.setattr(E2BExecutor, "open", open_session)
    executor = E2BExecutor(
        api_key="test-key", template="custom", binary="pi", owner="deployment", forward_ports=(9000,)
    )
    executor.preflight()
    executor.preflight()
    assert len(opened) == 1 and opened[0].owner == "" and opened[0].forward_ports == ()
    assert "command -v pi" in session.sandbox.commands.run.call_args.args[0]
    session.close.assert_called_once()


def test_unreachable_provider_refuses_startup(monkeypatch):
    pytest.importorskip("e2b")

    def fail(executor):
        raise ProgramLaunchError("provider unavailable")

    monkeypatch.setattr(E2BExecutor, "open", fail)
    with pytest.raises(SandboxUnavailableError, match="provider unavailable"):
        E2BExecutor(api_key="test-key", template="custom").preflight()


def test_remote_command_mounts_inputs_readonly_inside_writable_state(tmp_path):
    command = protected_command(
        "pi",
        {"HOME": remote_root(tmp_path)},
        tmp_path,
        tmp_path / "workspace",
        (tmp_path / "pi-agent",),
        (tmp_path / "pi-agent/models.json",),
    )
    args = shlex.split(command)
    state = f"{remote_root(tmp_path)}/pi-agent"
    config = f"{state}/models.json"
    assert args[:3] == ["exec", "bwrap", "--unshare-user"]
    assert args[args.index(state) - 1 : args.index(state) + 2] == ["--bind", state, state]
    assert args[args.index(config) - 1 : args.index(config) + 2] == ["--ro-bind", config, config]
    assert "--unshare-pid" in args and "--clearenv" in args


def test_startup_probe_starts_a_tool_jail_inside_the_run_jail(tmp_path: Path) -> None:
    run = shlex.split(protected_command("pi", {}, tmp_path, tmp_path, (), ()))
    probe = shlex.split(probe_command("my agent"))
    run_end = probe.index("--")
    tool_end = probe.index("--", run_end + 1)
    # The run jail is protected_command's before the run's binds, with the PATH it sets.
    assert probe[:run_end] == [*run[1 : run.index("--bind")], "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin"]
    # The tool jail is the native enforcer's without network. Its root comes before its /proc bind.
    assert probe[run_end + 1 : tool_end] == ["bwrap", "--ro-bind", "/", "/", *TOOL_ISOLATION, "--unshare-net"]
    # Only the run jail mounts a proc filesystem.
    assert probe.count("--proc") == 1
    assert probe[tool_end + 1 :] == ["/bin/true", "&&", "command", "-v", "my agent", ">/dev/null"]
    assert shlex.split(probe_command(""))[tool_end + 1 :] == ["/bin/true"]


@pytest.mark.parametrize(
    ("failure", "error"),
    [(OSError("connection lost"), ProgramLaunchError), (UntrustedArchiveError("too large"), ProgramOutputError)],
)
def test_failed_copy_back_cannot_be_scored_as_a_success(tmp_path, monkeypatch, failure, error):
    pytest.importorskip("e2b")
    sandbox = Mock()
    sandbox.commands.run.return_value.wait.return_value = SimpleNamespace(exit_code=0, stdout="ok", stderr="")
    session = E2BSession(sandbox)
    monkeypatch.setattr(session, "push", lambda root: None)
    monkeypatch.setattr(session, "read_start", lambda path, max_bytes: b"")

    def fail(root):
        raise failure

    monkeypatch.setattr(session, "pull", fail)
    try:
        with pytest.raises(ProgramLaunchError, match=r"copy .* back|refused what the run left") as raised:
            session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=10)
        assert type(raised.value) is error
    finally:
        session.close()


def test_invalid_archive_does_not_destroy_the_local_run(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "input").write_text("original")
    with pytest.raises(UntrustedArchiveError):
        unpack(b"interrupted archive", root)
    assert (root / "input").read_text() == "original"


def test_cleanup_failure_is_reported_and_can_be_retried():
    sandbox = Mock()
    sandbox.kill.side_effect = [OSError("connection lost"), True]
    session = E2BSession(sandbox)
    with pytest.raises(ProgramLaunchError, match="could not stop"):
        session.close()
    session.close()
    session.close()
    assert sandbox.kill.call_count == 2 and session.closed
    # A provider that does not answer holds the end of a run for a limited time.
    assert sandbox.kill.call_args.kwargs == {"request_timeout": DELETE_TIMEOUT_S}


def test_session_preserves_script_command_and_deployment_environment(tmp_path, monkeypatch):
    pytest.importorskip("e2b")
    sandbox = Mock()
    sandbox.commands.run.return_value.wait.return_value = SimpleNamespace(exit_code=0, stdout="ok", stderr="")
    session = E2BSession(sandbox, env={"SETTING": "deployment"})
    monkeypatch.setattr(session, "push", lambda root: None)
    monkeypatch.setattr(session, "read_start", lambda path, max_bytes: b"")
    monkeypatch.setattr(session, "pull", lambda root: None)
    try:
        session.launch(
            ["node", "trial.mjs"],
            root=tmp_path,
            workspace=tmp_path,
            env={"SETTING": "caller", "OTHER": "x"},
            timeout=10,
        )
        script = sandbox.files.write.call_args.args[1].decode()
        jail = shlex.split(script[script.index("( ") + 2 : script.rindex("\n)")])
        assert jail[-1] == "exec node trial.mjs"
        envs = sandbox.commands.run.call_args_list[0].kwargs["envs"]
        assert envs["SETTING"] == "deployment" and envs["OTHER"] == "x"
    finally:
        session.close()


def test_ordinary_run_reads_remote_trajectory_and_residue_and_closes(monkeypatch, tmp_path):
    pytest.importorskip("e2b")
    sandbox = Mock()
    sandbox.commands.run.return_value.wait.return_value = SimpleNamespace(exit_code=0, stdout="answer", stderr="")
    session = E2BSession(sandbox)
    monkeypatch.setattr(session, "push", lambda root: None)
    monkeypatch.setattr(session, "read_start", lambda path, max_bytes: b"")

    def pull(root):
        (root / "sessions/result.jsonl").write_text(
            json.dumps({"type": "message", "message": {"role": "assistant", "content": "answer"}}) + "\n"
        )
        (root / "unexpected.txt").write_text("residue")

    monkeypatch.setattr(session, "pull", pull)
    monkeypatch.setattr(E2BExecutor, "preflight", lambda self: None)
    monkeypatch.setattr(E2BExecutor, "open", lambda self: session)
    result = run_task(
        get_adapter("pi"),
        {"pi-agent/models.json": "{}"},
        "answer",
        executor=E2BExecutor(template="test"),
        keep_dir=tmp_path / "record",
    )
    assert result.exit_code == 0 and result.residue == ("unexpected.txt",)
    assert result.trajectory and (tmp_path / "record/result.jsonl").exists()
    assert b"--ro-bind" in sandbox.files.write.call_args.args[1]
    sandbox.kill.assert_called_once()


@pytest.fixture
def e2b_sdk(monkeypatch):
    """The installed E2B SDK, with time and jitter under the test's control: ``now`` is the monotonic clock in
    seconds, and each sleep moves it on and is recorded in ``sleeps``."""
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import executor as e2b_executor

    clock = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds

    # Only the executor's own ``time``: a patch of the module itself would record the sleeps of other threads.
    monkeypatch.setattr(e2b_executor, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(e2b_executor.random, "uniform", lambda low, high: 1.0)
    monkeypatch.setattr(e2b_executor, "CONFIRMED_TEMPLATES", set())
    return SimpleNamespace(module=e2b, clock=clock)


def fake_sandbox_class(answers, sandbox=None, running=()):
    """A stand-in for ``e2b.Sandbox``: ``create`` records its arguments and raises or returns the next answer;
    ``list`` gives the infos ``running``; ``connect`` answers ``sandbox``."""

    class FakeSandbox:
        create_calls: list[dict] = []
        list_queries: list = []
        list_options: list[dict] = []
        connect_calls: list[tuple] = []

        @classmethod
        def create(cls, **kwargs):
            cls.create_calls.append(kwargs)
            answer = answers[len(cls.create_calls) - 1]
            if isinstance(answer, BaseException):
                raise answer
            return answer

        @classmethod
        def list(cls, query, **kwargs):
            cls.list_queries.append(query)
            cls.list_options.append(kwargs)
            return SimpleNamespace(next_items=lambda: list(running))

        @classmethod
        def connect(cls, sandbox_id, **kwargs):
            cls.connect_calls.append((sandbox_id, kwargs))
            return sandbox

    return FakeSandbox


def test_open_passes_sandbox_options_to_create(monkeypatch, e2b_sdk):
    sandbox = Mock()
    fake = fake_sandbox_class([sandbox])

    class CustomE2BExecutor(E2BExecutor):
        def sandbox_options(self):
            return {"lifecycle": {"on_timeout": "kill"}}

    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake)
    session = CustomE2BExecutor(api_key="test-key", template="custom").open()
    try:
        assert fake.create_calls[0]["lifecycle"] == {"on_timeout": "kill"}
        assert session.sandbox is sandbox
    finally:
        session.close()


def test_open_kills_sandbox_and_skips_forwarding_when_check_sandbox_refuses(monkeypatch, e2b_sdk):
    sandbox = Mock()
    forward_calls = []

    class CheckingE2BExecutor(E2BExecutor):
        def check_sandbox(self, created):
            assert created is sandbox
            raise ProgramLaunchError("missing traffic token")

    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake_sandbox_class([sandbox]))
    monkeypatch.setattr(E2BSession, "forward", lambda self, port, target: forward_calls.append((port, target)))
    with pytest.raises(ProgramLaunchError, match="missing traffic token"):
        CheckingE2BExecutor(api_key="test-key", template="custom", forward_ports=(8000,)).open()
    sandbox.kill.assert_called_once()
    assert forward_calls == []


class RecordingSession(E2BSession):
    """A deployment's session: it records the ports that ``open`` forwards to it and whether it was closed."""

    def __init__(self, sandbox, *, env=None):
        super().__init__(sandbox, env=env)
        self.forwarded: list[tuple[int, int]] = []
        self.threads: list[int] = []
        self.close_calls = 0

    def forward(self, port, target):
        if port == 0:
            raise ProgramLaunchError("the relay refused the port")
        self.forwarded.append((port, target))
        self.threads.append(threading.get_ident())

    def close(self):
        self.close_calls += 1
        super().close()


class RecordingE2BExecutor(E2BExecutor):
    def new_session(self, sandbox):
        return RecordingSession(sandbox, env=self.env)


def test_open_forwards_the_ports_to_the_session_that_new_session_returns(monkeypatch, e2b_sdk):
    sandbox = Mock()
    fake = fake_sandbox_class([e2b_sdk.module.ServiceBusyException("busy"), sandbox])
    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake)
    session = RecordingE2BExecutor(
        api_key="test-key", template="custom", forward_ports=(9000, 9001), env={"SETTING": "on"}
    ).open()
    try:
        assert isinstance(session, RecordingSession) and session.sandbox is sandbox
        assert session.env == {"SETTING": "on"}
        assert sorted(session.forwarded) == [(9000, TUNNEL_PORT_BASE), (9001, TUNNEL_PORT_BASE + 1)]
        assert len(fake.create_calls) == 2
    finally:
        session.close()


class Pump:
    """Stands in for ``TunnelPump``: a start waits until every port's start runs, then port 9001's relay fails while
    the others still start."""

    started: threading.Barrier
    running: set[int]
    scopes: set[ProcessScope | None]

    def __init__(self, url, secret, destination, *, tunnel_headers):
        self.port = destination.port

    def start(self):
        self.started.wait(timeout=10)
        self.scopes.add(CURRENT_PROCESS_SCOPE.get())
        if self.port == 9001:
            raise ProgramLaunchError("the relay of port 9001 did not answer")
        time.sleep(0.05)
        self.running.add(self.port)

    def stop(self):
        self.running.discard(self.port)


def test_a_session_starts_its_ports_together_and_stops_them_all_when_one_fails(monkeypatch):
    monkeypatch.setattr("reef.execution.sandbox.remote.TunnelPump", Pump)
    Pump.running, Pump.scopes = set(), set()
    sandbox = Mock(traffic_access_token=None)
    session = E2BSession(sandbox)
    job_processes = ProcessScope()
    token = CURRENT_PROCESS_SCOPE.set(job_processes)
    try:
        Pump.started = threading.Barrier(3)
        session.forward_all((9000, 9002, 9003))
        assert Pump.running == {9000, 9002, 9003}
        written = [call.args[0] for call in sandbox.files.write.call_args_list]
        assert written.count("/root/reef-relay.py") == 1 and len(set(written)) == len(written) == 4
        # A provider that starts local processes attaches them to the job's scope, whichever thread it runs in.
        assert Pump.scopes == {job_processes}
        Pump.started = threading.Barrier(3)
        with pytest.raises(ProgramLaunchError, match="port 9001 did not answer"):
            session.forward_all((9000, 9001, 9002))
        assert Pump.running == set()
    finally:
        CURRENT_PROCESS_SCOPE.reset(token)
        session.close()


def test_a_session_forwards_one_port_in_the_thread_of_its_caller():
    session = RecordingSession(Mock())
    try:
        session.forward_all(())
        session.forward_all((9000,))
        assert session.forwarded == [(9000, TUNNEL_PORT_BASE)] and session.threads == [threading.get_ident()]
    finally:
        session.close()


def test_open_closes_the_session_of_new_session_when_forwarding_fails(monkeypatch, e2b_sdk):
    sandbox = Mock()
    sessions = []

    class KeepingE2BExecutor(RecordingE2BExecutor):
        def new_session(self, created):
            sessions.append(super().new_session(created))
            return sessions[-1]

    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake_sandbox_class([sandbox]))
    with pytest.raises(ProgramLaunchError, match="relay refused"):
        KeepingE2BExecutor(api_key="test-key", template="custom", forward_ports=(9000, 0)).open()
    assert len(sessions) == 1 and sessions[0].close_calls == 1
    sandbox.kill.assert_called_once()


@pytest.mark.parametrize("recovered", [False, True], ids=["created", "recovered"])
@pytest.mark.parametrize("kill_fails", [False, True], ids=["kill-ok", "kill-fails"])
def test_open_kills_sandbox_when_new_session_raises(monkeypatch, e2b_sdk, recovered, kill_fails):
    e2b = e2b_sdk.module
    sandbox = Mock()
    if kill_fails:
        sandbox.kill.side_effect = RuntimeError("kill failed")
    if recovered:
        unknown = e2b.SandboxException("the outcome of the original request is unknown", status_code=422)
        fake = fake_sandbox_class([unknown], sandbox=sandbox, running=[SimpleNamespace(sandbox_id="sandbox-1")])
    else:
        fake = fake_sandbox_class([sandbox])

    class FailingSessionExecutor(E2BExecutor):
        def new_session(self, created):
            assert created is sandbox
            raise RuntimeError("session setup failed")

    monkeypatch.setattr(e2b, "Sandbox", fake)
    with pytest.raises(RuntimeError, match="session setup failed"):
        FailingSessionExecutor(api_key="test-key", template="custom").open()
    sandbox.kill.assert_called_once()


@pytest.mark.parametrize("name", ["metadata", "idempotency_key"])
def test_open_refuses_sandbox_options_that_it_sets_itself(monkeypatch, e2b_sdk, name):
    fake = fake_sandbox_class([Mock()])

    class OverridingE2BExecutor(E2BExecutor):
        def sandbox_options(self):
            return {name: "set", "lifecycle": {"on_timeout": "kill"}}

    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake)
    with pytest.raises(ProgramLaunchError, match=f"must not set {name}"):
        OverridingE2BExecutor(api_key="test-key", template="custom").open()
    assert fake.create_calls == []


def test_open_retries_capacity_refusals_with_one_idempotency_key(monkeypatch, e2b_sdk):
    """A refusal can come after E2B placed the sandbox: each retry sends the same key, so E2B makes one sandbox."""
    e2b = e2b_sdk.module
    sandbox = Mock()
    fake = fake_sandbox_class(
        [
            e2b.RateLimitException("rate limited"),
            e2b.ServiceBusyException("busy"),
            e2b.SandboxException("an earlier call with the key still runs", status_code=409),
            sandbox,
        ]
    )
    monkeypatch.setattr(e2b, "Sandbox", fake)
    session = E2BExecutor(api_key="test-key", template="custom", owner="deployment").open()
    try:
        assert session.sandbox is sandbox
        assert e2b_sdk.clock.sleeps == [1.0, 2.0, 4.0]
        keys = {call["idempotency_key"] for call in fake.create_calls}
        assert len(fake.create_calls) == 4 and len(keys) == 1
        key = keys.pop()
        assert fake.create_calls[0]["metadata"] == {
            "reef": "sandbox",
            "reef_owner": "deployment",
            "reef_process": PROCESS_ID,
            "reef_create_key": key,
        }
        assert sandbox.connection_config.request_timeout == 60.0
    finally:
        session.close()
    # The next open is another sandbox, with another key.
    fake.create_calls.clear()
    E2BExecutor(api_key="test-key", template="custom").open().close()
    assert fake.create_calls[0]["idempotency_key"] != key


def test_open_stops_retrying_when_capacity_wait_expires(monkeypatch, e2b_sdk):
    e2b = e2b_sdk.module
    fake = fake_sandbox_class([e2b.RateLimitException("still full")] * 10)
    monkeypatch.setattr(e2b, "Sandbox", fake)
    with pytest.raises(ProgramLaunchError, match="no capacity for the sandbox after waiting 60 s") as raised:
        E2BExecutor(api_key="test-key", template="custom").open()
    assert isinstance(raised.value.__cause__, SandboxCapacityError)
    # Stops before issuing another create once the 60s budget is exhausted (0, 1, 3, 7, 15, 31, 47 -> 60).
    assert [call["request_timeout"] for call in fake.create_calls] == [60.0, 59.0, 57.0, 53.0, 45.0, 29.0, 13.0]
    assert fake.list_queries == []


def test_open_keeps_a_configured_request_timeout_longer_than_the_capacity_wait(monkeypatch, e2b_sdk):
    """The start of a large image can take longer than the capacity window: that window bounds only the retries."""

    class SlowStartExecutor(E2BExecutor):
        def sandbox_options(self):
            return {"request_timeout": 210}

    sandbox = MagicMock()
    fake = fake_sandbox_class([e2b_sdk.module.RateLimitException("full"), sandbox])
    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake)
    SlowStartExecutor(api_key="test-key", template="custom").open()
    assert [call["request_timeout"] for call in fake.create_calls] == [210.0, 210.0]
    assert sandbox.connection_config.request_timeout == 210


@pytest.mark.parametrize(
    ("status", "error_class"),
    [(400, SandboxRequestError), (500, SandboxCreateError)],
)
def test_open_does_not_retry_a_final_answer(monkeypatch, e2b_sdk, status, error_class):
    fake = fake_sandbox_class([e2b_sdk.module.SandboxException("bad template", status_code=status)])
    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake)
    with pytest.raises(ProgramLaunchError, match="bad template") as raised:
        E2BExecutor(api_key="test-key", template="custom").open()
    assert isinstance(raised.value.__cause__, error_class)
    assert len(fake.create_calls) == 1 and e2b_sdk.clock.sleeps == []


class Templates:
    """The template service: the aliases that exist for each API key, and the calls it got."""

    def __init__(self) -> None:
        self.existing: set[tuple[str, str]] = set()
        self.looks: list[tuple[str, str]] = []
        self.builds: list[tuple[str, str]] = []
        self.build_error: Exception | None = None

    def __call__(self):
        return MagicMock()

    def alias_exists(self, alias, *, api_key):
        self.looks.append((api_key, alias))
        # Long enough for the other opens to look too, if nothing makes them wait.
        time.sleep(0.05)
        return (api_key, alias) in self.existing

    def build(self, template, *, alias, api_key, **options):
        self.builds.append((api_key, alias))
        if self.build_error is not None:
            raise self.build_error
        self.existing.add((api_key, alias))


def test_opens_look_for_a_template_once_and_build_it_once(monkeypatch, e2b_sdk):
    templates = Templates()
    monkeypatch.setattr(e2b_sdk.module, "Template", templates)
    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake_sandbox_class([Mock() for _ in range(20)]))
    executor = E2BExecutor(api_key="test-key", template="pi-1", npm_package="pi@1")
    templates.build_error = RuntimeError("the build failed")
    with pytest.raises(ProgramLaunchError, match="the build failed"):
        executor.open()
    # A failed build is not remembered.
    templates.build_error = None
    templates.builds.clear()
    templates.looks.clear()
    with ThreadPoolExecutor(4) as pool:
        for session in pool.map(lambda _: executor.open(), range(8)):
            session.close()
    assert templates.builds == templates.looks == [("test-key", "pi-1")]
    # Another account and another alias are other templates.
    replace(executor, api_key="other-key").open().close()
    replace(executor, template="pi-2").open().close()
    assert templates.builds == [("test-key", "pi-1"), ("other-key", "pi-1"), ("test-key", "pi-2")]


def test_ensure_template_asks_e2b_also_after_an_open_confirmed_the_template(monkeypatch, e2b_sdk):
    templates = Templates()
    monkeypatch.setattr(e2b_sdk.module, "Template", templates)
    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake_sandbox_class([Mock()]))
    E2BExecutor(api_key="test-key", template="pi-1", npm_package="pi@1").open().close()
    templates.existing.clear()
    # A caller that prepares the template without an open gets a template that exists when the call returns.
    ensure_template("pi-1", "pi@1", "test-key")
    assert templates.looks == [("test-key", "pi-1")] * 2 and templates.builds == [("test-key", "pi-1")] * 2


def test_an_open_after_e2b_lost_the_template_builds_it_again(monkeypatch, e2b_sdk):
    e2b = e2b_sdk.module
    templates = Templates()
    monkeypatch.setattr(e2b, "Template", templates)
    missing = e2b.SandboxException("404: template 'pi-1' not found", status_code=404)
    broken = e2b.SandboxException("500: internal error", status_code=500)
    monkeypatch.setattr(e2b, "Sandbox", fake_sandbox_class([Mock(), broken, missing, Mock()]))
    executor = E2BExecutor(api_key="test-key", template="pi-1", npm_package="pi@1")
    executor.open().close()
    templates.existing.clear()
    # Only the answer that the template does not exist makes the next open look for it.
    for message in ("internal error", "not found"):
        with pytest.raises(ProgramLaunchError, match=message):
            executor.open()
    assert len(templates.looks) == 1
    executor.open().close()
    assert len(templates.looks) == len(templates.builds) == 2


def unknown_outcome(e2b):
    return e2b.SandboxException("the outcome of the original request is unknown", status_code=422)


@pytest.mark.parametrize(
    ("answers", "create_calls", "sleeps"),
    [
        pytest.param(lambda e2b: [unknown_outcome(e2b)], 1, [], id="unknown outcome"),
        pytest.param(
            lambda e2b: [ConnectionError("connection dropped"), unknown_outcome(e2b)],
            2,
            [1.0],
            id="connection drop, then unknown outcome",
        ),
        pytest.param(
            lambda e2b: [
                e2b.TimeoutException("timed out"),
                e2b.SandboxException("internal server error", status_code=500),
            ],
            2,
            [1.0],
            id="timeout, then server error",
        ),
        # The window of 60 s ends after seven calls.
        pytest.param(lambda e2b: [e2b.TimeoutException("timed out")] * 10, 7, None, id="timeouts only"),
        pytest.param(
            lambda e2b: [e2b.TimeoutException("timed out"), *[e2b.ServiceBusyException("busy")] * 9],
            7,
            None,
            id="timeout, then no capacity",
        ),
    ],
)
def test_open_uses_the_sandbox_of_its_key_when_a_call_may_have_made_it(
    monkeypatch, e2b_sdk, answers, create_calls, sleeps
):
    e2b = e2b_sdk.module
    sandbox = Mock()
    fake = fake_sandbox_class(answers(e2b), sandbox=sandbox, running=[SimpleNamespace(sandbox_id="sandbox-1")])
    monkeypatch.setattr(e2b, "Sandbox", fake)
    session = E2BExecutor(api_key="test-key", template="custom").open()
    try:
        assert session.sandbox is sandbox
        assert len(fake.create_calls) == create_calls
        assert sleeps is None or e2b_sdk.clock.sleeps == sleeps
        [key] = {call["idempotency_key"] for call in fake.create_calls}
        assert fake.list_queries[0].metadata == {"reef_create_key": key}
        assert fake.list_queries[0].state == [e2b.SandboxState.RUNNING]
        assert fake.connect_calls[0][0] == "sandbox-1" and fake.connect_calls[0][1]["api_key"] == "test-key"
    finally:
        session.close()


def test_open_bounds_the_search_for_the_sandbox_of_its_key_by_the_configured_request_timeout(monkeypatch, e2b_sdk):
    class SlowStartExecutor(E2BExecutor):
        def sandbox_options(self):
            return {"request_timeout": 210}

    e2b = e2b_sdk.module
    unknown = e2b.SandboxException("the outcome of the original request is unknown", status_code=422)
    fake = fake_sandbox_class([unknown], sandbox=MagicMock(), running=[SimpleNamespace(sandbox_id="sandbox-1")])
    monkeypatch.setattr(e2b, "Sandbox", fake)
    SlowStartExecutor(api_key="test-key", template="custom").open().close()
    assert fake.list_options[0]["request_timeout"] == 210.0
    assert fake.connect_calls[0][1]["request_timeout"] == 210.0


def test_open_fails_when_e2b_does_not_know_the_outcome_and_no_sandbox_has_its_key(monkeypatch, e2b_sdk):
    e2b = e2b_sdk.module
    still_running = e2b.SandboxException("the original request has not recorded a response yet", status_code=409)
    fake = fake_sandbox_class([still_running] * 10)
    monkeypatch.setattr(e2b, "Sandbox", fake)
    with pytest.raises(ProgramLaunchError, match="no running sandbox of the call") as raised:
        E2BExecutor(api_key="test-key", template="custom").open()
    assert isinstance(raised.value.__cause__, SandboxCreateError) and raised.value.__cause__.status == 409
    # E2B answered 409 until the end of the window; then the open looked for the sandbox of its key once.
    assert len(fake.create_calls) == 7 and len(fake.list_queries) == 1


def test_open_bounds_zero_request_timeout_and_restores_none(monkeypatch, e2b_sdk):
    class ZeroTimeoutExecutor(E2BExecutor):
        def sandbox_options(self):
            return {"request_timeout": 0}

    sandbox = Mock()
    fake = fake_sandbox_class([sandbox])
    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake)
    session = ZeroTimeoutExecutor(api_key="test-key", template="custom").open()
    try:
        assert len(fake.create_calls) == 1 and 0 < fake.create_calls[0]["request_timeout"] <= 60.0
        assert sandbox.connection_config.request_timeout is None
    finally:
        session.close()


@pytest.mark.parametrize("failure_kind", ["timeout", "transport"])
def test_open_retries_timeout_and_transport_error_with_one_idempotency_key(monkeypatch, e2b_sdk, failure_kind):
    import httpx

    e2b = e2b_sdk.module
    failure = e2b.TimeoutException("timed out") if failure_kind == "timeout" else httpx.ReadTimeout("read timed out")
    sandbox = Mock()
    fake = fake_sandbox_class([failure, sandbox])
    monkeypatch.setattr(e2b, "Sandbox", fake)
    session = E2BExecutor(api_key="test-key", template="custom").open()
    try:
        assert session.sandbox is sandbox
        assert e2b_sdk.clock.sleeps == [1.0]
        assert len(fake.create_calls) == 2
        assert fake.create_calls[0]["idempotency_key"] == fake.create_calls[1]["idempotency_key"]
    finally:
        session.close()


def test_open_raises_timeout_when_window_expires_and_no_running_sandbox_exists(monkeypatch, e2b_sdk):
    e2b = e2b_sdk.module
    timeouts = [e2b.TimeoutException(f"timeout {index}") for index in range(10)]
    fake = fake_sandbox_class(timeouts)
    monkeypatch.setattr(e2b, "Sandbox", fake)
    with pytest.raises(ProgramLaunchError, match="timeout 6") as raised:
        E2BExecutor(api_key="test-key", template="custom").open()
    assert len(fake.create_calls) == 7 and len(fake.list_queries) == 1
    assert raised.value.__cause__ is timeouts[6]


def test_open_raises_create_error_when_timeout_is_followed_by_server_error_and_no_sandbox_exists(monkeypatch, e2b_sdk):
    e2b = e2b_sdk.module
    server_error = e2b.SandboxException("internal server error", status_code=500)
    fake = fake_sandbox_class([e2b.TimeoutException("timed out"), server_error])
    monkeypatch.setattr(e2b, "Sandbox", fake)
    with pytest.raises(ProgramLaunchError, match="internal server error") as raised:
        E2BExecutor(api_key="test-key", template="custom").open()
    assert isinstance(raised.value.__cause__, SandboxCreateError)
    assert raised.value.__cause__.status == 500
    assert raised.value.__cause__.__cause__ is server_error
    assert e2b_sdk.clock.sleeps == [1.0]
    assert len(fake.create_calls) == 2 and len(fake.list_queries) == 1


def test_open_propagates_budget_above_one_hour_to_relay_and_pump(monkeypatch, e2b_sdk):
    seen: list[float | None] = []

    class AnswerPump:
        def __init__(self, url, secret, destination, *, tunnel_headers, answer_seconds=None):
            seen.append(answer_seconds)

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr("reef.execution.sandbox.remote.TunnelPump", AnswerPump)
    sandbox = Mock(traffic_access_token=None)
    fake = fake_sandbox_class([sandbox])
    monkeypatch.setattr(e2b_sdk.module, "Sandbox", fake)
    session = E2BExecutor(api_key="test-key", template="custom", forward_ports=(9000,), timeout_s=7200.0).open()
    try:
        assert seen == [7200.0]
        relay_commands = [
            call.args[0] for call in sandbox.commands.run.call_args_list if "reef-relay.py --port" in call.args[0]
        ]
        assert len(relay_commands) == 1
        assert "--answer-seconds 7200.0" in relay_commands[0]
    finally:
        session.close()


def test_a_command_on_a_tree_has_the_time_of_a_tree():
    """The SDK allows a command 60 s unless it is told otherwise."""
    sandbox = Mock()
    session = E2BSession(sandbox)
    try:
        for as_root in (False, True):
            session.run("tar czf copy.tgz .", as_root=as_root)
            assert sandbox.commands.run.call_args.kwargs["timeout"] == TREE_COPY_S
    finally:
        session.close()
