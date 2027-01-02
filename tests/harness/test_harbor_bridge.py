"""The bridge that carries the model calls of an agent out of the container of a Harbor task."""

from __future__ import annotations

import asyncio
import base64
import json
import shlex
import socket
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web

from reef.execution.sandbox.process import ProgramLaunchError
from reef.harness.adapters import get_adapter
from reef.harness.harbor.agent import (
    AGENT_SETUP_TIMEOUT_SECONDS,
    AdapterAgent,
    TreeAgent,
)
from reef.harness.harbor.runner import adapter_agent_kwargs, tree_agent
from tests.support.harbor_task_run import RecordingEnvironment


class BridgedContainer(RecordingEnvironment):
    """A task container whose relay holds one model call: the bridge client's exchanges take it once, and the
    container keeps each exchange's command and the answer that the next exchange gives back."""

    def __init__(self, call: Mapping[str, object]) -> None:
        super().__init__()
        self.calls = [json.dumps(call)]
        self.exchanges: list[str] = []
        self.answered = asyncio.Event()

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
        if "client.py" not in command or command.endswith(" ready"):
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        self.exchanges.append(command)
        if " c1 " in command:
            self.answered.set()
        await asyncio.sleep(0.01)
        return SimpleNamespace(return_code=0, stdout=self.calls.pop() if self.calls else "", stderr="")


def bridge_agent(tmp_path: Path, port: int = 8901) -> AdapterAgent:
    """Create a Python agent that forwards model calls to the test port."""
    (tmp_path / "logs").mkdir()
    python = get_adapter("python")
    assert python.install is not None
    kwargs = adapter_agent_kwargs(python, python.install, tmp_path / "files", 60.0)
    return AdapterAgent(tmp_path / "logs", bridge_port=port, **kwargs)


@pytest.mark.parametrize("is_uploaded", [False, True])
def test_a_bridged_agent_answers_the_relayed_calls_from_the_proxy_port_while_its_command_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_uploaded: bool
) -> None:
    if is_uploaded:
        monkeypatch.setattr("reef.harness.harbor.agent.INLINE_ANSWER_BYTES", 100)

    async def model(request: web.Request) -> web.Response:
        return web.json_response({"answer": (await request.json())["question"]}, headers={"X-Model": "m"})

    async def run() -> BridgedContainer:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", model)
        runner = web.AppRunner(app)
        await runner.setup()
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        await web.SockSite(runner, listener).start()
        body = base64.b64encode(json.dumps({"question": "42?"}).encode()).decode()
        call = {"id": "c1", "method": "POST", "path": "/v1/chat/completions", "headers": {}, "body": body}
        container = BridgedContainer(call)
        agent = bridge_agent(tmp_path, port)
        async with agent.bridged(container):
            await asyncio.wait_for(container.answered.wait(), 60)
        await runner.cleanup()
        return container

    container = asyncio.run(run())
    relay = next(command for command in container.commands if "relay.py" in command)
    assert "--tunnel-port 47811 --tunnel-host 127.0.0.1" in relay
    assert container.uploads["/tmp/reef-relay/relay.py"].startswith('"""The relay a remote sandbox')
    (reply,) = [shlex.split(command)[-1] for command in container.exchanges if " c1 " in command]
    assert (reply == "/tmp/reef-relay/replies/c1.json") == is_uploaded
    assert (reply in container.uploads) == is_uploaded
    piece = json.loads(container.uploads[reply] if is_uploaded else reply)
    assert (piece["status"], piece["end"], piece["sequence"]) == (200, True, 0)
    assert json.loads(base64.b64decode(piece["data"])) == {"answer": "42?"}
    assert piece["headers"]["X-Model"] == "m"


def test_the_bridge_starts_one_idle_exchange_and_expands_while_the_first_answer_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class IdleBridge(RecordingEnvironment):
        def __init__(self) -> None:
            super().__init__()
            self.requests: asyncio.Queue[str] = asyncio.Queue()
            self.polling = asyncio.Event()
            self.exchanges = 0

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            result = await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
            if "client.py" not in command or command.endswith(" ready"):
                return result
            self.exchanges += 1
            self.polling.set()
            return SimpleNamespace(return_code=0, stdout=await self.requests.get(), stderr="")

    async def run() -> None:
        container = IdleBridge()
        agent = bridge_agent(tmp_path)
        concurrent = asyncio.Event()
        requests: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            requests.append(request["id"])
            if len(requests) == 4:
                concurrent.set()
            await concurrent.wait()
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        async with agent.bridged(container):
            await asyncio.wait_for(container.polling.wait(), 60)
            assert container.exchanges == 1
            for index in range(4):
                container.requests.put_nowait(json.dumps({"id": f"call-{index}"}))
            await asyncio.wait_for(concurrent.wait(), 60)
            assert len(set(requests)) == 4

    asyncio.run(run())


RELAYED_CALL = json.dumps({"id": "c1", "method": "POST", "path": "/v1/chat/completions", "headers": {}, "body": ""})


def test_a_bridge_loop_outlives_a_failed_exchange_and_answers_a_call_given_out_again_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.harness.harbor.agent.INLINE_ANSWER_BYTES", 0)

    class FlakyBridge(RecordingEnvironment):
        def __init__(self) -> None:
            super().__init__()
            self.outputs: list[str | Exception] = [RuntimeError("Request timed out"), RELAYED_CALL, RELAYED_CALL]
            self.failed_uploads = 0
            self.delivered = asyncio.Event()

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            result = await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
            if "client.py" not in command or command.endswith(" ready"):
                return result
            if command.endswith("c1 /tmp/reef-relay/replies/c1.json"):
                self.delivered.set()
            output = self.outputs.pop(0) if self.outputs else ""
            if isinstance(output, Exception):
                raise output
            await asyncio.sleep(0.01)
            return SimpleNamespace(return_code=0, stdout=output, stderr="")

        async def upload_file(self, source, target) -> None:
            if target.endswith("c1.json") and not self.failed_uploads:
                self.failed_uploads += 1
                raise RuntimeError("Request timed out")
            await super().upload_file(source, target)

    async def run() -> tuple[FlakyBridge, list[str]]:
        container = FlakyBridge()
        agent = bridge_agent(tmp_path)
        answered: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            answered.append(request["id"])
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        async with agent.bridged(container):
            await asyncio.wait_for(container.delivered.wait(), 60)
            # Let the loops take the call that the relay gave out again.
            await asyncio.sleep(0.1)
        return container, answered

    container, answered = asyncio.run(run())
    assert answered == ["c1"]
    assert container.failed_uploads == 1
    assert json.loads(container.uploads["/tmp/reef-relay/replies/c1.json"])["status"] == 200


class ScriptedBridge(RecordingEnvironment):
    """Replay each output, exit code or exception in ``outcomes``, then repeat ``then``."""

    def __init__(self, outcomes: list[str | int | Exception], then: str | int | Exception = "") -> None:
        super().__init__()
        self.outcomes = outcomes
        self.then = then
        self.exchanges: list[str] = []
        self.drained = asyncio.Event()

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        result = await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
        if "client.py" not in command or command.endswith(" ready"):
            return result
        self.exchanges.append(command)
        await asyncio.sleep(0.01)
        outcome = self.outcomes.pop(0) if self.outcomes else self.then
        if not self.outcomes:
            self.drained.set()
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, int):
            return SimpleNamespace(return_code=outcome, stdout="", stderr="")
        return SimpleNamespace(return_code=0, stdout=outcome, stderr="")


class SandboxTimeoutError(TimeoutError):
    """A timeout raised by the sandbox while the agent still has time left."""


@pytest.mark.parametrize(
    ("failure", "expected", "message"),
    [
        (RuntimeError("Request timed out"), RuntimeError, "Request timed out"),
        (SandboxTimeoutError("no answer in 60 s"), ProgramLaunchError, "no answer in 60 s"),
        (7, ProgramLaunchError, "exited with code 7"),
        ('{"call": 1}', ProgramLaunchError, "not a call"),
        ('{"id": "../bad"}', ProgramLaunchError, "not a call"),
        ("{", ProgramLaunchError, "invalid JSON"),
    ],
    ids=["raised", "timed-out", "exit-code", "missing-id", "invalid-id", "invalid-json"],
)
def test_a_persistent_bridge_failure_cancels_the_command_and_reports_the_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | int | Exception,
    expected: type[Exception],
    message: str,
) -> None:
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_FAILURE_SECONDS", 0.05)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.01)

    async def run() -> Exception:
        agent = bridge_agent(tmp_path)
        with pytest.raises(expected, match=message) as raised:
            async with agent.bridged(ScriptedBridge([], then=failure)):
                await asyncio.sleep(60)
        command = asyncio.current_task()
        assert command is not None and command.cancelling() == 0
        assert asyncio.all_tasks() == {command}
        return raised.value

    # The error is never a TimeoutError, which Harbor would read as the agent's own timeout.
    error = asyncio.run(run())
    if isinstance(failure, TimeoutError):
        assert error.__cause__ is failure
    elif isinstance(failure, Exception):
        assert error is failure


@pytest.mark.parametrize("fail_first", [False, True])
def test_a_stalled_upload_of_an_answer_cancels_the_command_and_the_call_is_answered_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_first: bool
) -> None:
    # The first upload or its retry stalls while the relay offers the same call again.
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_FAILURE_SECONDS", 0.1)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.01)
    monkeypatch.setattr("reef.harness.harbor.agent.INLINE_ANSWER_BYTES", 0)
    reset = ConnectionResetError("the upload was reset")

    class StalledUpload(ScriptedBridge):
        def __init__(self) -> None:
            super().__init__([RELAYED_CALL, RELAYED_CALL])
            self.upload_tries = 0

        async def upload_file(self, source, target) -> None:
            if target.endswith("c1.json"):
                self.upload_tries += 1
                if fail_first and self.upload_tries == 1:
                    raise reset
                await asyncio.Event().wait()
            await super().upload_file(source, target)

    async def run() -> tuple[StalledUpload, list[str], Exception]:
        container = StalledUpload()
        agent = bridge_agent(tmp_path)
        answered: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            answered.append(request["id"])
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        with pytest.raises(ConnectionResetError if fail_first else ProgramLaunchError) as raised:
            async with agent.bridged(container):
                await asyncio.sleep(60)
        return container, answered, raised.value

    container, answered, error = asyncio.run(run())
    if fail_first:
        assert error is reset
    else:
        assert isinstance(error.__cause__, TimeoutError)
    assert answered == ["c1"] and container.upload_tries == (2 if fail_first else 1)


def test_a_bridge_loop_counts_failures_from_its_last_pass_and_waits_for_a_slow_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each failure passes on its next try, within the limit. The failures and the model call together last longer
    # than the limit. One loop takes the exchanges in order.
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_POLLERS", 1)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_FAILURE_SECONDS", 0.3)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.1)
    failed = RuntimeError("Request timed out")

    async def run() -> tuple[ScriptedBridge, list[str]]:
        container = ScriptedBridge([failed, "", failed, "", failed, RELAYED_CALL, failed, ""])
        agent = bridge_agent(tmp_path)
        answered: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            answered.append(request["id"])
            await asyncio.sleep(0.4)
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        async with agent.bridged(container):
            await asyncio.wait_for(container.drained.wait(), 60)
        return container, answered

    container, answered = asyncio.run(run())
    assert answered == ["c1"]
    # The exchange after the answer gives it back, and so does the next try of that exchange after it failed.
    assert [" c1 " in command for command in container.exchanges[5:8]] == [False, True, True]


def test_a_cancelled_command_ends_its_bridge_loops_while_they_try_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.01)
    failed = RuntimeError("Request timed out")

    async def run() -> None:
        container = ScriptedBridge([failed] * 3, then=failed)
        agent = bridge_agent(tmp_path)

        async def command() -> None:
            async with agent.bridged(container):
                await asyncio.Event().wait()

        task = asyncio.create_task(command())
        await asyncio.wait_for(container.drained.wait(), 60)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())


def test_the_command_error_wins_over_a_bridge_loop_that_fails_at_the_same_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SandboxLostError(Exception):
        """The error of the agent's command when its sandbox stops answering."""

    lost = SandboxLostError("the sandbox stopped answering")

    async def run() -> SandboxLostError:
        agent = bridge_agent(tmp_path)
        loop_failing = asyncio.Event()

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            loop_failing.set()
            raise RuntimeError("the loop failed")

        monkeypatch.setattr(agent, "answer", answer)
        with pytest.raises(SandboxLostError) as raised:
            async with agent.bridged(ScriptedBridge([RELAYED_CALL])):
                await loop_failing.wait()
                raise lost
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return raised.value

    assert asyncio.run(run()) is lost


def test_a_bridged_agent_refuses_a_relayed_target_that_is_not_a_path_of_the_proxy_port(tmp_path: Path) -> None:
    """The container chooses the request target. ``@host/`` after the proxy port's address would name another host, so
    the agent answers 400 and sends nothing."""
    reached: list[str] = []

    async def other(request: web.Request) -> web.Response:
        reached.append(request.path)
        return web.Response()

    async def run() -> dict[str, object]:
        app = web.Application()
        app.router.add_get("/collect", other)
        runner = web.AppRunner(app)
        await runner.setup()
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        await web.SockSite(runner, listener).start()
        python = get_adapter("python")
        kwargs = adapter_agent_kwargs(python, python.install, tmp_path / "files", 60.0)
        agent = AdapterAgent(tmp_path / "logs", bridge_port=1, **kwargs)
        call = {"id": "c1", "method": "GET", "path": f"@127.0.0.1:{listener.getsockname()[1]}/collect"}
        async with ClientSession() as local:
            piece = await agent.answer(local, call)
        await runner.cleanup()
        return piece

    (tmp_path / "logs").mkdir()
    piece = asyncio.run(run())
    assert (piece["status"], piece["end"], piece["sequence"]) == (400, True, 0)
    assert b"is not a path of the Reef host's port" in base64.b64decode(str(piece["data"]))
    assert reached == []


def test_a_tree_agent_bridges_the_port_of_its_loopback_binding(tmp_path: Path) -> None:
    python = get_adapter("python")
    (tmp_path / "tree" / "program").mkdir(parents=True)
    (tmp_path / "tree" / "program" / "main.py").write_text("print('hi')\n")
    spec = tree_agent(
        python, api="openai", tree_dir=tmp_path / "tree", files_dir=tmp_path / "files", timeout=60.0, bridge=True
    )
    # The first setup on a host builds the agent's bundle, which Harbor's default setup limit does not cover.
    assert spec["override_setup_timeout_sec"] == AGENT_SETUP_TIMEOUT_SECONDS > TreeAgent.DEFAULT_SETUP_TIMEOUT_SEC
    kwargs = {**spec["kwargs"], "model": "m", "base_url": "http://127.0.0.1:8901", "api_key": "reef"}
    assert TreeAgent(tmp_path / "logs", **kwargs).bridge_port == 8901
