"""Exercise the examples' local model call adapters in memory."""

import asyncio
import importlib
import importlib.util
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.support.example_entrypoints import install_harbor_protocol, load_harness

pytestmark = pytest.mark.unit


class ParsedRequest:
    def parse_request(self):
        return True


def stream_agent(patch):
    install_harbor_protocol(patch)
    # Keep the stub Harbor parent class out of the import used by other suites.
    source = Path(__file__).resolve().parents[2] / "recipes/openclawrl/examples/openclawrl/harness/agent.py"
    spec = importlib.util.spec_from_file_location("_openclawrl_stream_agent", source)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Fixes: bdc05d6b6, 4e4a0e14c
@pytest.mark.parametrize("example", ["ceobench", "openclawrl"])
@settings(max_examples=18, deadline=None)
@given(
    scenario=st.from_regex(r"trial-[a-z]{1,8}", fullmatch=True),
    method=st.sampled_from(("GET", "POST")),
    route=st.sampled_from(("/v1/chat/completions", "/v1/models")),
    signed_in=st.booleans(),
)
def test_examples_only_relay_a_trial_chat_post_to_its_own_scenario(example, scenario, method, route, signed_in):
    with pytest.MonkeyPatch.context() as patch:
        if example == "ceobench":
            load_harness(patch, "ceobench")
            module = importlib.import_module("_reef_ceobench_example_harness.harbor_agent")
        else:
            module = stream_agent(patch)
        build = Mock(return_value=ParsedRequest)
        patch.setattr(module, "build_handler", build)
        patch.setattr(
            module, "ThreadingHTTPServer", lambda addr, cls: SimpleNamespace(handler=cls, serve_forever=lambda: None)
        )
        patch.setattr(module, "threading", Mock())
        if example == "ceobench":
            trial = SimpleNamespace(service_url="http://local", scenario=scenario, token="fixture-client")
            server = module.HarborAgent.start_proxy(trial, "fixture-trial")
        else:
            issue = Mock(return_value=SimpleNamespace(returncode=0, stdout="fixture-client"))
            patch.setattr(module, "subprocess", SimpleNamespace(run=issue))
            trial = SimpleNamespace(_reef_url="http://local")
            server = module.HermesStreamAgent._start_shim(trial, scenario, "chat", "fixture-trial")
            assert issue.call_args.args[0][-2:] == ["--", scenario]
        headers = build.call_args.args[0].override_headers
        assert headers["x-reef-scenario"] == scenario
        assert headers["authorization"] == "Bearer fixture-client"
        request = server.handler()
        request.command = method
        request.requestline = f"{method} {route} HTTP/1.1"
        request.headers = Message()
        request.send_error = Mock()
        if signed_in:
            request.headers["Authorization"] = "Bearer fixture-trial"
        chat = method == "POST" and route == "/v1/chat/completions"
        assert request.parse_request() == (chat and signed_in)
        if not chat or not signed_in:
            request.send_error.assert_called_once_with(401 if chat else 404)


# Fixes: 8e8782957
@settings(max_examples=15, deadline=None)
@given(st.integers(1, 65535), st.integers(1, 65535))
def test_stream_commands_keep_the_host_user_and_group(uid, gid):
    with pytest.MonkeyPatch.context() as patch:
        module = stream_agent(patch)
        patch.setattr(module.BaseAgent, "__init__", lambda self, **kwargs: None)
        patch.setattr(module, "os", SimpleNamespace(getuid=lambda: uid, getgid=lambda: gid))
        agent = module.HermesStreamAgent(reef_url="http://local", prm_url="http://local", model="m")
        environment = SimpleNamespace(exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="done")))
        assert asyncio.run(agent._exec(environment, "echo done")) == "done"
        environment.exec.assert_awaited_once_with("echo done", user=f"{uid}:{gid}")
