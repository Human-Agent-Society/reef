"""Fake models, tool runs and checks for tests of the native harness."""

from __future__ import annotations

import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from tests.support.harness_render import native_json

from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.process import SandboxUnavailableError
from reef.harness.runners.native.loader import ToolRunner


class ConstantToolRun(ToolRunner):
    def __init__(self, result: str = "") -> None:
        self.result = result

    def __call__(self, args, workdir):
        return self.result


PROBE = """\
import errno
import json
import os
import socket
import subprocess


def run(args, workdir):
    print("noise on stdout must not reach the reply")
    seen = {}
    try:
        with open(os.path.join(workdir, "probe.txt"), "w") as handle:
            handle.write("x")
        seen["write"] = "ok"
    except OSError as exc:
        seen["write"] = errno.errorcode.get(exc.errno, str(exc))
    try:
        subprocess.run(["sh", "-c", "true"], check=True)
        seen["exec"] = "ok"
    except (OSError, subprocess.CalledProcessError) as exc:
        seen["exec"] = type(exc).__name__
    # bwrap brings loopback up in an empty namespace, so the interfaces, not a connect, tell the namespaces apart.
    names = sorted(name for _, name in socket.if_nameindex())
    seen["network"] = "ok" if names != ["lo"] else "lo only"
    if args.get("raise"):
        raise RuntimeError("kaboom")
    return json.dumps(seen, sort_keys=True)
"""


def require_nested_jail() -> None:
    """Require nested jails in sandbox CI; allow local runs to skip unsupported hosts."""
    if shutil.which("bwrap") is None:
        reason = "bubblewrap (bwrap) is not on PATH"
    else:
        try:
            BwrapExecutor().preflight()
            return
        except SandboxUnavailableError as exc:
            reason = str(exc)
    if os.environ.get("REEF_REQUIRE_SANDBOX") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def model_completion(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"id": "fake", "object": "chat.completion", "choices": [{"index": 0, "message": message}]}


def tool_call_completion(name, arguments, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class FakeModel(ThreadingHTTPServer):
    """Answers /v1/chat/completions by conversation state, so every run gets the same script."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeModelHandler)
        self.requests: list[dict] = []
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()
        self.server_close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def status(self, body: dict) -> int:
        return 200

    def script(self, body: dict) -> dict:
        tool_results = [m for m in body["messages"] if m.get("role") == "tool"]
        if not tool_results:
            return model_completion(
                tool_calls=[tool_call_completion("write_file", {"path": "notes.txt", "content": "hello"}, "c1")]
            )
        if len(tool_results) == 1:
            return model_completion(tool_calls=[tool_call_completion("read_file", {"path": "notes.txt"}, "c2")])
        return model_completion(content=f"The file says: {tool_results[-1]['content']}")


class FakeModelHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        self.server.requests.append(body)  # type: ignore[attr-defined]
        payload = json.dumps(self.server.script(body)).encode()  # type: ignore[attr-defined]
        self.send_response(self.server.status(body))  # type: ignore[attr-defined]
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        return None


CHECKER_AGENT = {
    "name": "checker",
    "prompt": "You are the checker. Verify the claim you are given and answer in one line.",
    "tools": ["read_file"],
    "skills": [],
    "max_steps": 2,
}


CHECKER = native_json("agents", CHECKER_AGENT)
