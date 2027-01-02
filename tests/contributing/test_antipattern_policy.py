import ast
from pathlib import Path

from tests.support.check_scripts import check_script

policy = check_script("check_antipatterns")


def test_antipattern_policy_flags_unsafe_extractall_and_async_time_sleep() -> None:
    findings = policy.inspect_source(
        """
import asyncio
import time

tar.extractall(path)
tar.extractall(path, filter="fully_trusted")
tar.extractall(path, filter=None)
tar.extractall(path, filter="data")
tar.extractall(path, **opts)
tar.extractall(path, **{"filter": "fully_trusted"})
tar.extractall(path, **{"filter": "data"})
tar.extractall(path, **{})
tar.extractall(path, **{"other": 1})
tar.extractall(path, **{"filter": "data", **{"filter": None}})
tar.extractall(path, **{"filter": None, **{"filter": "data"}})
tar.extractall(path, **{"filter": None}, **opts)

async def handle():
    time.sleep(1)
    asyncio.run(helper())
    def helper(x=time.sleep(1)):
        time.sleep(1)
        asyncio.run(other())
    async def inner():
        time.sleep(1)
    class Result:
        value = asyncio.run(fetch())
        def method(self):
            asyncio.run(other())
""",
        "reef/example.py",
    )
    # A class suite runs on the event loop at once; a method body runs when it is called.
    assert [finding.line for finding in findings] == [5, 6, 7, 10, 12, 13, 14, 16, 19, 20, 21, 25, 27]


def test_antipattern_policy_refuses_raw_shields_and_suppressed_cancels() -> None:
    source = """
await asyncio.shield(work())
await shield(task)
with contextlib.suppress(asyncio.CancelledError):
    await task
with suppress(OSError, CancelledError):
    await task
with suppress(OSError):
    await task
await run_to_end(work())
"""
    assert [finding.line for finding in policy.inspect_source(source, "reef/example.py")] == [2, 3, 4, 6]
    assert [finding.line for finding in policy.inspect_source(source, policy.CANCELLATION_MODULE)] == [4, 6]


def test_antipattern_policy_refuses_servers_with_a_short_connection_queue() -> None:
    source = """
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.server import HTTPServer
from http.server import BaseHTTPRequestHandler
http.server.ThreadingHTTPServer(address, http.server.BaseHTTPRequestHandler)
server.HTTPServer(address, Handler)
"""
    assert [finding.line for finding in policy.inspect_source(source, "reef/example.py")] == [2, 3, 5, 6]
    assert policy.inspect_source(source, policy.CALL_SERVER_MODULE) == []


def test_ruff_version_matches_pre_commit_and_pyproject() -> None:
    import re
    import tomllib

    root = Path(__file__).parents[2]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    dev = pyproject["project"]["optional-dependencies"]["dev"]
    ruff_pin = next(item for item in dev if item.startswith("ruff=="))
    expected_version = ruff_pin.removeprefix("ruff==")
    pre_commit = (root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    match = re.search(r"astral-sh/ruff-pre-commit\s+rev:\s*v([^\s]+)", pre_commit)
    assert match is not None
    assert match.group(1) == expected_version


def test_each_served_app_cancels_the_handler_of_a_client_that_disconnects() -> None:
    root = Path(__file__).parents[2] / "reef"
    for path, starts in (("deploy/orchestrator.py", 4), ("inference/remote/__main__.py", 2)):
        calls = [
            node
            for node in ast.walk(ast.parse((root / path).read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run_app"
        ]
        assert len(calls) == starts, path
        for call in calls:
            flags = [ast.unparse(option.value) for option in call.keywords if option.arg == "handler_cancellation"]
            assert flags == ["True"], f"{path}:{call.lineno}"


def test_antipattern_policy_refuses_unicode_line_splits_of_json_and_event_streams() -> None:
    source = """
rows = [json.loads(line) for line in text.splitlines() if line]
for line in path.read_text().splitlines():
    rows.append(json.loads(line))
lines = frame.decode().splitlines()
rows = [json.loads(line) for line in path.read_bytes().splitlines()]
rows = [json.loads(line) for line in text.split("\\n")]
names = [line.strip() for line in output.splitlines()]
for name in names.splitlines():
    rows.append(json.loads(metadata))
rows = [json.loads(s=line) for line in text.splitlines()]
"""
    assert [finding.line for finding in policy.inspect_source(source, "reef/example.py")] == [2, 3, 5, 11]
