#!/usr/bin/env python3
"""Start, check, call and stop one throwaway Reef for a verification run.

Every command names the instance by its directory, which holds the data, the logs, ``instance.json`` with the
process IDs that this script started, and ``exchanges/``. The provider is the repository's stub, which answers ``READY``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import psutil

from tests.support.openai_stub import StubOpenAI

READY_SECONDS = 90
# The instance is on this machine, so a proxy of the environment never gets its requests.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def checkout() -> str:
    """The commit of this repository, with a digest of the edits and the new files when there are any."""

    def git(*arguments: str) -> bytes:
        return subprocess.run(["git", "-C", str(ROOT), *arguments], check=True, capture_output=True).stdout

    commit, edits = git("rev-parse", "HEAD").decode().strip(), git("diff", "HEAD")
    for name in filter(None, git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0")):
        path = ROOT / os.fsdecode(name)
        edits += name + b"\0" + (hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b"")
    return f"{commit}+{hashlib.sha256(edits).hexdigest()[:12]}" if edits else commit


def read_instance(directory: Path) -> dict:
    path = directory / "instance.json"
    if not path.is_file():
        raise SystemExit(f"{directory} holds no instance: run start")
    return json.loads(path.read_text())


def running(process: dict) -> psutil.Process | None:
    """The process that this script started, or None when it ended and the ID can belong to another program."""
    try:
        found = psutil.Process(process["pid"])
        alive = found.create_time() == process["created"] and found.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return None
    return found if alive else None


def call(instance: dict, method: str, path: str, body: str | None = None, headers: dict | None = None) -> dict:
    """The request without its token, and the answer. Without a whole answer the status is None and the body says why."""
    shown = {"content-type": "application/json"} if body is not None else {}
    shown.update(headers or {})
    sent = {"authorization": f"Bearer {instance['token']}", **shown}
    request = urllib.request.Request(
        instance["url"] + path, None if body is None else body.encode(), sent, method=method
    )
    try:
        try:
            response = DIRECT.open(request, timeout=60)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            status, answer, text = response.status, dict(response.headers), response.read()
    except (OSError, http.client.HTTPException) as error:
        status, answer, text = None, {}, repr(error).encode()
    return {
        "request": {"method": method, "path": path, "headers": shown, "body": body},
        "status": status,
        "headers": answer,
        "body": text.decode(errors="replace"),
    }


def spawn(directory: Path, name: str, arguments: list[str], env: dict[str, str]) -> dict:
    with (directory / f"{name}.log").open("a") as log:
        process = subprocess.Popen(
            arguments, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    return {"pid": process.pid, "created": psutil.Process(process.pid).create_time()}


def wait_for(instance: dict, name: str, ready: object) -> object:
    deadline = time.monotonic() + READY_SECONDS
    while time.monotonic() < deadline:
        value = ready()
        if value:
            return value
        if running(instance[name]) is None:
            break
        time.sleep(0.2)
    raise SystemExit(f"{name} did not become ready; read {instance['directory']}/{name}.log")


def start(arguments: argparse.Namespace) -> int:
    """Start the stub and Reef. A stopped directory starts again on its data, which is how to check a restart.

    A failed start leaves no process behind.
    """
    directory = arguments.directory.resolve()
    record = directory / "instance.json"
    if record.exists():
        instance = read_instance(directory)
        if any(running(instance[name]) for name in ("stub", "reef") if name in instance):
            raise SystemExit(f"{directory} already runs: stop it, or use another directory")
    elif directory.exists() and any(directory.iterdir()):
        raise SystemExit(f"{directory} is not empty and holds no instance")
    (directory / "exchanges").mkdir(parents=True, exist_ok=True)
    # Git then ignores an instance inside the checkout, so its files do not count as edits.
    (directory / ".gitignore").write_text("*\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith("REEF_")}
    env |= {"PYTHONPATH": str(ROOT), "HOME": str(directory), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    address = directory / "stub.url"
    address.unlink(missing_ok=True)
    instance = {"directory": str(directory), "checkout": checkout(), "token": secrets.token_hex(16)}

    def save() -> None:
        record.touch(mode=0o600)
        record.write_text(json.dumps(instance, indent=2))

    healthy = False
    try:
        instance["stub"] = spawn(
            directory, "stub", [sys.executable, str(Path(__file__).resolve()), "stub", str(directory)], env
        )
        save()
        upstream = wait_for(instance, "stub", lambda: address.exists() and address.read_text())
        env |= {"REEF_TOKEN": instance["token"], "REEF_UPSTREAM_API_KEY": "stub-key"}
        serve = ["serve", "--inference.upstream-url", str(upstream), "--reef.host", "127.0.0.1", "--reef.port", "0"]
        log = directory / "reef.log"
        offset = log.stat().st_size if log.exists() else 0
        instance["reef"] = spawn(directory, "reef", [sys.executable, "-m", "reef.cli", *serve, *arguments.serve], env)
        save()
        instance["url"] = wait_for(instance, "reef", lambda: server_url(log, offset))
        save()
        healthy = doctor(arguments) == 0
    finally:
        if not healthy and record.exists():
            stop(arguments)
    return 0 if healthy else 1


def server_url(log: Path, offset: int) -> str | None:
    """The address in the line that Reef writes when it is ready, after byte ``offset`` of its log."""
    found = re.search(r"\[reef\] reef: ready at (http://\S+)", log.read_bytes()[offset:].decode(errors="replace"))
    return None if found is None else found[1]


def doctor(arguments: argparse.Namespace) -> int:
    """Say whether the instance is worth driving. It changes nothing."""
    instance = read_instance(arguments.directory.resolve())
    reef = running(instance["reef"]) if "reef" in instance else None
    checks = {"the stub runs": running(instance["stub"]) is not None, "Reef runs": reef is not None}
    checks["it runs this checkout"] = instance["checkout"] == checkout()
    if reef is not None and "url" in instance:
        port = int(instance["url"].rsplit(":", 1)[1])
        family = [reef, *reef.children(recursive=True)]
        checks["its own process holds the port"] = any(
            connection.laddr.port == port and connection.status == psutil.CONN_LISTEN
            for process in family
            for connection in process.net_connections("tcp")
        )
        checks["the token opens /reef/status"] = call(instance, "GET", "/reef/status")["status"] == 200
    for name, passed in checks.items():
        print(f"{'ok  ' if passed else 'FAIL'} {name}")
    print(f"url {instance.get('url')}  commit {instance['checkout']}")
    return 0 if len(checks) == 5 and all(checks.values()) else 1


def request(arguments: argparse.Namespace) -> int:
    """Send one request, print the status and the body, and keep the exchange in ``exchanges/NAME.json``."""
    instance = read_instance(arguments.directory.resolve())
    path = arguments.directory / "exchanges" / f"{arguments.name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: give this request another name")
    headers = {name.lower(): value for name, value in (line.split(": ", 1) for line in arguments.header)}
    deadline = time.monotonic() + (READY_SECONDS if arguments.method == "GET" and arguments.contains else 0)
    while True:
        exchange = call(instance, arguments.method, arguments.path, arguments.body, headers)
        passed = exchange["status"] == arguments.expect and all(
            text in exchange["body"] for text in arguments.contains
        )
        if passed or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    path.write_text(json.dumps({"passed": passed, "checkout": instance["checkout"], **exchange}, indent=2))
    receipt = {name.lower(): value for name, value in exchange["headers"].items()}.get("x-reef-agent-record-id")
    output = sys.stdout if passed else sys.stderr
    print(
        f"{'ok  ' if passed else 'FAIL'} HTTP {exchange['status']}" + (f" receipt {receipt}" if receipt else ""),
        file=output,
    )
    print(exchange["body"], file=output)
    return 0 if passed else 1


def stop(arguments: argparse.Namespace) -> int:
    """Stop the processes that ``start`` recorded, and keep the directory. Fail when Reef did not stop by itself."""
    instance = read_instance(arguments.directory.resolve())
    clean = True
    for name in ("reef", "stub"):
        process = running(instance[name]) if name in instance else None
        if process is None:
            continue
        family = process.children(recursive=True)
        process.send_signal(signal.SIGTERM)
        _, alive = psutil.wait_procs([process, *family], timeout=30)
        for left in alive:
            clean = False
            print(f"killed {name} process {left.pid}, which ignored SIGTERM for 30 s")
            left.kill()
    print(f"stopped; exchanges: {arguments.directory.resolve() / 'exchanges'}")
    return 0 if clean else 1


def stub(arguments: argparse.Namespace) -> int:
    """The provider process that ``start`` runs. It lists the calls that it got in ``provider-calls.jsonl``."""
    with StubOpenAI() as server, (arguments.directory / "provider-calls.jsonl").open("a") as calls:
        signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
        address = arguments.directory / "stub.url.new"
        address.write_text(f"http://127.0.0.1:{server.server_port}")
        address.rename(arguments.directory / "stub.url")
        server.timeout = 0.1
        while True:
            server.handle_request()
            while server.requests:
                path, _, body = server.requests.pop(0)
                calls.write(json.dumps({"path": path, "body": json.loads(body)}) + "\n")
                calls.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(required=True)
    for function in (start, doctor, request, stop, stub):
        summary = (function.__doc__ or "").split("\n")[0]
        command = commands.add_parser(function.__name__, help=summary)
        command.set_defaults(function=function)
        command.add_argument("directory", type=Path)
        if function is start:
            command.add_argument("serve", nargs="*", help="more options of reef serve, after --")
        if function is request:
            command.add_argument("name", help="the exchange file's name; a used name is refused")
            command.add_argument("method")
            command.add_argument("path")
            command.add_argument("body", nargs="?")
            command.add_argument("-H", "--header", action="append", default=[], metavar="'name: value'")
            command.add_argument("--expect", type=int, default=200, metavar="STATUS")
            command.add_argument(
                "--contains", action="append", default=[], metavar="TEXT", help="a GET repeats until the body has it"
            )
    arguments = parser.parse_args()
    return arguments.function(arguments)


if __name__ == "__main__":
    sys.exit(main())
