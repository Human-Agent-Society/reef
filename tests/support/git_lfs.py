import json
import os
import subprocess
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


@pytest.fixture
def fake_git_lfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "bin" / "git-lfs"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{executable.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)


class GitLFSServer:
    """A Git and Git LFS server over HTTP on this host, for a repository that is not local.

    Values: ``url`` names the repository ``repository``, and ``objects`` holds the bytes of each LFS object by its ID.
    ``uploaded`` and ``downloaded`` list the IDs of the objects whose bytes a client sent and got, in order.
    ``ranges`` says how it answers a request for a byte range: "ignored" gives the whole object, "right" the range, and
    "spoiled" a range with other bytes. ``range_requests`` counts the last two.
    ``git http-backend`` serves Git, and the server itself the batch API of Git LFS.
    """

    def __init__(self, directory: Path) -> None:
        self.repository = directory / "repository.git"
        subprocess.run(["git", "init", "-q", "--bare", str(self.repository)], check=True)
        subprocess.run(["git", "-C", str(self.repository), "config", "http.receivepack", "true"], check=True)
        self.objects: dict[str, bytes] = {}
        self.uploaded: list[str] = []
        self.downloaded: list[str] = []
        self.ranges = "ignored"
        self.range_requests = 0
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def body(self) -> bytes:
                if self.headers.get("Transfer-Encoding", "").lower() != "chunked":
                    return self.rfile.read(int(self.headers.get("Content-Length") or 0))
                chunks = []
                while size := int(self.rfile.readline(), 16):
                    chunks.append(self.rfile.read(size))
                    self.rfile.readline()
                self.rfile.readline()
                return b"".join(chunks)

            def answer(self, status: int, data: bytes, headers: dict[str, str]) -> None:
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(data))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self.answer_request()

            def do_PUT(self) -> None:
                self.answer_request()

            def do_POST(self) -> None:
                self.answer_request()

            def answer_request(self) -> None:
                path, _, query = self.path.partition("?")
                data = self.body()
                if path.startswith("/objects/"):
                    self.answer_object(path.rsplit("/", 1)[1], data)
                elif path.endswith("/info/lfs/objects/batch"):
                    self.answer_batch(json.loads(data))
                elif "/info/lfs/" in path:
                    self.answer(404, b"{}", {"Content-Type": "application/vnd.git-lfs+json"})
                else:
                    self.answer_git(path, query, data)

            def answer_object(self, object_id: str, data: bytes) -> None:
                if self.command == "PUT":
                    server.objects[object_id] = data
                    server.uploaded.append(object_id)
                    self.answer(200, b"", {})
                elif server.ranges != "ignored" and "Range" in self.headers:
                    server.range_requests += 1
                    held = server.objects[object_id]
                    first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
                    part = held[first : last + 1]
                    named = {"Content-Range": f"bytes {first}-{last}/{len(held)}"}
                    self.answer(206, bytes(len(part)) if server.ranges == "spoiled" else part, named)
                else:
                    server.downloaded.append(object_id)
                    self.answer(200, server.objects[object_id], {"Content-Type": "application/octet-stream"})

            def answer_batch(self, request: dict) -> None:
                answers = []
                for wanted in request["objects"]:
                    link = {"href": f"http://127.0.0.1:{server.http.server_port}/objects/{wanted['oid']}"}
                    held = wanted["oid"] in server.objects
                    named = {"oid": wanted["oid"], "size": wanted["size"], "authenticated": True}
                    if request["operation"] == "upload":
                        answers.append(named if held else {**named, "actions": {"upload": link}})
                    elif held:
                        answers.append({**named, "actions": {"download": link}})
                    else:
                        answers.append({**named, "error": {"code": 404, "message": "no such object"}})
                content = json.dumps({"transfer": "basic", "objects": answers}).encode()
                self.answer(200, content, {"Content-Type": "application/vnd.git-lfs+json"})

            def answer_git(self, path: str, query: str, data: bytes) -> None:
                environment = {
                    **os.environ,
                    "GIT_PROJECT_ROOT": str(directory),
                    "GIT_HTTP_EXPORT_ALL": "1",
                    "PATH_INFO": path,
                    "QUERY_STRING": query,
                    "REQUEST_METHOD": self.command,
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    "CONTENT_LENGTH": str(len(data)),
                    "GIT_PROTOCOL": self.headers.get("Git-Protocol", ""),
                    "HTTP_CONTENT_ENCODING": self.headers.get("Content-Encoding", ""),
                }
                output = subprocess.run(
                    ["git", "http-backend"], input=data, capture_output=True, env=environment, check=True
                ).stdout
                head, _, content = output.partition(b"\r\n\r\n")
                headers = dict(line.split(": ", 1) for line in head.decode().split("\r\n"))
                self.answer(int(headers.pop("Status", "200").split()[0]), content, headers)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}/repository.git"
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()


@pytest.fixture
def git_lfs_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GitLFSServer]:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    directory = tmp_path / "server"
    directory.mkdir()
    server = GitLFSServer(directory)
    yield server
    server.close()
