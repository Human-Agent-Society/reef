"""A fake Reef service and helpers that run turns of the native harness against it."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from tests.support.harness_render import native_json, native_tool

from reef.harness.adapters import get_adapter
from reef.harness.runners.native import serve, serve_types
from reef.harness.runners.native.serve import Server
from reef.harness.runners.native.serve_types import HARNESS_SNAPSHOT_FILE
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

SCENARIO = "serve-demo"


NATIVE = get_adapter("native")


def tool_files(name: str, body: str = "    return 'ok'") -> dict[str, str]:
    """The file of a tool that takes no arguments and runs ``body``."""
    return native_tool(
        name,
        f"def run(args, workdir):\n{body}\n",
        description=f"the {name} tool",
        parameters={"type": "object", "properties": {}},
    )


def main_graph(stages: dict[str, Any], edges: list[dict[str, str]], start: str = "think") -> dict[str, str]:
    return native_json("graphs", {"name": "main", "start": start, "max_steps": 8, "stages": stages, "edges": edges})


SEED_STAGES: dict[str, Any] = {
    "think": {"kind": "model"},
    "act": {"kind": "tools"},
    "done": {"kind": "end", "reason": "completed"},
}


SEED_EDGES = [
    {"from": "think", "when": "tool_calls", "to": "act"},
    {"from": "think", "when": "text", "to": "done"},
    {"from": "act", "when": "done", "to": "think"},
]


def model_reply(content: str | None = None, tool_calls: list[dict] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def tool_call(name: str, arguments: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


@dataclass(frozen=True)
class HeadMove:
    """What the next model call does: publish ``tree`` as the new head of ``r1``, and have ``server`` poll for it."""

    artifact_id: str
    tree: Mapping[str, str]
    server: Any

    def apply(self, reef: FakeReef) -> None:
        reef.head_move = None
        reef.publish(self.artifact_id, dict(self.tree), parent="r1")
        self.server._watch.poll_once()


class FakeReef(ThreadingHTTPServer):
    """The model, the snapshot catalog, and one source tree per snapshot."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeReefHandler)
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.head = ""
        self.replies: list[dict[str, Any]] = []
        self.head_move: HeadMove | None = None
        self.requests: list[dict[str, Any]] = []
        self.fail_artifacts = False
        self.delay_s = 0.0
        self.hang_manifest_s = 0.0  # the next manifest read sleeps this long once, as behind a step's lock
        self.polls = 0
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def publish(
        self, artifact_id: str, files: Mapping[str, str], parent: str | None = None, **evaluation_metrics: Any
    ) -> None:
        self.snapshots[artifact_id] = {
            "artifact_id": artifact_id,
            "parent_artifact_id": parent,
            "operation": "training",
            "files": dict(files),
            "metrics": {"wins": 1, **evaluation_metrics},
        }
        self.order.append(artifact_id)
        self.head = artifact_id

    def close(self) -> None:
        self.shutdown()
        self.server_close()


class FakeReefHandler(BaseHTTPRequestHandler):
    def _json(self, status: int, payload: Any, **headers: str) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        reef: FakeReef = self.server  # type: ignore[assignment]
        split = urlsplit(self.path)
        if split.path == "/reef/harness/artifacts":
            reef.polls += 1
            if reef.fail_artifacts:
                self._json(500, {"error": {"message": "catalog down"}})
                return
            rows = [{k: v for k, v in reef.snapshots[rid].items() if k != "files"} for rid in reef.order]
            for row in rows:
                # Every snapshot here was published to serve, so each one was activated when it was made.
                row["active"] = row["artifact_id"] == reef.head
                row["activated"] = True
            self._json(200, {"scenario": SCENARIO, "artifacts": rows})
        elif split.path == "/reef/harness":
            if reef.hang_manifest_s:
                hang, reef.hang_manifest_s = reef.hang_manifest_s, 0.0
                time.sleep(hang)
            query = parse_qs(split.query)
            artifact_id = query.get("artifact_id", [reef.head])[0]
            row = reef.snapshots.get(artifact_id)
            if row is None:
                self._json(404, {"error": {"message": f"unknown snapshot {artifact_id}"}})
                return
            manifest = {k: v for k, v in row.items() if k not in ("metrics", "operation")}
            if query.get("form", ["rendered"])[0] != "source":
                # As Reef serves it: the snapshot rendered for the adapter; the serve process asks for the source.
                manifest["files"] = render_tree(HarnessTree(row["files"]), NATIVE)
            manifest["evaluation"] = row["metrics"]
            self._json(200, manifest, x_reef_artifact_id=artifact_id)
        else:
            self._json(404, {"error": {"message": "no route"}})

    def do_POST(self) -> None:
        reef: FakeReef = self.server  # type: ignore[assignment]
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path.startswith("/v1/chat/completions"):
            reef.requests.append({"headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            if reef.delay_s:
                time.sleep(reef.delay_s)
            message = reef.replies.pop(0) if reef.replies else model_reply("done")
            if reef.head_move is not None:
                reef.head_move.apply(reef)
            self._json(
                200,
                {
                    "choices": [
                        {"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}
                    ]
                },
                x_reef_agent_record_id=f"r-{len(reef.requests)}",
            )
        else:
            self._json(404, {"error": {"message": "no route"}})

    def log_message(self, *args: Any) -> None:
        pass


def pulled_tree(tmp_path: Path, reef: FakeReef, artifact_id: str) -> Path:
    """The pulled tree: the model binding at the fake reef and the snapshot file naming ``artifact_id``.

    No source tree is stored yet, so the process fetches the snapshot's source tree at boot.
    """
    dest = tmp_path / "reef-harness"
    (dest / "native").mkdir(parents=True)
    (dest / "native" / "models.json").write_text(
        json.dumps({"api": "openai", "base_url": reef.base_url, "api_key": "tok", "model": "fake"}) + "\n",
        encoding="utf-8",
    )
    (dest / HARNESS_SNAPSHOT_FILE).write_text(json.dumps({"artifact_id": artifact_id}) + "\n", encoding="utf-8")
    return dest


@contextlib.contextmanager
def running(dest: Path, **options: Any) -> Iterator[Server]:
    server = Server(dest, scenario=SCENARIO, poll_interval_s=options.pop("poll_interval_s", 60.0), **options)
    server.start()
    try:
        yield server
    finally:
        server.stop()


def logged_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def typed(events: list[dict[str, Any]], type_: str) -> list[dict[str, Any]]:
    return [event["data"] for event in events if event["type"] == type_]


class Lines(serve_types.EventSink):
    def __init__(self) -> None:
        self.lines: list[str] = []

    def send(self, line: str) -> None:
        self.lines.append(line)


def run_turn(
    server: Server, prompt: str, session: str | None = None, workdir: Path | None = None
) -> tuple[dict, list[dict]]:
    """One turn over the socket: the result and the events that streamed on the way."""
    sink = Lines()
    payload = {"turn": {"prompt": prompt, "session": session, "workdir": str(workdir or server.dest)}}
    reply = serve.request(server.socket_path, payload, sink)
    assert reply["type"] == "turn/result", reply
    return reply["data"], [json.loads(line) for line in sink.lines]


def session_file(server: Server, session: str) -> Path:
    return server.sessions_dir / session / "session.jsonl"
