"""A stand-in for the Reef service that a task rollout runner talks to."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class StandInReef:
    """A Reef server that answers inference with a receipt and keeps every report it gets.

    Chat Completions replies ``reply``; Responses replies it one ``output_text`` part per character, after a
    reasoning item. With ``chat_stream``, Chat Completions instead answers 200 with these Server-Sent Events bytes
    and then closes the connection.
    """

    def __init__(
        self,
        *,
        refuse_reports: bool = False,
        refuse_inference: bool = False,
        reply: str = "ls",
        chat_stream: bytes | None = None,
    ) -> None:
        self.inferences: list[dict[str, object]] = []
        self.reports: list[dict[str, object]] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                headers = {name.lower(): value for name, value in self.headers.items()}
                if self.path in ("/v1/chat/completions", "/v1/responses"):
                    service.inferences.append({"path": self.path, "headers": headers, "body": body})
                    receipt = f"rec-{len(service.inferences)}"
                    if refuse_inference:
                        self.answer(401, {"error": {"message": "invalid service token"}})
                    elif self.path == "/v1/responses":
                        parts = [{"type": "output_text", "text": character} for character in reply]
                        message = {"type": "message", "role": "assistant", "content": parts}
                        output = [{"type": "reasoning", "summary": []}, message]
                        answer = {"id": receipt, "object": "response", "status": "completed", "output": output}
                        self.answer(200, answer, receipt=receipt)
                    elif chat_stream is not None:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(chat_stream)))
                        self.send_header("x-reef-agent-record-id", receipt)
                        self.end_headers()
                        self.wfile.write(chat_stream)
                    else:
                        choice = {"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                        answer = {"id": receipt, "choices": [choice]}
                        self.answer(200, answer, receipt=receipt)
                elif self.path == "/reef/report":
                    service.reports.append({"headers": headers, "body": body})
                    if refuse_reports:
                        self.answer(400, {"error": "references must identify an existing inference"})
                    else:
                        self.answer(200, {"agent_record_id": f"rep-{len(service.reports)}"})
                else:
                    self.answer(404, {"error": self.path})

            def answer(self, status: int, document: dict[str, object], *, receipt: str | None = None) -> None:
                payload = json.dumps(document).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                if receipt is not None:
                    self.send_header("x-reef-agent-record-id", receipt)
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
