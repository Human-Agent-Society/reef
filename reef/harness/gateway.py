"""The loopback gateway an agent process reaches its model and its tools through.

The agent holds one URL and nothing else: no provider key and no Reef token.
The URL's path carries a random token, so the agent and every program it
starts reach the gateway with no credential of their own. Behind it:

- the model routes (``MODEL_CALL_ROUTES``) go to one model binding with its key;
  each call spends one call of a ``ModelCalls`` budget and lands in its
  record, and the request's ``model`` is always the binding's. The forwarding
  is that of the capture proxy (``reef_client.serve.Relay``), so an observer
  gets each call whole, as the capture proxy's observer does;
- ``GET /tools`` lists the tools (``AgentTool``), each with its input
  schema, and ``POST /<tool>`` calls one with a JSON object of arguments;
- everything else is 404.

A subclass serves more routes by overriding ``post`` or ``get``.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

from reef_client.provider_protocol import (
    ANTHROPIC_CLIENT_HEADERS,
    ANTHROPIC_PATHS,
    MODEL_CALL_ROUTES,
    provider_headers,
    response_events,
    usage_of,
)
from reef_client.serve import CapturedTurn, Exchange, Relay
from reef_client.upstream import UpstreamPool

from reef.core.http.wire import parse_content_length
from reef.harness.capture import CaptureObserver
from reef.harness.runs.model_binding import ModelBinding

logger = logging.getLogger(__name__)


class ModelCalls(ABC):
    """A budget of model calls, their record, and the live activity of what calls them.

    Purpose: a harness evolution step's model calls spend and record through
    one (``Services.calls``): its budgeted bindings, and a gateway that relays an
    agent process's calls.
    """

    @abstractmethod
    def spend(self) -> None:
        """Count one call; raise ``RuntimeError`` when the budget is exhausted."""

    @abstractmethod
    def record(self, entry: Mapping[str, Any]) -> None:
        """Append one call to the call record, which redacts and clips its texts."""

    @abstractmethod
    def note(self, kind: str, text: str, *, failed: bool = False) -> None:
        """Add one line to the live activity: ``kind`` names what acted (such as ``model``, ``agent`` or
        ``evaluate``), ``text`` what it did, and ``failed`` marks a line that went wrong."""


class AgentTool(ABC):
    """One tool the gateway serves: ``POST /<name>`` with a JSON object of arguments.

    Values: ``name`` is one route segment that is not ``v1`` or ``tools``.
    ``description`` says what the tool does and what it answers, and
    ``input_schema`` is the JSON schema of its arguments.
    Purpose: an agent run gives the gateway its tools; ``GET /tools`` lists
    them. The gateway serves each request on its own thread, so a tool whose
    calls must take turns holds a lock of its own.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    input_schema: ClassVar[Mapping[str, Any]]

    @abstractmethod
    def call(self, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        """The tool's answer as a JSON object; ``ValueError`` or ``RuntimeError`` refuses the call with its message."""


class AgentGateway:
    """A loopback HTTP server for one agent run; ``base_url`` is the only thing the agent is given.

    Values: ``binding`` is the model every model route reaches; ``calls`` is
    the step's budget, call record and activity; ``tools`` are the tools
    the gateway serves by name. ``observer``, when set, gets each model call
    that the binding answered, with its whole request and answer
    (``CaptureObserver``). ``address`` is the loopback address it
    listens on and ``token`` the random path segment every route needs.
    ``server`` is the running server, ``None`` before ``start`` and after
    ``stop``. ``pool`` keeps the connections to the model between two
    calls, so a call costs no handshake; ``stop`` closes the ones that wait.
    Purpose: an agent run starts one and stops it when the agent ends.
    """

    def __init__(
        self,
        binding: ModelBinding,
        calls: ModelCalls,
        tools: Sequence[AgentTool] = (),
        *,
        host: str = "127.0.0.1",
        observer: CaptureObserver | None = None,
    ) -> None:
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names) or {"v1", "tools"} & set(names):
            raise ValueError("gateway tools need distinct names other than v1 and tools")
        self.binding = binding
        self.calls = calls
        self.tools = {tool.name: tool for tool in tools}
        self.observer = observer
        self.address = host
        self.token = secrets.token_urlsafe(24)
        self.server: ThreadingHTTPServer | None = None
        self.pool = UpstreamPool()

    @property
    def port(self) -> int:
        if self.server is None:
            raise RuntimeError("the agent gateway is not running")
        return int(self.server.server_address[1])

    @property
    def base_url(self) -> str:
        """The address the agent uses in place of Reef's: no ``/v1`` suffix."""
        return f"http://{self.address}:{self.port}/t/{self.token}"

    def start(self) -> None:
        if self.pool.closed:
            self.pool = UpstreamPool()
        server = ThreadingHTTPServer((self.address, 0), self.handler_class())
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, name="reef-agent-gateway", daemon=True).start()
        self.server = server

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        # The pool stays closed, so a request that still runs leaves no connection behind; ``start`` takes a new one.
        self.pool.close()

    def handler_class(self) -> type[BaseHTTPRequestHandler]:
        gateway = self
        prefix = f"/t/{self.token}"

        class Handler(BaseHTTPRequestHandler):
            # A streamed answer is relayed in chunks, which HTTP/1.0 does not have.
            protocol_version = "HTTP/1.1"
            # A reply leaves in two writes or more. With Nagle's algorithm the second one waits for the client's
            # acknowledgement of the first, which a client that waits for the reply delays by about 40 ms.
            disable_nagle_algorithm = True

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                if not secrets.compare_digest(path[: len(prefix)], prefix):
                    # The body stays unread, so the connection cannot serve another request.
                    self.close_connection = True
                    respond(self, 404, {"error": "not found"})
                    return
                try:
                    length = parse_content_length(self.headers)
                except ValueError as exc:
                    self.close_connection = True
                    respond(self, 400, {"error": str(exc)})
                    return
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw or b"{}")
                except json.JSONDecodeError:
                    respond(self, 400, {"error": "the body must be JSON"})
                    return
                if not isinstance(payload, dict):
                    respond(self, 400, {"error": "the body must be a JSON object"})
                    return
                gateway.post(self, path[len(prefix) :], payload)

            def do_GET(self) -> None:
                try:
                    has_body = "Transfer-Encoding" in self.headers or parse_content_length(self.headers) > 0
                except ValueError as exc:
                    self.close_connection = True
                    respond(self, 400, {"error": str(exc)})
                    return
                if has_body:
                    # The body stays unread, so the connection cannot serve another request.
                    self.close_connection = True
                path, _, query = self.path.partition("?")
                if not secrets.compare_digest(path[: len(prefix)], prefix):
                    respond(self, 404, {"error": "not found"})
                    return
                gateway.get(self, path[len(prefix) :], query)

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("agent gateway: %s", format % args)

        return Handler

    def post(self, client: BaseHTTPRequestHandler, route: str, payload: dict[str, Any]) -> None:
        """Answer ``POST <route>``: a model call or a tool call; 404 for anything else."""
        if route in MODEL_CALL_ROUTES:
            self.relay_model_call(client, route, payload)
        elif route.removeprefix("/") in self.tools:
            self.call_tool(client, self.tools[route.removeprefix("/")], payload)
        else:
            respond(client, 404, {"error": f"the gateway serves no {route}"})

    def get(self, client: BaseHTTPRequestHandler, route: str, query: str) -> None:
        """Answer ``GET <route>``: the tool list; 404 for anything else."""
        if route != "/tools":
            respond(client, 404, {"error": "not found"})
            return
        listed = [
            {"name": tool.name, "description": tool.description, "input_schema": dict(tool.input_schema)}
            for tool in self.tools.values()
        ]
        respond(client, 200, {"tools": listed})

    def forward(
        self,
        client: BaseHTTPRequestHandler,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        *,
        timeout_s: float,
        answered: Callable[[Exchange], None],
        route: str | None = None,
    ) -> None:
        """Send ``payload`` to ``url`` with ``headers`` and relay the answer to ``client`` as it arrives.

        ``answered`` gets the exchange once: the status and the whole answer, which is the JSON body or the answer
        that a stream adds up to. The client gets the upstream's own status, also when it asked for a stream. An
        upstream that does not answer gives the client a 502, and an exchange with ``error``.

        ``answered`` runs before the client has the whole response: the body of a buffered answer, or the last chunk
        of a stream. So what it records is there when the client acts on its answer. With ``route``, a model route,
        the gateway's observer gets the call as a ``CapturedTurn`` at the same point, as the observer of a capture
        proxy does. For an upstream that did not answer, ``answered`` runs after the 502, and the observer gets
        nothing.
        """
        options = payload.get("stream_options")
        client_stream = payload.get("stream") is True

        def captured(exchange: Exchange) -> None:
            if self.observer is not None and route is not None:
                self.observer.call_captured(
                    CapturedTurn(
                        "",
                        route,
                        exchange.status,
                        dict(payload),
                        exchange.response,
                        exchange.receipt,
                        client_stream,
                        exchange.duration_s,
                    )
                )
            answered(exchange)

        exchange = Relay(client, timeout_s=timeout_s, early_sse_head=False, pool=self.pool).forward(
            "POST",
            url,
            json.dumps(payload).encode(),
            headers,
            client_stream=client_stream,
            include_usage=isinstance(options, Mapping) and bool(options.get("include_usage")),
            on_exchange=captured,
        )
        if exchange.error is not None:
            answered(exchange)

    def call_tool(self, client: BaseHTTPRequestHandler, tool: AgentTool, arguments: Mapping[str, Any]) -> None:
        try:
            answer = tool.call(arguments)
        except (ValueError, RuntimeError) as exc:
            respond(client, 400, {"error": str(exc)})
            return
        respond(client, 200, answer)

    def relay_model_call(self, client: BaseHTTPRequestHandler, route: str, payload: dict[str, Any]) -> None:
        try:
            self.calls.spend()
        except RuntimeError as exc:
            refuse(client, 429, str(exc))
            return
        # The binding's model is the only one the agent reaches: a request naming another is sent to it anyway.
        payload = {**payload, "model": self.binding.model}
        headers = {
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
            **provider_headers(route, self.binding.api_key),
        }
        if route in ANTHROPIC_PATHS:
            # The agent's own API version and beta features win over the default version.
            for name in ANTHROPIC_CLIENT_HEADERS:
                value = client.headers.get(name)
                if value:
                    headers[name] = value

        # A Responses call holds its conversation in ``input``, where a text is one user message.
        conversation = payload.get("messages") or payload.get("input") or []
        if not isinstance(conversation, list):
            conversation = [conversation]

        def record(exchange: Exchange) -> None:
            status = exchange.status
            # The answer as the upstream wrote it: the body of a buffered answer, or, for a stream, the JSON
            # document that the stream added up to.
            if exchange.error is not None:
                text = exchange.error
            elif exchange.body:
                try:
                    # A byte order mark is no part of the text: with it, a JSON body would not read as one.
                    text = exchange.body.decode("utf-8-sig")
                except UnicodeDecodeError:
                    # A body in another encoding: the document that the relay read from it, when it read one.
                    if exchange.response is None:
                        text = exchange.body.decode("utf-8", errors="replace")
                    else:
                        text = json.dumps(exchange.response)
            else:
                text = "" if exchange.response is None else json.dumps(exchange.response)
            entry: dict[str, Any] = {
                "source": "agent",
                "model": self.binding.model,
                "path": route,
                "status": status,
                "messages": len(conversation),
                "last_message": conversation[-1] if conversation else None,
                "reply": reply_text(text),
                "seconds": round(exchange.duration_s, 3),
            }
            usage = sse_usage(text)
            if usage is not None:
                entry["usage"] = usage
            self.calls.record(entry)
            # What the agent decided this turn, for the step page: each tool it called, else what it said.
            if status >= 400:
                self.calls.note(
                    "agent", f"{self.binding.model} answered {status}: {entry['reply'] or text[:200]}", failed=True
                )
                return
            called = reply_tool_calls(text)
            for name, arguments in called:
                self.calls.note("agent", tool_summary(name, arguments))
            said = entry["reply"].strip()
            if said and not called:
                self.calls.note("agent", said.splitlines()[0])

        self.forward(
            client,
            f"{self.binding.base_url.rstrip('/')}{route}",
            headers,
            payload,
            timeout_s=self.binding.timeout_s,
            answered=record,
            route=route,
        )


def respond(client: BaseHTTPRequestHandler, status: int, body: Mapping[str, Any]) -> None:
    """Answer ``client`` with ``body`` as JSON."""
    respond_encoded(client, status, json.dumps(body, default=str).encode())


def respond_encoded(client: BaseHTTPRequestHandler, status: int, data: bytes) -> None:
    """Answer ``client`` with the JSON text ``data``, and tell it when the connection closes after the answer."""
    client.send_response(status)
    client.send_header("Content-Type", "application/json")
    client.send_header("Content-Length", str(len(data)))
    if client.close_connection:
        client.send_header("Connection", "close")
    client.end_headers()
    client.wfile.write(data)


def refuse(client: BaseHTTPRequestHandler, status: int, message: str) -> None:
    """Refuse a model call as a provider would: ``{"error": {"message": ...}}``."""
    respond(client, status, {"error": {"message": message}})


def reply_text(text: str) -> str:
    """The text a model reply carries, whole or streamed, in the chat, Anthropic or Responses dialect."""
    parts: list[str] = []
    for event in response_events(text):
        for choice in event.get("choices") or ():
            if isinstance(choice, dict):
                piece = (choice.get("delta") or choice.get("message") or {}).get("content")
                if isinstance(piece, str):
                    parts.append(piece)
        delta = event.get("delta")
        if isinstance(delta, dict) and isinstance(delta.get("text"), str):
            parts.append(delta["text"])
        elif event.get("type") == "response.output_text.delta" and isinstance(delta, str):
            parts.append(delta)
        parts.extend(
            block["text"]
            for block in event.get("content") or ()
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
        if event.get("object") == "response":
            # A whole Responses answer: the text parts of its message items.
            parts.extend(
                part["text"]
                for item in event.get("output") or ()
                if isinstance(item, dict)
                for part in item.get("content") or ()
                if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str)
            )
    return "".join(parts)[:20_000]


def reply_tool_calls(text: str) -> list[tuple[str, str]]:
    """The tools a model reply called, whole or streamed, in the chat, Anthropic or Responses dialect: each
    ``(name, arguments as JSON text)``, in order."""
    calls: dict[tuple[str, Any], list[str]] = {}
    for event in response_events(text):
        # Chat Completions: tool_calls on the message, or their pieces on each delta, keyed by index.
        for choice in event.get("choices") or ():
            if not isinstance(choice, dict):
                continue
            holder = choice.get("delta") or choice.get("message") or {}
            for position, call in enumerate(holder.get("tool_calls") or ()):
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                slot = calls.setdefault(("chat", call.get("index", position)), ["", ""])
                slot[0] += function.get("name") or ""
                arguments = function.get("arguments")
                slot[1] += arguments if isinstance(arguments, str) else json.dumps(arguments or {})
        # Anthropic: tool_use blocks whole, or started and filled by input_json_delta.
        block = event.get("content_block")
        if event.get("type") == "content_block_start" and isinstance(block, dict) and block.get("type") == "tool_use":
            calls[("anthropic", event.get("index"))] = [str(block.get("name") or ""), ""]
        delta = event.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "input_json_delta":
            started = calls.get(("anthropic", event.get("index")))
            if started is not None:
                started[1] += str(delta.get("partial_json") or "")
        for position, part in enumerate(event.get("content") or ()):
            if isinstance(part, dict) and part.get("type") == "tool_use":
                calls[("anthropic-whole", position)] = [
                    str(part.get("name") or ""),
                    json.dumps(part.get("input") or {}),
                ]
        # Responses: a finished function_call item carries its whole arguments.
        items = [event.get("item")] if event.get("type") == "response.output_item.done" else []
        items += list(event.get("output") or ()) if event.get("object") == "response" else []
        for item in items:
            if isinstance(item, dict) and item.get("type") == "function_call":
                key = ("responses", item.get("call_id") or item.get("id") or len(calls))
                calls[key] = [str(item.get("name") or ""), str(item.get("arguments") or "")]
    return [(name, arguments) for name, arguments in calls.values() if name]


#: The argument that says what a tool call did, in the order a summary looks for it.
SUMMARY_ARGUMENTS = ("path", "file_path", "command", "task", "url", "pattern", "query")


def tool_summary(name: str, arguments: str) -> str:
    """One line for a tool call: its name and the argument that says what it did (a path, a command, a task)."""
    try:
        parsed = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError:
        parsed = arguments
    detail = ""
    if isinstance(parsed, dict):
        named = [parsed[key] for key in SUMMARY_ARGUMENTS if isinstance(parsed.get(key), str)]
        strings = named or [value for value in parsed.values() if isinstance(value, str)]
        detail = strings[0] if strings else ""
    elif isinstance(parsed, str):
        detail = parsed
    detail = " ".join(detail.split())
    return f"{name} {detail[:160]}".strip()


def sse_usage(text: str) -> dict[str, int] | None:
    """Input and output tokens a reply reported, whole or streamed; ``None`` when it reported none."""
    input_tokens = output_tokens = 0
    seen = False
    for event in response_events(text):
        for holder in (event, event.get("message") if isinstance(event.get("message"), dict) else None):
            if holder is None or not isinstance(holder.get("usage"), dict):
                continue
            usage = usage_of(holder)
            if usage is None:
                continue
            seen = True
            input_tokens = max(input_tokens, usage.get("input_tokens", 0))
            output_tokens = max(output_tokens, usage.get("output_tokens", 0))
    return {"input_tokens": input_tokens, "output_tokens": output_tokens} if seen else None


__all__ = [
    "AgentGateway",
    "AgentTool",
    "ModelCalls",
    "refuse",
    "reply_text",
    "reply_tool_calls",
    "respond",
    "respond_encoded",
    "sse_usage",
    "tool_summary",
]
