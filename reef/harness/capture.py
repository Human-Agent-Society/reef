"""The capture proxy between a harness and Reef: forward model calls, tag them, keep their receipts.

A harness that runs outside Reef's evaluation, such as a Harbor task run
or the native serve process, reaches Reef through this proxy. It forwards to
Reef with ``x-reef-scenario`` and the token, tags every call as
``x-reef-tag-<name>``, and keeps the receipt each answer carries. The harness watch polls its own catalog for
updates.
"""

from __future__ import annotations

import json
import re
import secrets
import socket
import sys
import threading
import time
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass, replace
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from reef_client.provider_protocol import MODEL_CALL_ROUTES
from reef_client.serve import (
    CapturedTurn,
    CaptureStore,
    Exchange,
    Relay,
    ServeConfig,
    ServeHandler,
    ServeState,
    build_handler,
)
from reef_client.upstream import UpstreamPool

from reef.core.errors import InternalError, inference_aborted
from reef.execution.sandbox.relay import read_request_body
from reef.protocol.headers import ROLLOUT_HEADER, SCENARIO_HEADER, TAG_HEADER_PREFIX

#: URL prefix used by ``SharedCaptureProxy`` to isolate concurrent trials on one listening socket.
TRIAL_ROUTE_PREFIX = "/t/"
#: Allowed characters for trial route IDs.
TRIAL_ID_PATTERN = re.compile(r"[A-Za-z0-9._~-]+")
#: Inference POSTs the proxy may forward. Counting tokens does not create a captured turn.
INFERENCE_POST_PATHS = frozenset((*MODEL_CALL_ROUTES, "/v1/messages/count_tokens"))
#: The credential headers used by OpenAI and Anthropic clients, consumed at the proxy.
PROXY_AUTH_HEADERS = ("authorization", "x-api-key")
PROXY_HEALTH_PATH = "/_health"
#: HTTP hop-by-hop headers stripped when forwarding through ``SharedCaptureProxy``.
HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


class CaptureError(InternalError):
    """The capture proxy could not start or is not running."""


def wait_for_proxy(port: int, timeout_s: float = 5.0) -> bool:
    """Whether the capture proxy on this host's ``port`` answers within ``timeout_s`` seconds."""
    deadline = time.monotonic() + timeout_s
    # A proxy of the environment cannot reach this host's loopback address, or answers for it.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        try:
            with opener.open(f"http://127.0.0.1:{port}{PROXY_HEALTH_PATH}", timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def tag_headers(tags: Mapping[str, str]) -> dict[str, str]:
    """Each of ``tags`` as ``x-reef-tag-<name>``, for ``http.client``.

    Reef reads a header as UTF-8 and ``http.client`` writes each character as the byte of its number, so a value, such
    as the name of a task directory, holds the bytes of its UTF-8 text.
    """
    return {
        f"{TAG_HEADER_PREFIX}{name}": value.encode("utf-8", "surrogateescape").decode("latin-1")
        for name, value in tags.items()
    }


class ProxyTags(MutableMapping[str, str]):
    """The proxy's tag channel: each name rides every forwarded call as ``x-reef-tag-<name>``."""

    def __init__(self, config: ServeConfig, fixed: Mapping[str, str]) -> None:
        self.config = config
        self.fixed = dict(fixed)
        self.tag_values: dict[str, str] = {}
        self.publish()

    def publish(self) -> None:
        # A fresh dict per change: a handler reads config.override_headers whole per request, never a torn one.
        self.config.override_headers = {**self.fixed, **tag_headers(self.tag_values)}

    def __getitem__(self, name: str) -> str:
        return self.tag_values[name]

    def __setitem__(self, name: str, value: str) -> None:
        self.tag_values[name] = value
        self.publish()

    def __delitem__(self, name: str) -> None:
        self.tag_values.pop(name)
        self.publish()

    def __iter__(self) -> Iterator[str]:
        return iter(dict(self.tag_values))

    def __len__(self) -> int:
        return len(self.tag_values)


def call_answered(status: int, response: object, *, streamed: bool) -> bool:
    """Whether a captured model call has a complete answer.

    ``status`` is the HTTP status of the call. ``response`` is the body that the capture keeps: the JSON body of a
    buffered answer, or the answer that a stream adds up to (``StreamFold``). ``streamed`` is true when the client
    asked for a stream (``CapturedTurn.client_stream``). The call is answered exactly when ``status`` is 200,
    ``response`` reports no engine abort (``inference_aborted``), ``streamed`` is false or ``response`` has no
    top-level ``error``, and ``response`` holds the terminal field of its API:

    - a chat completion: a nonempty ``choices`` list in which each choice has a nonempty ``finish_reason`` other
      than ``error``;
    - an Anthropic message (``type`` ``message``): a nonempty ``stop_reason``;
    - an OpenAI response (``object`` ``response``): ``status`` ``completed``, or ``status`` ``incomplete`` with
      ``incomplete_details``.

    A stream sets these fields only in its terminal event: the last chunk of a chat completion, ``message_delta``
    of a message, and ``response.completed`` or ``response.incomplete`` of a response. A stream that a closed
    connection ends before that event is therefore not answered, although its status is 200. A stream that sends an
    error event, before or after that event, is not answered either: the fold gives its answer the top-level
    ``error``, and the OpenAI and Anthropic SDKs raise on that event. A buffered 200 body keeps the rule of its
    terminal field, whatever else it holds. Any other body is not answered.
    """
    if status != 200 or not isinstance(response, Mapping) or inference_aborted(response):
        return False
    if streamed and response.get("error") is not None:
        return False
    choices = response.get("choices")
    if isinstance(choices, list):
        return bool(choices) and all(
            isinstance(choice, Mapping)
            and isinstance(choice.get("finish_reason"), str)
            and choice["finish_reason"] not in ("", "error")
            for choice in choices
        )
    if response.get("type") == "message":
        return isinstance(response.get("stop_reason"), str) and bool(response["stop_reason"])
    if response.get("object") == "response":
        state = response.get("status")
        return state == "completed" or (
            state == "incomplete" and isinstance(response.get("incomplete_details"), Mapping)
        )
    return False


class CaptureObserver(ABC):
    """Receives each call that a capture proxy captures, as it lands.

    Purpose: a caller that keeps the calls while the rollout runs gives one to ``CaptureProxy``. The proxy calls
    ``call_captured`` once for each captured call, on the thread that answered the call, after the call is in the
    proxy's store. Calls that end at the same time reach it from several threads at once.
    """

    @abstractmethod
    def call_captured(self, turn: CapturedTurn) -> None:
        """Take ``turn``, one captured call. An error that this raises reaches the proxy's request handler."""


class TaggedStore(CaptureStore):
    """The capture store plus, per capture, the tags in force when it landed, so a trial's receipts are told apart.
    ``observer``, when set, gets each capture after it landed, with its bodies.

    Each capture that ``drain`` returns has the fields of its ``CapturedTurn``, with the turn's own bodies and no copy
    of them, its ``tags``, and ``answered``, the value of ``call_answered`` for the call. With ``keeps_bodies`` false,
    the store keeps a capture without its request body, and without its response body when the call is answered: the
    body of a failed call stays, to name the failure. An agent's request carries the whole conversation so far, so the
    kept bodies of one long rollout grow with the square of its calls."""

    def __init__(
        self, tags: Mapping[str, str], observer: CaptureObserver | None = None, *, keeps_bodies: bool = True
    ) -> None:
        super().__init__()
        self.tag_values = tags
        self.observer = observer
        self.keeps_bodies = keeps_bodies
        self.tagged: list[dict[str, Any]] = []
        self.guard = threading.Lock()

    def add(self, turn: CapturedTurn) -> None:
        answered = call_answered(turn.status, turn.response, streamed=turn.client_stream)
        kept = turn if self.keeps_bodies else replace(turn, request=None, response=None if answered else turn.response)
        with self.guard:
            super().add(kept)
            self.tagged.append({**vars(kept), "tags": dict(self.tag_values), "answered": answered})
        if self.observer is not None:
            self.observer.call_captured(turn)

    def drain(self) -> list[dict[str, Any]]:
        """Return the tagged captures since the last drain and clear the underlying CaptureStore."""
        with self.guard:
            turns, self.tagged = self.tagged, []
            super().clear()
            return turns

    def clear(self) -> int:
        # An agent that reported its receipts clears the proxy; the list a publish drains must go with them.
        with self.guard:
            self.tagged = []
            return super().clear()


class CaptureProxyServer(ThreadingHTTPServer):
    """The proxy's HTTP server, quiet when a client resets a connection.

    An agent that drops a kept alive connection with a reset, as hermes does
    on every run, ends that connection normally, so no traceback reaches the
    person's terminal; every other error still prints one."""

    def handle_error(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: tuple[str, int]
    ) -> None:
        if isinstance(sys.exc_info()[1], ConnectionResetError):
            return
        super().handle_error(request, client_address)


def forwarded_headers(
    scenario: str, token: str | None, tags: Mapping[str, str], *, is_unrecorded: bool
) -> dict[str, str]:
    """The headers that a capture proxy sets on every call it forwards, in place of the agent's own: the scenario,
    the bearer ``token`` when there is one, ``ROLLOUT_HEADER`` for a call that Reef keeps no record of, and each of
    ``tags`` as ``x-reef-tag-<name>``."""
    headers = {SCENARIO_HEADER: scenario}
    if token:
        headers["authorization"] = f"Bearer {token}"
    if is_unrecorded:
        headers[ROLLOUT_HEADER] = "1"
    return {**headers, **tag_headers(tags)}


def refuse(client: BaseHTTPRequestHandler, status: int, message: str) -> None:
    """Close the connection after refusing a request whose body has not been read."""
    client.close_connection = True
    Relay(client).reply_error(status, message)


def allows_inference(client: BaseHTTPRequestHandler, path: str) -> bool:
    """Check the exact method and path before forwarding."""
    if client.command == "POST" and path in INFERENCE_POST_PATHS:
        return True
    refuse(client, 404, "unknown inference route")
    return False


def has_proxy_key(client: BaseHTTPRequestHandler, api_key: str) -> bool:
    """Read the proxy key from the credential header used by the provider client."""
    bearers = client.headers.get_all("Authorization", [])
    keys = client.headers.get_all("X-Api-Key", [])
    if len(bearers) == 1 and not keys:
        scheme, _, credential = bearers[0].partition(" ")
        keys = [credential] if scheme.lower() == "bearer" else []
    elif bearers:
        keys = []
    return len(keys) == 1 and secrets.compare_digest(keys[0].encode(), api_key.encode())


class BaseCaptureProxy:
    """The listening socket of a capture proxy: a free port of ``listen_host`` from ``start`` to ``stop``.

    Values: ``handler`` answers the requests of the proxy, including the health check that ``start`` waits for.
    ``server`` is the running ``CaptureProxyServer``, or None while the proxy does not run.
    Purpose: the base of ``CaptureProxy`` and ``SharedCaptureProxy``.
    """

    def __init__(self, handler: type[BaseHTTPRequestHandler], listen_host: str) -> None:
        self.handler = handler
        self.listen_host = listen_host
        self.server: CaptureProxyServer | None = None

    def close_upstream_connections(self) -> None:
        """Close the connections to the upstream that wait for a next call, and each one that comes back later, from
        a request that was still running. Nothing here: a proxy that keeps such connections overrides it, and
        ``stop`` calls it."""

    def open_upstream_connections(self) -> None:
        """Take a new pool in place of one that ``close_upstream_connections`` closed, which keeps nothing.
        ``start`` calls it."""

    @property
    def port(self) -> int:
        if self.server is None:
            raise CaptureError("the capture proxy is not running")
        return int(self.server.server_address[1])

    def start(self) -> None:
        """Start the server, unless it runs. Raise ``CaptureError`` when it does not answer."""
        if self.server is not None:
            return
        self.open_upstream_connections()
        self.server = CaptureProxyServer((self.listen_host, 0), self.handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        if not wait_for_proxy(self.port):
            self.stop()
            raise CaptureError("capture proxy failed to start")

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        self.close_upstream_connections()


class CaptureProxy(BaseCaptureProxy):
    """The capture proxy between an agent and Reef, in process.

    Forwards to ``upstream`` with ``x-reef-scenario`` and the token, tags every
    call with ``tags`` as ``x-reef-tag-<name>`` headers, and keeps the receipts.

    ``api_key`` is a random key that the proxy makes at construction. The proxy forwards only a POST on a route of
    ``INFERENCE_POST_PATHS`` whose ``Authorization: Bearer`` or ``x-api-key`` header holds this key, and removes both
    headers before it forwards the call. It answers ``GET /_health`` without the key, and 404 to any other request.
    The agent gets the upstream's answer as it is, a stream's bytes unchanged. The proxy captures a streamed answer
    as the answer that the stream adds up to (``SSEAccumulator``), with every field that the stream carried. With
    ``is_unrecorded``, every call carries ``ROLLOUT_HEADER``: Reef keeps no record of it.

    ``observer``, when set, gets each captured call as it lands (``CaptureObserver``). The captures that ``drain``
    returns say whether the call is answered (``call_answered``). With ``keeps_bodies`` false, they have no request
    body, and no response body when the call is answered (``TaggedStore``).

    A call takes the connection to the upstream that the call before left open (``UpstreamPool``, which the handler
    of ``build_handler`` holds); ``stop`` closes the ones that wait."""

    def __init__(
        self,
        upstream: str,
        scenario: str,
        token: str | None = None,
        *,
        tags: Mapping[str, str] | None = None,
        listen_host: str = "127.0.0.1",
        is_unrecorded: bool = False,
        observer: CaptureObserver | None = None,
        keeps_bodies: bool = True,
    ) -> None:
        self.upstream = upstream
        self.scenario = scenario
        self.api_key = secrets.token_urlsafe(32)
        self.config = ServeConfig(upstream=upstream, listen_port=0, capture_paths=MODEL_CALL_ROUTES)
        #: The tag channel: the record keeps which snapshot (and which trial) answered, under ``metadata.tags``.
        self.tags: MutableMapping[str, str] = ProxyTags(
            self.config, forwarded_headers(scenario, token, {}, is_unrecorded=is_unrecorded)
        )
        self.tags.update(tags or {})
        self.store = TaggedStore(self.tags, observer, keeps_bodies=keeps_bodies)
        #: What the requests of the handler share, with the pool of kept connections to the upstream.
        # Keep the class alive until the lookup finishes. GC can clear a temporary class's namespace.
        upstream_handler = build_handler(self.config, self.store)
        self.serve_state: ServeState = vars(upstream_handler)["state"]
        relay_state = self.serve_state
        api_key = self.api_key

        class Handler(ServeHandler):
            """Serve one proxy: answer the health check, and relay an authenticated model call."""

            headers: HTTPMessage
            state = relay_state

            def handle_request(self) -> None:
                split = urlsplit(self.path)
                if self.command == "GET" and split.path == PROXY_HEALTH_PATH:
                    self.close_connection = True
                    Relay(self).reply_json(200, {})
                elif allows_inference(self, split.path):
                    if not has_proxy_key(self, api_key):
                        refuse(self, 401, "invalid capture proxy credentials")
                        return
                    headers = HTTPMessage()
                    for name, value in self.headers.items():
                        if name.lower() not in PROXY_AUTH_HEADERS:
                            headers.add_header(name, value)
                    self.headers = headers
                    super().handle_request()

        super().__init__(Handler, listen_host)

    def drain(self) -> list[dict[str, Any]]:
        """The captures since the last drain or publish, each with the tags in force when it landed."""
        return self.store.drain()

    def close_upstream_connections(self) -> None:
        if self.serve_state.pool is not None:
            self.serve_state.pool.close()

    def open_upstream_connections(self) -> None:
        pool = self.serve_state.pool
        if pool is not None and pool.closed:
            self.serve_state.pool = UpstreamPool(idle_s=pool.idle_s)


@dataclass(frozen=True)
class TrialCaptureRoute:
    """Per-trial routing entry held by ``SharedCaptureProxy``.

    Values: ``route_key`` is the random key in the trial's path ``/t/<trial_id>/<route_key>``, which a request must
    hold; ``upstream_root`` is the normalized ``scheme://netloc[/prefix]`` target URL; ``override_headers`` holds
    headers enforced on every forwarded call (lower-case names checked when replacing client headers); ``store`` is
    the trial's isolated ``TaggedStore``; ``capture_paths`` lists paths whose JSON exchanges are captured;
    ``timeout_s`` bounds the upstream request in seconds.
    Purpose: ``SharedCaptureProxy.register_trial`` creates one entry per active rollout, and the shared HTTP handler
    reads it to forward and capture calls under ``/t/<trial_id>/<key>/...`` without starting a server per trial.
    """

    upstream_root: str
    route_key: str
    override_headers: Mapping[str, str]
    store: TaggedStore
    capture_paths: tuple[str, ...]
    timeout_s: float = 7200.0


class TrialCallRelay(Relay):
    """The relay of one call of a trial through ``SharedCaptureProxy``, which keeps the call in the trial's store.

    Values: ``store`` is the trial's ``TaggedStore``. ``path`` is the path and query of the call upstream.
    ``request`` is the JSON body of a call that the store keeps, or None for a call that it does not keep.
    ``client_stream`` tells whether the client asked for a stream. ``started`` is the ``time.monotonic()`` at the
    start of the call, and ``recorded`` is true once the call is in ``store``.
    Purpose: the shared handler relays each call with one, and gives ``record_answer`` to ``forward`` as its
    ``on_exchange``. A kept call lands in ``store`` once, before the client has the end of its answer: an answer that
    ended, as the upstream gave it (``record_answer``), or a call whose upstream did not answer or stopped in its
    stream, as status 502 with the body ``{"error": {"message": <why>}}`` (``reply_error``, ``stream_error``). So
    an agent that tries a failed call again finds the failure in the store before its later call.
    """

    def __init__(
        self,
        client: BaseHTTPRequestHandler,
        *,
        timeout_s: float,
        store: TaggedStore,
        path: str,
        request: dict[str, Any] | None,
        client_stream: bool,
        pool: UpstreamPool | None = None,
    ) -> None:
        super().__init__(client, timeout_s=timeout_s, pool=pool)
        self.store = store
        self.path = path
        self.request = request
        self.client_stream = client_stream
        self.started = time.monotonic()
        self.recorded = False

    def record(self, status: int, response: dict[str, Any] | None, receipt: str | None, duration_s: float) -> None:
        """Keep the call with ``status``, ``response``, ``receipt`` and ``duration_s`` in ``store``, once. Do nothing
        for a call that the store does not keep, or that it already has."""
        if self.request is None or self.recorded:
            return
        self.recorded = True
        self.store.add(
            CapturedTurn("", self.path, status, self.request, response, receipt, self.client_stream, duration_s)
        )

    def record_answer(self, exchange: Exchange) -> None:
        """Keep ``exchange``, an answer of the upstream that ended."""
        self.record(exchange.status, exchange.response, exchange.receipt, exchange.duration_s)

    def reply_error(self, status: int, message: str) -> None:
        """Keep the failed call, then give the client ``status`` with the error ``message``, also when the store's
        observer raises. Its error then reaches the request handler."""
        try:
            self.record(status, {"error": {"message": message}}, None, time.monotonic() - self.started)
        finally:
            super().reply_error(status, message)

    def stream_error(self, message: str, status: int = 502) -> None:
        """Keep the failed call, then give the client the error event of ``message``, also when the store's observer
        raises. After an answer that ended, the store already has the call, with its own status."""
        try:
            self.record(status, {"error": {"message": message}}, None, time.monotonic() - self.started)
        finally:
            super().stream_error(message, status)


class SharedCaptureProxy(BaseCaptureProxy):
    """One in-process HTTP capture proxy shared by concurrent trials via ``/t/<trial_id>/<key>/...`` routes.

    Values: ``routes`` maps active ``trial_id`` strings to ``TrialCaptureRoute`` objects guarded by ``routes_lock``.
    Purpose: ``TaskRolloutRunner`` keeps one server open across a batch of rollouts, registering and draining each
    trial independently so N concurrent trials use one listening socket and zero per-trial server start/stop loops.
    Each call to a model route lands in the store of its trial (``TrialCallRelay``). ``pool`` keeps the connections
    to the upstreams between two calls, for every trial: a call then costs no handshake with the upstream. A
    ``POST`` that reaches a kept connection as the upstream closes it fails with 502 and is not sent again
    (``reef_client.upstream``). ``stop`` closes the connections that wait.
    """

    def __init__(self, *, listen_host: str = "127.0.0.1") -> None:
        self.routes: dict[str, TrialCaptureRoute] = {}
        self.routes_lock = threading.Lock()
        self.pool = UpstreamPool()
        super().__init__(self.build_shared_handler(), listen_host)

    def close_upstream_connections(self) -> None:
        self.pool.close()

    def open_upstream_connections(self) -> None:
        if self.pool.closed:
            self.pool = UpstreamPool()

    def build_shared_handler(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class SharedHandler(BaseHTTPRequestHandler):
            """Serve the shared proxy, looking up each request's active trial and private route key."""

            protocol_version = "HTTP/1.1"
            # A reply leaves in two writes or more. With Nagle's algorithm the second one waits for the client's
            # acknowledgement of the first, which a client that waits for the reply delays by about 40 ms.
            disable_nagle_algorithm = True

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def handle_request(self) -> None:
                split = urlsplit(self.path)
                if self.command == "GET" and split.path == PROXY_HEALTH_PATH:
                    self.close_connection = True
                    Relay(self).reply_json(200, {})
                    return
                if not split.path.startswith(TRIAL_ROUTE_PREFIX):
                    refuse(self, 404, "unknown capture route")
                    return
                trial_id, _, remainder = split.path[len(TRIAL_ROUTE_PREFIX) :].partition("/")
                route_key, _, route_path = remainder.partition("/")
                with proxy.routes_lock:
                    route = proxy.routes.get(trial_id)
                if route is None or not secrets.compare_digest(route_key.encode(), route.route_key.encode()):
                    refuse(self, 404, "unknown capture route")
                    return
                request_route_path = "/" + route_path
                if not allows_inference(self, request_route_path):
                    return
                forward_path = request_route_path
                if split.query:
                    forward_path += f"?{split.query}"
                try:
                    raw = read_request_body(self.headers, self.rfile) or None
                except ValueError as exc:
                    refuse(self, 400, str(exc))
                    return
                body_json: dict[str, Any] | None = None
                if raw:
                    try:
                        parsed_body = json.loads(raw)
                        if isinstance(parsed_body, dict):
                            body_json = parsed_body
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        body_json = None
                client_stream = bool(body_json is not None and body_json.get("stream") is True)
                stream_options = body_json.get("stream_options") if body_json is not None else None
                include_usage = bool(isinstance(stream_options, Mapping) and stream_options.get("include_usage"))
                override_lower = {name.lower() for name in route.override_headers}
                headers = {
                    key: value
                    for key, value in self.headers.items()
                    if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() not in override_lower
                }
                headers.update(route.override_headers)
                if raw is not None:
                    headers["Content-Length"] = str(len(raw))

                captured = request_route_path in route.capture_paths and body_json is not None
                relay = TrialCallRelay(
                    self,
                    timeout_s=route.timeout_s,
                    store=route.store,
                    path=forward_path,
                    request=body_json if captured else None,
                    client_stream=client_stream,
                    pool=proxy.pool,
                )
                relay.forward(
                    self.command,
                    route.upstream_root + forward_path,
                    raw,
                    headers,
                    client_stream=client_stream,
                    include_usage=include_usage,
                    on_exchange=relay.record_answer,
                )

            def do_GET(self) -> None:
                self.handle_request()

            def do_POST(self) -> None:
                self.handle_request()

            def do_PUT(self) -> None:
                self.handle_request()

            def do_DELETE(self) -> None:
                self.handle_request()

            def do_PATCH(self) -> None:
                self.handle_request()

        return SharedHandler

    def register_trial(
        self,
        trial_id: str,
        *,
        upstream: str,
        scenario: str,
        token: str | None = None,
        tags: Mapping[str, str] | None = None,
        is_unrecorded: bool = False,
        observer: CaptureObserver | None = None,
        keeps_bodies: bool = True,
        timeout_s: float = 7200.0,
    ) -> str:
        """Register ``trial_id`` and return its path on this proxy, ``/t/<trial_id>/<route_key>``: the agent's base URL
        without the host. Only a POST on a route of ``INFERENCE_POST_PATHS`` under this path goes upstream."""
        if not TRIAL_ID_PATTERN.fullmatch(trial_id):
            raise ValueError(f"invalid trial id for shared capture proxy: {trial_id!r}")
        parsed = urlsplit(upstream)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"upstream must be an http or https URL, got {upstream!r}")
        upstream_root = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        tag_values = dict(tags or {})
        store = TaggedStore(tag_values, observer, keeps_bodies=keeps_bodies)
        route = TrialCaptureRoute(
            upstream_root=upstream_root,
            route_key=secrets.token_urlsafe(32),
            override_headers=forwarded_headers(scenario, token, tag_values, is_unrecorded=is_unrecorded),
            store=store,
            capture_paths=MODEL_CALL_ROUTES,
            timeout_s=timeout_s,
        )
        with self.routes_lock:
            if trial_id in self.routes:
                raise ValueError(f"trial {trial_id!r} is already registered")
            self.routes[trial_id] = route
        return f"{TRIAL_ROUTE_PREFIX}{trial_id}/{route.route_key}"

    def unregister_trial(self, trial_id: str) -> list[dict[str, Any]]:
        """Remove ``trial_id`` and return its captured turns."""
        with self.routes_lock:
            route = self.routes.pop(trial_id, None)
        if route is None:
            return []
        return route.store.drain()


__all__ = ["CaptureError", "CaptureObserver", "CaptureProxy", "SharedCaptureProxy", "TrialCaptureRoute"]
