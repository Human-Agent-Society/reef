"""Run task processes in an E2B cloud sandbox (:mod:`reef.execution.sandbox.remote`).

An E2B sandbox is a microVM of its own. :class:`E2BExecutor` is the deployment's
setting (the API key, the template, how long a sandbox may live);
:meth:`E2BExecutor.open` starts one sandbox and answers an :class:`E2BSession`.
The template is the harness's pinned binary on Node 22; one Reef builds on
first use (about a minute) when the alias does not exist yet. E2B grants a
sandbox at most an hour when it is created, so a session that runs longer
asks for the hour again before it ends (:class:`SandboxKeeper`). Each open sends one idempotency key with each
create call that it retries, so that E2B makes at most one sandbox for it (:func:`create_sandbox`).

A service can keep a sandbox's ports private and return a traffic access token for them. An :class:`E2BSession`
then sends that token with each request to the sandbox's relays (:meth:`E2BSession.tunnel_headers`).

This module loads without the optional E2B SDK; opening a sandbox requires it (``reef-infra[e2b]``).
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
import threading
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Self

from reef.execution.sandbox.e2b.command_io import RecordedCommandIO
from reef.execution.sandbox.process import (
    ProcessOutcome,
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxCapacityError,
    SandboxCreateError,
    SandboxProgram,
    SandboxRequestError,
    SandboxUnavailableError,
    parse_env_from,
)
from reef.execution.sandbox.relay import ANSWER_SECONDS
from reef.execution.sandbox.remote import (
    PROVIDER_CALL_THREADS,
    SANDBOX_MARGIN_S,
    RemoteExecutor,
    RemoteSession,
    check_options,
    parse_forward_ports,
    probe_command,
    protected_command,
    remote_command,
    remote_root,
)

logger = logging.getLogger(__package__)

#: The longest life E2B grants a sandbox at creation; asking for more is refused outright, so a run that needs
#: more keeps its own sandbox alive instead (:class:`SandboxKeeper`).
SANDBOX_MAX_TIMEOUT_S = 3600
#: How long before that deadline the keeper asks for it again, so a slow extension still lands in time.
SANDBOX_RENEW_MARGIN_S = 300
#: How long the keeper waits after a failed request before the next one.
SANDBOX_RENEW_RETRY_S = 10
#: The header that carries a sandbox's traffic access token to a port of a private sandbox.
TRAFFIC_ACCESS_TOKEN_HEADER = "e2b-traffic-access-token"
#: The arguments of ``Sandbox.create`` that ``E2BExecutor.open`` sets; ``sandbox_options`` must not name them.
SANDBOX_CREATE_ARGUMENTS = frozenset({"template", "timeout", "api_key", "metadata", "idempotency_key"})
#: The metadata key of a sandbox that holds the idempotency key of its create call. A create call whose outcome E2B
#: does not know finds its sandbox by this key.
CREATE_KEY_LABEL = "reef_create_key"
#: Retry parameters when ``Sandbox.create`` is refused for capacity (HTTP 429 or 503), while an earlier call with
#: the same idempotency key still runs (HTTP 409), or after a timeout or connection drop.
CREATE_CAPACITY_FIRST_PAUSE_S = 1.0
CREATE_CAPACITY_MAX_PAUSE_S = 16.0
CREATE_CAPACITY_WAIT_S = 60.0
#: How long the request that kills a command can take, in seconds.
KILL_TIMEOUT_S = 10.0
#: The seconds that the request to delete a sandbox may take, whatever the options say. The end of a run waits for it, and
#: the timeout of the sandbox ends one that stays.
DELETE_TIMEOUT_S = 30.0
#: How much earlier than its time limit, in seconds, a program can end for the limit: the clock of the sandbox is not the
#: one of the Reef host.
CLOCK_SLACK_S = 1.0
#: The templates that this process found or built (:func:`template_key`), and one lock for each template that it looked
#: for, so that concurrent opens build a missing one once.
CONFIRMED_TEMPLATES: set[tuple[str, str]] = set()
TEMPLATE_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def create_sandbox(create_arguments: Mapping[str, Any], request_timeout_s: float | None) -> Any:
    """Create one E2B sandbox with ``Sandbox.create(**create_arguments)`` and return it.

    ``create_arguments`` holds the keyword arguments of each call. Its ``idempotency_key`` is the key of this create,
    and its ``metadata`` names the key under :data:`CREATE_KEY_LABEL`. Each call sends the same arguments, so E2B
    makes at most one sandbox for all the calls. ``request_timeout_s`` is the time in seconds that one request may take;
    with None, a create call gets the rest of the capacity window (:data:`CREATE_CAPACITY_WAIT_S`).

    The call is sent again after a growing pause until the window ends on a capacity refusal (HTTP 429 or 503), an
    in-progress idempotency key (HTTP 409), a timeout, or a connection drop (``TimeoutException``, ``TimeoutError``,
    ``ConnectionError``, or ``httpx.TransportError``).

    After a timeout, connection drop, or HTTP 409 or 422, an earlier call may have created the sandbox. When the
    window ends, Reef lists running sandboxes with :data:`CREATE_KEY_LABEL` equal to ``idempotency_key`` and connects
    to the first one. It runs this check immediately on HTTP 422, or on another non-400 HTTP error after an uncertain
    outcome. This check also runs when a later retry returns HTTP 429 or 503.

    Raises:
        SandboxCapacityError: The last error was a capacity refusal (HTTP 429 or 503) at the end of the window, and
            no running sandbox matched the key when recovery ran.
        SandboxRequestError: E2B answered that the request is bad (HTTP 400).
        SandboxCreateError: E2B answered a non-400 HTTP error status. For HTTP 409, HTTP 422, or another non-400
            status after an uncertain outcome, this is raised only when recovery finds no running sandbox matching the
            key. ``status`` is that status.

    If recovery finds no running sandbox after a timeout or connection drop, that last error is raised unchanged.
    Other SDK errors, such as authentication errors, are raised unchanged without retrying.
    """
    from e2b import (
        ApiParams,
        RateLimitException,
        Sandbox,
        SandboxException,
        SandboxQuery,
        SandboxState,
        ServiceBusyException,
        TimeoutException,
    )
    from httpx import TransportError

    deadline = time.monotonic() + CREATE_CAPACITY_WAIT_S
    pause_s = CREATE_CAPACITY_FIRST_PAUSE_S
    last_refusal: Exception | None = None
    uncertain_outcome = False
    while True:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            break
        call_request_timeout_s = request_timeout_s if request_timeout_s is not None else remaining_s
        try:
            return Sandbox.create(**create_arguments, request_timeout=call_request_timeout_s)
        except (RateLimitException, ServiceBusyException) as exc:
            last_refusal = exc
        except (TimeoutException, TimeoutError, ConnectionError, TransportError) as exc:
            last_refusal = exc
            uncertain_outcome = True
        except SandboxException as exc:
            # The SDK keeps the HTTP status of the service's answer; an error without one is the SDK's own.
            if exc.status_code is None:
                raise
            if exc.status_code == 400:
                raise SandboxRequestError(f"E2B refused the sandbox's request: {exc}") from exc
            if exc.status_code not in (409, 422):
                create_error = SandboxCreateError(f"the E2B create call failed: {exc}", exc.status_code)
                create_error.__cause__ = exc
                if not uncertain_outcome:
                    raise create_error from exc
                last_refusal = create_error
                break
            last_refusal = exc
            uncertain_outcome = True
            if exc.status_code == 422:
                break
        remaining_s = deadline - time.monotonic()
        wait_s = max(min(pause_s, remaining_s), 0.0) * random.uniform(0.5, 1.0)
        logger.info("E2B sandbox create waits %.2f s and sends the call again: %s", wait_s, last_refusal)
        time.sleep(wait_s)
        pause_s = min(pause_s * 2, CREATE_CAPACITY_MAX_PAUSE_S)
    if not uncertain_outcome:
        raise SandboxCapacityError(
            f"E2B had no capacity for the sandbox after waiting {CREATE_CAPACITY_WAIT_S:g} s: {last_refusal}"
        ) from last_refusal
    # An earlier call with the key can have made the sandbox, with the key in its metadata.
    api_options = {name: value for name, value in create_arguments.items() if name in ApiParams.__optional_keys__}
    # The configured time of one request also bounds the search and the connect; without one, the SDK default applies.
    if request_timeout_s is not None:
        api_options["request_timeout"] = request_timeout_s
    query = SandboxQuery(
        metadata={CREATE_KEY_LABEL: create_arguments["idempotency_key"]}, state=[SandboxState.RUNNING]
    )
    sandboxes = Sandbox.list(query=query, **api_options).next_items()
    if not sandboxes:
        if isinstance(last_refusal, SandboxCreateError):
            raise last_refusal
        if isinstance(last_refusal, SandboxException) and last_refusal.status_code in (409, 422):
            raise SandboxCreateError(
                f"E2B gave no outcome of the create call, and has no running sandbox of the call: {last_refusal}",
                last_refusal.status_code,
            ) from last_refusal
        if last_refusal is not None and not isinstance(last_refusal, (RateLimitException, ServiceBusyException)):
            raise last_refusal
        raise SandboxCapacityError(
            f"E2B had no capacity for the sandbox after waiting {CREATE_CAPACITY_WAIT_S:g} s: {last_refusal}"
        ) from last_refusal
    logger.info("E2B gave no outcome of the create call; using its running sandbox %s", sandboxes[0].sandbox_id)
    return Sandbox.connect(sandboxes[0].sandbox_id, timeout=create_arguments["timeout"], **api_options)


def template_alias(adapter: str, version: str) -> str:
    """The pinned agent template, versioned separately for its run isolation dependencies."""
    return f"reef-{adapter}-{version}-runs-v1".replace(".", "-").lower()


def template_key(alias: str, api_key: str) -> tuple[str, str]:
    """What identifies the template ``alias`` of one account: the SHA-256 of its ``api_key``, never the key, and the
    alias."""
    return hashlib.sha256(api_key.encode()).hexdigest(), alias


def ensure_template(alias: str, npm_package: str, api_key: str) -> None:
    """Build ``alias`` from Node 22 with ``npm_package`` installed globally, unless it exists already. Each call asks
    E2B, so a return means that the template exists now."""
    from e2b import Template

    if Template.alias_exists(alias, api_key=api_key):
        return
    logger.warning(
        "building the E2B template %s with %s; the first run takes about a minute longer", alias, npm_package
    )
    Template.build(
        Template().from_node_image("22").apt_install("bubblewrap").npm_install(npm_package, g=True),
        alias=alias,
        cpu_count=2,
        memory_mb=2048,
        api_key=api_key,
    )


def ensure_template_once(alias: str, npm_package: str, api_key: str) -> None:
    """``ensure_template`` for the opens of ``E2BExecutor``: a template that this process found or built is in
    :data:`CONFIRMED_TEMPLATES`, and E2B is not asked for it again. Concurrent calls for one template wait for one
    check, and a failed check or build confirms nothing. ``E2BExecutor.open`` removes the template from the set when
    E2B answers that it does not exist (HTTP 404)."""
    template = template_key(alias, api_key)
    with TEMPLATE_LOCKS.setdefault(template, threading.Lock()):
        if template in CONFIRMED_TEMPLATES:
            return
        ensure_template(alias, npm_package, api_key)
        CONFIRMED_TEMPLATES.add(template)


@dataclass(frozen=True)
class E2BExecutor(RemoteExecutor):
    """A :class:`RemoteExecutor` on E2B.

    ``api_key`` is the E2B key; ``template`` is the sandbox's image by alias. With ``npm_package`` a missing
    alias is built first.

    A deployment on another E2B-compatible service can subclass it and override three methods, which :meth:`open`
    calls in this order: :meth:`sandbox_options` for the extra arguments of ``Sandbox.create``, :meth:`check_sandbox`
    to refuse a new sandbox, and :meth:`new_session` for the session of the sandbox.
    """

    provider: ClassVar[str] = "e2b"
    provider_options: ClassVar[frozenset[str]] = frozenset({"e2b_api_key", "e2b_api_key_env", "e2b_template"})
    image_option: ClassVar[str] = "e2b_template"
    limits_network: ClassVar[bool] = True

    api_key: str = field(default="", repr=False)
    template: str = ""

    @classmethod
    def from_config(cls, section: Mapping[str, object], environ: Mapping[str, str]) -> Self:
        check_options("E2B", section, cls.provider_options)
        key_name = section.get("e2b_api_key_env", "E2B_API_KEY")
        if not isinstance(key_name, str) or not key_name.isidentifier():
            raise SandboxUnavailableError("e2b_api_key_env must name an environment variable")
        api_key = section.get("e2b_api_key") or environ.get(key_name, "")
        template = section.get("e2b_template", "")
        if not isinstance(api_key, str) or not isinstance(template, str):
            raise SandboxUnavailableError("e2b_api_key and e2b_template must be strings")
        return cls(
            api_key=api_key.strip(),
            template=template.strip(),
            forward_ports=parse_forward_ports(section),
            env=parse_env_from(section, environ),
        )

    def has_image(self) -> bool:
        return bool(self.template)

    def with_program(self, program: SandboxProgram, binary: str) -> Self:
        return replace(
            self,
            template=template_alias(program.name, program.version),
            npm_package=program.npm_package,
            binary=binary,
        )

    def reap(self) -> int:
        if not self.owner:
            return 0
        from e2b import Sandbox, SandboxQuery

        def _kill(sandbox_id: str) -> bool:
            return Sandbox.kill(sandbox_id, api_key=self.api_key)

        pages = Sandbox.list(query=SandboxQuery(metadata=self.labels()), api_key=self.api_key)
        # Each stop starts when its page is read, and the pool waits for the stops also when a later page fails.
        with ThreadPoolExecutor(PROVIDER_CALL_THREADS, thread_name_prefix="reef-reap") as pool:
            stops = []
            while pages.has_next:
                stops += [
                    pool.submit(_kill, info.sandbox_id)
                    for info in pages.next_items()
                    if self.is_leftover(info.metadata or {})
                ]
            return sum(stop.result() for stop in stops)

    def preflight(self) -> None:
        if not self.api_key:
            raise SandboxUnavailableError(
                "an E2B sandbox needs an API key: set E2B_API_KEY or the selected sandbox's e2b_api_key"
            )
        try:
            import e2b
        except ImportError as exc:
            raise SandboxUnavailableError(
                "an E2B sandbox needs the e2b package: pip install 'reef-infra[e2b]'"
            ) from exc
        if not self.template or self.validated:
            return
        # Probing must not reap a running deployment's sandboxes or require its HTTP server to be listening yet.
        session = None
        try:
            session = replace(self, owner="", forward_ports=(), timeout_s=60).open()
            session.sandbox.commands.run(probe_command(self.binary), timeout=30)
        except (e2b.SandboxException, ProgramLaunchError) as exc:
            raise SandboxUnavailableError(f"E2B startup check failed: {exc}") from exc
        finally:
            if session is not None:
                try:
                    session.close()
                except ProgramLaunchError as exc:
                    raise SandboxUnavailableError("E2B startup probe could not be cleaned up") from exc
        self.mark_validated()

    def sandbox_options(self) -> dict[str, Any]:
        """Return extra keyword arguments passed to ``Sandbox.create``.

        :meth:`open` sets ``SANDBOX_CREATE_ARGUMENTS`` itself, and refuses options that name one of them.
        """
        return {}

    def check_sandbox(self, sandbox: Any) -> None:
        """Inspect a newly created sandbox before port forwarding starts.

        Raise :class:`ProgramLaunchError` to refuse the sandbox; :meth:`open` kills it.
        """

    def new_session(self, sandbox: Any) -> E2BSession:
        """Return the session of ``sandbox``, a sandbox that :meth:`check_sandbox` accepted.

        :meth:`open` calls it once for each sandbox, then forwards the ports to the session. It kills the sandbox when
        :meth:`new_session` raises, and closes the session when forwarding fails. Override it to return a subclass of
        :class:`E2BSession`, such as one that reads files or reaches ports in another way. The default is
        ``E2BSession(sandbox, env=self.env)``.
        """
        return E2BSession(sandbox, env=self.env)

    def open(self) -> E2BSession:
        if not self.template:
            raise ProgramLaunchError("an E2B sandbox needs a template")
        from e2b.connection_config import REQUEST_TIMEOUT

        options = self.sandbox_options()
        reserved = sorted(options.keys() & SANDBOX_CREATE_ARGUMENTS)
        if reserved:
            raise ProgramLaunchError(f"sandbox_options must not set {', '.join(reserved)}: E2BExecutor sets them")
        self.reap_once()
        if self.npm_package:
            try:
                ensure_template_once(self.template, self.npm_package, self.api_key)
            except Exception as exc:
                raise ProgramLaunchError(f"the E2B sandbox did not start: {exc}") from exc
        # One key for each open: every call to Sandbox.create sends it, so a retry cannot make a second sandbox.
        create_key = uuid.uuid4().hex
        request_timeout = options.get("request_timeout")
        # A request timeout that the executor sets is the time that one create may take, such as the start of a
        # large image: the capacity window bounds only the retries. Without one, a create gets the rest of the window.
        if isinstance(request_timeout, (int, float)) and not isinstance(request_timeout, bool) and request_timeout > 0:
            call_request_timeout_s: float | None = float(request_timeout)
        else:
            call_request_timeout_s = None
        create_arguments = {
            **{name: value for name, value in options.items() if name != "request_timeout"},
            "template": self.template,
            # E2B refuses a longer life than its ceiling; the session extends it while the run still needs it.
            "timeout": min(int(self.timeout_s + SANDBOX_MARGIN_S), SANDBOX_MAX_TIMEOUT_S),
            "api_key": self.api_key,
            "metadata": {**self.started_labels(), CREATE_KEY_LABEL: create_key},
            "idempotency_key": create_key,
        }
        try:
            sandbox = create_sandbox(create_arguments, call_request_timeout_s)
        except Exception as exc:
            if isinstance(exc, SandboxCreateError) and exc.status == 404:
                # The template is gone since this process confirmed it: the next open looks for it again.
                CONFIRMED_TEMPLATES.discard(template_key(self.template, self.api_key))
            raise ProgramLaunchError(f"the E2B sandbox did not start: {exc}") from exc
        # Sandbox.create keeps request_timeout on connection_config; restore the session timeout before use.
        if request_timeout is None:
            sandbox.connection_config.request_timeout = REQUEST_TIMEOUT
        elif request_timeout == 0 and not isinstance(request_timeout, bool):
            sandbox.connection_config.request_timeout = None
        else:
            sandbox.connection_config.request_timeout = request_timeout
        try:
            self.check_sandbox(sandbox)
            session = self.new_session(sandbox)
        except BaseException:
            try:
                sandbox.kill(request_timeout=DELETE_TIMEOUT_S)
            except Exception:
                logger.exception("failed to kill E2B sandbox")
            raise
        try:
            floor = ANSWER_SECONDS if session.answer_seconds is None else session.answer_seconds
            if self.timeout_s > floor:
                session.answer_seconds = float(self.timeout_s)
            session.forward_all(self.forward_ports)
        except BaseException:
            session.close()
            raise
        return session


class SandboxKeeper(threading.Thread):
    """Hold one sandbox open past E2B's creation ceiling, for as long as its session is.

    E2B grants a sandbox at most :data:`SANDBOX_MAX_TIMEOUT_S` when it is created, so an agent run allowed more
    than that would lose its sandbox mid-run. The keeper asks for the ceiling again
    :data:`SANDBOX_RENEW_MARGIN_S` before each one expires. After a failure, such as a lost connection, it asks again
    each :data:`SANDBOX_RENEW_RETRY_S` until the old ceiling expires. It stops with the session, and when the sandbox
    is gone.
    """

    def __init__(self, sandbox: Any) -> None:
        super().__init__(name="reef-e2b-keeper", daemon=True)
        self.sandbox = sandbox
        self.stopped = threading.Event()

    def run(self) -> None:
        from e2b import NotFoundException, SandboxNotRunningException

        period = max(SANDBOX_MAX_TIMEOUT_S - SANDBOX_RENEW_MARGIN_S, 1)
        expires = time.monotonic() + SANDBOX_MAX_TIMEOUT_S
        pause = period
        while not self.stopped.wait(pause):
            asked = time.monotonic()
            try:
                self.sandbox.set_timeout(SANDBOX_MAX_TIMEOUT_S)
                expires, pause = asked + SANDBOX_MAX_TIMEOUT_S, period
            except (NotFoundException, SandboxNotRunningException) as exc:
                logger.warning("the E2B sandbox is gone: %s", exc)
                return
            except Exception as exc:
                logger.warning("the E2B sandbox's deadline could not be extended, it may end mid-run: %s", exc)
                pause = SANDBOX_RENEW_RETRY_S
                if time.monotonic() + pause >= expires:
                    return

    def stop(self) -> None:
        self.stopped.set()


class E2BSession(RemoteSession, RecordedCommandIO):
    """One running E2B sandbox (:class:`RemoteSession`), kept alive by its :class:`SandboxKeeper`."""

    provider: ClassVar[str] = "E2B"

    def __init__(self, sandbox: Any, *, env: Mapping[str, str] | None = None) -> None:
        super().__init__(env=env)
        self.sandbox = sandbox
        self.keeper = SandboxKeeper(sandbox)
        self.keeper.start()

    def write_file(self, path: str, data: bytes, *, as_root: bool = False) -> None:
        if as_root:
            self.sandbox.files.write(path, data, user="root")
        else:
            self.sandbox.files.write(path, data)

    def read_file(self, path: str) -> bytes:
        return bytes(self.sandbox.files.read(path, format="bytes"))

    def read_stream(self, path: str) -> Generator[bytes, None, None]:
        with self.sandbox.files.read(path, format="stream", user="root") as reader:
            yield from reader

    def run(self, command: str, *, as_root: bool = False) -> None:
        if as_root:
            self.sandbox.commands.run(command, user="root")
        else:
            self.sandbox.commands.run(command)

    def start(self, command: str, *, as_root: bool = False) -> None:
        if as_root:
            self.sandbox.commands.run(command, background=True, user="root", timeout=0)
        else:
            self.sandbox.commands.run(command, background=True, timeout=0)

    def public_url(self, port: int) -> str:
        return f"https://{self.sandbox.get_host(port)}"

    def tunnel_headers(self) -> dict[str, str]:
        """The sandbox's traffic access token, when the service returned a non-empty one; a private sandbox's ports
        require it. The E2B API key is never one of these headers."""
        token = self.sandbox.traffic_access_token
        return {TRAFFIC_ACCESS_TOKEN_HEADER: token} if token else {}

    def limit_network(self, hosts: Sequence[str]) -> None:
        """Replace the sandbox's network configuration: ``hosts`` only, or no internet.

        E2B finds a host by its name on ports 80 and 443 only, so another port needs an IP address or a CIDR range. A
        name can start with ``*.``. E2B's ranges are IPv4: a sandbox has no IPv6 route, and the service refuses
        ``::/0``.
        """
        from e2b import ALL_TRAFFIC

        try:
            if hosts:
                self.sandbox.update_network({"allow_out": list(hosts), "deny_out": [ALL_TRAFFIC]})
            else:
                self.sandbox.update_network({"allow_internet_access": False})
        except Exception as exc:
            raise ProgramLaunchError(f"could not limit the network of the E2B sandbox: {exc}") from exc

    def stop(self) -> None:
        self.keeper.stop()
        self.sandbox.kill(request_timeout=DELETE_TIMEOUT_S)

    def kill_command(self, process_id: int | None, record: str = "") -> None:
        """Kill the process group in ``<record>.pid``, and ``process_id``, if there is one. Log a failure, and still try
        the other kill."""
        commands = self.sandbox.commands
        kills: list[Callable[[], object]] = []
        if record:
            kill_group = f"kill -KILL -- -$(cat {record}.pid) || true"
            kills.append(partial(commands.run, kill_group, user="root", timeout=KILL_TIMEOUT_S))
        if process_id is not None:
            kills.append(partial(commands.kill, process_id))
        for kill in kills:
            try:
                kill()
            except Exception as exc:
                logger.warning("could not stop the E2B process %s: %s", process_id, exc)

    def read_start(self, path: str, max_bytes: int) -> bytes:
        """The first ``max_bytes`` of ``path`` in the sandbox; nothing is read further."""
        data = bytearray()
        with closing(self.read_stream(path)) as chunks:
            for chunk in chunks:
                data += chunk
                if len(data) >= max_bytes:
                    break
        return bytes(data[:max_bytes])

    def execute(self, command: str, *, env: Mapping[str, str], timeout: float) -> ProcessOutcome:
        from reef.execution.sandbox.e2b.commands import run_recorded

        return run_recorded(self.sandbox, self, command, env, timeout)

    def launch(
        self,
        argv: Sequence[str],
        *,
        root: Path,
        workspace: Path,
        env: Mapping[str, str],
        timeout: float,
        writable_paths: Sequence[Path] = (),
        readonly_paths: Sequence[Path] = (),
    ) -> ProcessOutcome:
        from e2b import CommandExitException, TimeoutException

        from reef.execution.sandbox.e2b.commands import LAUNCH_RETRIES, wait_process

        command, envs = remote_command(argv, {**env, **self.env}, root)
        command = protected_command(command, envs, root, workspace, writable_paths, readonly_paths)
        cwd = f"{remote_root(root)}/{workspace.relative_to(root).as_posix()}"
        process_id: int | None = None
        finished = False
        deadline = math.inf
        try:
            self.push(root)
            deadline = time.monotonic() + timeout
            process = self.sandbox.commands.run(command, envs=envs, cwd=cwd, timeout=timeout, background=True)
            process_id = process.pid
            result = wait_process(self.sandbox, process, deadline, LAUNCH_RETRIES)
            finished = True
            return ProcessOutcome(result.exit_code, result.stdout, result.stderr)
        except CommandExitException as exc:
            finished = True
            return ProcessOutcome(exc.exit_code, exc.stdout, exc.stderr)
        except TimeoutException as exc:
            # The SDK also raises it for its own requests, such as the start, and for a lost connection.
            if process_id is None or time.monotonic() < deadline - CLOCK_SLACK_S:
                raise ProgramLaunchError(f"the E2B sandbox could not run the process: {exc}") from exc
            raise ProgramTimeoutError(f"the process ran past its {timeout:g} s limit in the E2B sandbox") from exc
        except Exception as exc:
            raise ProgramLaunchError(f"the E2B sandbox could not run the process: {exc}") from exc
        finally:
            if process_id is not None and not finished:
                self.kill_command(process_id)
            try:
                self.pull(root)
            except Exception as exc:
                if finished:
                    raise ProgramLaunchError(f"could not copy {root.name} back from the E2B sandbox") from exc
                logger.warning("could not copy %s back from the failed E2B process", root.name)


__all__ = [
    "SANDBOX_MAX_TIMEOUT_S",
    "SANDBOX_RENEW_MARGIN_S",
    "TRAFFIC_ACCESS_TOKEN_HEADER",
    "E2BExecutor",
    "E2BSession",
    "SandboxKeeper",
    "ensure_template",
    "template_alias",
]
