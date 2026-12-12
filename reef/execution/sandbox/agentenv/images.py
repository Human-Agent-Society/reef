"""AgentENV's create call of a sandbox, and the start of a prepared task image
(``reef.execution.sandbox.prepared_images``) on AgentENV.

``create_sandbox`` sends one create call, from a template (``POST /sandboxes``) or from an image
(``POST /sandboxes-cold``). It asks AgentENV to hold the call until a worker can place the sandbox, and waits for the
answer until the start's deadline. It sends the call once: only a refusal that proves that AgentENV made no sandbox
lets the caller ask again.

``start_prepared_image`` starts an environment with a prepared image from the image's template when the template is
ready. Otherwise it starts the image itself with AgentENV's ``POST /sandboxes-cold`` (``ColdSandbox``), also after
AgentENV answered that its worker has no snapshot of the template (``is_missing_snapshot``), and runs the image's start
as the template ran it (``run_image_start``). So a template that is missing or not ready never sends a task with a
verified image back through a Dockerfile build. The trial environment does the sandbox's own operations through
``PreparedImageHost``; Reef's E2B trial class implements them with the E2B SDK, so this module needs no SDK.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass

import aiohttp

from reef.core.errors import InternalError
from reef.execution.sandbox.agentenv.attempts import create_headers, track_create
from reef.execution.sandbox.agentenv.build import BUILD_OUTPUT_TAIL_CHARS, AgentEnvTemplates
from reef.execution.sandbox.prepared_images import IMAGE_REFERENCE, PreparedImage
from reef.execution.sandbox.process import SandboxCapacityError, SandboxRequestError

logger = logging.getLogger(__name__)

#: The pause between two runs of a prepared image's ready command after a cold start, in seconds, as in AgentENV's
#: template runner.
READY_POLL_SECONDS = 2.0
#: The longest wait of a cold start for a prepared image's start to be ready, in seconds, as in AgentENV's template
#: runner. The environment's start time limit can end it sooner.
READY_LIMIT_SECONDS = 600.0
#: When the start of a prepared image without a ready command is ready, in seconds after it began: AgentENV's template
#: runner then uses ``/agentenv/bin/busybox sleep 20`` as the ready command.
DEFAULT_READY_SECONDS = 20.0
#: The longest wait for AgentENV's state of a prepared image's template, in seconds.
TEMPLATE_STATUS_WAIT_SECONDS = 5.0
#: The ``error_code`` of AgentENV's HTTP 503 when no worker can place a sandbox now. AgentENV gives it before it
#: allocates, so the refusal made no sandbox, and a later create can pass.
CAPACITY_ERROR_CODE = "sandbox_capacity_unavailable"
#: The seconds before a create call's deadline at which AgentENV's hold of the call ends (``Prefer: wait``): the
#: time for AgentENV's refusal, or for a sandbox placed at the end of the hold, to reach Reef before Reef stops
#: waiting.
ANSWER_MARGIN_SECONDS = 10.0
#: The names of E2B's network options (``SandboxNetworkOpts`` of the E2B SDK) in AgentENV's sandbox request.
NETWORK_FIELDS = {
    "allow_out": "allowOut",
    "deny_out": "denyOut",
    "allow_public_traffic": "allowPublicTraffic",
    "mask_request_host": "maskRequestHost",
}


def is_missing_snapshot(status: int | None, message: str, template_id: str) -> bool:
    """Whether an answer of AgentENV's sandbox create, with the HTTP status ``status`` and the message ``message``,
    refused the template ``template_id`` because the worker has no snapshot of it. AgentENV gives these answers before
    it allocates a sandbox: HTTP 400 ``template <ID> not found``, and HTTP 500 ``snapshot '<ID>' is not ready``. The
    message can have text before the answer, but it must name ``template_id`` whole: the answer of another template,
    or any other answer with these statuses, is not one."""
    identifier = re.escape(template_id)
    if status == 400:
        pattern = rf"(?<![^\s:])template {identifier} not found\b"
    elif status == 500:
        pattern = rf"(?<![^\s:])snapshot '{identifier}' is not ready\b"
    else:
        return False
    return re.search(pattern, message) is not None


def is_capacity_refusal(status: int, answer: object) -> bool:
    """Whether AgentENV's answer to a create call, with the HTTP status ``status`` and the JSON value ``answer`` of its
    body (None for a body that is not JSON), refused the sandbox for want of capacity now, before it allocated one.

    That holds for HTTP 429, and for HTTP 503 with a JSON object whose ``error_code`` is ``CAPACITY_ERROR_CODE``. Only
    that field is read. Any other answer is no proof, such as a proxy's 503 page or a 503 for a reset upstream connection: a proxy
    can give it after AgentENV began to make the sandbox."""
    if status == 429:
        return True
    if status != 503 or not isinstance(answer, dict):
        return False
    return answer.get("error_code") == CAPACITY_ERROR_CODE


def network_body(network: Mapping[str, object]) -> dict[str, object]:
    """The network options ``network``, with the names of the E2B SDK, under the names of AgentENV's create call
    (``NETWORK_FIELDS``). Raise ``ValueError`` for an option without such a name: the call cannot carry it, and the
    sandbox would be less isolated than asked."""
    unknown = set(network) - set(NETWORK_FIELDS)
    if unknown:
        raise ValueError(f"AgentENV's create call cannot apply the network options {', '.join(sorted(unknown))}")
    return {NETWORK_FIELDS[name]: value for name, value in network.items()}


class SandboxCreateError(InternalError):
    """A create call to AgentENV (``create_sandbox``) gave its caller no sandbox that it holds.

    Values: the message names the call and the answer. ``status`` is the HTTP status of AgentENV's answer, or None when
    no answer was read: none came by the deadline, the connection was lost, or the body could not be read. ``detail``
    is the string ``message`` of the answer's JSON object, or empty when the body has none.
    Purpose: ``create_sandbox`` raises it for each answer that is neither a sandbox, a refusal for want of capacity,
    nor a bad request; the trial raises it when it cannot connect to the sandbox of a 201. After such an answer,
    AgentENV can still hold a sandbox, which it deletes at the end of the sandbox's lifetime. So no caller sends the
    call again after this error, and it is no refusal for want of capacity: a rollout does not wait in the queue for
    it. ``create_sandbox`` also sets one, which it does not raise, as the cause of the ``SandboxRequestError`` of an
    HTTP 400, to keep that answer's status and detail. The trial's start reads ``status`` and ``detail`` to tell
    AgentENV's answer of a missing snapshot (``is_missing_snapshot``).
    """

    def __init__(self, message: str, status: int | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.detail = detail


async def create_sandbox(templates: AgentEnvTemplates, path: str, body: Mapping[str, object], deadline: float) -> str:
    """Send one create call, ``POST`` of the JSON ``body`` to ``path`` of ``templates``' deployment, and return the ID
    of the new sandbox: the non-empty ``sandboxID`` of an HTTP 201.

    ``path`` is ``/sandboxes`` (from a template, E2B's call) or ``/sandboxes-cold`` (from an image). ``deadline`` is a
    ``time.monotonic()`` time. The call waits for its answer until then, and its header ``Prefer: wait=<seconds>``
    (RFC 7240) asks AgentENV to hold it while no worker can place the sandbox, until ``ANSWER_MARGIN_SECONDS`` before
    ``deadline``. That wait is independent of the sandbox's lifetime in ``body``. The header and the API key go only to
    ``templates.api_url``: a redirect is not followed.

    The call is sent at most once. Raise ``TimeoutError``, and send nothing, when ``deadline`` has passed. Raise
    ``SandboxCapacityError`` for a refusal for want of capacity (``is_capacity_refusal``), and
    ``SandboxRequestError`` for HTTP 400; AgentENV made no sandbox for either. Raise ``SandboxCreateError`` for every
    other answer, also a redirect or a 201 without a sandbox ID, and when no answer could be read by ``deadline``.

    In an open attempt (``reef.execution.sandbox.agentenv.attempts``), the call sends the attempt's headers and the
    new sandbox joins the attempt. An invalid header raises ``ValueError`` before anything is sent.
    """
    seconds_left = deadline - time.monotonic()
    if seconds_left <= 0:
        raise TimeoutError(f"the deadline of AgentENV's POST {path} passed before it was sent")
    hold_seconds = max(math.floor(seconds_left - ANSWER_MARGIN_SECONDS), 0)
    headers = create_headers()

    def refused(error: BaseException) -> bool:
        return isinstance(error, (SandboxRequestError, SandboxCapacityError)) or (
            isinstance(error, SandboxCreateError)
            and isinstance(template := body.get("templateID"), str)
            and is_missing_snapshot(error.status, error.detail, template)
        )

    return await track_create(
        templates, _post_sandbox(templates, path, body, seconds_left, hold_seconds, headers), refused
    )


async def _post_sandbox(
    templates: AgentEnvTemplates,
    path: str,
    body: Mapping[str, object],
    seconds_left: float,
    hold_seconds: int,
    headers: Mapping[str, str],
) -> str:
    try:
        async with (
            aiohttp.ClientSession(
                headers={"X-API-Key": templates.api_key, "Prefer": f"wait={hold_seconds}", **headers},
                timeout=aiohttp.ClientTimeout(total=seconds_left),
            ) as session,
            session.post(f"{templates.api_url}{path}", json=dict(body), allow_redirects=False) as response,
        ):
            status = response.status
            text = await response.text(errors="replace")
    except TimeoutError as error:
        raise SandboxCreateError(f"AgentENV did not answer POST {path} in time") from error
    except aiohttp.ClientError as error:
        raise SandboxCreateError(f"AgentENV's POST {path} lost its answer: {error!r}") from error
    try:
        answer: object = json.loads(text)
    except ValueError:
        answer = None
    message = answer.get("message") if isinstance(answer, dict) else None
    detail = message if isinstance(message, str) else ""
    if status == 201:
        sandbox_id = answer.get("sandboxID") if isinstance(answer, dict) else None
        if isinstance(sandbox_id, str) and sandbox_id:
            return sandbox_id
        raise SandboxCreateError(f"AgentENV's POST {path} made a sandbox and named no sandbox ID", status, detail)
    refusal = f"AgentENV refused POST {path} (HTTP {status}): {text[-BUILD_OUTPUT_TAIL_CHARS:].strip()}".strip()
    if is_capacity_refusal(status, answer):
        raise SandboxCapacityError(refusal)
    if status == 400:
        raise SandboxRequestError(refusal) from SandboxCreateError(refusal, status, detail)
    raise SandboxCreateError(refusal, status, detail)


class ColdSandboxError(InternalError):
    """The sandbox that a cold start of a prepared image made did not pass its start: the connect to it, or the
    image's start (``run_image_start``), failed. The start deleted the sandbox and does not send its request again."""


@dataclass(frozen=True)
class ColdSandbox:
    """One request to AgentENV's ``POST /sandboxes-cold``: a sandbox started from an image, without a template.

    Values: ``image`` is the image by digest. ``timeout_seconds`` is the sandbox's lifetime, at least 1; AgentENV
    deletes the sandbox at its end and does not pause it. ``allow_internet_access``, ``network``, ``metadata`` and
    ``env_vars`` are the values of E2B's create call: ``network`` has the names of the E2B SDK's network options
    (``NETWORK_FIELDS``), or is None for no options. ``cpu_count`` and ``memory_mb`` are the sandbox's resources,
    None for AgentENV's default.
    Purpose: ``KillOnTimeoutE2BEnvironment`` makes one for an environment whose prepared image has no ready template,
    and ``create`` sends it.
    """

    image: str
    timeout_seconds: int
    allow_internet_access: bool
    network: Mapping[str, object] | None
    metadata: Mapping[str, str]
    env_vars: Mapping[str, str]
    cpu_count: int | None
    memory_mb: int | None

    def __post_init__(self) -> None:
        if IMAGE_REFERENCE.fullmatch(self.image) is None:
            raise ValueError(f"a cold sandbox starts an image by digest, not {self.image!r}")
        if self.timeout_seconds < 1:
            raise ValueError("a cold sandbox needs a lifetime of at least 1 s")
        if self.network is not None:
            # Raises for an option that the request cannot carry.
            network_body(self.network)

    def body(self) -> dict[str, object]:
        """The JSON body of the request."""
        body: dict[str, object] = {
            "image": self.image,
            "timeout": self.timeout_seconds,
            "autoPause": False,
            "secure": True,
            "allowInternetAccess": self.allow_internet_access,
            "metadata": dict(self.metadata),
            "envVars": dict(self.env_vars),
        }
        if self.network is not None:
            body["network"] = network_body(self.network)
        if self.cpu_count is not None:
            body["cpuCount"] = self.cpu_count
        if self.memory_mb is not None:
            body["memoryMB"] = self.memory_mb
        return body

    async def create(self, templates: AgentEnvTemplates, wait_seconds: float) -> str:
        """Send one cold create within the remaining ``wait_seconds`` and return its sandbox ID."""
        return await create_sandbox(templates, "/sandboxes-cold", self.body(), time.monotonic() + wait_seconds)


class PreparedImageHost(ABC):
    """A trial environment whose sandbox starts from a prepared image on AgentENV (``start_prepared_image``).

    Values: the environment's own state. It holds at most one sandbox, and each operation below that runs a command
    acts on that sandbox.
    Purpose: ``KillOnTimeoutE2BEnvironment`` (``reef.execution.sandbox.e2b.trial``) implements these operations with
    the E2B SDK, and ``start_prepared_image`` calls them.
    """

    @abstractmethod
    async def start_from_template(self, template_id: str) -> bool:
        """Start from ``template_id`` within the host's launch deadline. Hold the sandbox and return True.
        Return False, and hold no sandbox, only when AgentENV answered that its worker has no snapshot of the template
        (``is_missing_snapshot``). Raise any other failure as the create call raises it."""

    @abstractmethod
    def cold_sandbox(self, image: str) -> ColdSandbox:
        """The cold start of ``image``, with the values of a template's create call: the environment's lifetime,
        network options, metadata and startup variables, and the resources that a template build would set."""

    @abstractmethod
    async def attach_sandbox(self, sandbox_id: str) -> None:
        """Connect to the sandbox ``sandbox_id``, which a cold start made, and hold it."""

    @abstractmethod
    async def discard_sandbox(self, sandbox_id: str) -> None:
        """Delete the sandbox ``sandbox_id`` of a start that did not finish, and hold no sandbox. A delete that fails
        is logged, and AgentENV deletes the sandbox at the end of its lifetime."""

    @abstractmethod
    def start_command(self, command: str) -> AbstractAsyncContextManager[asyncio.Future[None]]:
        """Start ``command`` in the background in the held sandbox, with no time limit, as the image's own user, in
        its working directory and with its variables. Entering the context returns once the command runs, with a future
        that ends with the command: with None for an exit with 0, else with the command's error. Leaving the context,
        also by an error or a cancellation, stops following the command, which keeps running."""

    @abstractmethod
    async def command_passes(self, command: str, timeout_seconds: int) -> bool:
        """Whether ``command`` exits with 0 in the held sandbox, run as ``start_command`` runs one but in the
        foreground, for at most ``timeout_seconds``. Raise when the command cannot run or runs past that time."""


async def start_prepared_image(
    host: PreparedImageHost,
    templates: AgentEnvTemplates,
    prepared: PreparedImage,
    deadline: float,
    create_deadline: float | None = None,
) -> None:
    """Start the sandbox of ``host`` from ``prepared`` on ``templates``' deployment, without a template build, by
    ``deadline``: the ``time.monotonic()`` time of the end of the environment's start time limit. Each create call
    waits for capacity and for its answer at most until ``create_deadline``, an earlier time (``create_sandbox``).

    When AgentENV reads the template ``prepared.template_id`` as ready (``template_is_ready``), the sandbox starts from
    it, as from any template (``PreparedImageHost.start_from_template``): its snapshot already ran the image's start.
    The image starts cold instead when it has no template, when the template is not ready, and when AgentENV answered
    that its worker has no snapshot of that template. AgentENV gives that answer before it allocates a sandbox, so the
    cold start makes no second sandbox. Every other failure of the template's start is raised as the host raises it:
    a refusal for want of capacity waits, and no cold start follows another answer, another template's answer, or an
    answer that did not come.

    The cold start (``ColdSandbox``) is sent once. Then the image's start runs (``run_image_start``). When the start
    fails after AgentENV made the sandbox, also when it is cancelled, the host deletes the sandbox before this raises.
    Raise what ``ColdSandbox.create`` raises, and ``ColdSandboxError`` for a later failure.
    """
    create_deadline = deadline if create_deadline is None else min(deadline, create_deadline)
    if prepared.template_id is not None and await template_is_ready(templates, prepared.template_id, create_deadline):
        if await host.start_from_template(prepared.template_id):
            return
        logger.info(
            "AgentENV has no snapshot of the template %s; starting %s cold", prepared.template_id, prepared.image
        )
    sandbox_id = await host.cold_sandbox(prepared.image).create(templates, create_deadline - time.monotonic())
    try:
        await host.attach_sandbox(sandbox_id)
        await run_image_start(host, prepared, deadline)
    except BaseException as error:
        await host.discard_sandbox(sandbox_id)
        if not isinstance(error, Exception) or isinstance(error, ColdSandboxError):
            raise
        raise ColdSandboxError(f"the sandbox {sandbox_id} of {prepared.image} did not start: {error}") from error


async def template_is_ready(templates: AgentEnvTemplates, template_id: str, deadline: float) -> bool:
    """Whether AgentENV reads the template ``template_id`` as ready (``AgentEnvTemplates.is_ready``). The read waits
    at most ``TEMPLATE_STATUS_WAIT_SECONDS``, and at most until ``deadline``, a ``time.monotonic()`` time, though at
    least 1 s. A read that gives no answer in that time, a lost connection, and an answer of 429 or 5xx count as not
    ready: the read allocates nothing, so the verified image can start at once. Credential and request errors reach
    the caller."""
    try:
        return await templates.is_ready(
            template_id, min(TEMPLATE_STATUS_WAIT_SECONDS, max(deadline - time.monotonic(), 1.0))
        )
    except aiohttp.ClientResponseError as error:
        if error.status != 429 and not 500 <= error.status < 600:
            raise
    except (TimeoutError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError):
        pass
    logger.warning("AgentENV could not report the state of template %s; starting from its image", template_id)
    return False


async def run_image_start(host: PreparedImageHost, prepared: PreparedImage, deadline: float) -> None:
    """Run the start of ``prepared`` in the sandbox that ``host`` holds, as AgentENV's template runner ran it before
    the template's snapshot.

    Both commands run as the image's own user, in its working directory and with its variables
    (``PreparedImageHost.start_command``). ``prepared.start`` starts in the background and keeps running. The start is
    ready when ``prepared.ready`` exits with 0; it runs again ``READY_POLL_SECONDS`` after each other exit. Without a
    ready command, the start is ready ``DEFAULT_READY_SECONDS`` after it began, and an image without either command is
    ready at once. When this returns or raises, also when it is cancelled, it has disconnected from the start command.

    Raise ``ColdSandboxError`` when the start command ends with an error before the start is ready, and when the start
    is not ready ``READY_LIMIT_SECONDS`` after it began, or at ``deadline``, a ``time.monotonic()`` time, when that
    comes first. A run of the ready command ends at that limit too."""
    if prepared.start is None and prepared.ready is None:
        return
    began = time.monotonic()
    limit_seconds = min(READY_LIMIT_SECONDS, max(deadline - began, 0.0))
    ready_by = began + limit_seconds
    # The start command runs before the first run of the ready command.
    starting: AbstractAsyncContextManager[asyncio.Future[None] | None] = (
        nullcontext(None) if prepared.start is None else host.start_command(prepared.start)
    )

    def check_start(ended: asyncio.Future[None] | None) -> None:
        # An end with 0 is a start that leaves no process of its own.
        failure = ended.exception() if ended is not None and ended.done() else None
        if failure is not None:
            raise ColdSandboxError(
                f"the start command of {prepared.image} ended before the start was ready: {failure}"
            ) from failure

    async with starting as ended:
        while True:
            check_start(ended)
            seconds_left = ready_by - time.monotonic()
            if seconds_left <= 0:
                raise ColdSandboxError(f"the start of {prepared.image} was not ready in {limit_seconds:.0f} s")
            if prepared.ready is None:
                if time.monotonic() - began >= DEFAULT_READY_SECONDS:
                    return
            elif await host.command_passes(prepared.ready, math.ceil(seconds_left)):
                # The ready command and the start command can end in the same turn of the event loop.
                if ended is not None:
                    await asyncio.sleep(0)
                    check_start(ended)
                return
            await asyncio.sleep(min(READY_POLL_SECONDS, seconds_left))


__all__ = [
    "ANSWER_MARGIN_SECONDS",
    "CAPACITY_ERROR_CODE",
    "DEFAULT_READY_SECONDS",
    "NETWORK_FIELDS",
    "READY_LIMIT_SECONDS",
    "READY_POLL_SECONDS",
    "TEMPLATE_STATUS_WAIT_SECONDS",
    "ColdSandbox",
    "ColdSandboxError",
    "PreparedImageHost",
    "SandboxCreateError",
    "create_sandbox",
    "is_capacity_refusal",
    "is_missing_snapshot",
    "network_body",
    "run_image_start",
    "start_prepared_image",
    "template_is_ready",
]
