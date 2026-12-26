"""Where the Harbor trial of a recipe round runs: on this host, or in a cloud sandbox of its own (RFC #2370).

The round worker holds one ``RoundTrials``. ``HostTrials`` runs Harbor on the worker's host (``run_round_trial``).
``MachineTrials`` starts one sandbox for each round, whose image holds a Docker engine and Harbor
(``docker/Dockerfile.recipe-round``), and does the whole trial in it:

1. The round's task directory goes in, and ``dockerd`` starts. The network is open while Docker builds the round's
   image from ``environment/``.
2. The network closes to the hosts of ``src.egress``. From then on the sandbox needs no other host: the task names the
   built image (``MachineTrials.image``), so Harbor builds and pulls nothing.
3. A relay starts on the address of Docker's bridge, which each container reaches, and sends the scripts' requests to
   Reef through the tunnel of ``reef.execution.sandbox.remote``. It accepts the routes of this round only
   (``RoundRoutes``). The containers reach no other port of the sandbox.
4. Harbor runs with the round's two tokens in its environment. Its jobs directory comes back as the data of a machine
   that nobody trusts, also when Harbor failed, and the sandbox is deleted.

``MachineRound`` does these steps on a thread, and ends them at a stop of the round or at its time limit.
"""

from __future__ import annotations

import logging
import re
import shlex
import shutil
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar
from urllib.parse import unquote, urlsplit

from reef.core.recipe_rounds.manifest import RecipeManifest
from reef.core.recipe_rounds.round_task import SRC_TOKEN_VARIABLE, TESTS_TOKEN_VARIABLE, RoundNetwork, RoundTask
from reef.core.work.recipe_rounds import ISOLATED_RECIPE_ROUND_KIND, RECIPE_ROUND_KIND
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope, ProcessScopeClosedError
from reef.execution.sandbox.harbor_cli import failure_output, harbor_command
from reef.execution.sandbox.process import ProgramLaunchError, ProgramTimeoutError, SandboxUnavailableError
from reef.execution.sandbox.remote import TUNNEL_PORT_BASE, RelayDestination, RemoteExecutor, RemoteSession
from reef.execution.sandbox.round_trial import (
    RoundTokens,
    RoundTrial,
    RoundTrialError,
    read_round_trial,
    run_round_trial,
)

logger = logging.getLogger(__name__)

#: Where the scripts of a round reach Reef in the sandbox: the address of Docker's bridge, and a port of the relay.
BRIDGE_ADDRESS = "172.17.0.1"
ROUND_PORT = 18900
#: The directories of the round in the sandbox, and the name of the image that Docker builds there for its scripts.
MACHINE_TASK = "/root/reef-round/task"
MACHINE_JOBS = "/root/reef-round/jobs"
ROUND_IMAGE = "reef-round"
#: The most that one round may leave in Harbor's jobs directory: the logs of both scripts and the carried files.
MAX_LEFT_BYTES = 256 * 1024 * 1024
MAX_LEFT_FILES = 20_000
#: How long Docker may take to start in the sandbox, a short step, and the check of the sandbox's image at the start of
#: the service.
DOCKER_START_SECONDS = 120.0
STEP_SECONDS = 60.0
#: How long the files of a round may take to come back, beside ``timeout_seconds`` of ``RoundTrials.run``: Harbor can use
#: all of that time, and its output comes back also then.
COPY_SECONDS = 300.0
IMAGE_CHECK_SECONDS = 120.0
DOCKER_LOG = "/var/log/reef-dockerd.log"
#: The start of ``dockerd``, unless the image starts it itself. ``--bip`` gives the bridge the address that the round's
#: task names. ``--init`` starts each container with an init process: Harbor's containers run a shell first, which
#: ignores SIGTERM, so without it each stop of a container waits 10 s.
START_DOCKER = f"docker info >/dev/null 2>&1 || exec dockerd --init --bip {BRIDGE_ADDRESS}/16 >{DOCKER_LOG} 2>&1"
#: Wait until Docker answers, then check that the sandbox has the address, also when the image started ``dockerd``.
WAIT_FOR_DOCKER = f"""\
for attempt in $(seq 90); do
  if docker info >/dev/null 2>&1; then
    python3 -c 'import socket; socket.create_server(("{BRIDGE_ADDRESS}", 0))' 2>/dev/null && exit 0
    echo 'the bridge of the running dockerd does not have the address {BRIDGE_ADDRESS}' >&2
    exit 1
  fi
  sleep 1
done
tail -n 5 {DOCKER_LOG} >&2
exit 1
"""
#: Let the containers of each Docker network reach the relay, and nothing else that listens in the sandbox, such as the
#: provider's own service.
ONLY_THE_RELAY = " && ".join(
    f"iptables -I INPUT -i {bridge} -j DROP"
    f" && iptables -I INPUT -i {bridge} -d {BRIDGE_ADDRESS} -p tcp --dport {ROUND_PORT} -j ACCEPT"
    for bridge in ("docker0", "br-+")
)
#: What the image of the sandbox must hold.
CHECK_IMAGE = (
    "command -v dockerd && command -v docker-init && command -v iptables && command -v python3"
    " && docker compose version && docker buildx version && harbor --version"
)
#: A request target in origin form: a path with the characters of RFC 3986, then a query of visible ASCII characters.
REQUEST_TARGET = re.compile(r"(?P<path>/(?:[A-Za-z0-9._~!$&'()*+,;=:@/-]|%[0-9A-Fa-f]{2})*)(?P<query>\?[!\"$-~]*)?")
#: The methods of the routes that a round's scripts call.
ROUND_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "DELETE"})


class RoundTrials(ABC):
    """How the evaluation service makes the Harbor trial of each round.

    Values: ``image`` is the name of the round's image in the Docker engine that Harbor uses, or None when Harbor
    builds it from the task's ``environment/``. ``kinds`` holds the kinds of the round items that may run here.
    Purpose: ``RoundTrialWorker`` holds one. It writes the round's task with ``image`` and ``script_network``, then
    calls ``run`` with the values of ``secrets``. Another kind of machine for the rounds is another subclass.
    """

    image: ClassVar[str | None] = None
    kinds: ClassVar[tuple[str, ...]] = (RECIPE_ROUND_KIND,)

    @abstractmethod
    def script_network(self, reef: RoundNetwork) -> RoundNetwork:
        """The network that the round's task gives to its scripts, for the addresses ``reef`` at which this process
        reaches the round's routes."""

    @abstractmethod
    def secrets(self, manifest: RecipeManifest) -> Mapping[str, str]:
        """The value of each variable that ``src.secrets`` of ``manifest`` names. Raise ``RoundTrialError``, which names
        the variables, when this place of the trials cannot give one."""

    @abstractmethod
    def run(
        self,
        round_task: RoundTask,
        manifest: RecipeManifest,
        tokens: RoundTokens,
        jobs_path: Path,
        *,
        reef: RoundNetwork,
        secrets: Mapping[str, str],
        timeout_seconds: float,
    ) -> RoundTrial:
        """Run ``round_task`` once, and answer what it left in the new directory ``jobs_path``.

        ``reef`` is the network that ``script_network`` got for this round, and ``secrets`` what ``self.secrets``
        answered for ``manifest``. ``timeout_seconds`` covers the two scripts and all else that Harbor needs; its files
        can take longer to come back from another machine. A stop of the ``CURRENT_PROCESS_SCOPE`` stops the trial.
        Raise ``RoundTrialError`` for a trial that did not end: ``jobs_path`` can then hold the output that its scripts
        wrote before.
        """


class HostTrials(RoundTrials):
    """Run Harbor on this host, in the Harbor environment of the deployment's task sandboxes.

    Values: ``harbor`` is the Harbor program, a name on ``PATH`` or a path. ``environment`` is the Harbor environment
    of each trial. ``environ`` gives the value of each secret that a recipe names in ``src.secrets``.
    Purpose: the default of a deployment, without ``sandbox.recipe-rounds``. A ``docker`` environment leaves the
    network public, since Docker cannot enforce Harbor's allowlist.
    """

    def __init__(self, harbor: str, environment: str, environ: Mapping[str, str]) -> None:
        self.harbor = harbor
        self.environment = environment
        self.environ = dict(environ)

    def script_network(self, reef: RoundNetwork) -> RoundNetwork:
        return replace(reef, restricted=self.environment != "docker")

    def secrets(self, manifest: RecipeManifest) -> Mapping[str, str]:
        missing = sorted(set(manifest.src.secrets) - set(self.environ))
        if missing:
            raise RoundTrialError(f"the evaluation service has no value of the secrets {missing}")
        return {name: self.environ[name] for name in manifest.src.secrets}

    def run(
        self,
        round_task: RoundTask,
        manifest: RecipeManifest,
        tokens: RoundTokens,
        jobs_path: Path,
        *,
        reef: RoundNetwork,
        secrets: Mapping[str, str],
        timeout_seconds: float,
    ) -> RoundTrial:
        return run_round_trial(
            round_task,
            manifest,
            tokens,
            jobs_path,
            harbor=self.harbor,
            timeout_seconds=timeout_seconds,
            environment=self.environment,
            secrets=secrets,
        )


@dataclass(frozen=True)
class RoundRoutes(RelayDestination):
    """The routes of one round, for the relay of its sandbox: the paths below some base URLs, and nothing else.

    Values: ``bases`` holds one or more absolute http or https URLs without a query, each with a path that does not
    end with ``/``.
    Purpose: ``MachineTrials`` makes it from the round's network, so the scripts reach the round routes and the model
    routes of their scenario at the paths that Reef serves, on whatever address this process uses.

    The sandbox chooses the target, so ``url`` compares it as Reef's server reads it: it splits the path at each
    literal ``/`` and decodes each segment once. Below the base, it refuses a path that a server or a proxy could
    shorten or read in another way: a segment that is empty, ``.`` or ``..``, also before a ``;``, a backslash or a
    control character, however often it is encoded.
    """

    bases: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.bases:
            raise ValueError("the routes of a round need a base URL")
        for base in self.bases:
            parts = urlsplit(base)
            if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
                raise ValueError(f"{base} is not an absolute http or https URL without a query")
            if not parts.path or parts.path.endswith("/"):
                raise ValueError(f"{base} has no path, or one that ends with /")

    @classmethod
    def of(cls, network: RoundNetwork) -> RoundRoutes:
        """The routes that the scripts of a round call at the addresses of ``network``."""
        urls = (network.recipe_api_url, network.models_url, network.model_gateway_url)
        return cls(tuple(url for url in urls if url is not None))

    def url(self, method: str, target: object) -> str:
        if method not in ROUND_METHODS:
            raise ValueError("the relay of a round does not take this method")
        parsed = REQUEST_TARGET.fullmatch(target) if isinstance(target, str) else None
        if parsed is None:
            raise ValueError("the request target is not a path with an optional query")
        segments = parsed["path"].split("/")
        for base in self.bases:
            prefix = [unquote(segment) for segment in urlsplit(base).path.split("/")]
            below = segments[len(prefix) :]
            if below and [decoded(segment) for segment in segments[: len(prefix)]] == prefix:
                check_plain_path("/".join(below))
                return "/".join([base, *below]) + (parsed["query"] or "")
        raise ValueError("the relay of a round reaches the routes of that round only")


def decoded(text: str) -> str:
    """``text`` with its percent-encoding decoded once; ``ValueError`` when the bytes are not UTF-8."""
    return unquote(text, errors="strict")


def check_plain_path(path: str) -> None:
    """Raise ``ValueError`` unless each server reads the segments of the relative ``path`` as they stand
    (``RoundRoutes``). Decode ``path`` until nothing changes, and check it each time."""
    while True:
        segments = [segment.partition(";")[0] for segment in path.split("/")]
        if any(segment in ("", ".", "..") for segment in segments) or "\\" in path or not path.isprintable():
            raise ValueError("the path has an empty segment, a dot segment, a backslash or a control character")
        once_more = decoded(path)
        if once_more == path:
            return
        path = once_more


class MachineRound(ProcessScope):
    """The work of one round in its sandbox, on a daemon thread, and the one place that ends it (``finish``).

    Values: ``executor`` starts the sandbox, and ``work_directory`` gets a directory that only the thread uses.
    ``round_task``, ``manifest``, ``tokens`` and ``reef`` are those of ``RoundTrials.run``. ``harbor_end`` and ``limit``
    are times of ``time.monotonic``: Harbor ends before the first, and the round before the second. ``session`` is the
    sandbox, ``failure`` why Harbor failed, and ``jobs`` the thread's copy of its jobs directory; each is None before.
    ``done`` ends with the work. ``changed`` is set at the end of the work and at a stop, and ``left`` once ``finish``
    waits no longer.

    Purpose: a call to a cloud service can wait for minutes, and no thread can interrupt another in it. So ``finish``
    waits for the thread, for a stop of the scope of the round, to which this scope is attached, and for the limit. Then
    it deletes the sandbox, whatever call the thread is in. A thread that it leaves behind writes to its own directory
    only, and deletes that one, and also a sandbox that starts only then.
    """

    def __init__(
        self,
        executor: RemoteExecutor,
        work_directory: Path,
        round_task: RoundTask,
        manifest: RecipeManifest,
        tokens: RoundTokens,
        reef: RoundNetwork,
        timeout_seconds: float,
    ) -> None:
        super().__init__()
        self.executor = replace(executor, timeout_s=max(executor.timeout_s, timeout_seconds + COPY_SECONDS))
        self.work_directory = work_directory
        self.round_task = round_task
        self.manifest = manifest
        self.tokens = tokens
        self.reef = reef
        self.harbor_end = time.monotonic() + timeout_seconds
        self.limit = self.harbor_end + COPY_SECONDS
        self.session: RemoteSession | None = None
        self.session_lock = threading.Lock()
        self.failure: Exception | None = None
        self.jobs: Path | None = None
        self.done: Future[None] = Future()
        self.changed = threading.Event()
        self.left = threading.Event()

    def request_stop(self, *, grace_seconds: float | None = None) -> None:
        super().request_stop(grace_seconds=grace_seconds)
        self.changed.set()

    def finish(self, jobs_path: Path) -> None:
        """Start the work, wait for its end, and move Harbor's jobs directory to ``jobs_path``, also after a failed
        run. Raise the error of the work, or ``RoundTrialError`` after a stop or at the limit."""
        self.work_directory.mkdir(parents=True, exist_ok=True)
        own = Path(tempfile.mkdtemp(prefix="machine-", dir=self.work_directory))
        threading.Thread(
            target=copy_context().run, args=(self.work, own), name="reef-round-machine", daemon=True
        ).start()
        try:
            self.changed.wait(self.limit - time.monotonic())
            if self.done.done():
                if self.jobs is not None:
                    shutil.move(self.jobs, jobs_path)
                self.done.result()
            elif self.closed:
                raise RoundTrialError("the round's Harbor run was stopped")
            else:
                raise self.failure or RoundTrialError("the round's sandbox did not finish in time")
        finally:
            with self.session_lock:
                self.left.set()
            if self.session is not None:
                close(self.session)

    def work(self, own: Path) -> None:
        """Do the steps of the module docstring, and delete the directory ``own`` once ``finish`` no longer needs it."""
        try:
            session = self.open()
            self.prepare(session)
            self.run_harbor(session, own / "jobs")
        except (RoundTrialError, ProgramLaunchError, ProgramTimeoutError, ImportError, OSError) as exc:
            self.done.set_exception(exc)
        except BaseException as exc:
            # A fault of the code: the caller gets it, and the thread logs it.
            self.done.set_exception(exc)
            raise
        else:
            self.done.set_result(None)
        finally:
            self.changed.set()
            self.left.wait()
            shutil.rmtree(own, ignore_errors=True)

    def open(self) -> RemoteSession:
        """Start the sandbox. ``finish`` deletes it, unless it already left."""
        session = self.executor.open()
        with self.session_lock:
            if not self.left.is_set():
                self.session = session
                return session
        close(session)
        raise ProgramLaunchError("the round ended before its sandbox started")

    def prepare(self, session: RemoteSession) -> None:
        """Do steps 1 to 3 of the module docstring. The image's build must leave the scripts their own time."""
        session.write_tree(self.round_task.directory, MACHINE_TASK)
        session.start(START_DOCKER, as_root=True)
        run_step(session, "Docker did not start", WAIT_FOR_DOCKER, {}, DOCKER_START_SECONDS)

        scripts_seconds = self.manifest.src.timeout_seconds
        if self.manifest.tests is not None:
            scripts_seconds += self.manifest.tests.timeout_seconds
        build_seconds = self.harbor_end - time.monotonic() - scripts_seconds
        build = f"docker build --tag {ROUND_IMAGE} {MACHINE_TASK}/environment"
        run_step(session, "the round's image did not build", build, {}, build_seconds)

        # No script ran yet, and no token is in the sandbox.
        session.limit_network(self.manifest.src.egress)
        session.forward_to(RoundRoutes.of(self.reef), ROUND_PORT, TUNNEL_PORT_BASE, address=BRIDGE_ADDRESS)
        run_step(session, "the ports of the sandbox did not close", ONLY_THE_RELAY, {}, STEP_SECONDS)

    def run_harbor(self, session: RemoteSession, jobs: Path) -> None:
        """Run Harbor, and copy its jobs directory to ``jobs``. After a failed run too: the directory holds the output
        of the scripts. The error stays that of Harbor then, also when the copy fails."""
        options = ["--yes"] + ([] if self.round_task.runs_tests else ["--disable-verification"])
        harbor = harbor_command(
            "harbor", Path(MACHINE_TASK), "oracle", Path(MACHINE_JOBS), environment="docker", options=options
        )
        environment = {
            "TYPER_STANDARD_TRACEBACK": "1",
            SRC_TOKEN_VARIABLE: self.tokens.src,
            TESTS_TOKEN_VARIABLE: self.tokens.tests,
        }
        command = f"cd {MACHINE_TASK} && exec {shlex.join(harbor)}"
        try:
            run_step(
                session, "the round's Harbor run failed", command, environment, self.harbor_end - time.monotonic()
            )
        except (RoundTrialError, ProgramLaunchError) as exc:
            if self.left.is_set():
                raise
            self.failure = exc
        try:
            session.read_tree(MACHINE_JOBS, jobs, max_bytes=MAX_LEFT_BYTES, max_files=MAX_LEFT_FILES)
            self.jobs = jobs
        except (ProgramLaunchError, ProgramTimeoutError) as exc:
            if self.failure is None:
                raise
            logger.warning("the output of a failed recipe round was not copied: %s", exc)
        if self.failure is not None:
            raise self.failure


class MachineTrials(RoundTrials):
    """Run each round in a cloud sandbox of its own, which holds Docker and Harbor (the module docstring).

    Values: ``executor`` is a cloud sandbox provider that can limit the network of a running sandbox
    (``RemoteExecutor.limits_network``), with an image or template, without forwarded ports and without environment
    variables of its own (``reef.execution.sandbox.config.round_executor`` checks this). ``work_directory`` gets a
    directory for each round, which holds the files that come back until ``run`` moves them.
    Purpose: a deployment with ``sandbox.recipe-rounds``. Only the task directory and the two tokens go into the
    sandbox, so a recipe with ``src.secrets`` is refused. ``src`` and ``tests`` share the machine and its network.
    """

    image: ClassVar[str | None] = ROUND_IMAGE
    #: Also a round that was queued before the deployment got these sandboxes.
    kinds: ClassVar[tuple[str, ...]] = (ISOLATED_RECIPE_ROUND_KIND, RECIPE_ROUND_KIND)

    def __init__(self, executor: RemoteExecutor, work_directory: Path) -> None:
        self.executor = executor
        self.work_directory = work_directory

    def script_network(self, reef: RoundNetwork) -> RoundNetwork:
        def relayed(url: str) -> str:
            return f"http://{BRIDGE_ADDRESS}:{ROUND_PORT}{urlsplit(url).path}"

        gateway = reef.model_gateway_url
        return RoundNetwork(
            relayed(reef.recipe_api_url),
            relayed(reef.models_url),
            None if gateway is None else relayed(gateway),
            # The sandbox's own network is limited, not that of the containers in it.
            restricted=False,
        )

    def secrets(self, manifest: RecipeManifest) -> Mapping[str, str]:
        if manifest.src.secrets:
            raise RoundTrialError(
                f"a round in a sandbox of its own gets no secrets, and the recipe names {sorted(manifest.src.secrets)}"
            )
        return {}

    def check_image(self) -> None:
        """Start one sandbox and check that its image holds Docker and Harbor; raise ``SandboxUnavailableError``."""
        # Without an owner, the check does not stop the rounds of a process that still runs.
        executor = replace(self.executor, owner="", timeout_s=IMAGE_CHECK_SECONDS)
        try:
            session = executor.open()
            try:
                outcome = session.execute(CHECK_IMAGE, env={}, timeout=IMAGE_CHECK_SECONDS)
            finally:
                close(session)
        except (ImportError, ProgramLaunchError, ProgramTimeoutError) as exc:
            raise SandboxUnavailableError(f"the sandbox of sandbox.recipe-rounds did not start: {exc}") from exc
        if outcome.exit_code != 0:
            raise SandboxUnavailableError(
                "the image of sandbox.recipe-rounds needs Docker with Compose and buildx, python3 and Harbor: build it "
                f"from docker/Dockerfile.recipe-round ({failure_output(outcome.stdout, outcome.stderr)})"
            )

    def run(
        self,
        round_task: RoundTask,
        manifest: RecipeManifest,
        tokens: RoundTokens,
        jobs_path: Path,
        *,
        reef: RoundNetwork,
        secrets: Mapping[str, str],
        timeout_seconds: float,
    ) -> RoundTrial:
        if secrets:
            raise ValueError("a round in a sandbox of its own gets no secrets")
        if (round_task.directory / "environment" / "docker-compose.yaml").exists():
            raise RoundTrialError(
                "a round in a sandbox of its own builds environment/Dockerfile only: remove "
                "environment/docker-compose.yaml"
            )
        machine = MachineRound(self.executor, self.work_directory, round_task, manifest, tokens, reef, timeout_seconds)
        try:
            if (scope := CURRENT_PROCESS_SCOPE.get()) is not None:
                scope.attach(machine)
            machine.finish(jobs_path)
        except ProcessScopeClosedError as exc:
            raise RoundTrialError("the process scope is closing; the round did not start") from exc
        except (ProgramLaunchError, ProgramTimeoutError) as exc:
            raise RoundTrialError(f"the round's sandbox failed: {exc}") from exc
        return read_round_trial(jobs_path, manifest, runs_tests=round_task.runs_tests)


def run_step(session: RemoteSession, failure: str, command: str, env: Mapping[str, str], timeout: float) -> None:
    """Run ``command`` in the sandbox of ``session``. Raise ``RoundTrialError``, which starts with ``failure``, when it
    exits with an error or runs longer than ``timeout`` seconds."""
    if timeout <= 0:
        raise RoundTrialError(f"{failure}: no time was left for it")
    try:
        outcome = session.execute(command, env=env, timeout=timeout)
    except ProgramTimeoutError as exc:
        raise RoundTrialError(f"{failure}: it did not finish within {timeout:.0f} s") from exc
    if outcome.exit_code != 0:
        raise RoundTrialError(
            f"{failure}: exit code {outcome.exit_code}: {failure_output(outcome.stdout, outcome.stderr)}"
        )


def close(session: RemoteSession) -> None:
    """Delete the sandbox of ``session``. A provider that does not answer changes nothing of the round's result: its
    own timeout ends the sandbox."""
    try:
        session.close()
    except ProgramLaunchError:
        logger.exception("the sandbox of a recipe round was not deleted")


__all__ = ["HostTrials", "MachineTrials", "RoundRoutes", "RoundTrials"]
