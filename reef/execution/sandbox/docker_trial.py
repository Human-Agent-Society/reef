"""Start and graceful teardown of the default Linux task on Harbor's Docker environment."""

import asyncio
import contextlib
import sys
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import override

from harbor.constants import MAIN_SERVICE_NAME
from harbor.environments.base import EnvironmentPath, ExecResult, OutputCallback
from harbor.environments.docker.docker import DockerEnvironment, _sanitize_docker_compose_project_name
from harbor.environments.docker.runtime import DOCKER_RUNTIME, ContainerRuntime

#: The exit code of a command that SIGTERM ended.
TERMINATED = 143
#: Runs its arguments with the exit codes 0 and ``TERMINATED`` swapped, and ``DockerTrialEnvironment.exec`` swaps them
#: back. The client of ``docker exec`` also ends with 0 when a signal stops it while the command still runs, such as
#: at the stop of Reef's service. Only with the swap does that read as an ended command and not as a success. The
#: shell's own error output is closed, so it reports no signal that ended the command. It outlives a SIGTERM that the
#: command sends to its whole process group, such as ``kill 0``: its own end by that signal would read as a success.
#: Harbor's commands need bash anyway, and sh drops variables such as ``a.b`` from the environment. In its POSIX mode
#: bash leaves the file of ``BASH_ENV`` to the command's own shell.
SWAP_EXIT_CODES = (
    "bash",
    "--posix",
    "-c",
    (
        'exec 3>&2 2>/dev/null; trap : TERM; ("$@" 2>&3 3>&-) && code=0 || code=$?; '
        f"case $code in 0) exit {TERMINATED};; {TERMINATED}) exit 0;; esac; exit $code"
    ),
    "bash",
)


class LoneContainerRuntime(ContainerRuntime):
    """Docker for a trial of one container: ``up`` ends as soon as the container runs.

    Purpose: ``docker compose up --wait`` looks at the containers every 500 ms, so it ends about half a second after
    the container runs, and a container without a health check has nothing else to wait for.
    """

    @property
    @override
    def up_args(self) -> list[str]:
        return ["--detach"]


LONE_CONTAINER_RUNTIME = LoneContainerRuntime(engine=DOCKER_RUNTIME.engine, compose=DOCKER_RUNTIME.compose)
#: Whether the current task starts a trial of one container. Harbor asks the class for its runtime, not the trial.
STARTS_ONE_CONTAINER: ContextVar[bool] = ContextVar("starts_one_container", default=False)


class DockerTrialEnvironment(DockerEnvironment):
    """Run Harbor's idle command under Docker's init so it receives SIGTERM during Compose teardown.

    Task and run overrides stay in charge of their own process tree. Apply the overlay only while starting
    the container. Harbor classifies a task with an extra Compose file as a multi-service task when it
    sets up credentials and decides whether SSH is available.

    A command in the task's container, and a copy into it, go to the Docker engine by the container's ID. Harbor uses
    Compose for them, which reads its files and looks the container up again each time: about 50 ms of each call.
    """

    #: Whether the container was started and nobody waited for its health yet.
    awaits_health = False
    #: The ID of the task's container, from its first command on. A start makes another container.
    container_id = ""

    @classmethod
    @override
    def runtime(cls) -> ContainerRuntime:
        return LONE_CONTAINER_RUNTIME if STARTS_ONE_CONTAINER.get() else super().runtime()

    @override
    async def start(self, force_build: bool) -> None:
        self.container_id = ""
        if self._is_windows_container or self._uses_compose:
            await super().start(force_build)
            return
        self.extra_docker_compose_paths.append(Path(__file__).with_name("docker-init.yaml"))
        # The container that controls a task's network is a second one, and Harbor waits for its health.
        is_alone = not self._enable_egress_control
        token = STARTS_ONE_CONTAINER.set(is_alone)
        self.awaits_health = is_alone
        try:
            await super().start(force_build)
            # A container can end after the first look at it.
            self.awaits_health = is_alone
            await self.wait_for_health()
        finally:
            STARTS_ONE_CONTAINER.reset(token)
            self.extra_docker_compose_paths.pop()

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        # Harbor's start uploads the task's files, and the image's own start may still write to the same directory.
        await self.wait_for_health()
        # Harbor first copies a directory that the container can change to a place that the container cannot reach.
        # On a Windows host it also corrects the line ends of scripts.
        if sys.platform != "win32" and await self.main_container():
            is_shared = self._platform._bind_mount_containing(source_dir) is not None
            # The "/." copies what is in the directory.
            if not is_shared and await self.copied_in(source_dir, target_dir, suffix="/."):
                return
        await super().upload_dir(source_dir, target_dir)

    @override
    async def ensure_dirs(self, dirs: Sequence[EnvironmentPath], *, chmod: bool = True) -> ExecResult | None:
        # Harbor's start ends with this call.
        await self.wait_for_health()
        return await super().ensure_dirs(dirs, chmod=chmod)

    async def wait_for_health(self) -> None:
        """After a start, let Compose wait when the image has a health check, or report why the container ended."""
        if not self.awaits_health:
            return
        self.awaits_health = False
        status = await self.container_status()
        # The engine adds the health in parentheses, such as "Up 1 second (health: starting)".
        if status and ("(" not in status or status.endswith("(healthy)")):
            return
        # Compose leaves a running container as it is. It starts an ended one again, and raises its exit code.
        await self._run_docker_compose_command(["up", *DOCKER_RUNTIME.up_args])
        if not status:
            raise RuntimeError("the task's container ended while it started")

    async def container_status(self) -> str:
        """The engine's status of the trial's container, or "" when it does not run."""
        project = _sanitize_docker_compose_project_name(self.session_id)
        process = await asyncio.create_subprocess_exec(
            *self._engine_cmd(
                "ps", "--filter", f"label=com.docker.compose.project={project}", "--format", "{{.Status}}"
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        output, _ = await process.communicate()
        return output.decode(errors="replace").strip()

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        container = await self.main_container()
        if not container:
            return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
        arguments = ["exec"]
        if directory := cwd or self.task_env_config.workdir:
            arguments += ["-w", directory]
        for name, value in (self._merge_env(env) or {}).items():
            arguments += ["-e", f"{name}={value}"]
        if (account := self._resolve_user(user)) is not None:
            arguments += ["-u", str(account)]
        shell = self._platform.exec_shell_args(command)
        result = await self.engine(
            [*arguments, container, *SWAP_EXIT_CODES, *shell],
            timeout_sec=timeout_sec,
            on_output=self._output_callback(),
        )
        code = {0: TERMINATED, TERMINATED: 0}.get(result.return_code, result.return_code)
        return result.model_copy(update={"return_code": code})

    @override
    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        if not await self.copied_in(source_path, target_path):
            await super().upload_file(source_path, target_path)

    async def copied_in(self, source: Path | str, target: str, suffix: str = "") -> bool:
        """Whether the engine copied ``source`` of this host to ``target`` in the container. Harbor has another way
        for a container that refuses the copy, and for a Windows container."""
        container = await self.main_container()
        if not container:
            return False
        # An absolute path drops a "/." at its end, so the suffix comes after.
        path = f"{self._platform._compose_host_path(source)}{suffix}"
        copied = await self.engine(["cp", path, f"{container}:{target}"])
        return copied.return_code == 0

    async def main_container(self) -> str:
        """The ID of the task's Linux container, or "" when there is none and Harbor has to answer for it."""
        if not self.container_id and not self._is_windows_container:
            with contextlib.suppress(RuntimeError):
                self.container_id = await self._platform._resolve_service_container(MAIN_SERVICE_NAME)
        return self.container_id

    async def engine(
        self, arguments: list[str], timeout_sec: int | None = None, on_output: OutputCallback | None = None
    ) -> ExecResult:
        """Run one command of the engine's client, with its output and its time limit as Harbor gives them."""
        process = await asyncio.create_subprocess_exec(
            *self._engine_cmd(*arguments),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        if on_output is None:
            return await self._collect_buffered_output(process, timeout_sec=timeout_sec)
        return await self._collect_streamed_output(
            process, timeout_sec=timeout_sec, stdin_data=None, on_output=on_output
        )
