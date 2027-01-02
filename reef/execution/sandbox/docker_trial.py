"""Start and graceful teardown of the default Linux task on Harbor's Docker environment."""

import asyncio
from contextvars import ContextVar
from pathlib import Path
from typing import override

from harbor.environments.docker.docker import DockerEnvironment, _sanitize_docker_compose_project_name
from harbor.environments.docker.runtime import DOCKER_RUNTIME, ContainerRuntime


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
    """

    @classmethod
    @override
    def runtime(cls) -> ContainerRuntime:
        return LONE_CONTAINER_RUNTIME if STARTS_ONE_CONTAINER.get() else super().runtime()

    @override
    async def start(self, force_build: bool) -> None:
        if self._is_windows_container or self._uses_compose:
            await super().start(force_build)
            return
        self.extra_docker_compose_paths.append(Path(__file__).with_name("docker-init.yaml"))
        # The sidecar that controls a task's network is a second container, and Harbor waits for its health.
        is_alone = not self._enable_egress_control
        token = STARTS_ONE_CONTAINER.set(is_alone)
        try:
            await super().start(force_build)
            if is_alone:
                await self.wait_for_health()
        finally:
            STARTS_ONE_CONTAINER.reset(token)
            self.extra_docker_compose_paths.pop()

    async def wait_for_health(self) -> None:
        """Let Compose wait when the image has a health check, or report why the container no longer runs."""
        status = await self.container_status()
        # The engine adds the health in parentheses, such as "Up 1 second (health: starting)".
        if status and "(" not in status:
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
