"""Graceful teardown of the default Linux task on Harbor 0.30."""

from pathlib import Path

from harbor.environments.docker.docker import DockerEnvironment


class DockerTrialEnvironment(DockerEnvironment):
    """Run Harbor's idle command under Docker's init so it receives SIGTERM during Compose teardown.

    Task and run overrides stay in charge of their own process tree. Apply the overlay only while starting
    the container. Harbor classifies a task with an extra Compose file as a multi-service task when it
    sets up credentials and decides whether SSH is available.
    """

    async def start(self, force_build: bool) -> None:
        if self._is_windows_container or self._uses_compose:
            await super().start(force_build)
            return
        self.extra_docker_compose_paths.append(Path(__file__).with_name("docker-init.yaml"))
        try:
            await super().start(force_build)
        finally:
            self.extra_docker_compose_paths.pop()
