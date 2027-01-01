"""Graceful teardown of the default Linux task on Harbor 0.30."""

from pathlib import Path

from harbor.environments.docker.docker import DockerEnvironment


class DockerTrialEnvironment(DockerEnvironment):
    """Run Harbor's idle command under Docker's init so it receives SIGTERM during Compose teardown.

    Keep task and run overrides in charge of their own process tree. Adding this as a user Compose file
    would also change Harbor's capability checks for a single-container environment.
    """

    @property
    def _docker_compose_paths(self) -> list[Path]:
        paths = super()._docker_compose_paths
        if not self._is_windows_container and not self._uses_compose:
            paths.append(Path(__file__).with_name("docker-init.yaml"))
        return paths
