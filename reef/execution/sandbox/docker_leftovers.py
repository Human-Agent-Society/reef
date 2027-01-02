"""Remove the Docker sandboxes of trials whose process was killed.

Harbor runs each environment of a trial as a Compose project and stops it when the trial ends. A process that ends by
SIGKILL stops nothing, and the containers have no time limit of their own. On E2B and Modal the sandbox's lifetime ends
them (``task_environment.trial_environment``).
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Collection

from harbor.environments.docker.docker import _sanitize_docker_compose_project_name as compose_project_name

logger = logging.getLogger(__name__)

#: The label with which Compose marks each container and network of a project.
PROJECT_LABEL = "com.docker.compose.project"
#: How long one Docker command may take. Stopping a container takes up to 10 seconds.
DOCKER_TIMEOUT_S = 60.0


def trial_projects(projects: Collection[str], trials: Collection[str]) -> list[str]:
    """The Compose projects of ``projects`` that belong to the trials named ``trials``, sorted.

    Harbor names a project after its trial's name, ``__`` and the environment, such as ``__env``.
    """
    prefixes = tuple(f"{compose_project_name(trial)}__" for trial in trials)
    return sorted({project for project in projects if project.startswith(prefixes)})


def docker(*arguments: str) -> str:
    done = subprocess.run(("docker", *arguments), capture_output=True, text=True, timeout=DOCKER_TIMEOUT_S, check=True)
    return done.stdout


def remove_leftover_trials(trials: Collection[str]) -> list[str]:
    """Remove the containers, networks and volumes that the ended trials named ``trials`` left, and return their
    Compose projects.

    Call it only for trials that no process runs. A Docker failure is logged, and the other projects are still removed:
    a leftover costs resources, and the caller's own trials report a Docker that does not work.
    """
    removed: list[str] = []
    if not trials:
        return removed
    try:
        label = f'{{{{.Label "{PROJECT_LABEL}"}}}}'
        found = [
            *docker("ps", "--all", "--filter", f"label={PROJECT_LABEL}", "--format", label).split(),
            *docker("network", "ls", "--filter", f"label={PROJECT_LABEL}", "--format", label).split(),
        ]
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("could not look for the sandboxes of killed trials: %s", exc)
        return removed
    for project in trial_projects(found, trials):
        try:
            docker("compose", "--project-name", project, "down", "--volumes", "--remove-orphans")
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("could not remove the sandbox %s of a killed trial: %s", project, exc)
        else:
            removed.append(project)
    if removed:
        logger.info("removed the sandboxes of %d killed trials: %s", len(removed), ", ".join(removed))
    return removed


__all__ = ["remove_leftover_trials", "trial_projects"]
