"""The image of a round's sandbox, docker/Dockerfile.recipe-round, fits the Reef that starts it."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (REPO_ROOT / "docker" / "Dockerfile.recipe-round").read_text()


def test_the_image_installs_the_harbor_that_reef_pins() -> None:
    """The evaluation service writes the task and reads the trial with its own Harbor."""
    dependencies = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    [pinned] = [dependency for dependency in dependencies if dependency.startswith("harbor==")]
    assert re.findall(r"harbor==[0-9.]+", DOCKERFILE) == [pinned]


def test_a_template_builder_without_copy_steps_and_docker_flags_of_reef_take_the_image() -> None:
    assert not re.search(r"^\s*(COPY|ADD)\b", DOCKERFILE, re.MULTILINE)
    # Reef starts dockerd with its own --bip: dockerd refuses the same option in a configuration file.
    assert not re.search(r"^RUN .*daemon\.json", DOCKERFILE, re.MULTILINE)
