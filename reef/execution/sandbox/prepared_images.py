"""Images a deployment has verified for a specific task version.

Evaluation receives image records from its template builder. Training reads them from a deployment-supplied
manifest. Each trial uses the task directory and source image to select the record for its environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from reef.core.values import strict_json_object
from reef.protocol.evaluation.images import (
    IMAGE_REFERENCE,
    PREPARED_IMAGE_FIELDS,
    PreparedImage,
    PreparedImageJson,
    prepared_images_from_json,
)


def select_prepared_image(
    images: Sequence[PreparedImage], task_directory: Path, environment_dir: Path, source_image: str | None
) -> PreparedImage | None:
    """The descriptor of ``images`` for the environment of the task at ``task_directory`` whose directory is
    ``environment_dir`` and whose config's ``docker_image`` is ``source_image``. A deployment may have rewritten
    the config to the verified digest. That digest must identify one descriptor in this directory.

    The environment's directory in the task is its path from the task's directory after both resolve their links, as
    a build reads them. An environment directory outside the task has no descriptor."""
    try:
        directory = Path(os.path.realpath(environment_dir)).relative_to(os.path.realpath(task_directory)).as_posix()
    except ValueError:
        return None
    candidates = [image for image in images if image.directory == directory]
    for image in candidates:
        if image.source_image == source_image:
            return image
    pinned = [image for image in candidates if image.image == source_image]
    return pinned[0] if len(pinned) == 1 else None


@dataclass(frozen=True)
class TaskImages:
    """The prepared images of the tasks of one run, by task directory.

    Values: ``by_task`` maps task directories to their descriptors. Each key is an absolute path in the form of
    ``os.path.abspath``: lexically normalized, with its links as they are. A task with an empty tuple has no prepared
    image.
    Purpose: a trusted caller makes one, ``from_manifest`` in a training process or ``of_task`` in an evaluation.
    ``TaskRolloutRunner`` gives each trial the descriptors of its task (``for_task``).
    """

    by_task: Mapping[str, tuple[PreparedImage, ...]]

    def __post_init__(self) -> None:
        for task, images in self.by_task.items():
            if not isinstance(task, str) or os.path.abspath(task) != task:
                raise ValueError(f"a task of prepared images is an absolute normalized path, not {task!r}")
            if not isinstance(images, tuple) or not all(isinstance(image, PreparedImage) for image in images):
                raise TypeError("the prepared images of a task are a tuple of PreparedImage")

    @classmethod
    def of_task(cls, task_path: Path, images: Sequence[PreparedImage]) -> Self:
        """The prepared images ``images`` of the one task at ``task_path``."""
        return cls({os.path.abspath(task_path): tuple(images)})

    def for_task(self, task_path: Path) -> tuple[PreparedImage, ...]:
        """The descriptors of the task at ``task_path``, found by the ``os.path.abspath`` of the path, never by the
        task's name alone. Raise ``ValueError`` for a task without an entry: a run with prepared images lists each of
        its tasks."""
        key = os.path.abspath(task_path)
        if key not in self.by_task:
            raise ValueError(f"the prepared task images list no task at {key}")
        return self.by_task[key]

    def has_images(self, task_path: Path) -> bool:
        """Whether the task at ``task_path`` has an entry with one or more descriptors (``for_task``)."""
        return bool(self.by_task.get(os.path.abspath(task_path)))

    @classmethod
    def from_manifest(cls, manifest: Path) -> Self:
        """The prepared images of the manifest file ``manifest``: a JSON object that maps each absolute task path of
        the run to its JSON list of descriptors (``prepared_images_from_json``). Raise ``OSError`` for a file that
        cannot be read, and ``ValueError`` for one that is not such an object or that names one task twice."""
        try:
            value = strict_json_object(manifest.read_bytes())
        except ValueError as error:
            raise ValueError(f"invalid JSON task image manifest: {error}") from error
        by_task: dict[str, tuple[PreparedImage, ...]] = {}
        for task, images in value.items():
            if not os.path.isabs(task):
                raise ValueError(f"the task image manifest names the task path {task!r}, which is not absolute")
            key = os.path.normpath(task)
            if key in by_task:
                raise ValueError(f"the task image manifest names the task {key} twice")
            by_task[key] = prepared_images_from_json(images)
        return cls(by_task)


__all__ = [
    "IMAGE_REFERENCE",
    "PREPARED_IMAGE_FIELDS",
    "PreparedImage",
    "PreparedImageJson",
    "TaskImages",
    "prepared_images_from_json",
    "select_prepared_image",
]
