"""Verified image descriptors carried by task template results."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self


#: The fields of the JSON object of one ``PreparedImage``: each one is required, and no other field is allowed.
PREPARED_IMAGE_FIELDS = ("directory", "source_image", "image", "template_id", "start", "ready")
#: One label of a registry host name.
HOST_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
#: A registry host and repository pinned by SHA-256 digest. The hostname must contain a dot, include a port,
#: or be ``localhost`` to identify an explicit registry in a Docker image reference.
IMAGE_REFERENCE = re.compile(
    rf"(?:(?:{HOST_LABEL}(?:\.{HOST_LABEL})+|localhost)(?::[0-9]+)?|{HOST_LABEL}:[0-9]+)"
    r"(?:/[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*)+"
    r"@sha256:[0-9a-f]{64}"
)

#: The JSON object of one ``PreparedImage`` (``PreparedImage.to_json``).
PreparedImageJson = dict[str, str | None]


@dataclass(frozen=True)
class PreparedImage:
    """One environment image of a task, which a deployment verified for one version of the task.

    Values: ``directory`` is the environment's directory in the task, a relative POSIX path whose parts are not
    empty, ``.`` or ``..``: ``environment``, ``tests``, or the directory of a step's verifier. ``source_image`` is
    the ``docker_image`` of that environment's config, or None when the config has none; with ``directory``, it
    tells apart two environments in one directory. ``image`` is the image by digest (``IMAGE_REFERENCE``).
    ``template_id`` is a template of the image in the sandbox service that was ready when the deployment checked it,
    or None. ``start`` is the command that the template started before its snapshot, and ``ready`` the command whose
    success ended that start; each is a non-empty string, or None when the template has none.
    Purpose: ``prepared_images_from_json`` reads a list of them, and a trial environment starts from the one of its
    directory and its ``docker_image`` (``select_prepared_image``).
    """

    directory: str
    source_image: str | None
    image: str
    template_id: str | None
    start: str | None
    ready: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.directory, str) or any(part in ("", ".", "..") for part in self.directory.split("/")):
            raise ValueError(f"a prepared image's directory must be a normalized task path, not {self.directory!r}")
        if not isinstance(self.image, str) or IMAGE_REFERENCE.fullmatch(self.image) is None:
            raise ValueError(
                "a prepared image must be host/repository@sha256:<digest>, whose registry host has a dot or a port "
                f"or is localhost, not {self.image!r}"
            )
        for name, value in (
            ("source_image", self.source_image),
            ("template_id", self.template_id),
            ("start", self.start),
            ("ready", self.ready),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"a prepared image's {name} must be a non-empty string or null")

    @classmethod
    def from_json(cls, value: object) -> Self:
        """The descriptor of the JSON object ``value``. Raise ``ValueError`` unless the object has exactly the
        fields of ``PREPARED_IMAGE_FIELDS``, with valid values."""
        if not isinstance(value, Mapping) or set(value) != set(PREPARED_IMAGE_FIELDS):
            fields = ", ".join(PREPARED_IMAGE_FIELDS)
            raise ValueError(f"a prepared image is a JSON object with exactly the fields {fields}")
        return cls(
            directory=value["directory"],
            source_image=value["source_image"],
            image=value["image"],
            template_id=value["template_id"],
            start=value["start"],
            ready=value["ready"],
        )

    def to_json(self) -> PreparedImageJson:
        """The JSON object of this descriptor, with each field, null too."""
        return {
            "directory": self.directory,
            "source_image": self.source_image,
            "image": self.image,
            "template_id": self.template_id,
            "start": self.start,
            "ready": self.ready,
        }


def prepared_images_from_json(value: object) -> tuple[PreparedImage, ...]:
    """The descriptors of the JSON list ``value``, in order. Raise ``ValueError`` unless it is a list of valid
    descriptors (``PreparedImage.from_json``) in which no two have the same directory and source image."""
    if not isinstance(value, list):
        raise ValueError("the prepared images of a task are a JSON list")
    images = tuple(PreparedImage.from_json(entry) for entry in value)
    keys = [(image.directory, image.source_image) for image in images]
    if len(set(keys)) != len(keys):
        raise ValueError("two prepared images of a task have the same directory and source image")
    return images
