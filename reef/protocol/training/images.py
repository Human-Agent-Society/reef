"""The images of a training job: which image parts a trajectory can hold, and which of them can train.

A job holds images when one of its trajectories does (``JobData.holds_images``). The job runs only where its images
train: on a backend that states ``TrainingBackendFacts.trains_images``, and, for a backend whose jobs name a training
image, on one that says so. Nothing trains on the text of a message without its image.
"""

from __future__ import annotations

import base64
import mimetypes
from collections.abc import Iterator, Mapping
from typing import Any

#: The media types of an image in an ATIF trajectory. Each of them can train.
ATIF_IMAGE_TYPES = ("image/jpeg", "image/png", "image/gif", "image/webp")
#: The part types of an image. Reef's ATIF form keeps an image of the first three as an image part.
MESSAGE_IMAGE_TYPES = ("image", "image_url", "input_image")
IMAGE_TYPES = (*MESSAGE_IMAGE_TYPES, "computer_screenshot", "image_generation_call")


def image_path(part: Mapping[str, Any]) -> tuple[str, str] | None:
    """The ``(media_type, path)`` of a provider image part that ATIF can name, or ``None``."""
    source = part.get("source")
    image_url = part.get("image_url")
    path = image_url.get("url") if isinstance(image_url, Mapping) else image_url
    if isinstance(source, Mapping):
        if source.get("type") == "base64":
            path = f"data:{source.get('media_type')};base64,{source.get('data')}"
        else:
            path = path or source.get("url") or source.get("path")
    if not isinstance(path, str):
        return None
    media_type = (source.get("media_type") if isinstance(source, Mapping) else None) or (
        path[5:].split(";", 1)[0] if path.startswith("data:") else mimetypes.guess_type(path.split("?", 1)[0])[0]
    )
    return (media_type, path) if media_type in ATIF_IMAGE_TYPES else None


def image_parts(payload: Mapping[str, object]) -> Iterator[Mapping[str, Any]]:
    """Each image part of the provider conversation fields or the ATIF steps of ``payload``, in no given order.

    Only conversation fields are searched; metadata, tool definitions and tool arguments are ignored.
    """
    pending = [
        payload.get(key) for key in ("messages", "input", "prompt", "system", "instructions", "response", "steps")
    ]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, Mapping):
            if value.get("type") in IMAGE_TYPES:
                yield value
                continue
            pending.extend(
                value.get(key)
                for key in ("content", "output", "source", "message", "choices", "observation", "results")
            )


def has_image_content(payload: Mapping[str, object]) -> bool:
    """Whether provider conversation fields or ATIF steps contain an image part (``image_parts``)."""
    return next(image_parts(payload), None) is not None


def check_training_image(part: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` unless a job can train on the image part ``part``: a part of ``MESSAGE_IMAGE_TYPES``
    that holds its bytes, as a base64 ``data:`` URI of a type of ``ATIF_IMAGE_TYPES``.

    A job reads its data only, so an address or a file path names an image that the job does not have.
    """
    image = image_path(part) if part.get("type") in MESSAGE_IMAGE_TYPES else None
    if image is None:
        raise ValueError(f"an image that trains is one of {', '.join(ATIF_IMAGE_TYPES)}")
    head, separator, data = image[1].partition(";base64,")
    if not separator or head.partition(";")[0].removeprefix("data:") not in ATIF_IMAGE_TYPES:
        raise ValueError("an image that trains holds its bytes as a base64 data: URI, not an address or a path")
    try:
        content = base64.b64decode(data, validate=True)
    except ValueError as exc:
        raise ValueError(f"an image that trains has valid base64 data: {exc}") from exc
    if not content:
        raise ValueError("an image that trains is not empty")


__all__ = [
    "ATIF_IMAGE_TYPES",
    "IMAGE_TYPES",
    "MESSAGE_IMAGE_TYPES",
    "check_training_image",
    "has_image_content",
    "image_parts",
    "image_path",
]
