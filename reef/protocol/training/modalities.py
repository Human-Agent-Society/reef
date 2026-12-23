"""The modalities of a training job: what its data holds, and what its backend and its training image train on.

A job states the modalities of its data (``JobData.modalities``). A backend states the ones that its jobs can train on
(``TrainingBackendFacts.modalities``), and a training image states its own. A job runs only where each of its
modalities trains, so nothing trains on the text of a message without its image. Every job and every backend has
``text``. ``reef.protocol.training.images`` says which images can train.
"""

from __future__ import annotations

from typing import Any

#: Every modality that a job's data can have.
MODALITIES = frozenset({"text", "image"})
TEXT_ONLY = frozenset({"text"})
TEXT_AND_IMAGES = frozenset({"text", "image"})


def check_modalities(value: Any, owner: str) -> None:
    """Raise ``ValueError``, which names ``owner``, unless ``value`` is a frozenset of ``MODALITIES`` with ``text``."""
    if not isinstance(value, frozenset) or not TEXT_ONLY <= value <= MODALITIES:
        raise ValueError(f"{owner} must be a frozenset of {sorted(MODALITIES)} that holds text, got {value!r}")


__all__ = ["MODALITIES", "TEXT_AND_IMAGES", "TEXT_ONLY", "check_modalities"]
