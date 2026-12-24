"""The file names and the training metadata of a Hugging Face PEFT adapter that Reef's training exports.

An exported adapter holds ``adapter_config.json``, its weights and ``reef-adapter.json``: the training metadata with
the base model, the PEFT settings, the training step and a checksum of each file (``adapter_metadata_text``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path


ADAPTER_CONFIG = "adapter_config.json"
#: Training metadata Reef writes beside the PEFT files. Loaders ignore files
#: they do not know, so an artifact carrying it still loads with plain
#: ``transformers`` + ``peft``.
ADAPTER_METADATA = "reef-adapter.json"
#: Increase this when a field changes meaning. A reader that does not know
#: the schema refuses the artifact instead of checking it against wrong rules.
METADATA_SCHEMA = 1


def adapter_metadata_text(
    *,
    base_model: str,
    tokenizer: Mapping[str, str],
    peft: Mapping[str, object],
    dtype: str | None,
    rollout_id: int,
    files: Mapping[str, str],
) -> str:
    """Encode Reef training metadata with the checksums of the exported PEFT files."""
    metadata = {
        "schema": METADATA_SCHEMA,
        "base_model": {"name_or_path": base_model, "tokenizer": dict(tokenizer)},
        "peft": dict(peft),
        "dtype": dtype,
        "source": {"rollout_id": rollout_id},
        "files": dict(files),
    }
    return json.dumps(metadata, indent=2, sort_keys=True) + "\n"


def file_sha256(path: Path) -> str:
    """SHA-256 hex digest of one artifact file, streamed so a large adapter is never read whole."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


__all__ = [
    "ADAPTER_CONFIG",
    "ADAPTER_METADATA",
    "METADATA_SCHEMA",
    "adapter_metadata_text",
    "file_sha256",
]
