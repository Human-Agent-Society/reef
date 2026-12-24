"""Write a task split manifest, the file that Reef reads with ``read_split_manifest``."""

from __future__ import annotations

import json
from pathlib import Path

from reef.core.tasks.split import MANIFEST_VERSION, TaskSplit


def write_split_manifest(path: Path, split: TaskSplit) -> None:
    """Write ``split`` to ``path`` as a version ``MANIFEST_VERSION`` split manifest."""
    document = {
        "version": MANIFEST_VERSION,
        "seed": split.seed,
        "eval_fraction": split.eval_fraction,
        "train": list(split.train),
        "eval": list(split.eval),
    }
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
