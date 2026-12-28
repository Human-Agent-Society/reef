"""The terminus adapter of the cookbook, seen by the tests as installed.

Installing ``recipes/meta_harness/examples/terminus`` registers its adapter on the ``reef.harness_adapters`` entry point group.
``register_terminus`` puts the package ``reef_terminus`` on the import path, with a distribution record that declares that
entry point, so ``get_adapter("terminus")`` resolves as it does after an install. The cookbook's tests and the Reefine
method's tests call it from their ``conftest.py``.
"""

from __future__ import annotations

import functools
import sys
import tempfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "recipes" / "meta_harness" / "examples" / "terminus"


@functools.cache
def register_terminus() -> None:
    """Put ``reef_terminus`` and its distribution record on the import path, once in a process."""
    root = Path(tempfile.mkdtemp(prefix="reef-terminus-"))
    (root / "reef_terminus").symlink_to(PACKAGE / "reef_terminus", target_is_directory=True)
    distribution = root / "reef_terminus-0.1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text("Name: reef-terminus\nVersion: 0.1.0\n")
    (distribution / "entry_points.txt").write_text("[reef.harness_adapters]\nterminus = reef_terminus:descriptor\n")
    sys.path.insert(0, str(root))
