"""The check scripts of ``.github/scripts`` as modules."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

SCRIPTS = str(Path(__file__).resolve().parents[2] / ".github" / "scripts")


def check_script(name: str) -> ModuleType:
    """The module of the script ``name``, such as ``check_unused_code``. The directory stays on ``sys.path``, since a
    script can import another one."""
    if SCRIPTS not in sys.path:
        sys.path.insert(0, SCRIPTS)
    return importlib.import_module(name)
