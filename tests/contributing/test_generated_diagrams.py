"""Each generated diagram of ``docs/assets`` is the output of its script, so nobody edits an SVG by hand."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parents[2] / "docs" / "assets"


@pytest.mark.acceptance
@pytest.mark.parametrize("script", sorted(path.name for path in ASSETS.glob("render_*.py")))
def test_a_diagram_is_the_output_of_its_script(tmp_path: Path, script: str) -> None:
    copy = tmp_path / "docs" / "assets"
    shutil.copytree(ASSETS, copy)
    drawn = {path.relative_to(copy): path.stat().st_mtime_ns for path in copy.rglob("*.svg")}
    subprocess.run([sys.executable, str(copy / script)], check=True, capture_output=True, text=True, timeout=120)
    written = [
        path.relative_to(copy)
        for path in copy.rglob("*.svg")
        if drawn.get(path.relative_to(copy)) != path.stat().st_mtime_ns
    ]
    assert written, f"{script} writes no diagram"
    stale = [
        str(name)
        for name in written
        if not (ASSETS / name).is_file() or (ASSETS / name).read_bytes() != (copy / name).read_bytes()
    ]
    assert not stale, f"change the script, then run: python docs/assets/{script}; it draws {stale}"
