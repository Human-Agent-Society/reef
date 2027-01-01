"""Each generated diagram of ``docs/assets`` is the output of its script, so nobody edits an SVG by hand."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

ASSETS = Path(__file__).resolve().parents[2] / "docs" / "assets"


@pytest.mark.integration
@pytest.mark.parametrize("script", sorted(path.name for path in ASSETS.glob("render_*.py")))
def test_each_renderer_recreates_missing_and_stale_diagrams_without_touching_another_script(
    tmp_path: Path, script: str
) -> None:
    copy = tmp_path / "docs" / "assets"
    shutil.copytree(ASSETS, copy)
    expected = {path.relative_to(ASSETS): path.read_bytes() for path in ASSETS.rglob("*.svg")}
    for name in expected:
        (copy / name).unlink()

    def render():
        subprocess.run(
            [sys.executable, str(copy / script)], cwd=tmp_path, check=True, capture_output=True, text=True, timeout=120
        )
        return {path.relative_to(copy): path.read_bytes() for path in copy.rglob("*.svg")}

    drawn = render()
    outputs = {
        "render_architecture.py": ("architecture",),
        "render_service_architecture.py": ("services",),
        "render_harness_guides.py": ("reef-overview", "harness-adapter-modes"),
        "render_recipe_guides.py": ("reef-loop", "recipe-by-service", "production-choices", "production-interfaces"),
    }
    assert set(drawn) == {Path(f"{stem}-{theme}.svg") for stem in outputs[script] for theme in ("light", "dark")}
    for name, content in drawn.items():
        assert content == expected[name], name
        assert ElementTree.fromstring(content).tag.endswith("}svg")
    for name, content in expected.items():
        (copy / name).write_bytes(b"stale" if name in drawn else content)
    assert render() == expected
