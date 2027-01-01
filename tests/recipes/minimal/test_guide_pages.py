"""The guide pages whose Python blocks quote the tests of this directory and the cookbook, but that have no YAML
block for ``test_minimal_recipe.py`` to check: each Python block is a run of lines of a module of the repository."""

from pathlib import Path

import pytest
from tests.support.guide_code_blocks import code_blocks, holds, stripped_lines

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.property
def test_each_python_block_of_write_an_algorithm_is_code_of_the_repository():
    page = (REPO_ROOT / "docs" / "developer-guide" / "write-an-algorithm.rst").read_text(encoding="utf-8")
    modules = [
        stripped_lines(path.read_text(encoding="utf-8"))
        for directory in ("recipes", "tests/recipes", "reef")
        for path in (REPO_ROOT / directory).rglob("*.py")
    ]
    blocks = code_blocks(page, "python")
    assert blocks
    for block in blocks:
        assert any(holds(lines, stripped_lines(block)) for lines in modules), block
