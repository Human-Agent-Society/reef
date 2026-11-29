"""``reef/README.md`` maps every package of ``reef/``, and its diagram is the drawing of its table."""

import importlib
import shutil
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def structure(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / ".github/scripts"))
    return importlib.import_module("check_codebase_structure")


PAGE = """# The reef package

## Packages

```text
reef/
  Entry         how a request reaches Reef
    api/        the HTTP process
      routes/   the routes
  Control       the loaded scenarios
  Domain        the capabilities
  Foundation    the shared mechanisms
    core/       shared values
```

## Change the structure
"""


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repository(tmp_path: Path, structure: ModuleType) -> Path:
    write(tmp_path / structure.PAGE, PAGE)
    write(tmp_path / "reef/__init__.py", '"""Reef."""\n')
    write(tmp_path / "reef/api/__init__.py", '"""HTTP."""\nfrom reef.core import values\n')
    write(tmp_path / "reef/api/routes/__init__.py", '"""Routes."""\n')
    write(tmp_path / "reef/core/__init__.py", '"""Values."""\n')
    write(tmp_path / "reef/core/values.py", "VALUE = 1\n")
    for theme, diagram in structure.DIAGRAMS.items():
        page = structure.read_structure(PAGE)
        write(tmp_path / diagram, structure.render(page, theme))
    return tmp_path


@pytest.mark.unit
def test_the_page_and_the_diagrams_agree_with_the_code(structure: ModuleType) -> None:
    assert structure.check(REPO_ROOT) == []


@pytest.mark.unit
def test_a_tree_that_agrees_with_its_page_passes(structure: ModuleType, repository: Path) -> None:
    assert structure.check(repository) == []


@pytest.mark.unit
def test_each_disagreement_with_the_code_is_reported(structure: ModuleType, repository: Path) -> None:
    write(repository / "reef/execution/__init__.py", '"""Workers."""\n')
    shutil.rmtree(repository / "reef/api/routes")
    write(repository / "reef/api/pages/__init__.py", "")
    write(repository / "reef/core/upward.py", "def load():\n    from reef.api import pages\n")
    write(repository / "reef/core/facade.py", "from reef import Scenario\nimport recipes.sao\n")

    errors = structure.check(repository)

    assert errors == [
        f"reef/execution/ has no line in the tree of {structure.PAGE}",
        f"the tree of {structure.PAGE} has no line for reef/api/pages/",
        f"the tree of {structure.PAGE} names reef/api/routes/, which is not a subpackage",
        "reef/api/pages/__init__.py has no docstring: give the package's responsibility and contract",
        "reef/core/facade.py imports reef.Scenario: import the owning module, not the reef facade or the CLI",
        "reef/core/facade.py imports recipes.sao: reef never imports a method or an example",
        "reef/core/upward.py imports reef.api.pages: core (Foundation) imports from api (Entry), a higher layer",
    ]


@pytest.mark.unit
def test_a_tree_out_of_line_and_a_stale_diagram_are_reported(structure: ModuleType, repository: Path) -> None:
    write(repository / structure.PAGE, PAGE.replace("api/        the HTTP", "api/  the HTTP"))
    misaligned = structure.check(repository)
    write(repository / structure.PAGE, PAGE.replace("the HTTP process", "the HTTP process of each service"))
    reworded = structure.check(repository)
    moved = PAGE.replace(
        "  Foundation    the shared mechanisms\n    core/       shared values\n",
        "  Foundation    the shared mechanisms\n",
    )
    write(
        repository / structure.PAGE,
        moved.replace(
            "  Domain        the capabilities\n", "  Domain        the capabilities\n    core/       shared values\n"
        ),
    )
    stale = structure.check(repository)

    assert misaligned == [f"the tree of {structure.PAGE} is not aligned; run: {structure.COMMAND}"]
    assert reworded == []
    assert stale == [
        f"{diagram} is not the drawing of the tree of {structure.PAGE}; run: {structure.COMMAND}"
        for diagram in structure.DIAGRAMS.values()
    ]


@pytest.mark.unit
def test_a_tree_with_a_missing_layer_or_a_bad_indent_is_refused(structure: ModuleType) -> None:
    with pytest.raises(structure.PageFormatError, match="must have the layers Entry, Control, Domain, Foundation"):
        structure.read_structure(PAGE.replace("  Control       the loaded scenarios\n", ""))
    with pytest.raises(structure.PageFormatError, match="a package 4 and a subpackage 6"):
        structure.read_structure(PAGE.replace("    api/ ", "     api/"))
