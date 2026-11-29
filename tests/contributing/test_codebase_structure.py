"""The codebase structure page maps every package of ``reef/``, and its diagram is the drawing of its table."""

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


PAGE = """Codebase structure
==================

Layers
------

- **Entry**: how a request reaches Reef.
- **Control**: the loaded scenarios.
- **Domain**: the capabilities.
- **Foundation**: the shared mechanisms.

Packages
--------

.. list-table::
   :header-rows: 1

   * - Package
     - Layer
     - Responsibility
   * - ``api``
     - Entry
     - The HTTP process. ``routes/`` holds the routes.
   * - ``core``
     - Foundation
     - Shared values.

Extending Reef
--------------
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
        f"reef/execution/ has no row in the package table of {structure.PAGE}",
        f"the row of api in {structure.PAGE} does not name its subpackage ``pages/``",
        f"the row of api in {structure.PAGE} names ``routes/``, which is not a subpackage of it",
        "reef/api/pages/__init__.py has no docstring: give the package's responsibility and contract",
        "reef/core/facade.py imports reef.Scenario: import the owning module, not the reef facade or the CLI",
        "reef/core/facade.py imports recipes.sao: reef never imports a method or an example",
        "reef/core/upward.py imports reef.api.pages: core (Foundation) imports from api (Entry), a higher layer",
    ]


@pytest.mark.unit
def test_a_diagram_that_is_not_the_drawing_of_the_table_is_reported(structure: ModuleType, repository: Path) -> None:
    write(repository / structure.PAGE, PAGE.replace("``routes/`` holds the routes.", "``routes/`` holds routes."))
    assert structure.check(repository) == []

    write(repository / structure.PAGE, PAGE.replace("``core``\n     - Foundation", "``core``\n     - Domain"))

    assert structure.check(repository) == [
        f"{diagram} is not the drawing of the package table; run: {structure.COMMAND}"
        for diagram in structure.DIAGRAMS.values()
    ]


@pytest.mark.unit
def test_an_unknown_layer_and_rows_out_of_layer_order_are_reported(structure: ModuleType, repository: Path) -> None:
    write(repository / structure.PAGE, PAGE.replace("``api``\n     - Entry", "``api``\n     - Service"))
    unknown = structure.check(repository)
    write(
        repository / structure.PAGE,
        PAGE.replace("     - Entry", "     - Foundation").replace(
            "``core``\n     - Foundation", "``core``\n     - Entry"
        ),
    )
    reversed_rows = structure.check(repository)

    assert f"{structure.PAGE}: the layer of api is 'Service', not one of Entry, Control, Domain, Foundation" in unknown
    assert (
        f"{structure.PAGE}: the rows of the package table must go from the top layer to the bottom one"
        in reversed_rows
    )


@pytest.mark.unit
def test_a_page_without_the_layer_list_is_refused(structure: ModuleType) -> None:
    with pytest.raises(structure.PageFormatError, match="must list Entry, Control, Domain, Foundation"):
        structure.read_structure(PAGE.replace("- **Control**: the loaded scenarios.\n", ""))
