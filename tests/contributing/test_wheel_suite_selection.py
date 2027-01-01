"""The package job skips the installed-wheel contracts only for changes that cannot make the wheel differ."""

import importlib
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
from hypothesis import given
from hypothesis import strategies as st

BASE_MODULE = "import json\n\nfrom reef.core import values\n\n\ndef read(text):\n    return json.loads(text)\n"
#: Files that git tracks in the checkout of these tests.
CHECKOUT = ("README.md", ".gitignore", "docs/index.rst", "docs/assets/fonts/OFL-DM-Mono.txt", "reef/core/example.py")


@pytest.fixture
def selection(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / ".github/scripts"))
    return importlib.import_module("select_wheel_suite")


def modified(selection: ModuleType, path: str) -> object:
    return selection.ChangedPath("M", path, path)


def test_changes_outside_the_package_and_its_inputs_skip_the_contracts(selection: ModuleType) -> None:
    changes = [modified(selection, path) for path in ("tests/api/test_scenario_api.py", "docs/index.rst")]
    changes.append(selection.ChangedPath("A", "recipes/sao/notes.md", "recipes/sao/notes.md"))
    assert selection.wheel_suite(changes, {}, frozenset(), CHECKOUT) == selection.Selection(full=False, reasons=())


def test_a_module_edit_with_known_imports_skips_the_contracts(selection: ModuleType) -> None:
    head = (
        BASE_MODULE.replace("json.loads(text)", "json.loads(open(text, 'rb').read() or text.open('rb').read())")
        + "import os\n"
    )
    result = selection.wheel_suite(
        [modified(selection, "reef/core/example.py")],
        {"reef/core/example.py": (BASE_MODULE, head)},
        frozenset(),
        CHECKOUT,
    )
    assert result.full is False


@pytest.mark.parametrize(
    ("status", "path", "previous_path"),
    [
        ("A", "reef/harness/adapters/pi/new.ts", "reef/harness/adapters/pi/new.ts"),
        ("D", "reef/harness/adapters/pi/old.ts", "reef/harness/adapters/pi/old.ts"),
        ("R", "reef/core/table.py", "reef/core/table.yaml"),
        ("M", "reef/harness/adapters/pi/adapter.yaml", "reef/harness/adapters/pi/adapter.yaml"),
        ("M", "pyproject.toml", "pyproject.toml"),
        ("M", "third_party/reef-client", "third_party/reef-client"),
        ("M", "tests/packaging/wheel-tests.txt", "tests/packaging/wheel-tests.txt"),
        ("M", ".github/workflows/ci.yml", ".github/workflows/ci.yml"),
    ],
)
def test_changes_to_the_shipped_files_or_packaging_run_every_contract(
    selection: ModuleType, status: str, path: str, previous_path: str
) -> None:
    result = selection.wheel_suite([selection.ChangedPath(status, path, previous_path)], {}, frozenset(), CHECKOUT)
    assert result.full is True
    assert len(result.reasons) == 1


@pytest.mark.parametrize(
    ("status", "path", "previous_path"),
    [
        ("A", "reef/core/new.py", "reef/core/new.py"),
        ("D", "reef/core/old.py", "reef/core/old.py"),
        ("R", "reef/core/new.py", "reef/core/old.py"),
        ("C", "reef/core/copy.py", "reef/core/original.py"),
    ],
)
def test_a_new_moved_or_removed_module_runs_the_contracts_only_for_what_it_adds(
    selection: ModuleType, status: str, path: str, previous_path: str
) -> None:
    """The package job checks on every change that the wheel ships the tracked files."""
    change = selection.ChangedPath(status, path, previous_path)
    base = "" if status == "A" else BASE_MODULE
    assert selection.needs_sources(change, frozenset()) is (status != "D")
    assert selection.wheel_suite([change], {path: (base, BASE_MODULE)}, frozenset(), CHECKOUT).full is False
    if status != "D":
        needy = {path: (base, BASE_MODULE + "import numpy\n")}
        assert selection.wheel_suite([change], needy, frozenset(), CHECKOUT).full is True
        assert selection.wheel_suite([change], {}, frozenset(), CHECKOUT).full is True


@pytest.mark.parametrize(
    "added",
    [
        "import numpy\n",
        "def late():\n    from openai import OpenAI\n",
        "TEMPLATE = Path(__file__).with_name('template.txt')\n",
        "from importlib.resources import files\n",
        "ROOT = PROJECT_ROOT / 'recipes'\n",
        "TEXT = Path('README.md').read_text()\n",
        "STREAM = open(\n    'README.md',\n    encoding='utf-8',\n)\n",
        "STREAM = open(file=f'{read}.md')\n",
        "STREAM = open(b'README.md')\n",
        "TEXT = pathlib.Path(read.__name__, 'README.md').read_text()\n",
        "STREAM = open('templates/' + read.__name__)\n",
        "from pathlib import Path as P\nTEXT = P('README.md').read_text()\n",
        "TEXT = (Path(ROOT) / 'README.md').read_text()\n",
        "TEXT = Path(ROOT).joinpath('docs/index.rst').read_text()\n",
        "ROOT = 'docs'\nTEXT = (Path(ROOT) / 'assets/fonts/OFL-DM-Mono.txt').read_text()\n",
        "ROOT = 'docs'\nTEXT = Path(ROOT).joinpath('assets', 'fonts', 'OFL-DM-Mono.txt').read_text()\n",
        "from pathlib import Path as P\nTEXT = P('.gitignore').read_text()\n",
        "from io import open as read_file\nDATA = read_file(b'README.md').read()\n",
        "from pathlib import Path as P\nROOT = '.'\nTEXT = P(f'{ROOT}/README.md').read_text()\n",
        "PLUGIN = importlib.import_module(read.__name__)\n",
        "ROOT = reef.__path__[0]\n",
        "STORE = 'numpy.lib.format:open_memmap'\n",
        "PLUGIN = __import__(read.__name__)\n",
    ],
)
def test_a_module_edit_that_can_need_more_than_the_source_tree_runs_every_contract(
    selection: ModuleType, added: str
) -> None:
    result = selection.wheel_suite(
        [modified(selection, "reef/core/example.py")],
        {"reef/core/example.py": (BASE_MODULE, BASE_MODULE + added)},
        frozenset(),
        CHECKOUT,
    )
    assert result.full is True


def test_a_new_module_selects_the_contracts_for_the_start_or_the_end_of_a_tracked_path(selection: ModuleType) -> None:
    """Literals that a path joins from start with the first kind of fragment and end with the second."""
    assert selection.checkout_fragments(["docs/assets/logo.svg"]) == {
        "docs",
        "docs/assets",
        "docs/assets/logo.svg",
        "assets/logo.svg",
        "logo.svg",
    }
    change = selection.ChangedPath("A", "reef/core/new.py", "reef/core/new.py")
    for head, full in [
        ("ROOT = './docs/'\n", True),
        ("NAME = b'OFL-DM-Mono.txt'\n", True),
        ("NAME = 'assets'\n", False),
        ("NAME = 'reef.core'\n", False),
    ]:
        assert selection.wheel_suite([change], {change.path: ("", head)}, frozenset(), CHECKOUT).full is full


@pytest.mark.parametrize("status", ["R", "C"])
@pytest.mark.parametrize(
    "location", ["Path(__file__).parents[1]", "Path(reef.__path__[0]).parent", "files(__spec__.parent) / '..'"]
)
def test_a_module_that_moves_with_a_path_from_its_own_location_runs_every_contract(
    selection: ModuleType, status: str, location: str
) -> None:
    """The text of the module does not change, but its parents do."""
    change = selection.ChangedPath(status, "reef/core/deeper/example.py", "reef/core/example.py")
    module = BASE_MODULE + f"ROOT = {location}\n"
    sources = {change.path: (module, module)}
    assert selection.wheel_suite([change], sources, frozenset(), CHECKOUT).reasons == (
        "reef/core/deeper/example.py: moves code that reads a file location or a package resource",
    )


def test_a_new_import_by_an_alias_or_a_changed_form_of_a_path_runs_every_contract(selection: ModuleType) -> None:
    aliased = BASE_MODULE + "from importlib import import_module as load\n"
    formatted = BASE_MODULE + "NAME = f'{ROOT}/README.md'\n"
    for base, head in [
        (aliased, aliased + "ARRAYS = load('numpy.linalg')\n"),
        (formatted, formatted.replace("f'{ROOT}/README.md'", "'README.md'")),
    ]:
        sources = {"reef/core/example.py": (base, head)}
        assert selection.wheel_suite(
            [modified(selection, "reef/core/example.py")], sources, frozenset(), CHECKOUT
        ).full


def test_a_path_that_loses_its_root_runs_every_contract(selection: ModuleType) -> None:
    base = BASE_MODULE + "TEXT = Path(PACKAGE, 'README.md').read_text()\n"
    sources = {"reef/core/example.py": (base, base.replace("PACKAGE, ", ""))}
    result = selection.wheel_suite([modified(selection, "reef/core/example.py")], sources, frozenset(), CHECKOUT)
    assert result.reasons == ("reef/core/example.py: reads the literal path 'README.md'",)


LISTED = "tests/core/test_listed.py"


@pytest.mark.parametrize(
    ("status", "path", "base", "head", "full"),
    [
        ("M", LISTED, BASE_MODULE, BASE_MODULE + "import numpy\n", True),
        ("M", LISTED, BASE_MODULE, BASE_MODULE + "from tests.support import records\n", False),
        ("M", LISTED, BASE_MODULE, BASE_MODULE + "CONFIG = Path.cwd() / 'reef.yaml'\n", True),
        ("A", "tests/support/new_helper.py", "", "import yaml\n", True),
        ("A", "recipes/sao/new_step.py", "", "from recipes.sao import steps\nimport json\n", False),
        ("M", "tests/api/conftest.py", BASE_MODULE, BASE_MODULE + "import openai\n", True),
        ("M", "tests/api/test_not_listed.py", BASE_MODULE, BASE_MODULE + "import numpy\n", False),
    ],
)
def test_code_that_the_contracts_run_selects_them_when_it_can_need_more_than_their_packages(
    selection: ModuleType, status: str, path: str, base: str, head: str, full: bool
) -> None:
    """The contracts run without Reef's dev extra, from outside the checkout."""
    change = selection.ChangedPath(status, path, path)
    sources = {path: (base, head)} if selection.needs_sources(change, frozenset({LISTED})) else {}
    assert selection.wheel_suite([change], sources, frozenset({LISTED}), CHECKOUT).full is full


def test_an_unreadable_or_unparsable_module_runs_every_contract(selection: ModuleType) -> None:
    missing = selection.wheel_suite([modified(selection, "reef/core/example.py")], {}, frozenset(), CHECKOUT)
    broken = selection.wheel_suite(
        [modified(selection, "reef/core/example.py")],
        {"reef/core/example.py": (BASE_MODULE, "def broken(:\n")},
        frozenset(),
        CHECKOUT,
    )
    assert missing.full is True
    assert broken.full is True


def test_an_inconsistent_change_or_selection_is_refused(selection: ModuleType) -> None:
    with pytest.raises(ValueError):
        selection.ChangedPath("X", "reef/core/example.py", "reef/core/example.py")
    with pytest.raises(ValueError):
        selection.ChangedPath("M", "reef/core/example.py", "reef/core/other.py")
    with pytest.raises(ValueError):
        selection.Selection(full=False, reasons=("a reason",))


def test_the_script_reads_renames_from_git_and_falls_back_to_the_full_suite(
    selection: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "reef").mkdir()
    (tmp_path / "recipes").mkdir()
    (tmp_path / "tests/packaging").mkdir(parents=True)
    (tmp_path / "tests/packaging/wheel-tests.txt").write_text("")
    (tmp_path / "reef/example.py").write_text(BASE_MODULE * 3)
    (tmp_path / "recipes/step.py").write_text("import numpy\n" + BASE_MODULE * 2)
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    git("mv", "reef/example.py", "reef/renamed.py")
    git("commit", "-q", "-m", "rename")
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    assert selection.changed_paths(base) == [selection.ChangedPath("R", "reef/renamed.py", "reef/example.py")]
    assert selection.main([base]) == 0
    assert selection.main(["0" * 40]) == 0
    assert output.read_text() == "suite=skip\nsuite=full\n"

    # The wheel did not ship this module before, so its unchanged import of NumPy is new to the wheel.
    renamed = git("rev-parse", "HEAD")
    git("mv", "recipes/step.py", "reef/step.py")
    git("commit", "-q", "-m", "move into the package")
    assert selection.main([renamed]) == 0
    assert output.read_text() == "suite=skip\nsuite=full\nsuite=full\n"


@given(
    st.sampled_from(["def fn():", "async def fn():", "class Thing:\n    def fn(self):"]),
    st.sampled_from(["", "class Eager:\n    ", "if enabled:\n    "]),
    st.sampled_from(["import transformers", "from transformers import AutoTokenizer", "__import__('transformers')"]),
)
def test_moving_an_optional_dependency_to_import_time_runs_the_wheel_suite(deferred, eager, statement):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / ".github/scripts"))
        selector = importlib.import_module("select_wheel_suite")
        path = "reef/core/example.py"
        before = deferred + "\n        " + statement
        after = eager + statement
        result = selector.wheel_suite([modified(selector, path)], {path: (before, after)}, frozenset(), CHECKOUT)
        assert result.full
        assert f"{path}: imports transformers" in result.reasons


@given(st.sampled_from(["def", "async def"]), st.sampled_from(["transformers", "numpy", "torch"]))
def test_moving_a_dynamic_import_into_a_return_annotation_runs_the_suite(kind, dependency):
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / ".github/scripts"))
        selector = importlib.import_module("select_wheel_suite")
        path = "reef/core/example.py"
        prefix = f"from importlib import import_module as load\n{kind} fn()"
        before = prefix + f":\n    return load('{dependency}')"
        after = prefix + f" -> load('{dependency}'):\n    pass"
        result = selector.wheel_suite([modified(selector, path)], {path: (before, after)}, frozenset(), CHECKOUT)
        assert result.full
        assert f"{path}: imports {dependency}" in result.reasons
