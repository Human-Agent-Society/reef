import pytest

from tests.support.check_scripts import check_script

policy = check_script("check_python_design")


def test_design_policy_rejects_dynamic_shortcuts() -> None:
    source = """
from typing import TYPE_CHECKING
from collections.abc import Callable as Callback

if TYPE_CHECKING:
    from package import Hidden

Handler = Callback[[str], str]

class Service:
    callback: Handler

    def __init__(self, load: Handler):
        self.load = load

def compose(first: Handler, second: Handler):
    return first(second("value"))
"""

    findings = policy.inspect_source(source, "example.py")

    assert {finding.code for finding in findings} == {"PYD001", "PYD002", "PYD003", "PYD004"}


def test_design_policy_accepts_explicit_inheritance() -> None:
    source = """
from abc import ABC, abstractmethod

class Loader(ABC):
    @abstractmethod
    def load(self, value: str) -> str: ...

class FileLoader(Loader):
    def load(self, value: str) -> str:
        return value

class Service:
    def __init__(self, loader: Loader):
        self.loader = loader
"""

    assert policy.inspect_source(source, "example.py") == []


@pytest.mark.parametrize(
    "source",
    [
        "from typing import Protocol",
        "from typing import Protocol as Interface",
        "from typing_extensions import Protocol as Interface",
        "import typing\nclass Loader(typing.Protocol): pass",
        "import typing as t\nclass Loader(t.Protocol): pass",
        "import typing_extensions as t\nclass Loader(t.Protocol): pass",
        "import typing\nalias = typing\nclass Loader(alias.Protocol): pass",
        "import typing_extensions as t\nfirst = t\nsecond = first\nclass Loader(second.Protocol): pass",
        "import typing\nalias: object = typing\nchecked = alias.runtime_checkable",
        "import typing\nfirst = second = typing\nclass Loader(second.Protocol): pass",
        "def load():\n    from typing import Protocol as Interface",
        "from typing import runtime_checkable as checked",
        "import typing_extensions as t\nchecked = t.runtime_checkable",
        "from typing import *\nclass Loader(Protocol): pass",
    ],
)
def test_design_policy_rejects_protocol_imports_and_aliases(source: str) -> None:
    findings = policy.inspect_source(source, "example.py", check_callables=False)
    assert [finding.code for finding in findings] == ["PYD005"]
    assert findings[0].line >= 1


def test_design_policy_ignores_protocol_text_and_unrelated_classes() -> None:
    source = """
# from typing import Protocol
fixture = "from typing_extensions import Protocol"
class TransportProtocol:
    name = "runtime_checkable"
"""
    assert policy.inspect_source(source, "example.py") == []


@pytest.mark.parametrize(
    "relative",
    [
        "reef/example.py",
        "recipes/demo/examples/main.py",
        "tests/test_example.py",
        "tutorials/demo/main.py",
        "docker/start.py",
        "docs/conf.py",
        ".github/scripts/check_example.py",
        "new_package/example.py",
        "setup.py",
    ],
)
def test_protocol_ban_cannot_be_baselined(tmp_path, monkeypatch, capsys, relative: str) -> None:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("from typing_extensions import Protocol as Interface\n")
    baseline = tmp_path / "baseline.txt"
    baseline.write_text(f"PYD005|{relative}|<module>|Protocol\n")
    roots = tuple(tmp_path / name for name in ("reef", "recipes", "tests"))
    monkeypatch.setattr(policy, "ROOT", tmp_path)
    monkeypatch.setattr(policy, "BASELINE", baseline)
    monkeypatch.setattr(policy, "DESIGN_ROOTS", roots)
    monkeypatch.setattr(policy, "REQUIRED_ROOTS", roots)

    assert policy.main() == 1
    output = capsys.readouterr().out
    assert f"{relative}:1: PYD005" in output
    assert "Stale Python design baseline entries" in output


@pytest.mark.parametrize(
    "relative",
    [
        "third_party/library/example.py",
        ".venv/lib/example.py",
        ".venv-extra/lib/example.py",
        ".uv-cache/archive-v0/package/python_discovery/_compat.py",
        ".ci-uv/lib/python3.12/site-packages/uv/_find_uv.py",
        "docs/site/node_modules/package/example.py",
        "build/lib/example.py",
        "docs/_build/example.py",
        "dist/example.py",
        "recipes/tttd/examples/tttd/harbor/circle_packing_10/environment/score.py",
        "recipes/tttd/examples/tttd/results/run/best_solution.py",
        "tests/harness/data/harness_goldens/native/example.py",
    ],
)
def test_protocol_discovery_preserves_dependency_and_fixture_boundaries(tmp_path, monkeypatch, relative: str) -> None:
    excluded = tmp_path / relative
    excluded.parent.mkdir(parents=True)
    excluded.write_text("from typing import Protocol\n")
    owned = tmp_path / "tutorials" / "owned.py"
    owned.parent.mkdir(parents=True, exist_ok=True)
    owned.write_text("from abc import ABC\n")
    monkeypatch.setattr(policy, "ROOT", tmp_path)

    assert list(policy._protocol_python_files()) == [owned]


def test_protocol_discovery_prunes_custom_virtual_environment(tmp_path, monkeypatch) -> None:
    environment = tmp_path / "custom-python"
    environment.mkdir()
    (environment / "pyvenv.cfg").write_text("home = /python\n")
    (environment / "package.py").write_text("from typing import Protocol\n")
    monkeypatch.setattr(policy, "ROOT", tmp_path)

    assert list(policy._protocol_python_files()) == []


@pytest.mark.parametrize("relative", ["tutorials/example.py", ".github/scripts/example.py", "setup.py"])
def test_protocol_scope_does_not_expand_legacy_design_rules(tmp_path, monkeypatch, relative: str) -> None:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "from typing import TYPE_CHECKING, Callable\n"
        "class Service:\n"
        "    def __init__(self, load: Callable[[], str]):\n"
        "        self.load = load\n"
    )
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("")
    roots = tuple(tmp_path / name for name in ("reef", "recipes", "tests"))
    monkeypatch.setattr(policy, "ROOT", tmp_path)
    monkeypatch.setattr(policy, "BASELINE", baseline)
    monkeypatch.setattr(policy, "DESIGN_ROOTS", roots)
    monkeypatch.setattr(policy, "REQUIRED_ROOTS", roots)

    assert policy.main() == 0


def test_design_policy_enforces_post_init_setattr_ban_in_reef() -> None:
    bad = """
from dataclasses import dataclass

@dataclass(frozen=True)
class Box:
    value: int
    def update(self, new_value: int) -> None:
        object.__setattr__(self, "value", new_value)
"""
    good = """
from dataclasses import dataclass

@dataclass(frozen=True)
class Box:
    value: int
    def __new__(cls, value: int):
        instance = super().__new__(cls)
        object.__setattr__(instance, "value", value)
        return instance
    def __init__(self, value: int) -> None:
        object.__setattr__(self, "value", value)
    def __post_init__(self) -> None:
        object.__setattr__(self, "value", int(self.value))
"""
    deferred = """
from dataclasses import dataclass

@dataclass(frozen=True)
class Box:
    value: int
    def __post_init__(self) -> None:
        object.__setattr__(self, "reset", lambda: object.__setattr__(self, "value", 2))
"""
    findings = policy.inspect_source(bad, "reef/core/box.py")
    assert [finding.code for finding in findings] == ["PYD006"]
    assert policy.inspect_source(good, "reef/core/box.py") == []
    # A lambda that an initializer installs runs later: its body has no initializer's exemption.
    assert [(finding.code, finding.line) for finding in policy.inspect_source(deferred, "reef/core/box.py")] == [
        ("PYD006", 8)
    ]


def test_post_init_setattr_ban_cannot_be_baselined(tmp_path, monkeypatch, capsys) -> None:
    owned = tmp_path / "reef" / "core" / "box.py"
    owned.parent.mkdir(parents=True)
    owned.write_text('def mutate(obj):\n    object.__setattr__(obj, "x", 1)\n')
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("PYD006|reef/core/box.py|mutate|object.__setattr__\n")
    roots = tuple(tmp_path / name for name in ("reef", "recipes", "tests"))
    monkeypatch.setattr(policy, "ROOT", tmp_path)
    monkeypatch.setattr(policy, "BASELINE", baseline)
    monkeypatch.setattr(policy, "DESIGN_ROOTS", roots)
    monkeypatch.setattr(policy, "REQUIRED_ROOTS", roots)

    assert policy.main() == 1
    output = capsys.readouterr().out
    assert "reef/core/box.py:2: PYD006" in output
    assert "Stale Python design baseline entries" in output


@pytest.mark.parametrize(
    ("path", "expected_codes"),
    [
        ("reef/core/example.py", ["PYD007", "PYD007", "PYD007"]),
        ("reef/train/slime_backend/example.py", []),
        ("reef/observability/wandb.py", []),
    ],
)
def test_design_policy_checks_attribute_probing_outside_boundaries(path: str, expected_codes: list[str]) -> None:
    source = """
def inspect(obj):
    a = getattr(obj, "x", None)
    b = hasattr(obj, "y")
    delattr(obj, "z")
    return a, b
"""
    findings = policy.inspect_source(source, path)
    assert [finding.code for finding in findings] == expected_codes


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("import typing\n\nif typing.TYPE_CHECKING:\n    import json\n", "PYD001"),
        # Python reads these full-width letters as the plain name.
        ("import typing\n\n\nclass Loader(typing.\uff30rotocol): ...\n", "PYD005"),
    ],
)
def test_design_policy_finds_a_banned_name_in_every_spelling(source: str, code: str) -> None:
    assert [finding.code for finding in policy.inspect_source(source, "example.py")] == [code]
