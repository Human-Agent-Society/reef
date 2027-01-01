"""The conventions check finds each break, leaves correct code alone, and never takes more findings than before."""

from __future__ import annotations

import importlib
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / ".github/scripts"))
    return importlib.import_module("check_code_conventions")


@pytest.mark.property
@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ("_limit = 1", "underscore-name"),
        ("def _load(): ...", "underscore-name"),
        ("class _Store:\n    '''A store.'''", "underscore-name"),
        ("def make(self):\n    self._client = 1", "underscore-name"),
        ("def make_run_verdict(): ...", "uncommon-word"),
        ("def make(costGate): ...", "uncommon-word"),
        ("def read(value: Any): ...", "any-annotation"),
        ("def read() -> typing.Any | None: ...", "any-annotation"),
        ("try:\n    run()\nexcept Exception:\n    pass", "broad-except"),
        ("try:\n    run()\nexcept (OSError, BaseException):\n    pass", "broad-except"),
        ("try:\n    run()\nexcept:\n    pass", "broad-except"),
        ("try:\n    run()\nexcept Exception as error:\n    if error.args:\n        raise\n", "broad-except"),
        (
            "def f():\n    try:\n        run()\n    except Exception:\n        if x:\n            return\n        raise",
            "broad-except",
        ),
        (
            "while x:\n    try:\n        run()\n    except Exception:\n        for y in z: pass\n        else: continue\n        raise",
            "broad-except",
        ),
        ("def make(*verdicts): ...", "uncommon-word"),
        ("for gate in x:\n    pass", "uncommon-word"),
        ("with x as gate:\n    pass", "uncommon-word"),
        ("import x as gate", "uncommon-word"),
        ("class Store: ...", "class-docstring"),
        ("import missing  # type: ignore[import]", "suppression"),
        ("import unused  # noqa: F401", "suppression"),
    ],
)
def test_a_break_of_a_convention_is_found(policy: ModuleType, source: str, rule: str) -> None:
    for padding in ("", "\n", "# license\n\n"):
        findings = policy.inspect_source(padding + source, "reef/example.py")
        assert [finding.rule for finding in findings] == [rule]
        assert policy.problems(findings, Counter({(rule, "reef/example.py"): 1})) == []


@pytest.mark.property
@pytest.mark.parametrize(
    "source",
    [
        "__all__ = []\n_, name = pair\n_unused, name = pair",
        "def make():\n    def _inner(): ...\n    return _inner",
        "def on_event(self, _event): ...",
        "def read(value: dict[str, Any]) -> list[Any]: ...",
        "try:\n    run()\nexcept Exception as error:\n    raise RunError('no run') from error",
        "try:\n    run()\nexcept OSError:\n    pass",
        "try:\n    run()\nexcept Exception:\n    try:\n        close()\n    finally:\n        raise",
        "try:\n    run()\nexcept Exception:\n    for item in items:\n        continue\n    raise",
        "try:\n    run()\nexcept Exception as error:\n    if error.args:\n        raise\n    else:\n        raise RunError",
        "def investigate(): ...\ndelegate = aggregate = navigates = 1",
        "message = '# noqa'",
        "gate_proj = 1",
    ],
)
def test_correct_code_has_no_finding(policy: ModuleType, source: str) -> None:
    for padding in ("", "\n", "# license\n\n"):
        assert policy.inspect_source(padding + source, "reef/example.py") == []


@pytest.mark.property
def test_a_rule_applies_only_under_its_roots(policy: ModuleType) -> None:
    for helper in (
        "from tests.api.test_routes import client",
        "from tests.api import test_routes",
        "from .test_routes import client",
        "from . import test_routes",
        "import tests.api.test_routes as routes",
        "from tests.api.routes_test import client",
    ):
        found = policy.inspect_source(helper, "tests/api/test_jobs.py")
        assert [finding.rule for finding in found] == ["test-module-import"], helper
    assert policy.inspect_source("from tests.support.cookbook import test_url as url", "tests/api/test_jobs.py") == []
    assert policy.inspect_source("from aiohttp.test_utils import TestClient", "tests/api/test_jobs.py") == []
    assert policy.inspect_source("from tests.support.cookbook import cookbook_files", "tests/api/test_jobs.py") == []
    assert policy.inspect_source("class Stand: ...", "tests/api/test_jobs.py") == []


@pytest.mark.property
def test_findings_may_move_with_the_file_but_cannot_exceed_the_baseline(policy: ModuleType) -> None:
    key = ("underscore-name", "reef/new.py")
    for allowed in range(1, 5):
        before = Counter({("underscore-name", "reef/old.py"): allowed})
        assert policy.parse_baseline(policy.render_baseline(before)) == before
        for count in range(6):
            source = "\n".join(f"_name{i} = {i}" for i in range(count))
            findings = policy.inspect_source(source, "reef/new.py")
            assert len(findings) == count
            problems = policy.problems(findings, Counter({key: allowed}))
            assert bool(problems) == (count > allowed)
            assert policy.raised_totals(Counter({key: count}), before) == (
                ["underscore-name"] if count > allowed else []
            )
            if count == 2 and allowed == 1:
                assert "2 findings, 1 allowed" in problems[-1]
    assert policy.raised_totals(
        Counter({("broad-except", "reef/new.py"): 3}), Counter({("broad-except", "reef/old.py"): 2})
    ) == ["broad-except"]


@pytest.mark.acceptance
def test_a_missing_baseline_fails(policy: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(policy, "BASELINE", policy.ROOT / "no-baseline.txt")
    monkeypatch.setattr("sys.argv", ["check_code_conventions.py"])
    assert policy.main() == 1
