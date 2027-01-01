"""The conventions check finds each break, leaves correct code alone, and never takes more findings than before."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest
from hypothesis import given
from hypothesis import strategies as st


@pytest.fixture(scope="module")
def policy() -> ModuleType:
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / ".github/scripts"))
        return importlib.import_module("check_code_conventions")


@pytest.mark.property
@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ("with suppress(Exception): pass", "broad-except"),
        (
            "from contextlib import suppress as ignore\ndef run(*, value=ignore(Exception), **ignore): pass",
            "broad-except",
        ),
        (
            'class Holder:\n    "A holder."\n    from contextlib import suppress as ignore\n    def run(self, value=ignore(Exception)): pass',
            "broad-except",
        ),
        ("from contextlib import suppress as ignore\nignore: object\nwith ignore(Exception): pass", "broad-except"),
        ("from contextlib import suppress as ignore\nignore = ignore(Exception)", "broad-except"),
        ("from contextlib import suppress as ignore\nfor ignore in [ignore(Exception)]: pass", "broad-except"),
        ("from contextlib import suppress as ignore\nif (ignore := ignore(Exception)): pass", "broad-except"),
        ("from contextlib import suppress as ignore\ndef ignore(x=ignore(Exception)): pass", "broad-except"),
        ("from contextlib import suppress as ignore\nignore(Exception).value: object", "broad-except"),
        ("from contextlib import suppress as ignore\nholder[ignore(Exception)]: object", "broad-except"),
        ("with contextlib.suppress(OSError, BaseException): pass", "broad-except"),
        ("with contextlib.suppress(*(OSError, Exception)): pass", "broad-except"),
        ("from contextlib import suppress as f\ndef run(f=f(Exception)): pass", "broad-except"),
        ("with suppress(*[OSError, *(BaseException,)]): pass", "broad-except"),
        ("def run():\n    from contextlib import suppress as ignore\n    ignore(*[Exception])", "broad-except"),
        ("import contextlib as ctx\ndef run():\n    ctx.suppress(*(BaseException,))", "broad-except"),
        ("from contextlib import suppress as ignore\nwith ignore(Exception): pass", "broad-except"),
        ("import contextlib as ctx\nwith ctx.suppress(Exception): pass", "broad-except"),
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
        "with suppress(OSError, ValueError): pass",
        "with suppress(*[OSError, ValueError]): pass",
        "from contextlib import suppress as ignore\ndef run():\n    ignore: object\n    ignore(Exception)",
        "from contextlib import suppress as ignore\ndef later(): ignore(Exception)\nignore = None",
        "from contextlib import suppress as ignore\n[ignore(Exception) for ignore in callbacks]",
        (
            "def cleanup():\n    from contextlib import suppress as ignore\n    with ignore(OSError): pass\n"
            "def report(ignore):\n    ignore(Exception)"
        ),
        "from contextlib import suppress as ignore\ndef report(ignore):\n    ignore(Exception)",
        "import contextlib as ctx\ndef report(ctx):\n    ctx.suppress(Exception)",
        "from contextlib import suppress as ignore\ndef report():\n    ignore = callback\n    ignore(Exception)",
        "def cleanup():\n    import contextlib as ctx\ndef report():\n    ctx.suppress(Exception)",
        "gate_proj = 1",
    ],
)
def test_correct_code_has_no_finding(policy: ModuleType, source: str) -> None:
    for padding in ("", "\n", "# license\n\n"):
        assert policy.inspect_source(padding + source, "reef/example.py") == []


@pytest.mark.property
@given(st.integers(0, 12), st.sampled_from(("api", "control", "inference")))
def test_import_diagnostics_identify_the_source_line_and_respect_package_boundaries(policy, padding, package):
    path = f"tests/{package}/test_jobs.py"
    for helper in (
        "from tests.api.test_routes import client",
        "from tests.api import test_routes",
        "from .test_routes import client",
        "from . import test_routes",
        "import tests.api.test_routes as routes",
        "from tests.api.routes_test import client",
    ):
        source = "\n" * padding + helper
        found = policy.inspect_source(source, path)
        assert [(finding.path, finding.line) for finding in found] == [(path, padding + 1)]
        assert policy.inspect_source(source, "reef/jobs.py") == []
        assert [finding.rule for finding in found] == ["test-module-import"], helper
    assert policy.inspect_source("from tests.support.cookbook import test_url as url", "tests/api/test_jobs.py") == []
    assert policy.inspect_source("from aiohttp.test_utils import TestClient", "tests/api/test_jobs.py") == []
    assert policy.inspect_source("from tests.support.cookbook import cookbook_files", "tests/api/test_jobs.py") == []
    assert policy.inspect_source("class Stand: ...", path) == []
    assert [f.rule for f in policy.inspect_source("class Stand: ...", "reef/jobs.py")] == ["class-docstring"]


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


@pytest.mark.integration
def test_conventions_command_refuses_to_create_or_raise_an_allowance_then_removes_it_after_repair(
    tmp_path, policy, monkeypatch
):
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    ):
        monkeypatch.delenv(key, raising=False)
    script = tmp_path / ".github/scripts/check_code_conventions.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(policy.__file__, script)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    def run(*args):
        return subprocess.run(
            [sys.executable, str(script), *args], cwd=tmp_path, text=True, capture_output=True, timeout=30
        )

    baseline = tmp_path / ".github/code-conventions-baseline.txt"
    for args in ((), ("--write",)):
        result = run(*args)
        assert result.returncode == 1 and "is missing" in result.stdout
        assert not baseline.exists()
    source = tmp_path / "reef/jobs.py"
    source.parent.mkdir()
    source.write_text("_first = 1\n_second = 2\n")
    original = policy.render_baseline(Counter({("underscore-name", "reef/jobs.py"): 1}))
    baseline.write_text(original)
    for args in ((), ("--write",)):
        result = run(*args)
        assert result.returncode == 1 and "2 findings, 1 allowed" in result.stdout
        assert baseline.read_text() == original
    source.write_text("first = 1\nsecond = 2\n")
    assert run("--write").returncode == 0
    assert policy.parse_baseline(baseline.read_text()) == Counter()
    assert run().returncode == 0


@pytest.mark.property
@given(
    alias=st.sampled_from(["ignore", "skip", "handle", "quiet"]),
    error=st.sampled_from(["Exception", "BaseException", "OSError", "KeyError"]),
    expression=st.sampled_from(
        [
            "{call}.value: object",
            "items[{call}]: object",
            "def run(*, value={call}, **{alias}): pass",
            "def {alias}(value={call}): pass",
            "{alias}: object\n{call}",
            "{alias} = {call}",
            "if ({alias} := {call}): pass",
            "for {alias} in [{call}]: pass",
        ]
    ),
)
def test_rebinding_after_an_eager_expression_does_not_change_the_earlier_call(policy, alias, error, expression):
    call = f"{alias}({error})"
    source = f"from contextlib import suppress as {alias}\n" + expression.format(call=call, alias=alias)
    source += f"\n{alias}=print\n{call}"
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [] if error in {"OSError", "KeyError"} else [call]
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == expected


@pytest.mark.property
@given(
    alias=st.sampled_from(["ignore", "handle", "quiet"]),
    error=st.sampled_from(["Exception", "BaseException", "OSError"]),
)
def test_suppression_aliases_resolve_in_the_scope_that_executes_each_call(policy, alias, error):
    for body in [
        "items = [ignore(Exception) for item in (1,)]\nignore = None",
        "for ignore in callbacks: pass\nignore(Exception)",
        "class Holder:\n    value = ignore(Exception)\nignore = None",
        "def run():\n    from contextlib import suppress as ignore\n    ignore: object\n    ignore(Exception)",
        "if enabled:\n    ignore = print\nelse:\n    ignore(Exception)",
        "ignore(Exception) if enabled else (ignore := print)",
        "(ignore := print) if enabled else ignore(Exception)",
    ]:
        source = f"from contextlib import suppress as {alias}\n" + body.replace("ignore", alias).replace(
            "Exception", error
        )
        findings = policy.inspect_source(source, "reef/example.py")
        assert [f.subject for f in findings if f.rule == "broad-except"] == (
            [] if error == "OSError" else [f"{alias}({error})"]
        ), source


@pytest.mark.property
@given(left=st.booleans(), right=st.booleans(), broad=st.sampled_from(["Exception", "BaseException"]))
def test_a_rebound_alias_stops_reporting_only_when_both_branches_rebind_it(policy, left, right, broad):
    call = f"ignore({broad})"
    source = (
        "def run(enabled):\n"
        "    from contextlib import suppress as ignore\n"
        "    if enabled:\n"
        f"        {'ignore = print' if left else call}\n"
        "    else:\n"
        f"        {'ignore = print' if right else call}\n"
        f"    {call}\n"
    )
    source += f"    ignore=print\n    {call}\n"
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [line for line, rebound in [(4, left), (6, right), (7, left and right)] if not rebound]
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == expected
