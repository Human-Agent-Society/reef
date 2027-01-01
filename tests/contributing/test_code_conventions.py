"""The conventions check finds each break, leaves correct code alone, and never takes more findings than before."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from textwrap import indent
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


@pytest.mark.unit
@given(
    alias=st.sampled_from(["ignore", "quiet", "handle"]),
    target=st.sampled_from(["{call}.value", "items[{call}]"]),
    error=st.sampled_from(["Exception", "BaseException", "KeyError"]),
)
def test_bare_annotation_evaluates_the_attribute_or_subscript_target(policy, alias, target, error):
    call = f"{alias}({error})"
    source = f"from contextlib import suppress as {alias}\n{target.format(call=call)}: object"
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [] if error == "KeyError" else [call]
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == expected


@pytest.mark.property
@given(
    alias=st.sampled_from(["ignore", "quiet", "handle"]),
    error=st.sampled_from(["Exception", "BaseException", "OSError"]),
    branch=st.sampled_from(
        [
            "while enabled: NAME = print",
            "enabled and (NAME := print)",
            "enabled or (NAME := print)",
            "try: pass\nexcept OSError: NAME = print",
            "try: run()\nexcept OSError: pass\nelse: NAME = print",
            "match value:\n    case [NAME]: pass",
        ]
    ),
)
def test_optional_rebinding_preserves_the_skipped_path(policy, alias, error, branch):
    call = f"{alias}({error})"
    source = f"from contextlib import suppress as {alias}\n{branch.replace('NAME', alias)}\n{call}"
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == (
        [] if error == "OSError" else [call]
    )


@pytest.mark.property
@pytest.mark.parametrize(
    "body",
    [
        "match value:\n    case ignore: ignore(Exception)",
        "match value:\n    case [*ignore] if ignore(Exception): pass",
        "match value:\n    case {**ignore}: ignore(Exception)",
        "match value:\n    case ignore: pass\nignore(Exception)",
        "match value:\n    case ignore if enabled: pass\n    case _: ignore(Exception)",
        "match value:\n    case (0 | _) as ignore if enabled: pass\n    case _: ignore(Exception)",
        "while True:\n    ignore = print\n    break\nignore(Exception)",
        "(ignore := print) and enabled\nignore(Exception)",
        "while (ignore := get_callback()): break\nignore(Exception)",
        "try: ignore = print\nexcept OSError: ignore = print\nignore(Exception)",
        "try: pass\nfinally: ignore = print\nignore(Exception)",
    ],
)
def test_unconditional_bindings_hide_the_suppressor(policy, body):
    findings = policy.inspect_source("from contextlib import suppress as ignore\n" + body, "reef/example.py")
    assert not [finding for finding in findings if finding.rule == "broad-except"]


@pytest.mark.property
@given(
    class_import=st.booleans(),
    body=st.sampled_from(
        ["items = [ignore(Exception) for item in values]", "class Inner:\n        item = ignore(Exception)"]
    ),
)
def test_class_bindings_apply_to_the_first_iterable_but_skip_nested_bodies(policy, class_import, body):
    outer, inner = "from contextlib import suppress as ignore", "ignore = print"
    if class_import:
        outer, inner = inner, outer
    source = f"{outer}\nclass Holder:\n    {inner}\n    {body}\n    items = [item for item in ignore(Exception)]"
    findings = policy.inspect_source(source, "reef/example.py")
    expected = len(source.splitlines()) if class_import else len(source.splitlines()) - 1
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == [expected]


@pytest.mark.unit
@given(group=st.booleans(), error=st.sampled_from(["Exception", "BaseException", "ValueError"]))
def test_only_group_handlers_can_see_an_earlier_handler_import(policy, group, error):
    keyword = "except*" if group else "except"
    source = f"""ignore = print
try: run()
{keyword} ValueError: from contextlib import suppress as ignore
{keyword} OSError: ignore({error})
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == (
        [4] if group and error != "ValueError" else []
    )


@pytest.mark.unit
@given(
    pattern=st.sampled_from(
        [
            "matched",
            "_ as matched",
            "0 | _",
            "(0 | _) as matched",
            "(0 as matched) | (_ as matched)",
            "0 as matched",
            "0 | 1",
        ]
    ),
    guarded=st.booleans(),
)
def test_only_unguarded_irrefutable_patterns_always_replace_an_alias(policy, pattern, guarded):
    guard = " if enabled" if guarded else ""
    source = f"""from contextlib import suppress as ignore
match value:
    case {pattern}{guard}: ignore = print
ignore(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    can_skip = guarded or pattern in {"0 as matched", "0 | 1"}
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == ([4] if can_skip else [])


@pytest.mark.unit
@given(
    binding=st.sampled_from(["local", "import", "global", "nonlocal"]),
    branch=st.sampled_from(["try: ignore = print\nexcept OSError: pass", "while enabled: ignore = print"]),
    error=st.sampled_from(["Exception", "BaseException", "ValueError"]),
)
def test_optional_assignment_cannot_restore_a_shadowed_outer_import(policy, binding, branch, error):
    alias = "from contextlib import suppress as ignore"
    declaration = {"local": "pass", "import": alias, "global": "global ignore", "nonlocal": "nonlocal ignore"}
    body = indent(branch, " " * 8)
    source = f"""{alias}
def outer():
    {alias}
    def run(enabled):
        {declaration[binding]}
{body}
        ignore({error})
"""
    findings = policy.inspect_source(source, "reef/example.py")
    expected = binding != "local" and error != "ValueError"
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == (
        [f"ignore({error})"] if expected else []
    )


@pytest.mark.unit
@given(
    module_import=st.booleans(),
    lookup=st.sampled_from(["class-global", "class-local", "class-free", "function-global", "function-free"]),
)
def test_nested_names_use_the_module_only_for_global_or_class_local_lookup(policy, module_import, lookup):
    module, outer = "from contextlib import suppress as ignore", "ignore = print"
    if not module_import:
        module, outer = outer, module
    header = "class Holder:" if lookup.startswith("class") else "def inner():"
    declaration = "global ignore" if lookup.endswith("global") else "pass"
    assignment = "ignore = print" if lookup == "class-local" else "pass"
    source = f"""{module}
def outer():
    {outer}
    {header}
        {declaration}
        value = ignore(Exception)
        {assignment}
"""
    findings = policy.inspect_source(source, "reef/example.py")
    uses_module = not lookup.endswith("free")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == (
        [6] if uses_module == module_import else []
    )


@pytest.mark.unit
@given(target=st.sampled_from(["error", "ignore"]), star=st.booleans())
def test_only_the_exception_target_is_cleared_when_the_handler_exits(policy, target, star):
    keyword = "except*" if star else "except"
    source = f"""ignore = print
try: run()
{keyword} OSError as {target}:
    from contextlib import suppress as ignore
    ignore(Exception)
else: ignore = print
ignore(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == (
        [5] if target == "ignore" else [5, 7]
    )


@pytest.mark.unit
@given(alias=st.sampled_from(["ignore", "__ignore"]), module_import=st.booleans())
def test_method_parameters_shadow_both_import_forms_before_name_mangling(policy, alias, module_import):
    statement = f"from contextlib import suppress as {alias}"
    if module_import:
        statement = f"import contextlib as {alias}"
    call = f"{alias}.suppress" if module_import else alias
    source = f"""{statement}
class Holder:
    def run(self, {alias}):
        {call}(Exception)
"""
    assert not [
        finding for finding in policy.inspect_source(source, "reef/example.py") if finding.rule == "broad-except"
    ]


@pytest.mark.unit
@given(
    module_import=st.booleans(),
    body=st.sampled_from(
        [
            "global ignore",
            "ignore = print\ntry: run()\nexcept OSError as ignore: pass",
            "ignore = print\ndel ignore",
        ]
    ),
)
def test_class_global_lookup_and_deleted_class_names_see_the_current_module_alias(policy, module_import, body):
    initial, current = "ignore = print", "from contextlib import suppress as ignore"
    if not module_import:
        initial, current = current, initial
    suite = indent(body, " " * 8)
    source = f"""{initial}
def outer():
    global ignore
    {current}
    class Holder:
{suite}
        ignore(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == (
        ["ignore(Exception)"] if module_import else []
    )


@pytest.mark.unit
@given(
    declaration=st.sampled_from(["global ignore", "nonlocal ignore", "pass"]),
    update=st.sampled_from(["from contextlib import suppress as ignore", "ignore = print", "del ignore"]),
)
def test_class_writes_belong_to_the_declared_namespace(policy, declaration, update):
    source = f"""from contextlib import suppress as ignore
def outer():
    ignore = print
    class Holder:
        {declaration}
        {update}
        item = ignore(Exception)
        values = [ignore(Exception) for x in (1,)]
        class Inner:
            value = ignore(Exception)
    ignore(Exception)
"""
    imported = update.startswith("from ")
    direct = imported or (declaration == "pass" and update == "del ignore")
    captured = imported and declaration == "nonlocal ignore"
    expected = ([7] if direct else []) + ([8, 10, 11] if captured else [])
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == expected


@pytest.mark.unit
@given(declaration=st.sampled_from(["global ignore", "pass"]), imported=st.booleans())
def test_a_class_global_write_reaches_nested_and_subsequent_module_reads(policy, declaration, imported):
    before, after = "ignore = print", "from contextlib import suppress as ignore"
    if not imported:
        before, after = after, before
    source = f"""{before}
class Outer:
    {declaration}
    {after}
    items = [ignore(Exception) for x in (1,)]
ignore(Exception)
"""
    expected = imported if declaration == "global ignore" else not imported
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == ([5, 6] if expected else [])


@pytest.mark.unit
@given(
    holder=st.sampled_from(["Holder", "_Holder", "__Nested", "___"]),
    module_import=st.booleans(),
    qualified=st.booleans(),
)
def test_private_class_bindings_do_not_change_unrelated_module_aliases(policy, holder, module_import, qualified):
    private = "__ignore"
    prefix = holder.lstrip("_")
    compiled = f"_{prefix}{private}" if prefix else private
    imported, shadow = f"from contextlib import suppress as {private}", f"from builtins import print as {private}"
    if not module_import:
        imported, shadow = shadow, imported
    source = f"""{imported}
class {holder}:
    {shadow}
    value = {compiled if qualified else private}(Exception)
{private}(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == ([5] if module_import else [4])
