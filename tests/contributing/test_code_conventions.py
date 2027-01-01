"""The conventions check finds each break, leaves correct code alone, and never takes more findings than before."""

from __future__ import annotations

import importlib
import inspect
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


@pytest.mark.unit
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
    assert [finding.rule for finding in policy.inspect_source(source, "reef/example.py")] == [rule]


@pytest.mark.unit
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
    assert policy.inspect_source(source, "reef/example.py") == []


@pytest.mark.unit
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


@pytest.mark.unit
def test_a_file_may_lose_findings_but_not_gain_them(policy: ModuleType) -> None:
    findings = policy.inspect_source("_one = 1\n_two = 2", "reef/example.py")
    key = ("underscore-name", "reef/example.py")
    assert policy.problems(findings, Counter({key: 2})) == []
    assert "2 findings, 1 allowed" in policy.problems(findings, Counter({key: 1}))[-1]
    assert policy.problems(findings, Counter({key: 3})) == []


@pytest.mark.unit
def test_a_baseline_moves_with_its_file_and_never_rises(policy: ModuleType) -> None:
    before = Counter({("broad-except", "reef/old.py"): 2})
    assert policy.raised_totals(Counter({("broad-except", "reef/new.py"): 2}), before) == []
    assert policy.raised_totals(Counter({("broad-except", "reef/new.py"): 3}), before) == ["broad-except"]
    assert policy.parse_baseline(policy.render_baseline(before)) == before


@pytest.mark.unit
def test_a_missing_baseline_fails(policy: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(policy, "BASELINE", policy.ROOT / "no-baseline.txt")
    monkeypatch.setattr("sys.argv", ["check_code_conventions.py"])
    assert policy.main() == 1


@pytest.mark.unit
@given(
    alias=st.sampled_from(["ignore", "skip", "handle"]),
    error=st.sampled_from(["Exception", "BaseException", "OSError"]),
    expression=st.sampled_from(
        [
            "def run(*, value={call}, **{alias}): pass",
            "def {alias}(value={call}): pass",
            "{alias}: object\n{call}",
            "{alias} = {call}",
            "if ({alias} := {call}): pass",
            "for {alias} in [{call}]: pass",
        ]
    ),
)
def test_suppression_uses_the_alias_before_a_signature_or_target_binds_it(policy, alias, error, expression):
    call = f"{alias}({error})"
    source = f"from contextlib import suppress as {alias}\n" + expression.format(call=call, alias=alias)
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [] if error == "OSError" else [call]
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "items = [ignore(Exception) for item in (1,)]\nignore = None",
        "for ignore in callbacks: pass\nignore(Exception)",
        "class Holder:\n    value = ignore(Exception)\nignore = None",
        "def run():\n    from contextlib import suppress as ignore\n    ignore: object\n    ignore(Exception)",
        "if enabled:\n    ignore = print\nelse:\n    ignore(Exception)",
        "ignore(Exception) if enabled else (ignore := print)",
        "(ignore := print) if enabled else ignore(Exception)",
    ],
)
def test_eager_suppressions_see_the_binding_at_the_call(policy, body):
    source = "from contextlib import suppress as ignore\n" + body
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == ["ignore(Exception)"]


@pytest.mark.unit
@given(left=st.booleans(), right=st.booleans(), broad=st.sampled_from(["Exception", "BaseException"]))
def test_branch_aliases_are_independent_until_the_branches_join(policy, left, right, broad):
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


@pytest.mark.unit
@given(
    definition=st.sampled_from(["from contextlib import suppress as ignore", "ignore = print"]),
    exception=st.sampled_from(["Exception", "BaseException", "ValueError"]),
    program=st.sampled_from(
        [
            "def run(): CALL\nrun()\nignore = print",
            "class Holder:\n    ignore = print\n    items = [CALL for item in (1,)]",
            "class Holder:\n    ignore = print\n    class Child:\n        item = CALL",
            "try: pass\nexcept OSError: ignore = print\nCALL",
            "try: raise OSError\nexcept KeyError: ignore = print\nexcept OSError: CALL",
            "enabled and (ignore := print)\nCALL",
            "enabled or (ignore := print)\nCALL",
            "while enabled: ignore = print\nCALL",
            "match value:\n    case [ignore]: pass\n    case _: CALL",
        ]
    ),
)
def test_possible_suppression_survives_paths_that_do_not_rebind_it(policy, definition, exception, program):
    call = f"ignore({exception})"
    source = definition + "\n" + program.replace("CALL", call)
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [call] if "contextlib" in definition and exception != "ValueError" else []
    assert [finding.subject for finding in findings if finding.rule == "broad-except"] == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "match value:\n    case ignore: ignore(Exception)",
        "match value:\n    case [*ignore] if ignore(Exception): pass",
        "match value:\n    case {**ignore}: ignore(Exception)",
        "match value:\n    case ignore: pass\nignore(Exception)",
        "(ignore := print) and enabled\nignore(Exception)",
        "try: ignore = print\nexcept OSError: ignore = print\nignore(Exception)",
        "try: pass\nfinally: ignore = print\nignore(Exception)",
        "def run(): ignore(Exception)\nignore = print\nrun()",
    ],
)
def test_definite_rebinding_hides_the_suppressor(policy, body):
    findings = policy.inspect_source("from contextlib import suppress as ignore\n" + body, "reef/example.py")
    assert not [finding for finding in findings if finding.rule == "broad-except"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "values = [ignore(Exception) for item in (1,)]",
        "class Inner:\n        value = ignore(Exception)",
    ],
)
def test_nested_bodies_skip_class_imports_but_the_outer_iterable_sees_them(policy, body):
    source = (
        "ignore = print\nclass Outer:\n    from contextlib import suppress as ignore\n"
        f"    {body}\n    more = [item for item in ignore(Exception)]"
    )
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == [len(source.splitlines())]


@pytest.mark.unit
@given(
    alias=st.sampled_from(["ignore", "quiet", "skip_errors"]), error=st.sampled_from(["Exception", "BaseException"])
)
def test_finally_observes_interrupted_bindings_only_inside_the_cleanup(
    policy: ModuleType, alias: str, error: str
) -> None:
    source = f"""from contextlib import suppress as {alias}
try:
    may_fail()
    {alias} = other
finally:
    {alias}: object
    with {alias}({error}):
        cleanup()
with {alias}({error}):
    finish()
"""
    assert [finding.rule for finding in policy.inspect_source(source, "reef/example.py")] == ["broad-except"]


@pytest.mark.unit
@given(alias=st.sampled_from(["quiet", "ignore"]), nested=st.booleans())
def test_only_reimports_at_the_cleanup_scope_survive_normal_completion(
    policy: ModuleType, alias: str, nested: bool
) -> None:
    statement = f"from contextlib import suppress as {alias}"
    cleanup = f'class Nested:\n        """An independent namespace."""\n        {statement}' if nested else statement
    source = f"""{statement}
try:
    may_fail()
    {alias} = other
finally:
    {cleanup}
with {alias}(Exception):
    finish()
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(not nested)


@pytest.mark.unit
@given(
    setup=st.sampled_from(["run = print", "if flag: run = print", "pass", "del run", "def run(value): pass"]),
    argument=st.sampled_from(["0", "ignore := print", "run := print"]),
)
def test_direct_calls_resolve_the_function_before_arguments_but_read_aliases_after_them(
    policy: ModuleType, setup, argument
):
    source = f"""from contextlib import suppress as ignore
def run(value):
    ignore(Exception)
{setup}
run({argument})
ignore = print
"""
    reaches_original = setup in ("pass", "if flag: run = print")
    assert len(policy.inspect_source(source, "reef/example.py")) == int(
        reaches_original and argument != "ignore := print"
    )


@pytest.mark.unit
@given(
    star=st.booleans(), alias=st.sampled_from(["ignore", "handle"]), error=st.sampled_from(["Exception", "ValueError"])
)
def test_only_exception_group_handlers_can_see_an_earlier_handler_import(policy, star, alias, error):
    handler = "except*" if star else "except"
    source = f"""{alias} = print
try:
    raise ExceptionGroup("both", [ValueError(), TypeError()])
{handler} ValueError:
    from contextlib import suppress as {alias}
{handler} TypeError:
    {alias}({error})
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == (
        [7] if star and error == "Exception" else []
    )


@pytest.mark.unit
@given(
    declaration=st.sampled_from(["async def", "def"]),
    statement=st.sampled_from(["yield 1", "yield from ()", "def inner(): yield 1", "pass"]),
    rebind=st.booleans(),
)
def test_creating_a_coroutine_or_generator_does_not_enter_its_body(policy, declaration, statement, rebind):
    if declaration == "async def" and statement == "yield from ()":
        statement = "yield 1"
    source = f"""from contextlib import suppress as ignore
{declaration} run():
    ignore(Exception)
    {statement}
result = run()
{"ignore = print" if rebind else "pass"}
"""
    findings = policy.inspect_source(source, "reef/example.py")
    deferred = declaration == "async def" or statement.startswith("yield")
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == (
        [] if rebind and deferred else [3]
    )


@pytest.mark.unit
@given(
    pattern=st.sampled_from(["ignore", "_ as ignore", "[ignore]", "_", "[value]"]),
    guard=st.sampled_from(["enabled", "(ignore := print) and enabled"]),
    error=st.sampled_from(["Exception", "BaseException", "ValueError"]),
)
def test_a_failed_match_guard_keeps_definite_captures_for_later_cases(policy, pattern, guard, error):
    source = f"""from contextlib import suppress as ignore
match subject:
    case {pattern} if {guard}: pass
    case _: ignore({error})
ignore({error})
"""
    definite = pattern in {"ignore", "_ as ignore"} or (pattern == "_" and "ignore :=" in guard)
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [] if definite or error == "ValueError" else [4, 5]
    assert [finding.line for finding in findings if finding.rule == "broad-except"] == expected


@pytest.mark.unit
@given(decorated=st.booleans(), rebind=st.booleans(), error=st.sampled_from(["ValueError", "Exception"]))
def test_only_a_plain_function_has_a_known_immediate_body(policy, decorated, rebind, error):
    source = f"""from contextlib import suppress as ignore
def defer(func): return lambda: func
{"@defer" if decorated else ""}
def run(): ignore({error})
run()
{"ignore = print" if rebind else "pass"}
"""
    expected = [4] if error == "Exception" and not (decorated and rebind) else []
    assert [f.line for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"] == expected


@pytest.mark.unit
@given(star=st.booleans(), in_type=st.booleans(), alias=st.sampled_from(["ignore", "handle"]))
def test_handler_type_bindings_reach_later_handlers_even_on_a_miss(policy, star, in_type, alias):
    handler = "except*" if star else "except"
    source = f"""from contextlib import suppress as {alias}
try:
    raise OSError
{handler} {f"({alias} := KeyError)" if in_type else "KeyError"}:
    {alias} = print
{handler} OSError:
    {alias}(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [f.line for f in findings if f.rule == "broad-except"] == ([] if in_type else [7])


@pytest.mark.unit
@given(
    star=st.booleans(),
    statement=st.sampled_from(["raise OSError", "if flag: raise OSError"]),
    rebind=st.booleans(),
)
def test_exceptional_cleanup_observes_the_handler_type_after_a_miss(policy, star, statement, rebind):
    handler = "except*" if star else "except"
    kind = "(ignore := KeyError)" if rebind else "KeyError"
    source = f"""from contextlib import suppress as ignore
try:
    {statement}
{handler} {kind}: pass
finally:
    ignore(Exception)
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"] == (
        [] if rebind and statement == "raise OSError" else [6]
    )


@pytest.mark.unit
@given(
    definition=st.sampled_from(
        [
            "def inner(value=(yield 1)): pass",
            "async def inner(*, value=(yield 1)): pass",
            "nested = lambda value=(yield 1): value",
            "class Inner((yield 1)): pass",
            "@(yield 1)\n    def inner(): pass",
            "def inner(): yield 1",
            "nested = lambda: (yield 1)",
        ]
    )
)
def test_nested_definition_inputs_belong_to_the_enclosing_generator(policy, definition):
    source = f"""from contextlib import suppress as ignore
def run():
    ignore(Exception)
    {definition}
result = run()
ignore = print
"""
    outer = next(
        code for code in compile(source, "<test>", "exec").co_consts if getattr(code, "co_name", None) == "run"
    )
    deferred = bool(outer.co_flags & inspect.CO_GENERATOR)
    assert [f.line for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"] == (
        [] if deferred else [3]
    )


@pytest.mark.unit
@given(
    clause=st.sampled_from(["except", "except BaseException", "except KeyError"]),
    rebind=st.booleans(),
    raises=st.booleans(),
)
def test_finally_observes_only_reachable_exception_paths(policy, clause, rebind, raises):
    source = f"""from contextlib import suppress as ignore
try:
    raise OSError
{clause}:
    {"ignore = print" if rebind else "pass"}
    {"raise" if raises else "pass"}
finally:
    ignore(Exception)
"""
    reports = [f.line for f in policy.inspect_source(source, "reef/example.py") if f.subject == "ignore(Exception)"]
    assert reports == ([8] if not rebind or clause == "except KeyError" else [])


@pytest.mark.unit
@given(st.sampled_from(["pass", "ignore = print"]), st.sampled_from(["OSError", "TypeError"]))
def test_outer_handlers_see_only_aliases_that_survive_inner_cleanup(policy, cleanup, error):
    source = f"""ignore = print
try:
    try:
        from contextlib import suppress as ignore
        raise {error}
    finally:
        {cleanup}
except {error}:
    with ignore(Exception):
        pass
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(cleanup == "pass")


@pytest.mark.unit
@given(
    prefix=st.sampled_from(["may_fail()", ""]),
    cleanup=st.sampled_from(["ignore = print", "pass", "from contextlib import suppress as ignore"]),
    entry=st.sampled_from(["ignore = print", "from contextlib import suppress as ignore"]),
)
def test_inner_finally_controls_escaping_aliases_without_erasing_earlier_failures(policy, prefix, cleanup, entry):
    source = f"""{entry}
try:
    {prefix}
    try:
        raise OSError
    finally:
        {cleanup}
except OSError:
    ignore(Exception)
"""
    prior = bool(prefix) and "suppress" in entry
    after = "suppress" in (entry if cleanup == "pass" else cleanup)
    assert len(policy.inspect_source(source, "reef/example.py")) == int(prior or after)


@pytest.mark.unit
@given(inside_handler=st.booleans(), later=st.booleans(), cleanup=st.booleans())
def test_outer_dispatch_observes_errors_during_else_and_handler_suites(policy, inside_handler, later, cleanup):
    suite = "from contextlib import suppress as ignore\n        " + (
        "may_fail()\n        ignore = print" if later else "raise OSError"
    )
    source = f"""ignore = print
try:
    try:
        {"raise KeyError" if inside_handler else "pass"}
    except KeyError:
        {suite if inside_handler else "pass"}
    else:
        {"pass" if inside_handler else suite}
    finally:
        {"ignore = print" if cleanup else "pass"}
except OSError:
    ignore(Exception)
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(not cleanup)


@pytest.mark.unit
@given(
    statement=st.sampled_from(
        ["x = may_fail()", "if may_fail(): pass", "ignore = obj.may_fail()", "x = obj.run(may_fail())"]
    )
)
def test_a_failing_nested_call_precedes_the_assignment_target(policy, statement):
    source = f"""ignore = print
try:
    try:
        pass
    except KeyError:
        pass
    else:
        from contextlib import suppress as ignore
        {statement}
        ignore = print
except OSError:
    ignore(Exception)
"""
    assert [finding.line for finding in policy.inspect_source(source, "reef/example.py")] == [12]


@pytest.mark.unit
@given(exit_kind=st.sampled_from(["break", "continue", "pass", "for x in xs: break"]), reset=st.booleans())
def test_a_loop_exit_in_finally_can_cancel_a_pending_exception(policy, exit_kind, reset):
    source = f"""ignore = print
for item in items:
    try:
        from contextlib import suppress as ignore
        raise OSError
    finally:
        {exit_kind}
else:
    {"ignore = print" if reset else "pass"}
ignore(Exception)
"""
    reaches = exit_kind == "break" or (exit_kind == "continue" and not reset)
    assert len(policy.inspect_source(source, "reef/example.py")) == int(reaches)


@pytest.mark.unit
@given(
    test=st.sampled_from(["True", "1", "flag"]),
    reset=st.booleans(),
)
def test_a_constant_true_loop_can_only_finish_at_a_break(policy, test, reset):
    source = f"""from contextlib import suppress as ignore
while {test}:
    {"ignore = print" if reset else "pass"}
    break
ignore(Exception)
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(test == "flag" or not reset)


@pytest.mark.unit
@given(
    kind=st.sampled_from(["global ignore", "pass"]),
    call=st.sampled_from(["disable()", "pass", "if flag: disable()"]),
    value=st.sampled_from(["ignore = print", "from contextlib import suppress as ignore"]),
)
def test_an_earlier_call_can_rebind_a_suppression_alias_in_the_module(policy, kind, call, value):
    source = f"""from contextlib import suppress as ignore
def disable():
    {kind}
    {value}
def run():
    ignore(Exception)
{call}
run()
ignore = print
"""
    changed = kind == "global ignore" and call == "disable()" and value == "ignore = print"
    assert len(policy.inspect_source(source, "reef/example.py")) == int(not changed)


@pytest.mark.unit
@given(enter=st.booleans(), leave=st.booleans(), depth=st.integers(1, 3))
def test_break_runs_each_enclosing_cleanup_before_leaving_the_loop(policy, enter, leave, depth):
    import textwrap

    alias = "from contextlib import suppress as ignore"
    reset = "ignore = print"
    body = "break"
    for i in range(depth):
        cleanup = (alias if leave else reset) if i == depth - 1 else "pass"
        body = "try:\n" + textwrap.indent(body, "    ") + "\nfinally:\n    " + cleanup
    source = (alias if enter else reset) + "\nwhile True:\n" + textwrap.indent(body, "    ") + "\nignore(Exception)"
    assert len(policy.inspect_source(source, "reef/example.py")) == int(leave)


@pytest.mark.unit
@given(
    branch=st.sampled_from(["pass", "if flag: configure = lambda value: None", "configure = lambda value: None"]),
    value=st.sampled_from(["print", "ignore", "value", "None"]),
)
def test_only_a_definite_non_suppressor_write_kills_the_original_alias(policy, branch, value):
    source = f"""from contextlib import suppress as ignore
def configure(value):
    global ignore
    ignore = {value}
{branch}
configure(ignore)
ignore(Exception)
"""
    cleared = branch == "pass" and value in ("print", "None")
    assert len(policy.inspect_source(source, "reef/example.py")) == int(not cleared)


@pytest.mark.unit
@given(st.sampled_from(["raise", "raise RuntimeError", "pass"]), st.booleans())
def test_reraising_one_subgroup_does_not_undo_bindings_for_other_subgroups(policy, ending, import_alias):
    source = f"""ignore = print
try:
    raise ExceptionGroup("both", [ValueError(), TypeError()])
except* ValueError:
    {"from contextlib import suppress as ignore" if import_alias else "pass"}
    {ending}
except* TypeError:
    ignore(Exception)
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(import_alias)


@pytest.mark.unit
@given(
    jump=st.sampled_from(["continue", "pass"]),
    first=st.sampled_from(["ignore = print", "from contextlib import suppress as ignore"]),
    call=st.booleans(),
)
def test_a_loop_header_sees_new_bindings_and_reports_each_call_once(policy, jump, first, call):
    source = f"""{first}
flag = False
while True:
    {"ignore(Exception)" if call else "pass"}
    if flag: break
    from contextlib import suppress as ignore
    flag = True
    {jump}
ignore(Exception)
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py")] == ([4, 9] if call else [9])


@pytest.mark.unit
@given(
    statement=st.sampled_from(["if flag:", "while flag:", "for x in xs:"]), alias=st.sampled_from(["ignore", "quiet"])
)
def test_a_possible_later_write_prevents_a_definite_global_removal(policy, statement, alias):
    source = f"""from contextlib import suppress as {alias}
def configure():
    global {alias}
    {alias} = print
    {statement}
        from contextlib import suppress as {alias}
configure()
{alias}(Exception)
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py")] == [8]


@pytest.mark.unit
@given(action=st.sampled_from(["enable()", "return enable()", "x = enable()", "x = (enable(),)"]))
def test_a_call_can_override_an_earlier_global_write(policy, action):
    source = f"""from contextlib import suppress as ignore
def enable():
    global ignore
    from contextlib import suppress as ignore
def configure():
    global ignore
    ignore = print
    {action}
configure()
ignore(Exception)
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py")] == [10]


@pytest.mark.unit
@given(
    failure=st.sampled_from(["disable()", "{}['missing']", "None.missing", "1 / 0", "-None"]),
    handler=st.booleans(),
)
def test_failed_expressions_carry_prior_aliases_to_outer_handlers(policy, failure, handler):
    dispatch = "except ValueError:" if handler else "except ValueError: pass\n    else:"
    source = f"""ignore = print
def disable():
    global ignore
    value = 1 / 0
    ignore = print
try:
    try:
        {"raise ValueError" if handler else "pass"}
    {dispatch}
        from contextlib import suppress as ignore
        result = {failure}
except (TypeError, AttributeError, KeyError, ZeroDivisionError):
    ignore(Exception)
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == 1


@pytest.mark.unit
@given(target=st.sampled_from(["ignore, _", "[ignore, _]", "ignore, *_"]), argument=st.booleans())
def test_a_shadowed_builtin_or_destructuring_can_restore_the_alias(policy, target, argument):
    action = "ignore = print" if argument else f"{target} = suppress, None"
    source = f"""from contextlib import suppress as ignore, suppress
def configure({"print" if argument else ""}):
    global ignore
    ignore = print
    {action}
configure({"ignore" if argument else ""})
ignore(Exception)
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py")] == [7]


@pytest.mark.unit
@given(st.booleans())
def test_a_yield_in_a_nested_return_annotation_defers_the_outer_call(policy, generator):
    source = f"""from contextlib import suppress as ignore
def run():
    ignore(Exception)
    def inner() -> {"(yield 1)" if generator else "int"}: pass
result = run()
ignore = print
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(not generator)


@pytest.mark.unit
@given(depth=st.integers(1, 16))
def test_cleanup_import_reaches_a_break_even_if_already_live_on_another_edge(policy, depth):
    from textwrap import indent

    body = "pass"
    for _ in range(depth):
        body = "ignore = print\nwhile flag:\n" + indent(body + "\nfrom contextlib import suppress as ignore", "    ")
    source = (
        body
        + """
while True:
    try:
        if flag:
            from contextlib import suppress as ignore
        else:
            ignore = print
            break
    finally:
        from contextlib import suppress as ignore
ignore(Exception)
"""
    )
    assert len(policy.inspect_source(source, "reef/example.py")) == 1


@pytest.mark.unit
@given(
    action=st.sampled_from(["enable()", "disable()"]),
    suite=st.sampled_from(["class", "cleanup", "class_cleanup"]),
)
def test_known_global_effects_are_visible_across_eager_scopes(policy, action, suite):
    statement = {
        "class": f"class Holder:\n    {action}",
        "cleanup": f"try: disable()\nfinally: {action}",
        "class_cleanup": f"try: disable()\nfinally:\n    class Holder:\n        {action}",
    }[suite]
    source = f"""from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
def run():
    ignore(Exception)
{statement}
run()
ignore = print
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"] == (
        [9] if action == "enable()" else []
    )


@pytest.mark.unit
@given(condition=st.sampled_from(["", "if flag: "]), local=st.booleans())
def test_a_class_body_can_change_globals_without_overwriting_class_locals(policy, condition, local):
    source = f'''from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def run():
    ignore(Exception)
class Holder:
    """A holder."""
    {"from contextlib import suppress as ignore" if local else "pass"}
    {condition}disable()
    ignore(Exception)
run()
ignore = print
'''
    assert sorted(f.line for f in policy.inspect_source(source, "reef/example.py")) == (
        [6, 11] if condition else [11] if local else []
    )


@pytest.mark.unit
@given(
    shadow=st.sampled_from(["pass", "if flag: ignore = print", "ignore = print", "ignore = print; del ignore"]),
    cleanup=st.booleans(),
)
def test_a_class_can_fall_back_to_a_restored_global_on_any_unshadowed_path(policy, shadow, cleanup):
    action = "try: disable()\n    finally: enable()" if cleanup else "disable()\n    enable()"
    source = f'''from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
class Holder:
    """A holder."""
    {shadow}
    {action}
    ignore(Exception)
ignore(Exception)
'''
    assert sorted(f.line for f in policy.inspect_source(source, "reef/example.py")) == (
        [14] if shadow == "ignore = print" else [13, 14]
    )


@pytest.mark.unit
@given(exit_kind=st.sampled_from(["return", "return 0", "if flag: return", "pass"]), final=st.booleans())
def test_returning_handlers_only_contribute_bindings_to_cleanup(policy, exit_kind, final):
    source = f"""def perform(error, flag):
    ignore = print
    try:
        raise error
    except ValueError:
        from contextlib import suppress as ignore
        {exit_kind}
    except TypeError:
        ignore = print
    finally:
        {"ignore(Exception)" if final else "pass"}
    ignore(Exception)
"""
    expected = [11] if final else []
    if exit_kind in ["if flag: return", "pass"]:
        expected.append(12)
    assert [f.line for f in policy.inspect_source(source, "reef/example.py")] == expected


@pytest.mark.unit
@given(cleanup=st.sampled_from(["pass", "ignore = print"]), direct=st.booleans())
def test_a_returned_closure_reads_bindings_after_cleanup(policy, cleanup, direct):
    source = f"""def factory():
    from contextlib import suppress as ignore
    def run():
        ignore(Exception)
    try:
        return {"run" if direct else "lambda: run()"}
    finally:
        {cleanup}
factory()()
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py")] == ([] if cleanup != "pass" else [4])


@pytest.mark.unit
@given(enable=st.booleans(), declared=st.booleans())
def test_explicit_class_globals_are_published_at_class_exit(policy, enable, declared):
    source = f'''from contextlib import suppress as ignore
class Holder:
    """A holder."""
    {"global ignore" if declared else "pass"}
    {"from contextlib import suppress as ignore" if enable else "ignore = print"}
def run():
    ignore(Exception)
run()
ignore = print
'''
    assert len(policy.inspect_source(source, "reef/example.py")) == int(enable or not declared)


@pytest.mark.unit
@given(reset=st.booleans(), alias=st.sampled_from(["quiet", "ignore"]))
def test_suppressed_exceptions_reach_the_following_statement_after_cleanup(policy, reset, alias):
    source = f"""import contextlib
{alias} = print
with contextlib.suppress(OSError):
    try:
        from contextlib import suppress as {alias}
        raise OSError
    finally:
        {"pass" if not reset else alias + " = print"}
{alias}(Exception)
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(not reset)


@pytest.mark.unit
@given(
    expression=st.sampled_from(["[disable() FOR]", "{disable() FOR}", "{item: disable() FOR}"]),
    iterable=st.sampled_from(["(1,)", "[]", "items", "[1] if flag"]),
)
def test_eager_comprehensions_publish_only_executed_global_writes(policy, expression, iterable):
    source = f"""from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def run():
    ignore(Exception)
{expression.replace("FOR", "for item in " + iterable)}
run()
ignore = print
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(iterable != "(1,)")


@pytest.mark.unit
@given(
    expression=st.sampled_from(
        [
            "[(disable := print) for x in xs]",
            "[x for x in xs if (disable := print)]",
            "[disable for disable in xs]",
            "[[(disable := print) for y in (1,)] for x in xs]",
        ]
    ),
    empty=st.booleans(),
)
def test_only_comprehension_assignment_expressions_replace_the_enclosing_function(policy, expression, empty):
    source = f"""from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
{expression.replace("xs", "[]" if empty else "(1,)")}
disable()
ignore(Exception)
"""
    assert len(policy.inspect_source(source, "reef/example.py")) == int(not empty and ":=" in expression)


@pytest.mark.unit
@given(depth=st.integers(1, 5), target=st.sampled_from(["ignore", "other", "(other, ignore)"]))
def test_nested_comprehensions_see_outer_targets_without_leaking_them(policy, depth, target):
    body = "ignore(Exception)"
    for _ in range(depth):
        body = f"[{body} for item in (1,)]"
    values = "((1, print),)" if target.startswith("(") else "(print,)"
    source = f"""from contextlib import suppress as ignore
[{body} for {target} in {values}]
ignore(Exception)
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py")] == ([2, 3] if target == "other" else [3])


@pytest.mark.unit
@given(
    deferred=st.sampled_from(["lambda: ignore(Exception)", "(ignore(Exception) for n in (1,))"]),
    target=st.sampled_from(["ignore", "item", "(item, ignore)"]),
    nested=st.booleans(),
)
def test_comprehension_closures_keep_their_iteration_cells(policy, deferred, target, nested):
    element = f"[{deferred} for k in (1,)]" if nested else deferred
    values = "((1, print),)" if target.startswith("(") else "(print,)"
    source = f"""from contextlib import suppress as ignore
funcs = [{element} for {target} in {values}]
ignore(Exception)
"""
    assert sorted(f.line for f in policy.inspect_source(source, "reef/example.py")) == (
        [2, 3] if target == "item" else [3]
    )


@pytest.mark.unit
@given(action=st.sampled_from(["switch.enable", "x = switch.enable", "return switch.enable", "switch[0]"]))
def test_implicit_calls_can_restore_a_global_alias(policy, action):
    source = f"""from contextlib import suppress as ignore
class Switch:
    @property
    def enable(self):
        global ignore
        from contextlib import suppress as ignore
    def __getitem__(self, key):
        return self.enable
switch = Switch()
def configure():
    global ignore
    ignore = print
    {action}
configure()
with ignore(Exception):
    raise ValueError
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"] == [15]


@pytest.mark.unit
@given(
    after=st.sampled_from(["obj.value", "obj[0]", "obj()", "if obj: pass"]),
    module=st.booleans(),
    reset=st.booleans(),
)
def test_uncertain_effects_keep_possible_global_imports(policy, after, module, reset):
    binding = "import contextlib as ignore" if module else "from contextlib import suppress as ignore"
    source = f"""ignore = print
def configure(obj):
    global ignore
    {binding}
    {"ignore = print" if reset else "pass"}
    {after}
configure(obj)
ignore{".suppress" if module else ""}(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [f.line for f in findings if f.rule == "broad-except"] == ([] if reset else [8])


@pytest.mark.unit
@given(local=st.booleans(), initial=st.booleans(), update=st.booleans())
def test_class_globals_bypass_function_bindings(policy, local, initial, update):
    alias = "from contextlib import suppress as ignore"
    reset = "ignore = print"
    source = f"""{alias if initial else reset}
def run():
    {alias if local else reset}
    class Switch:
        global ignore
        ignore(Exception)
        {alias if update else reset}
        ignore(Exception)
    ignore(Exception)
run()
"""
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [line for line, active in [(6, initial), (8, update), (9, local)] if active]
    assert [f.line for f in findings if f.rule == "broad-except"] == expected


@pytest.mark.unit
@given(
    assignment=st.sampled_from(["disable = value", "disable: object = value", "if value: disable = value"]),
    declare=st.booleans(),
    conditional=st.booleans(),
)
def test_possible_global_replacement_invalidates_a_callee(policy, assignment, declare, conditional):
    source = f"""from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def configure(value):
    {"global disable" if declare else "pass"}
    {assignment}
{"if flag: " if conditional else ""}configure(lambda: None)
disable()
ignore(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [f.line for f in findings if f.rule == "broad-except"] == ([10] if declare else [])


@pytest.mark.unit
@given(local=st.booleans(), outer=st.booleans(), inner=st.booleans(), module=st.booleans())
def test_nested_classes_share_live_module_writes(policy, local, outer, inner, module):
    alias = "import contextlib as ignore" if module else "from contextlib import suppress as ignore"
    reset = "ignore = print"
    call = "ignore.suppress(Exception)" if module else "ignore(Exception)"
    source = f"""ignore = print
def run():
    {alias if local else reset}
    class Outer:
        global ignore
        {alias if outer else reset}
        class Inner:
            global ignore
            {call}
            {alias if inner else reset}
        {call}
    {call}
run()
"""
    findings = policy.inspect_source(source, "reef/example.py")
    expected = [line for line, active in [(9, outer), (11, inner), (12, local)] if active]
    assert [f.line for f in findings if f.rule == "broad-except"] == expected


@pytest.mark.unit
@given(
    expression=st.sampled_from(
        [
            "[(disable := print) for item in (1,)]",
            "{(disable := print) for item in (1,)}",
            "{item: (disable := print) for item in (1,)}",
            "list((disable := print) for item in (1,))",
            "[item for item in (1,) if (disable := print)]",
            "[[(disable := print) for x in (1,)] for item in (1,)]",
            "lambda value=(disable := print): value",
            "def nested(value=(disable := print)): pass",
        ]
    ),
    global_write=st.booleans(),
)
def test_only_enclosing_expression_bindings_can_replace_global_callees(policy, expression, global_write):
    action = expression if global_write else "[lambda: (disable := print) for disable in (1,)]"
    source = f"""from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def configure():
    global disable
    {action}
configure()
disable()
ignore(Exception)
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"] == (
        [10] if global_write else []
    )


@pytest.mark.unit
@given(depth=st.integers(1, 3), global_write=st.booleans(), deferred=st.booleans())
def test_only_executed_class_globals_can_replace_module_callees(policy, depth, global_write, deferred):
    import textwrap

    body = ("global disable\n" if global_write else "") + "disable = print"
    if deferred:
        body = "def method(self):\n" + textwrap.indent(body, "    ")
    for level in range(depth):
        body = f"class Layer{level}:\n" + textwrap.indent(body, "    ")
    source = f"""from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def configure():
{textwrap.indent(body, "    ")}
configure()
disable()
ignore(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == (global_write and not deferred)


@pytest.mark.unit
@given(global_write=st.booleans(), module=st.booleans())
def test_class_imports_can_publish_global_aliases_from_calls(policy, global_write, module):
    source = f"""ignore = print
def configure():
    class Switch:
        {"global ignore" if global_write else "pass"}
        {"import contextlib as ignore" if module else "from contextlib import suppress as ignore"}
configure()
ignore{".suppress" if module else ""}(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [f.line for f in findings if f.rule == "broad-except"] == ([7] if global_write else [])


@pytest.mark.unit
@given(depth=st.integers(1, 5), recursive=st.booleans(), replace=st.booleans())
def test_transitive_calls_invalidate_only_reachable_global_writes(policy, depth, recursive, replace):
    source = """from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def replace():
    global disable
    disable = print
"""
    action = "replace()" if replace else "pass"
    for index in range(depth):
        source += f"def layer{index}():\n    {action}\n"
        action = f"layer{index}()"
    if recursive:
        source += "    if flag: layer0()\n"
    source += f"{action}\ndisable()\nignore(Exception)\n"
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == replace


@pytest.mark.unit
@given(kind=st.sampled_from(["local", "parameter", "nested", "global", "comprehension"]))
def test_transitive_call_resolution_respects_lexical_shadowing(policy, kind):
    body = {
        "local": "enable = lambda: None\n    enable()",
        "parameter": "enable()",
        "nested": "def enable(): pass\n    enable()",
        "global": "global enable\n    enable()",
        "comprehension": "[enable() for enable in (lambda: None,)]",
    }[kind]
    source = f"""ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
def configure({"enable" if kind == "parameter" else ""}):
    {body}
def run():
    ignore(Exception)
configure({"lambda: None" if kind == "parameter" else ""})
run()
ignore = print
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == (kind == "global")


@pytest.mark.unit
@given(in_class=st.booleans(), first=st.booleans(), module=st.booleans())
def test_function_effects_follow_the_order_of_calls_imports_and_overwrites(policy, in_class, first, module):
    alias = "import contextlib as ignore" if module else "from contextlib import suppress as ignore"
    if in_class:
        body = "class Holder:\n        global ignore\n        "
        actions = [alias, "ignore = print"]
    else:
        body = "global enable\n    "
        actions = ["enable()", "enable = print"]
    if not first:
        actions.reverse()
    source = f"""ignore = print
def enable():
    global ignore
    {alias}
def configure():
    {body}{actions[0]}
    {"    " if in_class else ""}{actions[1]}
def run():
    ignore{".suppress" if module else ""}(Exception)
configure()
run()
ignore = print
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == (first != in_class)


@pytest.mark.unit
@given(action=st.sampled_from(["conditional", "early", "late", "exception", "local"]))
def test_class_and_conditional_writes_reach_only_their_own_paths(policy, action):
    body = {
        "conditional": "def setup(flag):\n    global ignore\n    if flag:\n        from contextlib import suppress as ignore\nsetup(True)",
        "early": "def setup():\n    class Holder:\n        enable()\n        enable = print\nsetup()",
        "late": "def setup():\n    class Holder:\n        enable = print\n        enable()\nsetup()",
        "exception": "try:\n    class Holder:\n        global ignore\n        from contextlib import suppress as ignore\n        may_fail()\n        ignore = print\nexcept OSError:",
        "local": "try:\n    class Holder:\n        from contextlib import suppress as ignore\n        may_fail()\nexcept OSError:",
    }[action]
    indent = "    " if body.endswith(":") else ""
    source = f"""ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
{body}
{indent}ignore(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == (action not in {"late", "local"})


@pytest.mark.unit
@given(size=st.integers(0, 4), expression=st.sampled_from(["[BODY]", "{BODY}", "{x: BODY}"]))
def test_comprehensions_carry_aliases_to_later_iterations_once(policy, size, expression):
    body = f"(ignore(Exception), enable()) for x in {tuple(range(size))}"
    source = f"""ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
{expression.replace("BODY", body)}
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert [f.line for f in findings if f.rule == "broad-except"] == ([5] if size > 1 else [])


@pytest.mark.unit
@given(kind=st.sampled_from(["eager", "lazy", "iterable", "after", "before"]))
def test_only_executed_calls_whose_effects_survive_are_published(policy, kind):
    fragment = {
        "eager": "values = [enable() for x in (1,)]",
        "lazy": "values = (enable() for x in (1,))",
        "iterable": "values = (x for x in (enable(),))",
        "after": "enable(); ignore = print",
        "before": "ignore = print; enable()",
    }[kind]
    source = f"""ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
def configure():
    global ignore
    {fragment}
def run():
    ignore(Exception)
configure()
run()
ignore = print
"""
    assert len([f for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"]) == int(
        kind not in ("after", "lazy")
    )


@pytest.mark.unit
@given(reverse=st.booleans(), conditional=st.booleans(), depth=st.integers(0, 3))
def test_nested_calls_see_the_bindings_left_by_earlier_helpers(policy, reverse, conditional, depth):
    helpers = ""
    action = "replace()"
    for index in range(depth):
        helpers += f"def helper{index}():\n    {action}\n"
        action = f"helper{index}()"
    if conditional:
        action = "if flag: " + action
    first, second = ("enable()", action) if reverse else (action, "enable()")
    source = f"""ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
def replace():
    global enable
    enable = print
{helpers}def configure():
    {first}
    {second}
configure()
ignore(Exception)
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == (reverse or conditional)


@pytest.mark.unit
@given(shadow=st.sampled_from(["none", "local", "argument", "branch"]))
def test_deferred_calls_use_the_available_helper_binding(policy, shadow):
    local = {"local": "disable = lambda: None", "branch": "if flag: disable = lambda: None"}.get(shadow, "pass")
    source = f"""from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
def run({"disable" if shadow == "argument" else ""}):
    {local}
    disable()
    ignore(Exception)
run({"lambda: None" if shadow == "argument" else ""})
ignore = print
"""
    assert len([f for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"]) == int(
        shadow != "none"
    )


@pytest.mark.unit
@given(module=st.booleans(), reverse=st.booleans(), conditional=st.booleans())
def test_imports_and_nested_helper_writes_share_execution_order(policy, module, reverse, conditional):
    alias = "import contextlib as ignore" if module else "from contextlib import suppress as ignore"
    disable = "if flag: disable()" if conditional else "disable()"
    first, second = (disable, alias) if reverse else (alias, disable)
    source = f"""ignore = print
def disable():
    global ignore
    ignore = print
def configure():
    global ignore
    {first}
    {second}
def run():
    ignore{".suppress" if module else ""}(Exception)
configure()
run()
ignore = print
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == (reverse or conditional)


@pytest.mark.unit
@given(keyword=st.booleans(), nested=st.booleans(), preceding=st.booleans())
def test_helper_targets_are_captured_before_their_arguments(policy, keyword, nested, preceding):
    argument = "wrapper(replace())" if nested else "replace()"
    action = "replace(); disable()" if preceding else f"disable({'arg=' if keyword else ''}{argument})"
    source = f"""from contextlib import suppress as ignore
def disable(arg=None):
    global ignore
    ignore = print
def replace():
    global disable
    disable = print
def wrapper(value): return value
def configure():
    {action}
def run():
    ignore(Exception)
configure()
run()
ignore = print
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == preceding


@pytest.mark.unit
@given(
    iterable=st.sampled_from(["()", "[]", "{}", "''", "b''", "(1,)"]),
    expression=st.sampled_from(
        ["[enable() for i in ITEMS]", "{enable() for j in (1,) for i in ITEMS}", "{i:enable() for i in ITEMS}"]
    ),
)
def test_call_summary_matches_execution_of_eager_comprehensions(policy, iterable, expression):
    source = f"""ignore = print
def enable():
    global ignore
    from contextlib import suppress as ignore
def configure():
    values = {expression.replace("ITEMS", iterable)}
def run():
    ignore(Exception)
configure()
run()
ignore = print
"""
    assert [f.line for f in policy.inspect_source(source, "reef/example.py") if f.rule == "broad-except"] == (
        [8] if iterable == "(1,)" else []
    )


@pytest.mark.unit
@given(
    container=st.sampled_from(
        [
            "{0: disable()}",
            "{disable(): 0}",
            "{**disable()}",
            "{0: enable(), disable(): 1}",
            "{0: disable(), enable(): 1}",
            "not disable()",
            "(disable(),)[0]",
            "flag and disable()",
        ]
    )
)
def test_helper_effects_follow_eager_expression_evaluation(policy, container):
    source = f"""from contextlib import suppress as ignore
result = {"{}" if "**" in container else "None"}
def enable():
    global ignore
    from contextlib import suppress as ignore
def disable():
    global ignore
    ignore = print
    return result
def configure():
    return {container}
def run():
    ignore(Exception)
configure()
run()
ignore = print
"""
    findings = policy.inspect_source(source, "reef/example.py")
    assert any(f.rule == "broad-except" for f in findings) == (
        container in ("{0: disable(), enable(): 1}", "flag and disable()")
    )
