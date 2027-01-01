"""Config checks: the matchers a descriptor's ``checks`` use, how a key selects values, and how render refuses."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import reef.harness.adapters
from reef.harness.adapters import BUILTIN_ADAPTERS
from reef.harness.adapters.descriptor import (
    ADAPTER_FILE,
    AdapterDescriptor,
    AdapterRenderer,
    DescriptorError,
    RenderError,
)
from reef.harness.adapters.descriptor_parser import load_descriptor
from reef.harness.adapters.matchers import ABSENT, parse_matcher
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from tests.support.harness_render import descriptor_data, write_descriptor

OPENCODE = "plugin/config.json"


def test_every_descriptor_file_is_a_bundled_adapter() -> None:
    adapters_dir = Path(reef.harness.adapters.__file__).parent
    assert {path.parent.name for path in adapters_dir.glob(f"*/{ADAPTER_FILE}")} == set(BUILTIN_ADAPTERS)


SCALARS = (
    st.none() | st.booleans() | st.integers(-9, 9) | st.sampled_from(["a", "x", "1", "false", " FALSE ", "   ", ""])
)
JSON_VALUES = st.recursive(
    SCALARS,
    lambda children: (
        st.lists(children, max_size=3)
        | st.dictionaries(st.sampled_from(["a", "b", "model", "models"]), children, max_size=3)
    ),
    max_leaves=10,
)


@pytest.mark.property
@given(JSON_VALUES, JSON_VALUES)
@example({"a": [1, None]}, {"a": [True, None]})
@example(False, 0)
@example(1, "1")
def test_literal_matchers_agree_with_typed_json_equality(value, other):
    # Integer-only numbers make canonical JSON an independent oracle, including nested bool/int pairs.
    literal = json.dumps(value, sort_keys=True)
    equal = literal == json.dumps(other, sort_keys=True)
    matcher = parse_matcher(f"Eq({literal})", None)
    assert matcher.matches(value) and matcher.matches(other) == equal
    options = parse_matcher(f'IsIn(["alternative", {literal}])', None)
    assert options.matches(value) and options.matches(other) == equal
    if type(value) is int:
        assert matcher.matches(float(value))


@pytest.mark.property
@given(JSON_VALUES | st.just(ABSENT))
@example(ABSENT)
@example("x")
@example(["b", "a"])
@example({"models": [], "metadata": 1})
@example([1, 2])
def test_composite_matchers_obey_json_collection_and_absence_rules(value):
    def matches(source):
        return parse_matcher(source, None).matches(value)

    obj, array = isinstance(value, dict), isinstance(value, list)
    assert matches("AnyOf(IsAbsent(), Eq(null))") == (value is ABSENT or value is None)
    assert matches('Not(Eq("x"))') == (value != "x")
    assert matches("IsObject()") == obj
    assert matches("AllOf(IsInt(), Ge(1))") == (type(value) is int and value > 0)
    assert matches('Each(Key(IsIn(["a", "b"])))') == (
        value is ABSENT or (obj and set(value) <= {"a", "b"}) or value == []
    )
    assert matches('Contains(Key(IsIn(["model", "models"])))') == (obj and bool({"model", "models"} & value.keys()))
    assert matches("Each(Value(IsObject()))") == (
        value is ABSENT or (obj and all(isinstance(v, dict) for v in value.values())) or value == []
    )
    assert matches("Each(Ge(1))") == (
        value is ABSENT or value == {} or (array and all(type(v) is int and v >= 1 for v in value))
    )
    assert matches('Contains(Eq("a"))') == (array and "a" in value)
    assert not matches('Key(Eq("a"))')
    text = value if isinstance(value, str) else json.dumps(value) if value is not ABSENT else None
    assert matches('Strip(Lowercase(IsIn(["0", "false", ""])))') == (
        not obj and not array and text is not None and text.strip().lower() in ("0", "false", "")
    )
    assert matches('StartsWith("a")') == (isinstance(value, str) and value.startswith("a"))


@pytest.mark.property
@given(st.text(alphabet="abAB_!", max_size=16))
@example("aaa")
@example("aaab")
def test_text_matchers_compare_the_whole_scalar_or_the_requested_part(text):
    literal = json.dumps(text.upper())
    assert parse_matcher(f"Uppercase(Eq({literal}))", None).matches(text)
    assert parse_matcher('EndsWith("b")', None).matches(text) == text.endswith("b")
    assert parse_matcher('HasSubstr("a")', None).matches(text) == ("a" in text)
    assert parse_matcher('MatchesRegex("a+")', None).matches(text) == (set(text) == {"a"})


@pytest.mark.property
@given(st.dictionaries(st.sampled_from(["metadata", "model", "other"]), JSON_VALUES))
def test_parse_json_checks_nested_object_keys_and_refuses_unreadable_bodies(body):
    matcher = parse_matcher('ParseJson(AllOf(IsObject(), Not(Contains(Key(Eq("model"))))))', None)
    encoded = json.dumps(body)
    assert matcher.matches(encoded) == ("model" not in body)
    assert not matcher.matches(body)
    assert not matcher.matches("\ufeff" + encoded)
    assert not matcher.matches(encoded[:-1])


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("Eq(", "cannot parse"),
        ("Foo(1)", "unknown matcher Foo"),
        ("__import__('os')", "unknown matcher __import__"),
        ("Eq(True)", "write true for a boolean"),
        ("Eq(x)", "x is not a JSON literal"),
        ("Not(1)", "1 is not a matcher call"),
        ("Not(Eq(1)).matches", "is not a matcher call"),
        ("Eq(1, 2)", "Eq takes one argument"),
        ("Eq(value=1)", "is not a matcher call"),
        ("IsAbsent(1)", "IsAbsent takes no arguments"),
        ("AllOf()", "AllOf takes one or more matchers"),
        ("IsIn(1)", "IsIn takes a list"),
        ("StartsWith(1)", "StartsWith takes a string"),
        ("Ge('1')", "Ge takes a number"),
        ("MatchesRegex('(')", "is not a regular expression"),
        ("IsDefault()", r"IsDefault\(\) needs a key without \* or \*\*"),
    ],
)
def test_a_match_expression_that_is_not_one_matcher_call_is_refused(source: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_matcher(source, None)


def checked(
    tmp_path: Path, checks: object, defaults: dict[str, object] | None = None, *, renderer: bool = False
) -> AdapterDescriptor:
    """The opencode descriptor with these checks and defaults on its primary target, loaded from YAML; with the
    base renderer unless ``renderer``, so only the checks act."""
    data = descriptor_data("opencode")
    primary = data["config"]["primary"]
    primary["checks"] = checks
    if defaults is not None:
        primary["defaults"] = defaults
    descriptor = load_descriptor(write_descriptor(tmp_path, data))
    return descriptor if renderer else replace(descriptor, renderer=AdapterRenderer)


def render_config(descriptor: AdapterDescriptor, data: dict[str, object]) -> dict[str, object]:
    return json.loads(render_tree(HarnessTree({"config/primary.json": json.dumps(data)}), descriptor)[OPENCODE])


def test_is_default_keeps_the_value_the_defaults_set(tmp_path: Path) -> None:
    descriptor = checked(
        tmp_path,
        [{"key": ["autoupdate", "nested.key"], "match": "IsDefault()"}],
        {"autoupdate": False, "nested": {"key": 1}},
    )
    assert render_config(descriptor, {"autoupdate": False, "nested": {"key": 1}})["nested"] == {"key": 1}
    with pytest.raises(RenderError, match=r"on autoupdate in plugin/config\.json: it must match IsDefault\(\)"):
        render_config(descriptor, {"autoupdate": True})
    # Booleans only match booleans: false refuses 0, which == false.
    with pytest.raises(RenderError, match="on autoupdate in"):
        render_config(descriptor, {"autoupdate": 0})
    # A section the tree replaces with a value that is not an object takes the checked key below it away.
    with pytest.raises(RenderError, match=r"on nested\.key in"):
        render_config(descriptor, {"nested": "flat"})


def test_is_default_of_a_key_the_defaults_do_not_set_is_is_absent(tmp_path: Path) -> None:
    descriptor = checked(tmp_path, [{"key": "small_model", "match": "IsDefault()"}], {})
    for value in ["reef/served", None, "", {}, []]:
        # An empty value is a set one.
        with pytest.raises(RenderError, match="on small_model in"):
            render_config(descriptor, {"small_model": value})
    assert "small_model" not in render_config(descriptor, {})


def test_a_star_visits_every_key_of_an_object_and_every_item_of_a_list(tmp_path: Path) -> None:
    descriptor = checked(tmp_path, [{"key": ["agents.*.model", "tasks.*.model"], "match": "IsAbsent()"}], {})
    with pytest.raises(RenderError, match=r"on agents\.reviewer\.model in"):
        render_config(descriptor, {"agents": {"reviewer": {"model": "m"}}})
    with pytest.raises(RenderError, match=r"on tasks\.0\.model in"):
        render_config(descriptor, {"tasks": [{"model": "m"}]})
    assert render_config(descriptor, {"agents": {"reviewer": {"tools": ["read"]}}, "tasks": "none"})["tasks"] == "none"


def test_a_double_star_visits_every_value_below_the_key(tmp_path: Path) -> None:
    descriptor = checked(tmp_path, [{"key": "plugin.**", "match": 'Not(StartsWith("!!js "))'}], {})
    with pytest.raises(RenderError, match=r"on plugin\.config\.agents\.1\.model in"):
        render_config(descriptor, {"plugin": {"config": {"agents": [{}, {"model": "!!js pick()"}]}}})
    with pytest.raises(RenderError, match=r"on plugin in"):
        render_config(descriptor, {"plugin": "!!js ({})"})
    render_config(descriptor, {"plugin": {"config": {"model": "!!jsx is text"}}, "other": "!!js 1"})


def test_a_refusal_names_the_failing_key_and_the_reason_but_not_the_value(tmp_path: Path) -> None:
    check = {"key": "env", "match": 'Each(Key(Not(HasSubstr("TOKEN"))))', "reason": "the binding owns credentials"}
    descriptor = checked(tmp_path, [check], {})
    with pytest.raises(RenderError) as refusal:
        render_config(descriptor, {"env": {"A": "1", "MY_TOKEN": "secret-value"}})
    assert str(refusal.value) == (
        "opencode harness tree fails the check on env key 'MY_TOKEN' in plugin/config.json: "
        "the binding owns credentials"
    )
    # Without a reason, the refusal gives the match expression, on one line however the descriptor wraps it.
    descriptor = checked(tmp_path, [{"key": ".", "match": "Each(Key(\n  IsIn(['a'])\n))"}], {})
    with pytest.raises(RenderError, match=r"on key 'b' in plugin/config\.json: it must match Each\(Key\( IsIn"):
        render_config(descriptor, {"b": 1})


def test_checks_run_before_the_adapter_steps(tmp_path: Path) -> None:
    # opencode's own step would refuse this tree, which leaves no agent to start a run; the check refuses it first.
    descriptor = checked(tmp_path, [{"key": "agent", "match": "IsAbsent()", "reason": "checked first"}], renderer=True)
    with pytest.raises(RenderError, match="checked first"):
        render_config(descriptor, {"agent": {"build": {"disable": True}, "plan": {"disable": True}}})


@pytest.mark.parametrize(
    ("checks", "message"),
    [
        pytest.param({"key": "a"}, "must be a list", id="not-a-list"),
        pytest.param([{"key": "a"}], "requires a match expression", id="no-match"),
        pytest.param([{"match": "IsAbsent()"}], r"requires a key: .*'\.' for the whole file", id="no-key"),
        pytest.param([{"key": "", "match": "IsAbsent()"}], "dot separated key names", id="empty-key"),
        pytest.param(
            [{"key": "a", "match": "IsAbsent()", "why": "x"}], "must be an object with key and match", id="field"
        ),
        pytest.param([{"key": "a", "match": "IsAbsent()", "reason": 1}], "reason must be a string", id="reason"),
        pytest.param([{"key": "a..b", "match": "IsAbsent()"}], "dot separated key names", id="empty-segment"),
        pytest.param([{"key": [".a"], "match": "IsAbsent()"}], "dot separated key names", id="leading-dot"),
        pytest.param([{"key": ["a", 5], "match": "IsAbsent()"}], "list of non-empty strings", id="key-type"),
        pytest.param([{"key": "a", "match": "Foo()"}], r"checks\[0\] match: unknown matcher Foo", id="matcher"),
        pytest.param([{"key": "a.*", "match": "IsDefault()"}], r"IsDefault\(\) needs a key without", id="default"),
    ],
)
def test_checks_are_validated_at_load(tmp_path: Path, checks: object, message: str) -> None:
    with pytest.raises(DescriptorError, match=message):
        checked(tmp_path, checks)
