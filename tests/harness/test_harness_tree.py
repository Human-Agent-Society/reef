"""Guarantees of the harness source tree: the tree and patch values, the parts an adapter's tree takes, and
validation."""

from __future__ import annotations

import json
import os
import re
from itertools import product
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.harness.adapters import BUILTIN_ADAPTERS, get_adapter
from reef.harness.adapters.parts import Format, Part, TreeLayout, TreeLayoutError, layout_from_evolve
from reef.harness.tree.tree import HarnessTree, TreePatch, normalized_path
from reef.harness.tree.validate import ValidationResult, validate_patch, validate_tree

PI = get_adapter("pi")
NATIVE = get_adapter("native")

TOOL = (
    "def run(args, workdir):\n    return str(args.get('text', '')).upper()\n\n\n"
    "NAME = 'shout'\nDESCRIPTION = 'Upper-case a string.'\n"
    "PARAMETERS = {'type': 'object', 'properties': {'text': {'type': 'string'}}}\nCAPABILITIES = []\n"
)
GRAPH = {
    "name": "main",
    "start": "think",
    "stages": {"think": {"kind": "model"}, "act": {"kind": "tools"}, "done": {"kind": "end"}},
    "edges": [
        {"from": "think", "when": "tool_calls", "to": "act"},
        {"from": "think", "when": "text", "to": "done"},
        {"from": "act", "when": "done", "to": "think"},
    ],
}


def problems(files: dict[str, str], descriptor=PI) -> tuple[str, ...]:
    return validate_tree(HarnessTree(files), descriptor).problems


# -- the tree and the patch ---------------------------------------------------------------------------------------


@pytest.mark.property
@given(st.lists(st.text(alphabet="a./\\é☀\0", max_size=12), max_size=8))
@example(["skills", "a", "SKILL.md"])
@example(["a", "é" * 128])
@example(["a" * 255] * 4 + ["z"])
@example(["a" * 255] * 3 + ["b" * 254, "c"])
def test_paths_have_the_same_acceptance_at_every_tree_boundary(parts):
    path = "/".join(parts)
    valid = (
        len(path.encode()) <= 1024
        and not {"\\", "\0"}.intersection(path)
        and all(p not in ("", ".", "..") and len(p.encode()) <= 255 for p in path.split("/"))
    )
    if valid:
        assert normalized_path(path) == path
        assert HarnessTree({}).apply(TreePatch.from_json({path: ""})) == HarnessTree({path: ""})
    else:
        with pytest.raises(ValueError):
            normalized_path(path)
        with pytest.raises(ValueError):
            HarnessTree({path: ""})
        with pytest.raises(ValueError):
            TreePatch.from_json({path: None})


def test_a_tree_is_an_immutable_sorted_value_and_refuses_a_file_that_is_also_a_directory() -> None:
    tree = HarnessTree({"rules.md": "b", "config/primary.json": "{}"})
    assert list(tree.files) == ["config/primary.json", "rules.md"]
    with pytest.raises(TypeError):
        tree.files["x"] = "y"  # type: ignore[index]
    with pytest.raises(ValueError, match="is a file and also the directory"):
        HarnessTree({"skills": "x", "skills/a/SKILL.md": "y"})
    with pytest.raises(ValueError, match="must hold text"):
        HarnessTree({"rules.md": b"bytes"})  # type: ignore[dict-item]
    # A lone surrogate survives JSON but cannot be written as UTF-8.
    with pytest.raises(ValueError, match="must be UTF-8 encodable"):
        HarnessTree({"rules.md": "\udc80"})
    assert HarnessTree({}).files == {}


def test_a_json_patch_reaches_its_target_and_a_diff_changes_only_the_files_that_differ() -> None:
    # Each file can be absent, empty or nonempty on either side of an edit.
    paths = ("rules.md", "skills/a/SKILL.md", "skills/b/SKILL.md")
    states = [dict(zip(paths, values, strict=True)) for values in product((None, "", "é\n"), repeat=len(paths))]
    for before, after in product(states, repeat=2):
        original = {path: text for path, text in before.items() if text is not None}
        target = {path: text for path, text in after.items() if text is not None}
        head = HarnessTree(original)
        # Even a patch that repeats writes and deletes missing files must reach the same tree.
        assert head.apply(TreePatch.from_json(after)).files == target
        diff = head.diff(HarnessTree(target))
        assert diff.changes == {path: after[path] for path in paths if before[path] != after[path]}
        decoded = TreePatch.from_json(json.loads(json.dumps(diff.to_json())))
        assert decoded == diff
        assert head.apply(decoded).files == target
        assert head.files == original


def test_a_patch_refuses_malformed_json_entries() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        TreePatch.from_json({3: "text"})
    with pytest.raises(ValueError, match="JSON object"):
        TreePatch.from_json(["rules.md"])
    with pytest.raises(ValueError):
        TreePatch.from_json({"../escape": "x"})
    with pytest.raises(ValueError, match="must hold text"):
        TreePatch.from_json({"rules.md": 3})


@pytest.mark.property
@given(st.text(alphabet="abcé", min_size=3, max_size=24))
@example("abc")
def test_path_and_content_boundaries_are_part_of_the_checksum(text):
    # All splits have identical concatenated bytes. Moving a boundary must still change the checksum.
    trees = [HarnessTree({text[:cut]: text[cut:]}) for cut in range(1, len(text))]
    assert len({tree.checksum() for tree in trees}) == len(trees)
    for tree in trees:
        restored = HarnessTree({}).apply(TreePatch.from_json(dict(tree.files)))
        assert tree.checksum() == restored.checksum()
        assert tree.checksum() != HarnessTree({key: value + "!" for key, value in tree.files.items()}).checksum()


def test_read_and_write_round_trip_and_read_refuses_a_link_and_binary_text(tmp_path: Path) -> None:
    tree = HarnessTree({"rules.md": "rules\n", "skills/a/SKILL.md": "é\n"})
    tree.write(tmp_path / "out")
    assert HarnessTree.read(tmp_path / "out") == tree
    with pytest.raises(ValueError, match="not empty"):
        tree.write(tmp_path / "out")
    with pytest.raises(ValueError, match="does not exist"):
        HarnessTree.read(tmp_path / "missing")
    (tmp_path / "linked").mkdir()
    os.symlink(tmp_path / "out" / "rules.md", tmp_path / "linked" / "rules.md")
    with pytest.raises(ValueError, match="symbolic link"):
        HarnessTree.read(tmp_path / "linked")
    (tmp_path / "binary").mkdir()
    (tmp_path / "binary" / "rules.md").write_bytes(b"\xff\xfe")
    with pytest.raises(ValueError, match="not UTF-8"):
        HarnessTree.read(tmp_path / "binary")


# -- the parts ------------------------------------------------------------------------------------------------------


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.from_regex(r"[A-Za-z0-9][A-Za-z0-9._-]{0,24}", fullmatch=True))
@example("a.b")
def test_all_bundled_layouts_round_trip_tree_and_render_paths(name: str) -> None:
    paths: dict[str, set[str]] = {}
    for adapter in BUILTIN_ADAPTERS:
        layout = get_adapter(adapter).layout
        for part in layout.parts.values():
            paths.setdefault(part.name, set()).add(
                part.path.rsplit(".", 1)[0] if part.name == "extension" else part.path
            )
            key = name if "{name}" in part.path else ""
            path = part.tree_path(key)
            location = layout.locate(path)
            assert location is not None and (location.part, location.name) == (part, key)
            if part.renders is not None:
                assert layout.locate_render(part.render_path(key), known={path}) == location
    assert all(len(found) == 1 for found in paths.values())


@pytest.mark.parametrize(
    "path", ["RULES.md", "skills/notes.md", "skills/a/b/SKILL.md", "extensions/a.rb", "native/tools/a.ts", "x"]
)
def test_a_path_that_no_part_takes_locates_to_nothing(path: str) -> None:
    assert PI.layout.locate(path) is None


@pytest.mark.parametrize(
    ("evolve", "problem"),
    [
        ({"notes": "a.md"}, "'notes', which is not a kind"),
        ({"skill": "skills/SKILL.md"}, "renders {name} exactly"),
        ({"rules": "../AGENTS.md"}, "normal relative path"),
        ({"rules": {"renders": "AGENTS.md", "format": "prose"}}, "format must be one of"),
        ({"rules": {"renders": "AGENTS.md", "limit": 1}}, "takes a render path, or an object of renders"),
        ({}, "evolve must map kinds of file"),
    ],
)
def test_evolve_refuses_an_unknown_kind_and_a_malformed_entry(evolve: dict, problem: str) -> None:
    with pytest.raises(TreeLayoutError, match=re.escape(problem)):
        layout_from_evolve(evolve, {"primary": "settings.json"}, "agent")


def test_a_kind_gives_the_tree_path_the_format_and_the_merge() -> None:
    layout = layout_from_evolve(
        {"rules": "agent/AGENTS.md", "extension": "agent/plugins/{name}/index.js"},
        {"primary": "agent/s.json"},
        "agent",
    )
    rules, extension, config = layout.parts["rules"], layout.parts["extension"], layout.parts["config"]
    assert (rules.path, rules.format, rules.merge) == ("rules.md", Format.TEXT, "lines")
    # An extension's tree path takes the suffix of the file the agent loads; code merges by file.
    assert (extension.path, extension.format, extension.merge) == ("extensions/{name}.js", Format.CODE, "file")
    assert (config.path, config.renders, config.holds) == (
        "config/{name}.json",
        None,
        "a JSON object merged into agent/s.json (primary)",
    )


def test_a_layout_refuses_two_parts_that_take_one_path_and_a_second_config_part() -> None:
    rules = Part("rules", "rules.md", Format.TEXT, "AGENTS.md", "the rules")
    with pytest.raises(TreeLayoutError, match=re.escape("both take the path 'rules.md'")):
        TreeLayout({"rules": rules, "again": Part("again", "rules.md", Format.TEXT, "B.md", "the rules again")})
    config = Part("config", "config/{name}.json", Format.CONFIG, None, "a config")
    with pytest.raises(TreeLayoutError, match="at most one config part"):
        TreeLayout({"config": config, "settings": Part("settings", "s/{name}.json", Format.CONFIG, None, "more")})


# -- validation ----------------------------------------------------------------------------------------------------


def test_a_seed_like_tree_passes_and_the_result_has_no_problems() -> None:
    result = validate_tree(HarnessTree({"rules.md": "Be brief.\n", "skills/notes/SKILL.md": "# notes\n"}), PI)
    assert result == ValidationResult() and result.passed and result.message() == ""


def test_validation_reports_every_problem_of_the_tree_at_once() -> None:
    found = problems(
        {
            "RULES.md": "x",
            "config/primary.json": "[1]",
            "config/nope.json": "{}",
            "native/tools/shout.py": TOOL,
            "skills/empty/SKILL.md": "  \n",
            "extensions/tracer.js": "export default function () {}",
        }
    )
    assert len(found) == 6
    taken = "rules.md, skills/{name}/SKILL.md, commands/{name}.md, extensions/{name}.ts, config/{name}.json"
    assert found[0] == f"RULES.md: not a path of the pi harness tree, which takes {taken}"
    assert "config/nope.json: adapter 'pi' declares no config target 'nope'" in found
    assert any(problem.startswith("config/primary.json: must hold a JSON object") for problem in found)
    assert any(problem.startswith("native/tools/shout.py: not a path of the pi harness tree") for problem in found)
    assert "skills/empty/SKILL.md: the file is empty" in found
    assert any(problem.startswith("extensions/tracer.js: not a path of the pi harness tree") for problem in found)


def test_validation_refuses_a_credential_in_a_config() -> None:
    (config,) = problems({"config/primary.json": json.dumps({"providers": {"x": {"apiKey": "sk-123"}}})})
    assert "inline credential" in config and "sk-123" not in config


def test_a_native_file_must_declare_the_name_of_its_file() -> None:
    renamed = TOOL.replace("NAME = 'shout'", "NAME = 'yell'")
    (mismatch,) = problems({"native/tools/shout.py": renamed}, NATIVE)
    assert mismatch == "native/tools/shout.py: NAME 'yell' must be the file name 'shout'"
    (graph,) = problems({"native/graphs/main.json": json.dumps({**GRAPH, "name": "other"})}, NATIVE)
    assert graph == "native/graphs/main.json: the object's name 'other' must be the file name 'main'"


def test_a_tree_holds_at_most_one_native_loop() -> None:
    loop = "def run_turn(ctx):\n    return ctx.model()\n"
    found = problems({"native/loops/a.py": loop, "native/loops/b.py": loop}, NATIVE)
    assert found == ("one native loop per tree: native/loops/a.py, native/loops/b.py",)


def test_a_tree_whose_files_pass_must_still_render() -> None:
    # pi's models target refuses a provider other than Reef's: the file passes its own checks, the render does not.
    found = problems({"config/models.json": json.dumps({"providers": {"other": {}}})})
    assert len(found) == 1 and "fails the check on providers" in found[0]


def test_a_patch_that_changes_nothing_is_a_problem_and_a_real_one_is_the_tree_it_makes() -> None:
    head = HarnessTree({"rules.md": "Be brief.\n"})
    for empty in (TreePatch({}), TreePatch({"rules.md": "Be brief.\n"}), TreePatch({"skills/x/SKILL.md": None})):
        assert validate_patch(head, empty, PI).problems == ("the patch changes nothing",)
    assert validate_patch(head, TreePatch({"rules.md": "Be briefer.\n"}), PI).passed
    assert validate_patch(head, TreePatch({"RULES.md": "x"}), PI).problems[0].startswith("RULES.md: not a path")


def test_a_validation_result_holds_distinct_non_empty_messages() -> None:
    assert ValidationResult(("a", "b")).message() == "a; b"
    with pytest.raises(ValueError):
        ValidationResult(("",))
    with pytest.raises(ValueError):
        ValidationResult(("a", "a"))


@pytest.mark.parametrize("adapter", ["claude", "codex", "pi", "opencode", "hermes"])
def test_skill_bundles_render_with_the_selected_adapter(adapter: str) -> None:
    from reef.plugins.harness import render_tree, with_skills

    base = HarnessTree({"skills/first/SKILL.md": "Check the result."})
    extra = HarnessTree({"skills/second/SKILL.md": "Summarize the result."})
    descriptor = get_adapter(adapter)
    merged = with_skills(base, descriptor, [extra])
    rendered = render_tree(merged, descriptor)
    assert any("Summarize the result." in text for text in rendered.values())
    assert set(merged.files) == set(base.files) | set(extra.files)
    assert len(base.files) == 1
    for bundles in ([base], [extra, extra], [HarnessTree({})], [HarnessTree({"rules.md": "Replace"})]):
        with pytest.raises(ValueError):
            with_skills(base, descriptor, bundles)
