"""The contract every bundled adapter meets, checked the same way for each one.

Each test runs once per adapter in ``BUILTIN_ADAPTERS``, without the agent's binary:

- parts: each kind of file that the adapter lists renders at its declared path, and validation and render refuse
  a kind that it does not list;
- skills and commands: a skill and a command keep their text, and one name never renders both to one path;
- model route: the binding's keys come only from the binding, a tree cannot hold the credential, the credential
  lands only in config files, and a second route is refused;
- relocation: the rendered files stay below the run root and outside ``workspace/``, a run starts with no session
  log, the session log is in a directory that the agent can write, and ``{root}`` is replaced in every file that
  holds it;
- run: the command hands the agent its task;
- install: the version is pinned and the binary's path stays below the install prefix, and a layer's files stay
  below the client's install and never carry the client's token in a file that the client sends back.

The install checks read the bundled descriptors only: ``load_descriptor`` does not refuse an unpinned version or a
binary path outside the prefix.

What differs between the adapters is fixture data below: a sample file of each kind, the frontmatter that each
harness needs, and the second route that each harness reads. The per-adapter suites keep the detailed cases, and
the second routes here repeat one case of each in one form.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from tests.support.harness_render import NATIVE_SEED_FILES, native_json, native_loop

from reef.harness.adapters import BUILTIN_ADAPTERS, get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor, RenderError
from reef.harness.adapters.parts import KINDS
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import headless_argv
from reef.harness.sync import TOKEN_PLACEHOLDER, layer_install
from reef.harness.tree.render import binding_leaves, render_tree
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree

OTHER_URL = "http://127.0.0.1:9/v1"
BOUND_KEY = "k-contract-bound"
EXTENSION_CODE = {
    ".ts": "export default function tracer() {}\n",
    ".mjs": "export default function tracer() {}\n",
    ".py": "def register(ctx):\n    pass\n",
}
LOOP_CODE = "def run_turn(ctx):\n    while ctx.model() == 'tool_calls':\n        ctx.run_tools()\n"
#: One valid file, or the files that make one valid, of each kind of ``KINDS``. A native graph needs the tools it
#: allows, and the seed's tools need its graph, so the three kinds share the native seed.
KIND_FILES: Mapping[str, Mapping[str, str]] = {
    "rules": {"rules.md": "Answer briefly.\n"},
    "skill": {"skills/notes/SKILL.md": "# Notes\n\nKeep short notes.\n"},
    "command": {"commands/summarize.md": "Summarize $1.\n"},
    "memory": {"memory/MEMORY.md": "- a note\n"},
    "program": {"program/main.py": "print('ok')\n"},
    "native_tool": NATIVE_SEED_FILES,
    "native_hook": NATIVE_SEED_FILES,
    "native_graph": NATIVE_SEED_FILES,
    "native_agent": native_json("agents", {"name": "helper", "prompt": "You help.", "max_steps": 1}),
    "native_loop": native_loop("main", LOOP_CODE),
}

#: For each adapter that takes skills: whether the render writes ``name`` and ``description`` frontmatter on a skill
#: that has none, because the harness needs it, and whether it writes it on a command too, because the harness reads
#: a command as a skill. ``None`` for an adapter that takes no command.
FRONTMATTER: Mapping[str, tuple[bool, bool | None]] = {
    "claude": (False, False),
    "codex": (True, True),
    "dsh": (True, True),
    "hermes": (True, True),
    "native": (False, None),
    "opencode": (True, False),
    "pi": (True, False),
}
#: One config entry per adapter that names a model route beside the binding's: refused with and without the
#: binding. native and python read only the keys that the binding writes, so a tree has no second route to name.
SECOND_ROUTE: Mapping[str, tuple[str, Mapping[str, Any]] | None] = {
    "claude": ("primary", {"env": {"CLAUDE_CODE_USE_BEDROCK": "1", "ANTHROPIC_BEDROCK_BASE_URL": OTHER_URL}}),
    "codex": ("primary", {"model_providers": {"other": {"base_url": OTHER_URL, "wire_api": "responses"}}}),
    "dsh": (
        "primary",
        {"llm-pi-ai": {"config": {"providers": {"other": {"baseURL": OTHER_URL, "models": [{"id": "m"}]}}}}},
    ),
    "hermes": ("primary", {"fallback_model": {"provider": "custom", "model": "m", "base_url": OTHER_URL}}),
    "native": None,
    "opencode": ("primary", {"provider": {"other": {"options": {"baseURL": OTHER_URL}}}}),
    "pi": ("models", {"providers": {"other": {"api": "openai-completions", "baseUrl": OTHER_URL, "models": []}}}),
    "python": None,
}


def adapter_files(descriptor: AdapterDescriptor) -> dict[str, str]:
    """A tree that holds a file of each kind ``descriptor`` lists, and its primary config."""
    files: dict[str, str] = {"config/primary.json": "{}\n"}
    for part in descriptor.layout.parts.values():
        if part.name == "extension":
            suffix = PurePosixPath(part.path).suffix
            files[part.tree_path("tracer")] = EXTENSION_CODE[suffix]
        elif part.name != "config":
            files.update(KIND_FILES[part.name])
    return files


def binding(api: str) -> ModelBinding:
    """A binding of the served model in ``api``, with a credential that a test can find in the rendered files."""
    return ModelBinding(base_url="http://127.0.0.1:8900", model="served", api_key=BOUND_KEY, api=api)


def nested(segments: tuple[str, ...], value: object) -> dict[str, Any]:
    """``value`` at the key path ``segments``; a segment that holds a placeholder such as ``{model}`` is ``x``."""
    data: Any = value
    for segment in reversed(segments):
        data = {"x" if "{" in segment else segment: data}
    return data


def is_normal_relative(path: str) -> bool:
    pure = PurePosixPath(path)
    return not pure.is_absolute() and ".." not in pure.parts and str(pure) == path


def test_the_fixtures_cover_every_bundled_adapter_and_kind() -> None:
    assert set(SECOND_ROUTE) == set(BUILTIN_ADAPTERS)
    takes = {name: set(get_adapter(name).layout.parts) for name in BUILTIN_ADAPTERS}
    assert set(FRONTMATTER) == {name for name, parts in takes.items() if "skill" in parts}
    assert all((command is None) == ("command" not in takes[name]) for name, (_, command) in FRONTMATTER.items())
    assert set(KIND_FILES) | {"extension"} == set(KINDS)


@pytest.mark.parametrize("adapter", BUILTIN_ADAPTERS)
def test_each_listed_kind_validates_and_renders_at_its_declared_path(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    files = adapter_files(descriptor)
    assert validate_tree(HarnessTree(files), descriptor).problems == ()
    rendered = render_tree(HarnessTree(files), descriptor)
    for path, text in files.items():
        location = descriptor.layout.locate(path)
        assert location is not None, path
        if location.part.renders is None:
            continue
        # A render step can add a header or a preamble, never drop the file's own text.
        assert text.strip() in rendered[location.part.render_path(location.name)], path
    assert all(text.endswith("\n") for text in rendered.values() if text)


@pytest.mark.parametrize("adapter", BUILTIN_ADAPTERS)
def test_a_kind_that_the_adapter_does_not_list_is_refused(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    listed = descriptor.layout.parts
    # An extension's tree path takes the suffix of its render path; any suffix makes a path of the kind.
    unlisted = {
        name: (kind.path + ".md" if name == "extension" else kind.path).replace("{name}", "x")
        for name, kind in KINDS.items()
        if name not in listed
    }
    for path in [*unlisted.values(), "notes.txt"]:
        problems = validate_tree(HarnessTree({path: "Text.\n"}), descriptor).problems
        assert any(problem.startswith(f"{path}: not a path of the {adapter} harness tree") for problem in problems)
        with pytest.raises(RenderError, match=re.escape(f"{path} is not a path of the {adapter} harness tree")):
            render_tree(HarnessTree({path: "Text.\n"}), descriptor)


@pytest.mark.parametrize("adapter", sorted(FRONTMATTER))
def test_a_skill_and_a_command_keep_their_text_and_get_the_frontmatter_the_harness_needs(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    parts = descriptor.layout.parts
    files = {"skills/notes/SKILL.md": "# Notes\n\nKeep short notes.\n"}
    if "command" in parts:
        files["commands/summarize.md"] = "Summarize $1.\n"
    rendered = render_tree(HarnessTree(files), descriptor)
    skill = rendered[parts["skill"].render_path("notes")]
    assert skill.endswith("# Notes\n\nKeep short notes.\n")
    skill_frontmatter, command_frontmatter = FRONTMATTER[adapter]
    assert skill.startswith("---\n") == skill_frontmatter
    if skill_frontmatter:
        assert re.search(r"(?m)^name: \"?notes\"?$", skill) and re.search(r"(?m)^description: ", skill)
    # A skill that brings its own frontmatter keeps it.
    own = "---\nname: own\ndescription: Mine.\n---\nBody.\n"
    assert render_tree(HarnessTree({"skills/own/SKILL.md": own}), descriptor)[parts["skill"].render_path("own")] == own
    if "command" in parts:
        command = rendered[parts["command"].render_path("summarize")]
        assert command.endswith("Summarize $1.\n")
        assert command.startswith("---\n") == command_frontmatter


@pytest.mark.parametrize(
    "adapter", [name for name in BUILTIN_ADAPTERS if {"skill", "command"} <= set(get_adapter(name).layout.parts)]
)
def test_a_skill_and_a_command_of_one_name_never_replace_each_other(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    parts = descriptor.layout.parts
    files = {"skills/ship/SKILL.md": "Ship it.\n", "commands/ship.md": "Ship now.\n"}
    skill_path, command_path = parts["skill"].render_path("ship"), parts["command"].render_path("ship")
    if skill_path == command_path:
        with pytest.raises(RenderError, match="both render to"):
            render_tree(HarnessTree(files), descriptor)
    else:
        rendered = render_tree(HarnessTree(files), descriptor)
        assert "Ship it." in rendered[skill_path] and "Ship now." in rendered[command_path]


@pytest.mark.parametrize("adapter", BUILTIN_ADAPTERS)
def test_only_the_binding_writes_the_keys_of_the_model_route(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    files = adapter_files(descriptor)
    config_paths = {target.path for target in descriptor.config_targets.values()}
    assert descriptor.model_binding, "a run needs a model binding"
    for api, templates in descriptor.model_binding.items():
        bound = render_tree(HarnessTree(files), descriptor, binding(api).config_overlays(descriptor))
        # The credential lands in config files only, never in a file of a part, which a client sends back.
        holders = {path for path, text in bound.items() if BOUND_KEY in text}
        assert holders and holders <= config_paths, api
        assert any("127.0.0.1:8900" in bound.get(path, "") for path in config_paths), api
        for template in templates:
            target = template["target"]
            for segments, value in binding_leaves(template["data"], ()):
                tree = HarnessTree({**files, f"config/{target}.json": json.dumps(nested(segments, "other"))})
                if isinstance(value, str) and "{api_key}" in value:
                    # A tree that holds the credential would pass for a bound one: validation refuses it.
                    problems = validate_tree(tree, descriptor).problems
                    assert any("inline credential" in problem for problem in problems), (api, segments)
                else:
                    with pytest.raises(RenderError, match=re.escape(f"must not set {'.'.join(segments)} in")):
                        render_tree(tree, descriptor)


@pytest.mark.parametrize("adapter", [name for name, route in SECOND_ROUTE.items() if route is not None])
def test_a_second_model_route_is_refused_with_and_without_the_binding(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    route = SECOND_ROUTE[adapter]
    assert route is not None
    target, data = route
    tree = HarnessTree({**adapter_files(descriptor), f"config/{target}.json": json.dumps(data)})
    with pytest.raises(RenderError, match="Reef's model binding"):
        render_tree(tree, descriptor)
    for api in descriptor.model_binding:
        with pytest.raises(RenderError, match="Reef's model binding"):
            render_tree(tree, descriptor, binding(api).config_overlays(descriptor))


@pytest.mark.parametrize("adapter", BUILTIN_ADAPTERS)
def test_a_run_root_holds_the_rendered_files_below_it_and_no_session_log(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    api = next(iter(descriptor.model_binding))
    rendered = render_tree(
        HarnessTree(adapter_files(descriptor)), descriptor, binding(api).config_overlays(descriptor)
    )
    config_paths = {target.path for target in descriptor.config_targets.values()}
    sessions = descriptor.trajectory_path
    for path in rendered:
        # The agent works in workspace/, which starts empty, so no rendered file may land there.
        assert is_normal_relative(path) and PurePosixPath(path).parts[0] != "workspace", path
        assert path != sessions and not path.startswith(sessions + "/"), path
    # Only a config file is written with the root in place of {root}, so no other file may hold it.
    assert [path for path, text in rendered.items() if "{root}" in text and path not in config_paths] == []
    placed = descriptor.place_root(rendered, "/run/root")
    assert all("{root}" not in text for text in placed.values())
    # The agent writes its session log, so the log is in a directory that the agent can write.
    assert any(sessions == path or sessions.startswith(path + "/") for path in descriptor.writable_paths)


@pytest.mark.parametrize("adapter", BUILTIN_ADAPTERS)
@given(st.text(max_size=250))
@example("--continue\n{task} {root}")
def test_the_run_command_hands_the_agent_its_task(adapter: str, task: str) -> None:
    descriptor = get_adapter(adapter)
    for resume, template in ((False, descriptor.argv), (True, descriptor.resume_argv)):
        if resume and not template:
            continue
        root = Path("run directory")
        argv = headless_argv(descriptor, adapter, task, root, resume=resume)
        assert argv == [adapter, *(arg.format(root=root) for arg in template[:-1]), task]


@pytest.mark.parametrize("adapter", [name for name in BUILTIN_ADAPTERS if get_adapter(name).install is not None])
def test_the_install_is_pinned_and_stays_below_its_prefix(adapter: str) -> None:
    install = get_adapter(adapter).install
    assert install is not None
    assert re.search(r"\d", install.version) and install.version not in ("latest", "next"), install.version
    assert is_normal_relative(install.binary_path), install.binary_path
    if install.kind == "git":
        assert re.search(r"\d", install.ref) and install.ref not in ("main", "master", "HEAD"), install.ref


@pytest.mark.parametrize("adapter", [name for name in BUILTIN_ADAPTERS if get_adapter(name).layer is not None])
def test_a_layer_stays_below_the_install_and_keeps_the_token_out_of_synced_files(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    served = ModelBinding("http://127.0.0.1:8900", "served", api=next(iter(descriptor.model_binding)))
    tree = HarnessTree(
        {path: text for path, text in adapter_files(descriptor).items() if path != "config/primary.json"}
    )
    install = layer_install(tree, descriptor, served, "http://reef.invalid/reef/scenarios/s", "/home/me/install")
    config_paths = {target.path for target in descriptor.config_targets.values()}
    for path, text in install.files.items():
        assert is_normal_relative(path), path
        assert "{root}" not in text, path
        # The client writes its token where the placeholder is, so that file is never one it sends back. codex
        # holds the token in a variable of the layer, so none of its files holds the placeholder.
        if TOKEN_PLACEHOLDER in text:
            assert path in config_paths and descriptor.layout.locate_render(path) is None, path
    assert all(TOKEN_PLACEHOLDER not in argument for argument in install.args)
    converted_install = layer_install(
        tree, descriptor, replace(served, converted=True), "http://reef.invalid/reef/scenarios/s", "/home/me/install"
    )
    assert all(TOKEN_PLACEHOLDER not in argument for argument in converted_install.args)


@pytest.mark.parametrize("adapter", BUILTIN_ADAPTERS)
def test_each_adapter_declares_only_its_own_stream_rewrites(adapter: str) -> None:
    expected = ("openrouter_web_search",) if adapter == "codex" else ()
    assert get_adapter(adapter).stream_rewrites == expected
