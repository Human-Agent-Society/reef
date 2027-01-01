"""The adapter mapping in both directions: a tree rendered for an adapter reads back as the same tree."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urlsplit

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import deployed_live
from tests.support.harness_service import create_harness_scenario

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.operations.harness import harness_manifest
from reef.control.scenario.live_objects import LiveObjects
from reef.core.model_metadata import ModelMetadata
from reef.harness.adapters import available_adapters, get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.sync import (
    TOKEN_PLACEHOLDER,
    TreeMerge,
    import_files,
    layer_install,
    merge_lines,
    merge_rendered,
    merge_trees,
)
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.inference.local_engine import LocalEngineRuntime
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

SKILL = "---\nname: fix\ndescription: Fix the failing test first.\n---\n\nRun the tests, then fix.\n"
COMMAND = "---\ndescription: Ship the change.\n---\n\nRun the tests and commit.\n"
SYNCED = [name for name in available_adapters() if get_adapter(name).layer is not None]


def test_the_adapters_that_sync_are_the_ones_whose_roots_are_known() -> None:
    assert SYNCED == ["claude", "codex", "opencode", "pi"]


@pytest.mark.parametrize("adapter", SYNCED)
def test_a_rendered_tree_reads_back_as_the_tree(adapter: str) -> None:
    descriptor = get_adapter(adapter)
    files = {"skills/fix/SKILL.md": SKILL, "config/primary.json": "{}\n"}
    if "rules" in descriptor.layout.parts:
        files["rules.md"] = "Answer briefly.\n"
    files[descriptor.layout.parts["command"].tree_path("ship")] = COMMAND
    tree = HarnessTree(files)
    # The config files, the plugin's manifests and Reef's own code read back as nothing.
    assert import_files(render_tree(tree, descriptor), tree, descriptor).tree == tree


def test_an_import_replaces_the_heads_files_and_ignores_what_no_part_renders_to() -> None:
    pi = get_adapter("pi")
    config = json.dumps({"defaultTools": []}) + "\n"
    head = HarnessTree({"config/primary.json": config, "rules.md": "Old.\n", "skills/fix/SKILL.md": SKILL})
    files = {
        "plugin/rules.md": "Mine.\n",
        "plugin/prompts/ship.md": COMMAND,
        "pi-agent/auth.json": '{"anthropic": "a credential"}\n',
        "pi-agent/sessions/one.jsonl": "{}\n",
    }
    imported = import_files(files, head, pi)
    # The person removed the skill, so the tree has none; the head's config stays.
    assert imported.tree == HarnessTree(
        {"config/primary.json": config, "rules.md": "Mine.\n", "commands/ship.md": COMMAND}
    )
    assert imported.ignored == ("pi-agent/auth.json", "pi-agent/sessions/one.jsonl")


def test_codex_reads_a_file_where_a_skill_and_a_command_both_render_as_the_part_the_base_has() -> None:
    codex = get_adapter("codex")
    files = {"plugin/skills/ship/SKILL.md": COMMAND}
    # A command the snapshot had stays a command, so an unchanged sync changes nothing.
    base = HarnessTree({"commands/ship.md": COMMAND})
    assert import_files(files, base, codex).tree == base
    # A file the snapshot did not have is the part declared first, the skill.
    assert import_files(files, HarnessTree({}), codex).tree == HarnessTree({"skills/ship/SKILL.md": COMMAND})


def test_the_merge_keeps_each_sides_own_changes_and_merges_text_parts_by_line() -> None:
    layout = get_adapter("claude").layout
    base = HarnessTree(
        {"rules.md": "Test first.\nBe brief.\n", "extensions/a.js": "a\n", "skills/fix/SKILL.md": SKILL}
    )
    head = HarnessTree(
        {"rules.md": "Test first.\nBe very brief.\n", "extensions/a.js": "b\n", "skills/fix/SKILL.md": SKILL}
    )
    # The client added a memory note, removed the skill, and changed a line of the rules the head left alone.
    client = HarnessTree(
        {"rules.md": "Test first, always.\nBe brief.\n", "extensions/a.js": "a\n", "memory/MEMORY.md": "- note\n"}
    )
    merged = HarnessTree(
        {"rules.md": "Test first, always.\nBe very brief.\n", "extensions/a.js": "b\n", "memory/MEMORY.md": "- note\n"}
    )
    assert merge_trees(base, head, client, layout) == TreeMerge(merged, ())
    # A code file merges whole, so two changes to it are a conflict; so are two changes to one line.
    clash = HarnessTree({**client.files, "extensions/a.js": "c\n", "rules.md": "Test first.\nBe terse.\n"})
    assert merge_trees(base, head, clash, layout) == TreeMerge(None, ("extensions/a.js", "rules.md"))
    assert merge_trees(base, head, head, layout).tree == head


def test_three_way_merge_handles_edits_and_insertions_at_every_line_boundary() -> None:
    lines = ["start\n", "middle\n", "end\n"]
    base = "".join(lines)
    for index in range(len(lines) + 1):
        before, after = "".join(lines[:index]), "".join(lines[index:])
        head, client = before + "H\n" + after, before + "C\n" + after
        assert merge_lines(base, head, client) == before + "H\nC\n" + after
        assert merge_lines(base, head, head) == head

    for left, line in enumerate(lines):
        head = base.replace(line, "H\n")
        assert merge_lines(base, head, head) == head
        for right, other in enumerate(lines):
            client = base.replace(other, "C\n")
            expected = None if left == right else head.replace(other, "C\n")
            assert merge_lines(base, head, client) == expected


BINDINGS = {"claude": "anthropic", "codex": "responses", "opencode": "openai", "pi": "openai"}


@pytest.mark.parametrize("adapter", sorted(BINDINGS))
def test_a_layer_installs_the_artifact_as_the_agents_plugin_with_the_token_off_the_command_line(adapter) -> None:
    descriptor = get_adapter(adapter)
    served = ModelBinding(base_url="http://upstream.invalid", model="m1", api=BINDINGS[adapter])
    tree = HarnessTree({"skills/fix/SKILL.md": SKILL})
    scenario_url = f"http://reef.invalid/reef/scenarios/{quote('org/team#1?a=b%20c d', safe='')}"
    layer = layer_install(tree, descriptor, served, scenario_url, "/home/a/install")
    expected_url = scenario_url if adapter == "claude" else f"{scenario_url}/v1"
    assert layer_base_url(adapter, dict(layer.files), list(layer.args)) == expected_url
    assert all(TOKEN_PLACEHOLDER not in arg for command in (layer.args, *layer.register) for arg in command)
    assert TOKEN_PLACEHOLDER in "".join(layer.files.values()) + "".join(layer.env.values())
    assert any("{name}" in template for template in layer.synced)
    # The agent's own commands install the plugin, and the session that Reef starts binds the model; each was
    # checked with the agent's binary.
    expected = {
        "claude": (
            ["--settings", "/home/a/install/claude/settings.json"],
            [("plugin", "marketplace", "add", "/home/a/install"), ("plugin", "install", "reef@reef")],
        ),
        "codex": (
            ["-c", 'model_provider="reef"', "-c", 'model="m1"'],
            [("plugin", "marketplace", "add", "/home/a/install"), ("plugin", "add", "reef@reef")],
        ),
        "opencode": ([], [("plugin", "-g", "/home/a/install/plugin")]),
        "pi": (["--model", "reef/m1"], [("install", "/home/a/install/plugin")]),
    }[adapter]
    assert list(layer.args[: len(expected[0])]) == expected[0]
    assert list(layer.register) == expected[1]
    assert "plugin/skills/fix/SKILL.md" in layer.files or "plugin/skill/fix/SKILL.md" in layer.files
    if adapter == "claude":
        marketplace = json.loads(layer.files[".claude-plugin/marketplace.json"])
        assert marketplace["plugins"] == [{"name": "reef", "source": "./plugin"}]
    if adapter == "codex":
        # Codex copies the whole plugin into its cache, so the install keeps no config file with the credential.
        assert not any(path.startswith("codex/") for path in layer.files)
        assert (
            json.loads(layer.files[".agents/plugins/marketplace.json"])["plugins"][0]["source"]["path"] == "./plugin"
        )
        assert layer.args[-2:] == ("-c", "model_context_window=128000")
        assert 'web_search="disabled"' not in layer.args
    if adapter == "opencode":
        assert layer.env["OPENCODE_CONFIG"] == "/home/a/install/opencode/opencode.json"
        # A session skips npm's audit of the install opencode makes before it loads the plugin, as a run does.
        assert layer.env["npm_config_audit"] == "false"
    if adapter == "pi":
        assert "plugin/extensions/reef-provider/index.ts" in layer.files
    # The run defaults stay in runs: a layer never opens every permission of the person's agent.
    assert "permission" not in "".join(layer.files.values())


def test_codex_layer_passes_context_window_and_disables_web_search_only_when_converted() -> None:
    codex = get_adapter("codex")
    tree = HarnessTree({"skills/fix/SKILL.md": SKILL})
    native = ModelBinding(
        base_url="http://upstream.invalid",
        model="m1",
        api="responses",
        context_window=65536,
    )
    native_layer = layer_install(tree, codex, native, "http://reef.invalid/reef/scenarios/s", "/home/a/install")
    assert list(native_layer.args[-2:]) == ["-c", "model_context_window=65536"]
    assert 'web_search="disabled"' not in native_layer.args

    converted_layer = layer_install(
        tree, codex, replace(native, converted=True), "http://reef.invalid/reef/scenarios/s", "/home/a/install"
    )
    assert list(converted_layer.args[-4:]) == ["-c", "model_context_window=65536", "-c", 'web_search="disabled"']

    from_metadata = ModelBinding(
        base_url="http://upstream.invalid",
        model="m1",
        api="responses",
        metadata=ModelMetadata(context_window=200_000, reasoning=False),
    )
    metadata_layer = layer_install(
        tree, codex, from_metadata, "http://reef.invalid/reef/scenarios/s", "/home/a/install"
    )
    assert list(metadata_layer.args[-2:]) == ["-c", "model_context_window=200000"]


def test_model_binding_from_runtime_marks_converted_only_for_translated_reef_routes() -> None:
    codex = get_adapter("codex")
    engine = LocalEngineRuntime(
        command=["serve", "{model_path}", "{served_model_name}"],
        base_url="http://127.0.0.1:1",
        health_path="/health",
        ready_timeout_seconds=1,
    )
    converted = ModelBinding.from_runtime(engine, model="m1", descriptor=codex, through_reef=True)
    assert converted.api == "responses" and converted.converted is True
    assert replace(converted, base_url="http://reef.invalid/evaluation", api_key="k").converted is True

    direct = ModelBinding.from_runtime(engine, model="m1", through_reef=False)
    assert direct.api == "openai" and direct.converted is False

    responses_proxy = InferenceProxyRuntime(model_path="m1", base_url="http://upstream.invalid", apis=("responses",))
    native = ModelBinding.from_runtime(responses_proxy, descriptor=codex, through_reef=True)
    assert native.api == "responses" and native.converted is False

    multi_proxy = InferenceProxyRuntime(
        model_path="m1", base_url="http://upstream.invalid", apis=("openai", "responses")
    )
    multi = ModelBinding.from_runtime(multi_proxy, descriptor=codex, through_reef=True)
    assert multi.api == "responses" and multi.converted is False


def layer_base_url(adapter: str, files: dict[str, str], args: list[str]) -> str:
    if adapter == "claude":
        return str(json.loads(files["claude/settings.json"])["env"]["ANTHROPIC_BASE_URL"])
    if adapter == "opencode":
        return str(json.loads(files["opencode/opencode.json"])["provider"]["reef"]["options"]["baseURL"])
    if adapter == "pi":
        return str(json.loads(files["pi-agent/models.json"])["providers"]["reef"]["baseUrl"])
    provider_arg = next(arg for arg in args if arg.startswith("model_providers.reef="))
    return provider_arg.split('base_url="', 1)[1].split('"', 1)[0]


@pytest.mark.parametrize("adapter", sorted(BINDINGS))
def test_harness_manifest_client_form_quotes_scenario_name(tmp_path, adapter: str) -> None:
    """``harness_manifest(..., form='client')`` percent-encodes special scenario names before calling ``layer_install``."""
    name = "team#1?a=b%20c d"
    runtime = InferenceProxyRuntime(
        model_path="m1",
        base_url="http://upstream.invalid",
        api_key="dummy",
        api=BINDINGS[adapter],
    )
    live = deployed_live(harness={"adapter": adapter}, live=LiveObjects(runtime=runtime))
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        local_artifact_dir=tmp_path / "local",
        scenario_storage=SQLiteScenarioStorage(None),
        coordination=memory_coordination(),
    ).start()
    with closing(dispatcher):
        create_harness_scenario(dispatcher, name, HarnessTree({"skills/fix/SKILL.md": SKILL}))
        manifest = harness_manifest(
            dispatcher, name, form="client", service_url="http://reef.invalid/", root="/home/a/install"
        )
    scenario_url = f"http://reef.invalid/reef/scenarios/{quote(name, safe='')}"
    expected = scenario_url if adapter == "claude" else f"{scenario_url}/v1"
    assert layer_base_url(adapter, manifest["files"], manifest["run"]["args"]) == expected


# Fixes: 62fc5b755
@settings(max_examples=16, deadline=None)
@given(st.integers(2048, 1_000_000), st.one_of(st.none(), st.integers(2048, 1_000_000)), st.booleans())
def test_codex_layer_keeps_window_precedence_across_native_and_converted_routes(
    metadata_window: int, override: int | None, reasoning: bool
) -> None:
    codex = get_adapter("codex")
    tree = HarnessTree({"skills/fix/SKILL.md": SKILL})
    for apis in (("responses",), ("openai", "responses"), ("openai",)):
        runtime = InferenceProxyRuntime(model_path="m1", base_url="http://upstream.invalid", apis=apis)
        bound = ModelBinding.from_runtime(runtime, descriptor=codex, through_reef=True)
        served = replace(bound, context_window=override, metadata=ModelMetadata(metadata_window, reasoning))
        layer = layer_install(tree, codex, served, "http://reef.invalid/reef/scenarios/s", "/home/a/install")
        assert bound.api == "responses"
        assert bound.converted == ("responses" not in apis)
        # Every setting must be a complete -c pair, with no later flag overriding the window or policy.
        options = [value for flag, value in pairwise(layer.args) if flag == "-c"]
        window = [value for value in options if value.startswith("model_context_window=")]
        assert window == [f"model_context_window={override or metadata_window}"]
        search = [value for value in options if value.startswith("web_search=")]
        assert search == ([] if "responses" in apis else ['web_search="disabled"'])


# Fixes: 087b551e9
@pytest.mark.parametrize("adapter", sorted(BINDINGS))
@settings(max_examples=4, deadline=None)
@given(st.text(alphabet="abc123 %?#+é雪", min_size=1, max_size=10), st.booleans())
def test_client_model_url_round_trips_one_scenario_name(adapter: str, suffix: str, separate: bool) -> None:
    # An already percent-looking substring must survive one URL decode as literal text.
    name = f"team%20?#{suffix}end"
    service = "http://reef.invalid/control/"
    inference = "http://models.invalid/engine/" if separate else None
    runtime = InferenceProxyRuntime(
        model_path="m1", base_url="http://upstream.invalid", api_key="dummy", api=BINDINGS[adapter]
    )
    live = deployed_live(harness={"adapter": adapter}, live=LiveObjects(runtime=runtime))
    with TemporaryDirectory() as temp:
        root = Path(temp)
        dispatcher = assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=root / "repository"),
            live=live,
            local_artifact_dir=root / "local",
            scenario_storage=SQLiteScenarioStorage(None),
            coordination=memory_coordination(),
        ).start()
        with closing(dispatcher):
            create_harness_scenario(dispatcher, name, HarnessTree({"skills/fix/SKILL.md": SKILL}))
            manifest = harness_manifest(
                dispatcher, name, form="client", service_url=service, inference_url=inference, root="/home/a/install"
            )
    url = layer_base_url(adapter, manifest["files"], manifest["run"]["args"])
    parsed = urlsplit(url)
    target = urlsplit(inference or service)
    assert (parsed.scheme, parsed.netloc, parsed.query, parsed.fragment) == (target.scheme, target.netloc, "", "")
    prefix = target.path + "reef/scenarios/"
    assert parsed.path.startswith(prefix)
    segment, *remaining = parsed.path.removeprefix(prefix).split("/")
    assert remaining == ([] if adapter == "claude" else ["v1"])
    assert segment.isascii() and " " not in segment
    assert unquote(segment) == name


@given(st.sampled_from(["pi", "codex", "hermes"]), st.sampled_from(["\n", "\r\n"]), st.booleans())
def test_rendering_keeps_one_skill_header(adapter: str, ending: str, bom: bool) -> None:
    source = ("\ufeff" if bom else "") + SKILL.replace("\n", ending)
    files = render_tree(HarnessTree({"skills/fix/SKILL.md": source}), get_adapter(adapter))
    skills = [text for path, text in files.items() if path.endswith("/fix/SKILL.md")]
    assert skills and all(skill == SKILL.replace("\n", ending) for skill in skills)


@given(st.sampled_from(SYNCED), st.booleans(), st.booleans())
def test_client_round_trip_preserves_active_source(adapter: str, newline: bool, moved: bool) -> None:
    descriptor = get_adapter(adapter)
    path = "skills/fix/SKILL.md"
    base = HarnessTree({path: "Try tests." + ("\n" if newline else "")})
    head = HarnessTree({path: "Try something else."}) if moved else base
    client = import_files(render_tree(base, descriptor), base, descriptor)
    assert merge_rendered(base, head, client.tree, descriptor) == TreeMerge(head, ())


def test_changed_rules_merge_as_rendered_lines_and_preserve_the_untouched_skill() -> None:
    pi = get_adapter("pi")
    base = HarnessTree({"skills/fix/SKILL.md": "Old", "rules.md": "a"})
    head = HarnessTree({"skills/fix/SKILL.md": "New", "rules.md": "a\nfrom Reef"})
    files = {**render_tree(base, pi), "plugin/rules.md": "a\nfrom you\n"}
    client = import_files(files, base, pi)
    assert merge_rendered(base, head, client.tree, pi).tree == HarnessTree(
        {"skills/fix/SKILL.md": "New", "rules.md": "a\nfrom Reef\nfrom you\n"}
    )
