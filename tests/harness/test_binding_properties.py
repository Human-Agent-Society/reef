"""Read generated agent files as their consumers do, including bindings and deployment defaults."""

import json
from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import headless_env
from reef.harness.sync import TOKEN_PLACEHOLDER, layer_install
from reef.harness.tree.checks import redact_secret_shaped
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree

names = st.from_regex("[a-z][a-z0-9]{1,12}", fullmatch=True)


# Fixes: c7c3dfe6c, 303627715
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    st.sampled_from(["task", "ask", "desk", "risk"]),
    st.lists(names, min_size=3, max_size=9),
    st.integers(0, 60),
    st.sampled_from(["console.log", "console.warn", "console.error", "process.stdout.write", "process.stderr.write"]),
    names,
)
def test_repairing_a_pi_extension_preserves_the_reviewed_title_and_command_in_rendered_files(
    prefix, words, lines, writer, message
):
    title = "-".join([prefix, "decomposition", "and", "planning", *words])
    assert redact_secret_shaped(title) == title
    prefix = "// About this command\n" * lines
    write = f'{writer}("{message}");'
    adapter = get_adapter("pi")

    def build(code):
        return HarnessTree({"rules.md": title, "extensions/status.ts": prefix + code})

    (problem,) = validate_tree(build(write), adapter).problems
    assert f"at line {lines + 1} " in problem and "ctx.hasUI" in problem
    guarded = "if (!ctx.hasUI) {\n  " + write + "\n}"
    fixed = build(guarded)
    assert not validate_tree(fixed, adapter).problems
    files = render_tree(fixed, adapter)
    assert files["plugin/rules.md"].strip() == title
    assert files["plugin/extensions/status.ts"].strip() == (prefix + guarded).strip()


# Fixes: a3b730476
@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(names, names, st.sampled_from(["anthropic", "openai"]))
def test_opencode_registers_the_local_plugin_and_uses_only_scenario_credentials_in_its_files(name, model, api):
    directory = f"/home/{name}/agent files"
    served = ModelBinding("http://up.invalid", model, api=api, api_key="private-upstream-key")
    layer = layer_install(HarnessTree({}), get_adapter("opencode"), served, "http://reef.invalid/s", directory)
    assert layer.env["npm_config_audit"] == "false"
    assert layer.register == (("plugin", "-g", directory + "/plugin"),)
    assert layer.env["OPENCODE_CONFIG"] == directory + "/opencode/opencode.json"
    provider = json.loads(layer.files["opencode/opencode.json"])["provider"]["reef"]
    assert provider["options"] == {"apiKey": TOKEN_PLACEHOLDER, "baseURL": "http://reef.invalid/s/v1"}
    assert list(provider["models"]) == [model]
    assert "private-upstream-key" not in repr(layer) and "up.invalid" not in repr(layer)


# Fixes: 99f4ee692, f14c31522
@pytest.mark.property
@settings(max_examples=32, deadline=None)
@given(
    names,
    st.integers(2048, 2_000_000),
    st.integers(1, 10000),
    st.sampled_from(["openai", "responses", "anthropic"]),
)
def test_rebinding_pi_resets_the_key_and_budget_without_altering_the_previous_configuration(name, window, limit, api):
    tree = HarnessTree({})
    pi = get_adapter("pi")

    def render(limit, key):
        model = f"served/{name}"
        binding = ModelBinding(
            "http://up.invalid", model, api=api, context_window=window, max_output_tokens=limit, api_key=key
        )
        files = render_tree(tree, pi, binding.config_overlays(pi))
        route = json.loads(files["pi-agent/models.json"])["providers"]["reef"]
        assert route["apiKey"] == (key or "no-key")
        (entry,) = route["models"]
        assert type(entry["maxTokens"]) is int
        assert entry["maxTokens"] == (limit or min(128000, window // 4))
        assert entry["id"] == model
        assert entry["contextWindow"] == window
        assert json.loads(files["pi-agent/settings.json"])["defaultModel"] == "reef/" + model
        return files

    key = f"example-{name}"
    previous = render(limit, key)
    assert key not in repr(render(limit, None))
    assert key not in repr(render(None, None))
    render(None, key)
    assert render(limit, key) == previous


# Fixes: 8515f8387, 3867e772c, 1ea9e92e6
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(names, st.lists(names, max_size=4, unique=True), names)
def test_tuned_hermes_and_claude_keep_separate_homes_and_provider_credentials_in_a_shared_run(command, dirs, model):
    root = Path("/runs") / command
    config = {"skills": {"external_dirs": dirs}}
    tree = HarnessTree({"config/primary.json": json.dumps(config), f"commands/{command}.md": "Do the task."})
    adapter = get_adapter("hermes")
    key = f"sample-{model}"
    binding = ModelBinding("http://up.invalid", model, api_key=key)
    files = render_tree(tree, adapter, binding.config_overlays(adapter))
    home = yaml.safe_load(files["hermes/config.yaml"])
    assert home["model"]["api_key"] == key
    assert files["hermes/.env"].splitlines() == [f"OPENAI_API_KEY={key}"]
    assert home["skills"]["external_dirs"] == [*dirs, "${HERMES_HOME}/../hermes-commands"]
    assert "Do the task." in files[f"hermes-commands/{command}/SKILL.md"]
    assert home["curator"]["enabled"] is False
    assert home["skills"]["creation_nudge_interval"] == 0
    assert home["security"]["tirith_enabled"] is False
    assert home["sessions"]["write_json_snapshots"] is True
    hermes = headless_env(adapter, root)
    assert hermes["HERMES_HOME"] == str(root / "hermes")
    adapter = get_adapter("claude")
    env = headless_env(adapter, root)
    assert env["CLAUDE_CONFIG_DIR"] == str(root / "claude")
    assert env["DISABLE_AUTOUPDATER"] == env["DISABLE_UPDATES"] == "1"
    binding = ModelBinding("http://up.invalid", model, api="anthropic")
    files = render_tree(HarnessTree({}), adapter, binding.config_overlays(adapter))
    config = json.loads(files["claude/settings.json"])
    assert config["disableDeepLinkRegistration"] == "disable"
    assert config["env"]["ANTHROPIC_MODEL"] == model
    assert set(config["env"]).isdisjoint({"DISABLE_AUTOUPDATER", "DISABLE_UPDATES"})
    assert "HERMES_HOME" not in env and "CLAUDE_CONFIG_DIR" not in hermes
    assert key not in repr(files) and key not in repr(env)
