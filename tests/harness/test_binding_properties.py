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
from reef.harness.sync import layer_install
from reef.harness.tree.checks import redact_secret_shaped
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree

pytestmark = pytest.mark.unit

names = st.from_regex("[a-z][a-z0-9]{1,12}", fullmatch=True)


# Fixes: c7c3dfe6c
@settings(max_examples=24)
@given(st.sampled_from(["task", "ask", "desk", "risk"]), st.lists(names, min_size=3, max_size=9))
def test_a_hyphenated_title_survives_tree_review_and_display(prefix, words):
    title = "-".join([prefix, "decomposition", "and", "planning", *words])
    tree = HarnessTree({"rules.md": title})
    assert not validate_tree(tree, get_adapter("pi")).problems
    assert redact_secret_shaped(title) == title


# Fixes: 303627715
@settings(max_examples=25, deadline=None)
@given(
    st.integers(0, 60),
    st.sampled_from(["console.log", "console.warn", "console.error", "process.stdout.write", "process.stderr.write"]),
    names,
)
def test_extension_diagnostics_name_the_line_that_needs_a_ui_guard(lines, writer, message):
    prefix = "// About this command\n" * lines
    write = f'{writer}("{message}");'

    def problems(code):
        tree = HarnessTree({"extensions/status.ts": prefix + code})
        return validate_tree(tree, get_adapter("pi")).problems

    (problem,) = problems(write)
    assert f"at line {lines + 1} " in problem and "ctx.hasUI" in problem
    assert not problems("if (!ctx.hasUI) {\n  " + write + "\n}")


# Fixes: a3b730476
@settings(max_examples=16, deadline=None)
@given(names, names, st.sampled_from(["anthropic", "openai"]))
def test_opencode_session_disables_the_plugin_audit_at_any_install_root(name, model, api):
    directory = f"/home/{name}/agent files"
    served = ModelBinding("http://up.invalid", model, api=api)
    layer = layer_install(HarnessTree({}), get_adapter("opencode"), served, "http://reef.invalid/s", directory)
    assert layer.env["npm_config_audit"] == "false"
    assert layer.register == (("plugin", "-g", directory + "/plugin"),)
    assert layer.env["OPENCODE_CONFIG"] == directory + "/opencode/opencode.json"


# Fixes: 99f4ee692, f14c31522
@settings(max_examples=32, deadline=None)
@given(
    names,
    st.integers(2048, 2_000_000),
    st.one_of(st.none(), st.integers(1, 10000)),
    st.booleans(),
    st.sampled_from(["openai", "responses", "anthropic"]),
)
def test_pi_model_entry_carries_a_numeric_budget_and_a_usable_key(name, window, limit, keyed, api):
    model = f"served/{name}"
    key = f"example-{name}" if keyed else None
    binding = ModelBinding(
        "http://up.invalid", model, api=api, context_window=window, max_output_tokens=limit, api_key=key
    )
    pi = get_adapter("pi")
    files = render_tree(HarnessTree({}), pi, binding.config_overlays(pi))
    route = json.loads(files["pi-agent/models.json"])["providers"]["reef"]
    assert route["apiKey"] == (key or "no-key")
    (entry,) = route["models"]
    assert type(entry["maxTokens"]) is int
    assert entry["maxTokens"] == (limit or min(128000, window // 4))
    assert entry["id"] == model
    assert entry["contextWindow"] == window
    assert json.loads(files["pi-agent/settings.json"])["defaultModel"] == "reef/" + model


# Fixes: 8515f8387, 3867e772c
@settings(max_examples=20, deadline=None)
@given(names, st.lists(names, max_size=4, unique=True), names)
def test_hermes_keeps_command_discovery_and_a_single_provider_in_a_tuned_home(command, dirs, model):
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


# Fixes: 1ea9e92e6
@settings(max_examples=16, deadline=None)
@given(names, names)
def test_claude_headless_runs_isolate_the_config_and_keep_updates_off(directory, model):
    root = Path("/runs") / directory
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
