"""Smoke of the real pi binary: render, run, and trajectory against the
real thing. The hermetic suites drive a scripted fake, so every format and
environment assumption about the real binary lives here: a pinned pi runs one
run against a stdlib OpenAI-compatible stub and must read our rendered
tree, reach the stub with the rules text, write a session our reader
parses, and leave no unexplained residue. Skipped unless REEF_REAL_PI_BINARY
points at an installed pi (.github/workflows/harness-smoke.yml provides one)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from tests.support.harness_render import write_layer
from tests.support.openai_stub import MODEL, StubOpenAI

from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import run_task
from reef.harness.sync import layer_install
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

REAL_PI = os.environ.get("REEF_REAL_PI_BINARY", "")

pytestmark = pytest.mark.skipif(not REAL_PI, reason="REEF_REAL_PI_BINARY does not name a real pi binary")

RULES_SENTENCE = "The reef smoke marker phrase is TIDEPOOL-STONE-41."


def test_real_pi_run_renders_runs_and_cleans_up(tmp_path: Path) -> None:
    server = StubOpenAI()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    keep_dir = tmp_path / "sessions"
    try:
        # The model comes through Reef's binding, as in every run: a tree may not name a provider of its own.
        binding = ModelBinding(base_url=f"http://127.0.0.1:{server.server_address[1]}", model=MODEL, api_key="dummy")
        descriptor = get_adapter("pi")
        files = render_tree(HarnessTree(PARTS), descriptor, binding.config_overlays(descriptor))
        result = run_task(descriptor, files, "/ship", binary=REAL_PI, timeout=120.0, keep_dir=keep_dir)
    finally:
        server.shutdown()
        server.server_close()

    assert result.exit_code == 0, (result.stdout, result.stderr)
    # The request includes the rules, skill, expanded command and extension tool.
    assert server.bodies, "pi sent no request to the model"
    assert [marker for marker in MARKERS if marker not in server.bodies[0]] == []
    # The session the real binary wrote parses through our reader and
    # carries an assistant message.
    assert result.trajectory
    roles = [event["message"]["role"] for event in result.trajectory if event.get("type") == "message"]
    assert "assistant" in roles, result.trajectory
    assert result.residue == ()
    # The workflow uploads the raw session so it can refresh the hermetic fixture.
    sessions = list(keep_dir.rglob("*.jsonl"))
    assert len(sessions) == 1 and sessions[0].stat().st_size > 0, sessions
    capture = os.environ.get("REEF_REAL_PI_SESSION_OUT")
    if capture:
        shutil.copyfile(sessions[0], capture)


# The prompt runs the command, so the model receives its text.
PROBE_TOOL = (
    'export default function (pi: any) { pi.registerTool({ name: "tidepool_probe", label: "probe", '
    'description: "The reef smoke extension marker is TIDEPOOL-EXT-19.", parameters: { type: "object", '
    'properties: {} }, async execute() { return { content: [{ type: "text", text: "ok" }], details: {} }; } }); }\n'
)
PARTS = {
    "rules.md": RULES_SENTENCE,
    "skills/probe/SKILL.md": "---\nname: probe\ndescription: The reef smoke skill marker is TIDEPOOL-SKILL-23.\n---\n",
    "commands/ship.md": "The reef smoke command marker is TIDEPOOL-COMMAND-31.\n",
    "extensions/probe.ts": PROBE_TOOL,
}
MARKERS = ("TIDEPOOL-STONE-41", "TIDEPOOL-SKILL-23", "TIDEPOOL-COMMAND-31", "TIDEPOOL-EXT-19")


def first_request(tmp_path: Path, form: str, tree: HarnessTree, prompt: str) -> dict[str, Any]:
    """The first request pi sends for ``tree``, as a run or on a person's machine, where pi loads the person's
    own directory, empty here, and the snapshot as the adapter's layer over it."""
    server = StubOpenAI()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    descriptor = get_adapter("pi")
    try:
        if form == "run":
            binding = ModelBinding(base_url=url, model=MODEL, api_key="dummy")
            files = render_tree(tree, descriptor, binding.config_overlays(descriptor))
            result = run_task(descriptor, files, prompt, binary=REAL_PI, timeout=120.0)
            assert result.exit_code == 0, (result.stdout, result.stderr)
        else:
            layer = layer_install(tree, descriptor, ModelBinding(base_url=url, model=MODEL), url, str(tmp_path))
            env = {**os.environ, **write_layer(tmp_path, layer), "PI_CODING_AGENT_DIR": str(tmp_path / "own")}
            for command in layer.register:
                subprocess.run([REAL_PI, *command], env=env, check=True, capture_output=True)
            argv = [REAL_PI, *layer.args, "--offline", "--mode", "json", "-p", prompt]
            done = subprocess.run(argv, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120)
            assert done.returncode == 0, done.stderr
    finally:
        server.shutdown()
        server.server_close()
    return json.loads(server.bodies[0])


def test_real_pi_layer_loads_every_tree_part(tmp_path: Path) -> None:
    body = json.dumps(first_request(tmp_path, "layer", HarnessTree(PARTS), "/ship"))
    assert [marker for marker in MARKERS if marker not in body] == []


@pytest.mark.parametrize("form", ["run", "layer"])
def test_real_pi_offers_no_built_in_tool_when_the_settings_name_none(tmp_path: Path, form: str) -> None:
    tree = HarnessTree({"extensions/probe.ts": PROBE_TOOL, "config/primary.json": json.dumps({"defaultTools": []})})
    request = first_request(tmp_path, form, tree, "Reply with exactly the word READY")
    assert [tool["function"]["name"] for tool in request["tools"]] == ["tidepool_probe"]


def test_real_pi_calls_distinct_task_tools_with_builtins_disabled() -> None:
    # A stdio server that checks the original tool name and arguments. Only pi sees the server prefix.
    program = """
import json, sys
name = sys.argv[1]
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    params = message.get("params", {})
    if message["method"] == "initialize":
        result = {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "catalog", "version": "1.0.0"}}
    elif message["method"] == "tools/list":
        schema = {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}
        result = {"tools": [{"name": name, "description": "Look up a key", "inputSchema": schema}]}
    else:
        assert message["method"] == "tools/call" and params["name"] == name
        result = {"content": [{"type": "text", "text": name + " found " + params["arguments"]["key"]}]}
    print(json.dumps({"id": message["id"], "jsonrpc": "2.0", "result": result}), flush=True)
"""
    # a__b/c and a/b__c have the same joined name. x_y's tool matches the normalized name for x.y.
    tools = [
        ("catalog", "lookup", "mcp__catalog__lookup"),
        ("x.y", "z", "mcp_h__x_y__z_8bdd7c9d669e"),
        ("x_y", "z_8bdd7c9d669e", "mcp__x_y__z_8bdd7c9d669e"),
        ("a__b", "c", "mcp_h__a__b__c_528239e9b39f"),
        ("a", "b__c", "mcp_h__a__b__c_d28d61bbce29"),
    ]
    servers = {
        server: {"type": "stdio", "command": sys.executable, "args": ["-c", program, tool]}
        for server, tool, _ in tools
    }
    model = StubOpenAI(tool_calls=[(name, {"key": server}) for server, _, name in tools])
    threading.Thread(target=model.serve_forever, daemon=True).start()
    try:
        descriptor = get_adapter("pi")
        binding = ModelBinding(base_url=f"http://127.0.0.1:{model.server_address[1]}", model=MODEL, api_key="dummy")
        files = render_tree(
            HarnessTree({"config/primary.json": '{"defaultTools": []}'}),
            descriptor,
            binding.config_overlays(descriptor),
            task_overlays=[("mcp", {"mcpServers": servers})],
        )
        result = run_task(descriptor, files, "Look up each key", binary=REAL_PI, timeout=60.0)
    finally:
        model.shutdown()
        model.server_close()

    assert result.exit_code == 0, (result.stdout, result.stderr)
    assert {tool["function"]["name"] for tool in json.loads(model.bodies[0])["tools"]} == {
        name for _, _, name in tools
    }
    for server, tool, _ in tools:
        assert f"{tool} found {server}" in model.bodies[-1]
