"""End-to-end checks for rendering harness trees and interpreting the agent's output."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.model_metadata import ModelMetadata
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
from reef.harness.runners.native.loader import tool_from_source
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import headless_argv
from reef.harness.runs.trajectory import final_assistant_text, reader_for
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

pytestmark = pytest.mark.unit

names = st.from_regex(r"[a-z][a-z0-9]{1,12}", fullmatch=True)
windows = st.integers(2048, 2_000_000)


# Fixes: 01912698e, 54cf72b62
@settings(deadline=None, max_examples=30)
@given(
    st.integers(1, 2**53 - 1),
    st.lists(st.tuples(names, st.integers(0, 500), st.integers(0, 500)), min_size=1, max_size=5),
)
@example(10, [("answer", 1, 2)])
def test_dsh_raw_reply_atif_and_counters_agree_on_the_session_generation(version, rows):
    """Reading the same session for grading, display and token accounting must select identical events."""

    def event(reply, prompt, output):
        message = {"role": "assistant", "content": [{"type": "text", "text": reply}]}
        return {
            "type": "assistant/message",
            "data": {"usage": {"inputTokens": prompt, "outputTokens": output}, "message": message},
        }

    reader = reader_for("deepseek-session-jsonl")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for n, events in ((version - 1, [event("old", 1001, 1002)]), (version, [event(*row) for row in rows])):
            file = root / (f"session.v{n}.jsonl" if n else "session.jsonl")
            file.write_text("".join(json.dumps(e) + "\n" for e in [{"type": "session"}, *events]))
        raw = reader(root)
        (document,) = reader.to_atif(root)
    assert final_assistant_text(raw) == rows[-1][0]
    assert [step["message"] for step in document["steps"]] == [r[0] for r in rows]
    work = reader.agent_work(raw)["root"]
    assert work["turns"] == 1
    assert work["input_tokens"] == sum(prompt for _, prompt, _ in rows)
    assert work["output_tokens"] == sum(output for _, _, output in rows)


# Fixes: c9005a46f
@settings(deadline=None, max_examples=30)
@given(st.lists(st.lists(st.text(max_size=20), min_size=1, max_size=4), min_size=1, max_size=6))
def test_codex_reply_ignores_trailing_tool_and_user_messages(turns):
    """The text parts of the last assistant response are the answer, in order."""
    events = []
    for parts in turns:
        content = [{"type": "output_text", "text": s} for s in parts]
        events.extend(
            [
                {"type": "response_item", "payload": {"role": "assistant", "content": content}},
                {"type": "response_item", "payload": {"type": "function_call_output", "output": "result"}},
                {"type": "response_item", "payload": {"role": "user", "content": "next"}},
            ]
        )
    assert final_assistant_text(events) == "\n".join(turns[-1])


# Fixes: abde2c2ba
@settings(deadline=None, max_examples=40)
@given(st.text(max_size=100))
@example("--continue\n{task} with {root}")
def test_task_is_one_argument_after_all_agent_options(instruction):
    """An instruction beginning with options stays literal even during an OpenCode resume."""
    for name, resume in (("codex", False), ("opencode", False), ("opencode", True)):
        argv = headless_argv(get_adapter(name), name, instruction, Path("a path"), resume=resume)
        assert argv[-2:] == ["--", instruction]


# Fixes: 696719559
@settings(deadline=None, max_examples=15)
@given(names, windows, st.booleans())
def test_codex_publishes_the_served_models_capabilities(slug, window, reasoning):
    """Bound capabilities override both custom model defaults and native catalog entries."""
    adapter = get_adapter("codex")
    for model in (f"custom/{slug}", "gpt-5"):
        binding = ModelBinding("http://up", model, api="responses", metadata=ModelMetadata(window, reasoning))
        files = render_tree(HarnessTree({}), adapter, binding.config_overlays(adapter))
        catalog = json.loads(files["codex/models.json"])["models"]
        (entry,) = [row for row in catalog if row["slug"] == model]
        assert entry["context_window"] == entry["max_context_window"] == window
        assert bool(entry["supported_reasoning_levels"]) == reasoning
        assert entry["supports_reasoning_summary_parameter"] == reasoning


# Fixes: c9005a46f
@settings(max_examples=20, deadline=None)
@given(names, names)
def test_codex_command_becomes_one_cached_skill_and_refuses_collisions(name, body):
    """A named command survives plugin installation. A same-name skill cannot silently replace it."""
    adapter = get_adapter("codex")
    source = {f"commands/{name}.md": body}
    files = render_tree(HarnessTree(source), adapter)
    path = f"skills/{name}/SKILL.md"
    installed = files[f"codex/plugins/cache/reef/reef/0.0.0/{path}"]
    assert installed == files[f"plugin/{path}"]
    _, header, text = installed.split("---\n", 2)
    assert yaml.safe_load(header)["name"] == name
    assert text.strip() == body
    with pytest.raises(RenderError, match="both render"):
        render_tree(HarnessTree({**source, path: "Other skill"}), adapter)


# Fixes: 1e4a2bc4c
@settings(max_examples=24, deadline=None)
@given(names, st.sampled_from(["_", "..", "--", "."]), st.booleans(), st.booleans())
def test_dsh_headers_keep_skill_names_usable_and_commands_visible(name, separator, show, invoke):
    """DSH receives an admissible name, the author's command description and the original body."""
    skill = f"X{separator}{name}"
    source = {
        f"skills/{skill}/SKILL.md": "Skill body\n",
        f"commands/{name}.md": "---\n"
        + yaml.safe_dump({"userInvocable": show, "modelInvocable": invoke, "description": name})
        + "---\nRun\n",
    }
    files = render_tree(HarnessTree(source), get_adapter("dsh"))
    _, header, body = files[f"dsh/skills/{skill}/SKILL.md"].split("---\n", 2)
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", yaml.safe_load(header)["name"])
    assert body == "Skill body\n"
    _, header, body = files[f"dsh-agents/skills/{name}/SKILL.md"].split("---\n", 2)
    assert yaml.safe_load(header) == {"disable-model-invocation": True, "description": name, "name": name}
    assert body == "Run\n"


# Fixes: 1e4a2bc4c, 425337fe9
@settings(max_examples=18, deadline=None)
@given(names, windows, st.sampled_from(["openai", "anthropic"]))
def test_both_dsh_profiles_route_the_same_model_and_reply_limit(model, window, api):
    """Profile choice never changes the dialect, URL or effective model limits."""
    adapter = get_adapter("dsh")
    binding = ModelBinding("http://local", model, api=api, context_window=window)
    files = render_tree(HarnessTree({}), adapter, binding.config_overlays(adapter))
    for profile in ("headless", "web"):
        patch = files[f"dsh/profiles/{profile}/cordis.patch.yml"]
        plugins = {p["id"]: p for p in yaml.safe_load(patch.replace("!!js ", "")) if "id" in p}
        route = plugins["llm-pi-ai"]["config"]["providers"]["reef"]
        assert route["baseURL"] == "http://local" + ("/v1" if api == "openai" else "")
        assert route["api"] == ("openai-completions" if api == "openai" else "anthropic-messages")
        assert route["models"] == [{"id": model, "contextWindow": window, "maxTokens": min(128000, window // 4)}]


# Fixes: 195b6fb68, 2744fcbf0
@settings(max_examples=20, deadline=None)
@given(st.sets(names, max_size=4), st.sampled_from(["openai", "anthropic"]), st.booleans())
def test_opencode_keeps_title_defaults_separate_from_explicit_tree_options(models, api, disabled):
    """Headless title suppression stays out of user layers. Extra models share the served provider."""
    adapter = get_adapter("opencode")
    config = {"agent": {"title": {"disable": disabled}}}
    tree = HarnessTree({"config/primary.json": json.dumps(config)})
    binding = ModelBinding("http://local", "served", api=api)
    files = render_tree(tree, adapter, binding.config_overlays(adapter, models=tuple(sorted(models))))
    run = json.loads(files["opencode/opencode.json"])
    assert run["agent"]["title"]["disable"] is True
    assert set(run["provider"]["reef"]["models"]) == {"served", *models}
    assert json.loads(files["plugin/config.json"]) == config
    layer = render_tree(tree, adapter, layer=True)
    assert "agent" not in json.loads(layer["opencode/opencode.json"])


# Fixes: 42efdd514
@settings(max_examples=16, deadline=None)
@given(st.integers(0xD800, 0xDFFF))
def test_dsh_can_render_a_skill_with_an_escaped_surrogate_in_its_name(codepoint):
    """A single escaped UTF-16 code unit in a YAML name still produces a usable UTF-8 skill."""
    source = f'---\nname: "\\u{codepoint:04X}"\ndescription: Example\n---\nBody\n'
    files = render_tree(HarnessTree({"skills/demo/SKILL.md": source}), get_adapter("dsh"))
    _, header, body = files["dsh/skills/demo/SKILL.md"].split("---\n", 2)
    fields = yaml.safe_load(header)
    assert re.fullmatch(r"skill-[0-9a-f]{8}", fields["name"])
    assert fields["description"] == "Example"
    assert body == "Body\n"


# Fixes: 044a6ea77
@settings(max_examples=32, deadline=None)
@given(names, st.text(max_size=60), st.sampled_from(["NAME", "NAME: str"]))
def test_native_loader_reads_the_last_module_level_declaration_without_import(name, description, target):
    """Module-level declarations describe the tool even when the function body has local names of its own."""
    source = (
        "NAME = 'old'\n"
        f"{target} = {name!r}\n"
        f"DESCRIPTION = {description!r}\n"
        "def run(args, workdir):\n"
        "    NAME = 'inner'\n"
        "    return NAME\n"
        "raise AssertionError('a declaration read must not import the module')\n"
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "example.py"
        path.write_text(source, encoding="utf-8")
        declaration = tool_from_source(path).declaration()
    assert declaration["function"]["name"] == name
    assert declaration["function"]["description"] == description


@settings(deadline=None)
@given(st.sampled_from(["input", "tools", "output"]), st.sampled_from([None, 1, "bad"]))
def test_one_non_object_responses_item_keeps_independent_python_session_documents(field, item):
    """Imported JSONL bypasses serving validation. Preserve the native projection of malformed calls."""

    def call(name):
        answer = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": name}]}
        return {"input": [{"role": "user", "content": f"Read {name}"}], "response": {"output": [answer]}}

    names = ("first", "middle", "last")
    calls = [call(name) for name in names]
    middle = calls[1]["response"] if field == "output" else calls[1]
    middle.setdefault(field, []).append(item)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "session.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
        documents = reader_for("python-jsonl").to_atif(root)
    assert [[step["message"] for step in document["steps"]] for document in documents] == [
        [f"Read {name}", name] for name in names
    ]
