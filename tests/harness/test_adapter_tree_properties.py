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

names = st.from_regex(r"[a-z][a-z0-9]{1,12}", fullmatch=True)
windows = st.integers(2048, 2_000_000)


# Fixes: 01912698e, 54cf72b62
@pytest.mark.property
@settings(deadline=None, max_examples=30)
@given(
    st.integers(1, 2**53 - 1),
    st.lists(st.tuples(names, st.integers(0, 500), st.integers(0, 500)), min_size=1, max_size=5),
)
@example(10, [("answer", 1, 2)])
def test_each_dsh_session_update_switches_grading_display_and_token_counts_together(version, rows):
    def event(reply, prompt, output):
        message = {"role": "assistant", "content": [{"type": "text", "text": reply}]}
        return {
            "type": "assistant/message",
            "data": {"usage": {"inputTokens": prompt, "outputTokens": output}, "message": message},
        }

    reader = reader_for("deepseek-session-jsonl")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for n, expected in ((version - 1, [("old", 1001, 1002)]), (version, rows)):
            events = [event(*row) for row in expected]
            file = root / (f"session.v{n}.jsonl" if n else "session.jsonl")
            file.write_text("".join(json.dumps(e) + "\n" for e in [{"type": "session"}, *events]))
            raw = reader(root)
            (document,) = reader.to_atif(root)
            assert final_assistant_text(raw) == expected[-1][0]
            assert [step["message"] for step in document["steps"]] == [r[0] for r in expected]
            work = reader.agent_work(raw)["root"]
            assert work["turns"] == 1
            assert work["input_tokens"] == sum(prompt for _, prompt, _ in expected)
            assert work["output_tokens"] == sum(output for _, _, output in expected)


# Fixes: c9005a46f
@pytest.mark.property
@settings(deadline=None, max_examples=30)
@given(st.lists(st.lists(st.text(max_size=20), min_size=1, max_size=4), min_size=1, max_size=6))
def test_codex_session_replay_preserves_each_turns_last_assistant_across_trailing_events(turns):
    reader = reader_for("codex-session-jsonl")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        session = root / "session.jsonl"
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
            session.write_text("".join(json.dumps(e) + "\n" for e in events))
            recorded = reader(root)
            assert recorded == tuple(events)
            assert final_assistant_text(recorded) == "\n".join(parts)


# Fixes: abde2c2ba
@pytest.mark.property
@settings(deadline=None, max_examples=40)
@given(st.text(max_size=100))
@example("--continue\n{task} with {root}")
def test_changing_the_task_cannot_modify_the_agent_or_resume_options(instruction):
    for name, resume in (("codex", False), ("opencode", False), ("opencode", True)):
        argv = headless_argv(get_adapter(name), name, instruction, Path("a path"), resume=resume)
        assert argv[-2:] == ["--", instruction]
        baseline = headless_argv(get_adapter(name), name, "fixed", Path("a path"), resume=resume)
        assert argv[:-1] == baseline[:-1] and baseline[-1] == "fixed"


# Fixes: 696719559, c9005a46f
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(names, windows, st.booleans(), names, names)
def test_binding_custom_or_native_codex_models_keeps_the_cached_command_and_rejects_collisions(
    slug, window, reasoning, name, body
):
    adapter = get_adapter("codex")
    source = {f"commands/{name}.md": body}
    for model in (f"custom/{slug}", "gpt-5"):
        binding = ModelBinding("http://up", model, api="responses", metadata=ModelMetadata(window, reasoning))
        files = render_tree(HarnessTree(source), adapter, binding.config_overlays(adapter))
        catalog = json.loads(files["codex/models.json"])["models"]
        (entry,) = [row for row in catalog if row["slug"] == model]
        assert entry["context_window"] == entry["max_context_window"] == window
        assert bool(entry["supported_reasoning_levels"]) == reasoning
        assert entry["supports_reasoning_summary_parameter"] == reasoning
        path = f"skills/{name}/SKILL.md"
        installed = files[f"codex/plugins/cache/reef/reef/0.0.0/{path}"]
        assert installed == files[f"plugin/{path}"]
        _, header, text = installed.split("---\n", 2)
        assert yaml.safe_load(header)["name"] == name
        assert text.strip() == body
        with pytest.raises(RenderError, match="both render"):
            render_tree(HarnessTree({**source, path: "Other skill"}), adapter, binding.config_overlays(adapter))


# Fixes: 1e4a2bc4c, 425337fe9, 42efdd514
@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(
    names,
    st.sampled_from(["_", "..", "--", "."]),
    st.booleans(),
    st.booleans(),
    names,
    windows,
    st.sampled_from(["openai", "anthropic"]),
    st.integers(0xD800, 0xDFFF),
)
def test_dsh_profiles_bind_the_same_route_with_normalized_and_surrogate_skills_alongside_commands(
    name, separator, show, invoke, model, window, api, codepoint
):
    escaped = f'---\nname: "\\u{codepoint:04X}"\ndescription: Example\n---\nBody\n'
    skill = f"X{separator}{name}"
    source = {
        f"skills/{skill}/SKILL.md": "Skill body\n",
        f"commands/{name}.md": "---\n"
        + yaml.safe_dump({"userInvocable": show, "modelInvocable": invoke, "description": name})
        + "---\nRun\n",
        "skills/escaped-unit/SKILL.md": escaped,
    }
    adapter = get_adapter("dsh")
    binding = ModelBinding("http://local", model, api=api, context_window=window)
    files = render_tree(HarnessTree(source), adapter, binding.config_overlays(adapter))
    _, header, body = files[f"dsh/skills/{skill}/SKILL.md"].split("---\n", 2)
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", yaml.safe_load(header)["name"])
    assert body == "Skill body\n"
    _, header, body = files[f"dsh-agents/skills/{name}/SKILL.md"].split("---\n", 2)
    assert yaml.safe_load(header) == {"disable-model-invocation": True, "description": name, "name": name}
    assert body == "Run\n"
    _, header, body = files["dsh/skills/escaped-unit/SKILL.md"].split("---\n", 2)
    fields = yaml.safe_load(header)
    assert re.fullmatch(r"skill-[0-9a-f]{8}", fields["name"])
    assert fields["description"] == "Example"
    assert body == "Body\n"
    for profile in ("headless", "web"):
        patch = files[f"dsh/profiles/{profile}/cordis.patch.yml"]
        plugins = {p["id"]: p for p in yaml.safe_load(patch.replace("!!js ", "")) if "id" in p}
        route = plugins["llm-pi-ai"]["config"]["providers"]["reef"]
        assert route["baseURL"] == "http://local" + ("/v1" if api == "openai" else "")
        assert route["api"] == ("openai-completions" if api == "openai" else "anthropic-messages")
        assert route["models"] == [{"id": model, "contextWindow": window, "maxTokens": min(128000, window // 4)}]


# Fixes: 195b6fb68, 2744fcbf0
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.sets(names, max_size=4), st.sampled_from(["openai", "anthropic"]), st.booleans())
def test_opencode_layer_round_trip_retains_authored_options_without_copying_run_defaults(models, api, disabled):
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
    assert json.loads(layer["plugin/config.json"]) == config
    restored = HarnessTree({"config/primary.json": layer["plugin/config.json"]})
    assert render_tree(restored, adapter, binding.config_overlays(adapter, models=tuple(sorted(models)))) == files


# Fixes: 044a6ea77
@pytest.mark.property
@settings(max_examples=32, deadline=None)
@given(names, st.text(max_size=60), st.sampled_from(["NAME", "NAME: str"]))
def test_loader_refreshes_changed_declarations_on_disk_without_importing_the_module(name, description, target):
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
        path.write_text(source + f"NAME = {name + 'new'!r}\nDESCRIPTION = 'updated'\n")
        updated = tool_from_source(path).declaration()
        assert updated["function"]["name"] == name + "new"
        assert updated["function"]["description"] == "updated"
    assert declaration["function"]["name"] == name
    assert declaration["function"]["description"] == description


@pytest.mark.property
@settings(deadline=None)
@given(st.sampled_from(["input", "tools", "output"]), st.sampled_from([None, 1, "bad"]))
def test_malformed_responses_items_are_isolated_across_appended_session_documents(field, item):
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
        reader = reader_for("python-jsonl")
        documents = reader.to_atif(root)
        with (root / "session.jsonl").open("a") as stream:
            stream.write(json.dumps(call("after")) + "\n")
        replay = reader.to_atif(root)
    assert replay[:3] == documents
    assert [[step["message"] for step in document["steps"]] for document in replay] == [
        [f"Read {name}", name] for name in (*names, "after")
    ]
