"""The terminus adapter against the real Harbor package.

Skipped unless the ``terminus`` extra is installed. These are the contract
checks no hermetic mapping can make: that Harbor accepts the agent spec and
the trial overrides the runner builds, that the constructor arguments the
renderer admits are real Terminus 2 parameters, that Terminus 2 sends the
bound model name to the bound endpoint and reads that model's context limit.
They need Harbor, but not
Docker and not a model (a local endpoint stands in), so they run in any job
that installs the extra.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from reef_terminus import instruction_paths, skill_roots
from reef_terminus.runner import AGENT_NAME, agent_spec

from reef.harness.adapters import get_adapter
from reef.harness.adapters.matchers import Each, IsIn, Key
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

pytest.importorskip("harbor", reason="harbor is not installed")

TREE = {
    "rules.md": "Be brief.",
    "skills/notes/SKILL.md": "# Notes\n\nTake notes.",
    "commands/summarize.md": "Summarize.",
    "config/primary.json": json.dumps({"max_turns": 12}),
}
#: The model comes from Reef's binding: a tree cannot set model_name.
BINDING = ModelBinding(base_url="http://127.0.0.1:9", model="openai/stub", api_key="k")


def render(files: dict[str, str]) -> dict[str, str]:
    """``files`` rendered for terminus under ``BINDING``."""
    descriptor = get_adapter("terminus")
    return render_tree(HarnessTree(files), descriptor, BINDING.config_overlays(descriptor))


def bound_config(base_url: str, served: str, knobs: dict[str, Any] | None = None) -> dict[str, Any]:
    """The terminus config a tree with ``knobs`` renders under the model binding for ``served`` at ``base_url``."""
    descriptor = get_adapter("terminus")
    binding = ModelBinding(base_url=base_url, model=served, api_key="k-1")
    tree = HarnessTree({"config/primary.json": json.dumps(knobs or {})})
    return json.loads(render_tree(tree, descriptor, binding.config_overlays(descriptor))["terminus/config.json"])


@pytest.fixture
def endpoint() -> Iterator[tuple[str, list[tuple[str, dict[str, Any], str]]]]:
    """A local Chat Completions endpoint that records the path, body and Authorization header of every request."""
    seen: list[tuple[str, dict[str, Any], str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((self.path, body, self.headers.get("authorization", "")))
            message = {"role": "assistant", "content": "pong"}
            answer = json.dumps(
                {
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        server.server_close()


def _rendered(root: Path) -> dict[str, str]:
    files = render(TREE)
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return files


@pytest.mark.integration
def test_harbor_resolves_the_trial_instructions_and_skill_roots_after_serialization(tmp_path: Path) -> None:
    from harbor.models.trial.config import TaskConfig, TrialConfig
    from harbor.skills import resolve_skills

    files = _rendered(tmp_path / "root")
    config = TrialConfig.model_validate(
        {
            "task": TaskConfig.model_validate({"path": Path("recipes/basic/examples/arithmetic/harbor")}).model_dump(),
            "trials_dir": tmp_path / "trials",
            "agent": agent_spec(str(tmp_path / "root"), files),
            "extra_instruction_paths": instruction_paths(tmp_path / "root", files),
        }
    )
    # Harbor's own agent, configured rather than subclassed.
    assert config.agent.name == AGENT_NAME
    assert config.agent.model_name == "openai/stub"
    assert config.agent.kwargs == {
        "max_turns": 12,
        "api_base": "http://127.0.0.1:9/v1",
        "llm_kwargs": {"api_key": "k", "custom_llm_provider": "litellm_proxy"},
    }
    assert config.extra_instruction_paths == [tmp_path / "root" / "terminus/AGENTS.md"]

    restored = TrialConfig.model_validate_json(config.model_dump_json())
    assert restored.agent == config.agent
    assert restored.extra_instruction_paths == config.extra_instruction_paths
    for path in restored.extra_instruction_paths:
        assert path.read_text() == files["terminus/AGENTS.md"]
    roots = skill_roots(tmp_path / "root", files)
    assert restored.agent.skills == [str(root) for root in roots]
    resolved = resolve_skills(restored.agent.skills)
    assert len(resolved) == 2
    assert {item.name for item in resolved} == {"notes", "summarize"}
    for item in resolved:
        path = item.source / "SKILL.md"
        assert path.read_text() == files[path.relative_to(tmp_path / "root").as_posix()]


@pytest.mark.property
def test_every_admitted_knob_binds_as_a_keyword_in_the_real_constructor() -> None:
    import inspect

    from harbor.agents.terminus_2.terminus_2 import Terminus2

    # The descriptor's first check admits the config keys: Each(Key(IsIn([...]))).
    admitted = get_adapter("terminus").config_targets["primary"].checks[0].matcher
    assert isinstance(admitted, Each) and isinstance(admitted.matcher, Key)
    assert isinstance(admitted.matcher.matcher, IsIn)
    parameters = set(inspect.signature(Terminus2.__init__).parameters)
    unknown = sorted(set(admitted.matcher.matcher.choices) - parameters)
    assert unknown == [], f"the descriptor admits arguments Terminus 2 does not take: {unknown}"

    signature = inspect.signature(Terminus2.__init__)
    for name in admitted.matcher.matcher.choices:
        bound = signature.bind_partial(**{name: 42})
        assert bound.arguments == {name: 42}


#: Provider fields a tree may pass through llm_call_kwargs, for example OpenRouter's routing and sampling fields; its
#: fallback ``models`` names another model, which the renderer refuses.
CALL_KWARGS = {
    "provider": {"sort": "price"},
    "reasoning": {"effort": "low"},
    "transforms": ["middle-out"],
    "top_k": 5,
    "min_p": 0.1,
    "repetition_penalty": 1.1,
    "extra_body": {"plugins": [{"id": "web"}]},
}


@pytest.mark.integration
@pytest.mark.parametrize(
    "served",
    ["qwen/qwen3-coder", "deepseek/deepseek-chat", "openai/gpt-4o-mini", "gemma4:26b", "anthropic/claude-sonnet-4"],
)
def test_reusing_the_bound_endpoint_preserves_each_served_model_context_limit_and_provider_fields(
    tmp_path: Path, endpoint, served: str
) -> None:
    """Terminus 2 built from the bound config posts the served name unchanged to api_base. Without the binding's
    provider, a vendor prefix litellm does not know has no route, and one it knows picks that vendor's client and
    drops the prefix. The tree's reasoning_effort, thinking budget and provider fields reach the body: custom_openai
    would drop the first two and fail on the rest. The bound key arrives too."""
    from harbor.agents.terminus_2.terminus_2 import Terminus2

    base_url, seen = endpoint
    knobs = {"reasoning_effort": "low", "max_thinking_tokens": 2048, "llm_call_kwargs": CALL_KWARGS}
    agent = Terminus2(logs_dir=tmp_path, **bound_config(base_url, served, knobs))

    from harbor.llms.lite_llm import LiteLLM
    from litellm import get_model_info

    limit = agent._llm.get_model_context_limit()
    assert limit == LiteLLM(model_name=served).get_model_context_limit()
    if served in {"openai/gpt-4o-mini", "deepseek/deepseek-chat"}:
        assert limit == get_model_info(served)["max_input_tokens"] < 1_000_000
    elif served == "qwen/qwen3-coder":
        with pytest.raises(Exception, match="isn't mapped yet"):
            get_model_info(served)

    async def calls():
        for prompt in ("ping", "different prompt"):
            await agent._llm.call(prompt, **agent._llm_call_kwargs)

    asyncio.run(calls())
    assert len(seen) == 2
    for prompt, (path, body, authorization) in zip(("ping", "different prompt"), seen, strict=True):
        content = body["messages"][-1]["content"]
        if "claude" in served:
            assert [part["text"] for part in content if part["type"] == "text"] == [prompt]
        else:
            assert content == prompt
        assert (path, body["model"], body["reasoning_effort"]) == ("/v1/chat/completions", served, "low")
        assert authorization == "Bearer k-1"
        fields = {key: value for key, value in CALL_KWARGS.items() if key != "extra_body"} | CALL_KWARGS["extra_body"]
        assert {key: body.get(key) for key in fields} == fields
        # Harbor asks for extended thinking only for a Claude model.
        thinking = {"type": "enabled", "budget_tokens": 2048} if "claude" in served else None
        assert body.get("thinking") == thinking
        assert "custom_llm_provider" not in body


@pytest.mark.integration
def test_an_invalid_extension_cannot_change_the_agent_built_from_the_next_tree(monkeypatch) -> None:
    from reef_terminus.tree import ENVIRONMENT_ENV, TerminusTreeError

    from reef.execution.sandbox.process import ISOLATION_ENV

    monkeypatch.setenv(ISOLATION_ENV, "bwrap")
    monkeypatch.setenv(ENVIRONMENT_ENV, "e2b")
    files = render({**TREE, "extensions/agent.py": "class Agent: pass\n"})
    with pytest.raises(TerminusTreeError, match="must inherit Harbor's Terminus2"):
        agent_spec("/root", files)

    clean = agent_spec("/root", render(TREE))
    assert clean["name"] == AGENT_NAME and clean["model_name"] == "openai/stub"
    assert "import_path" not in clean
    with pytest.raises(TerminusTreeError, match="must inherit Harbor's Terminus2"):
        agent_spec("/root", files)
