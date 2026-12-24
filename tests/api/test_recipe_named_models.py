"""The scripts of the recipes that ask a model by name (``inference.models``), against Reef's own model route and a
provider of each API: what a script reads for an answer, and for each kind of refusal."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from reef_client.recipe import Reef
from tests.support.round_scripts import REPO_ROOT, ServedReef, bearer

from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.worker import named_models_url, round_routes_url
from reef.inference.named_models import NamedModels

KEY = "sk-provider-key"
#: The script module of each recipe that calls a model.
SCRIPTS = {
    "ace": "models",
    "gepa": "model",
    "meta_harness": "models",
    "reasoning_bank": "models",
    "beta/spade": "model",
}
#: The path and the answer of a provider of each API.
ANSWERS: dict[str, tuple[str, dict[str, Any]]] = {
    "openai": (
        "/v1/chat/completions",
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": "A lesson."}, "finish_reason": "stop"}]},
    ),
    "anthropic": (
        "/v1/messages",
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "big",
            "content": [{"type": "text", "text": "A lesson."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 5},
        },
    ),
    "responses": (
        "/v1/responses",
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "big",
            "output": [
                {
                    "type": "message",
                    "id": "m_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "A lesson.", "annotations": []}],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
        },
    ),
}


class Provider(ThreadingHTTPServer):
    """A provider of all three APIs. It answers with ``status``, or first with each of ``first_statuses``, and keeps the
    path and the body of each request."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), ProviderHandler)
        self.status = 200
        self.first_statuses: list[int] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []


class ProviderHandler(BaseHTTPRequestHandler):
    server: Provider

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        self.server.requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        answers = dict(ANSWERS.values())
        failure = {"error": {"message": f"the prompt is too long for {KEY}"}}
        status = self.server.first_statuses.pop(0) if self.server.first_statuses else self.server.status
        body = json.dumps(answers[self.path] if status == 200 else failure).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def provider() -> Iterator[Provider]:
    server = Provider()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def round_script(tmp_path: Path, provider: Provider, monkeypatch) -> Iterator[Reef]:
    """The ``Reef`` of a ``src`` script whose round is open, on a Reef that names one model for each API."""
    entries = {
        api: {"url": f"http://127.0.0.1:{provider.server_port}", "model": "big", "api": api, "api-key-env": "KEY"}
        for api in ANSWERS
    }
    served = ServedReef(tmp_path, named_models=NamedModels.from_config(entries, {"KEY": KEY}))
    served.dispatcher.lifecycle.registry.get_or_create("s")
    try:
        with served.dispatcher.lifecycle.access.locked("s") as current:
            run = scenario_recipe_runs(current).start("0" * 64, "weights", {})
            scenario_recipe_rounds(current, run.run_id).open(0, 1, None, None)
        address = f"http://127.0.0.1:{served.served.port}"
        monkeypatch.setenv("REEF_MODELS_URL", named_models_url(address, "s"))
        token = bearer(run.run_id, "src")["Authorization"].removeprefix("Bearer ")
        yield Reef(round_routes_url(address, "s"), token, tmp_path / "round.json")
    finally:
        served.close()


@pytest.fixture(params=SCRIPTS)
def ask(request, round_script: Reef, monkeypatch) -> Callable[[str], str]:
    """The function that asks the model with a name one question, with the class of one recipe's script and without
    its waits between two attempts."""
    recipe = request.param
    path = REPO_ROOT / "recipes" / recipe / "recipe" / "src" / f"{SCRIPTS[recipe]}.py"
    specification = importlib.util.spec_from_file_location("recipe_model_script", path)
    assert specification is not None and specification.loader is not None
    script = importlib.util.module_from_spec(specification)
    monkeypatch.setitem(sys.modules, "recipe_model_script", script)
    specification.loader.exec_module(script)
    if "RETRY_WAITS" in vars(script):
        monkeypatch.setattr(script, "RETRY_WAITS", ())
    questions: dict[str, Callable[[str], str]] = {
        "ace": lambda name: script.Model(round_script, name, 30).ask("Be brief.", "What did you learn?"),
        "gepa": lambda name: script.Model(round_script, name, 30).chat("What did you learn?"),
        "meta_harness": lambda name: script.Model(round_script.token, name, 30).chat("Be brief.", "Learned?"),
        "reasoning_bank": lambda name: script.Model(round_script, name, 30).ask("What did you learn?"),
        "beta/spade": lambda name: script.Model(round_script, name, {}, 30).chat("Be brief.", "Learned?"),
    }
    return questions[recipe]


@pytest.mark.integration
def test_a_recipe_reads_the_answer_of_a_provider_of_each_api(ask: Callable[[str], str], provider: Provider) -> None:
    for api, (path, _) in ANSWERS.items():
        assert ask(api) == "A lesson."
        asked, body = provider.requests[-1]
        assert (asked, body["model"]) == (path, "big")


@pytest.mark.integration
@pytest.mark.parametrize("status", [400, 401, 425, 429, 500])
def test_a_recipe_names_the_reason_of_a_refusal_without_the_key(
    ask: Callable[[str], str], provider: Provider, status: int
) -> None:
    provider.status = status
    for api in ANSWERS:
        # Each script has classes of its own: SystemExit is no Exception.
        with pytest.raises((Exception, SystemExit)) as refused:
            ask(api)
        text = str(refused.value)
        assert f"HTTP {502 if status == 500 else status}" in text and "the prompt is too long" in text, text
        assert KEY not in text


@pytest.mark.integration
@pytest.mark.parametrize("ask", ["gepa", "meta_harness"], indirect=True)
def test_a_recipe_repeats_a_call_that_came_too_early(
    ask: Callable[[str], str], provider: Provider, monkeypatch
) -> None:
    monkeypatch.setattr(sys.modules["recipe_model_script"], "RETRY_WAITS", (0.0,))
    for api in ANSWERS:
        provider.first_statuses = [425]
        assert ask(api) == "A lesson."
    assert len(provider.requests) == 2 * len(ANSWERS)


@pytest.mark.integration
def test_a_recipe_names_the_setting_for_a_model_that_reef_does_not_know(ask: Callable[[str], str]) -> None:
    with pytest.raises((Exception, SystemExit), match=r"inference\.models"):
        ask("other")
