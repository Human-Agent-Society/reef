"""The example clients of the minimal recipe wait until the new version serves, and stop when it does not start."""

import runpy
import time
from contextlib import closing, contextmanager
from pathlib import Path

import pytest
import reef_client
from aiohttp import web
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.served_app import Served

from reef.core.recipe_rounds.manifest import read_recipe_manifest

EXAMPLES = Path(__file__).resolve().parents[3] / "recipes" / "minimal" / "examples"


def status(state: str, artifact_id: str, error: str | None = None) -> dict[str, str | None]:
    return {"state": state, "artifact_id": artifact_id, "error": error}


@contextmanager
def example_server(serve, monkeypatch):
    """Point the example at a local port while preserving the real client and HTTP transport."""
    app = web.Application()
    app.router.add_post("/reef/scenarios", serve)
    app.router.add_get("/reef/scenarios/demo/artifacts", serve)
    app.router.add_post("/reef/scenarios/demo/update", serve)
    app.router.add_get("/reef/scenarios/demo/inference/status", serve)
    app.router.add_post("/v1/chat/completions", serve)
    app.router.add_post("/reef/report", serve)
    client = reef_client.ReefClient

    def local_client(url, **options):
        assert url == "http://127.0.0.1:8900"
        return client(f"http://127.0.0.1:{server.port}", **options)

    monkeypatch.setattr(reef_client, "ReefClient", local_client)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setenv("REEF_TOKEN", "client-token")
    with closing(Served(app)) as server:
        yield


@pytest.mark.integration
@pytest.mark.parametrize("script", ["client.py", "agent.py"])
@pytest.mark.parametrize("starts", [True, False])
def test_client_reports_last_call_receipts_and_waits_for_the_new_version(
    monkeypatch, capsys, script: str, starts: bool
) -> None:
    last = status("ready", "a2") if starts else status("failed", "a2", "no GPU is free")
    # The first version starts and serves; the second is asked for, starts, and serves or fails.
    statuses = [status("starting", "a1"), status("ready", "a1"), status("ready", "a1"), status("starting", "a2"), last]
    from reef.core.reasoning import ClosingTagWarning
    from reef.integration.tinker.sampling import SampleResult, TinkerSampler, sample_chat

    class Qwen3Sampler(TinkerSampler):
        """Thinks for more than max_tokens unless ``enable_thinking`` is false."""

        def render(self, messages, *, template_kwargs):
            self.thinks = template_kwargs.get("enable_thinking", True)
            left = int(messages[0]["content"].split()[2])
            # The first run must be reported, but cannot contribute to the recipe's batch of passing runs.
            self.answer = "I don't know" if left == 0 else f"{left} + 2 = {left + 2}"
            return [1, 2]

        def sample(self, sampler_path, prompt, params, *, topk_logprobs=0):
            thought = ["<think>\nOkay,"] + ["hmm"] * 80 + ["\n</think>\n\n"]
            self.words = (thought if self.thinks else []) + self.answer.split()
            count = min(len(self.words), params["max_tokens"])
            return SampleResult(tuple(range(count)), (0.0,) * count, "length" if count < len(self.words) else "stop")

        def decode(self, tokens, *, skip_special_tokens=True):
            return "" if list(tokens) == [1, 2] else " ".join(self.words[token] for token in tokens)

        def context_window(self):
            return None

        def close(self):
            pass

    scores = [0.0] + [1.0] * read_recipe_manifest(EXAMPLES.parent / "recipe").config["job_samples"]
    calls_per_run = 2 if script == "agent.py" else 1
    expected_calls = len(scores) * calls_per_run + (starts and script == "client.py")
    requests = []
    reports = []
    created = []

    async def serve(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer client-token"
        if request.method == "GET":
            return web.json_response(statuses.pop(0))
        body = await request.json()
        assert request.headers["x-reef-scenario"] == "demo"
        if request.path == "/reef/scenarios":
            created.append(body)
            return web.json_response({})
        if request.path == "/reef/report":
            reports.append(body)
            return web.json_response({})
        assert len(requests) < expected_calls, "client exceeded the expected number of attempts"
        requests.append(body)
        reply = sample_chat(
            Qwen3Sampler(),
            None,
            body,
            model="Qwen/Qwen3-8B",
            runtime_load_id="v1",
            closing_tag_warning=ClosingTagWarning(),
        )
        return web.json_response(reply, headers={"x-reef-agent-record-id": f"call-{len(requests)}"})

    with example_server(serve, monkeypatch):
        if starts:
            runpy.run_path(str(EXAMPLES / script), run_name="__main__")
        else:
            with pytest.raises(SystemExit, match="no GPU is free"):
                runpy.run_path(str(EXAMPLES / script), run_name="__main__")
    assert statuses == [] and created == [{"name": "demo"}]
    assert reports == [
        {"score": score, "references": [f"call-{i * calls_per_run}"]} for i, score in enumerate(scores, 1)
    ]
    assert all(request["chat_template_kwargs"] == {"enable_thinking": False} for request in requests)
    assert len(requests) == expected_calls
    assert ("a new version serves: a2" in capsys.readouterr().out) == starts


@pytest.mark.integration
def test_versions_routes_all_traffic_to_the_first_artifact_before_calling_it(monkeypatch, capsys):
    artifacts = [
        {"artifact_id": "recent", "active": True, "operation": "training"},
        {"artifact_id": "initial", "active": False, "operation": "creation"},
    ]
    states = ["starting", "ready"]
    calls = []

    async def serve(request):
        assert request.headers["Authorization"] == "Bearer client-token"
        calls.append(request.path)
        if request.path.endswith("/artifacts"):
            return web.json_response({"artifacts": artifacts})
        if request.method == "GET":
            return web.json_response(status(states.pop(0), "initial"))
        assert request.headers["x-reef-scenario"] == "demo"
        body = await request.json()
        if request.path.endswith("/update"):
            assert body == {"served": {"initial": 100}}
            return web.json_response(body)
        assert body["model"] == "active"
        return web.json_response({}, headers={"x-reef-artifact-id": "initial"})

    with example_server(serve, monkeypatch):
        runpy.run_path(str(EXAMPLES / "versions.py"), run_name="__main__")
    assert calls == [
        "/reef/scenarios/demo/artifacts",
        "/reef/scenarios/demo/update",
        "/reef/scenarios/demo/inference/status",
        "/reef/scenarios/demo/inference/status",
        "/v1/chat/completions",
    ]
    assert "answered by: initial" in capsys.readouterr().out


# Fixes: 3e5083f7e
@pytest.mark.property
@pytest.mark.parametrize("script", ["client.py", "agent.py"])
@settings(max_examples=12, deadline=None)
@given(polls=st.integers(0, 25), message=st.text("abcxyz", min_size=1, max_size=16))
def test_clients_stop_at_the_first_startup_failure(script, polls, message):
    answers = [status("starting", "a1")] * polls + [status("failed", "a1", message)]
    calls = []

    async def serve(request):
        calls.append(request.path)
        if request.path == "/reef/scenarios":
            return web.json_response({})
        if request.method == "GET" and answers:
            return web.json_response(answers.pop(0))
        return web.Response(status=400)

    with pytest.MonkeyPatch.context() as patch, example_server(serve, patch), pytest.raises(SystemExit, match=message):
        runpy.run_path(str(EXAMPLES / script), run_name="__main__")
    assert calls == ["/reef/scenarios"] + ["/reef/scenarios/demo/inference/status"] * (polls + 1)
    assert not answers
