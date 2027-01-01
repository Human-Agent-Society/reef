"""The model bindings reef hands to methods and runs: one value per
endpoint, translated per API dialect, with the named set a method may call."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any
from urllib.request import Request

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.control.scenario.live_objects import LiveObjects, harness_models
from reef.core.errors import ConfigError
from reef.core.model_metadata import ModelMetadata
from reef.core.work.harness import token_limits
from reef.harness.adapters import BUILTIN_ADAPTERS, get_adapter
from reef.harness.runs.model_binding import (
    DEFAULT_CONTEXT_WINDOW,
    NO_KEY_PLACEHOLDER,
    ModelBinding,
    ModelBindingError,
    ModelBindings,
    writes_model_metadata,
)
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.train.harness_backend.settings import HarnessDeploymentSettings


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _capture(monkeypatch: pytest.MonkeyPatch, reply: Any) -> list[dict[str, Any]]:
    """Route urlopen to a recorder; ``reply`` is the JSON body or SSE bytes."""
    seen: list[dict[str, Any]] = []

    def urlopen(request, timeout=None):
        seen.append(
            {
                "url": request.full_url,
                "headers": {k.lower(): v for k, v in request.header_items()},
                "body": json.loads(request.data),
                "timeout": timeout,
            }
        )
        return _Response(reply if isinstance(reply, bytes) else json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return seen


# -- dialects ----------------------------------------------------------------


def test_openai_chat_posts_chat_completions_with_a_bearer(monkeypatch) -> None:
    seen = _capture(monkeypatch, {"choices": [{"message": {"role": "assistant", "content": "hi"}}]})
    binding = ModelBinding("http://up/", "m", api_key="k")
    assert (
        binding.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], temperature=0.2) == "hi"
    )
    call = seen[0]
    assert call["url"] == "http://up/v1/chat/completions"
    assert call["headers"]["authorization"] == "Bearer k"
    assert call["body"]["model"] == "m" and call["body"]["temperature"] == 0.2
    assert [m["role"] for m in call["body"]["messages"]] == ["system", "user"]


def test_responses_chat_posts_input_with_a_bearer(monkeypatch) -> None:
    reply = {
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi"}],
            }
        ]
    }
    seen = _capture(monkeypatch, reply)
    binding = ModelBinding("http://up/", "m", api_key="k", api="responses")
    assert binding.chat([{"role": "user", "content": "u"}], temperature=0.2, max_tokens=16) == "hi"
    call = seen[0]
    assert call["url"] == "http://up/v1/responses"
    assert call["headers"]["authorization"] == "Bearer k"
    assert call["body"]["input"] == [{"role": "user", "content": "u"}]
    assert call["body"]["max_output_tokens"] == 16 and "max_tokens" not in call["body"]
    with pytest.raises(ValueError, match="both max_tokens and max_output_tokens"):
        binding.chat([{"role": "user", "content": "u"}], max_tokens=1, max_output_tokens=2)


def test_anthropic_chat_posts_messages_with_x_api_key_and_a_system_field(monkeypatch) -> None:
    seen = _capture(monkeypatch, {"content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "!"}]})
    binding = ModelBinding("http://up", "claude", api_key="k", api="anthropic")
    assert binding.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], max_tokens=16) == "hi!"
    call = seen[0]
    assert call["url"] == "http://up/v1/messages"
    assert call["headers"]["x-api-key"] == "k" and call["headers"]["anthropic-version"]
    assert "authorization" not in call["headers"]
    assert call["body"]["system"] == "s"
    assert call["body"]["messages"] == [{"role": "user", "content": "u"}]  # system never rides as a message
    assert call["body"]["max_tokens"] == 16


def test_anthropic_chat_supplies_the_required_max_tokens(monkeypatch) -> None:
    seen = _capture(monkeypatch, {"content": [{"type": "text", "text": "x"}]})
    ModelBinding("http://up", "claude", api="anthropic").chat([{"role": "user", "content": "u"}])
    assert seen[0]["body"]["max_tokens"] > 0


def test_streams_fold_to_one_reply_in_all_dialects(monkeypatch) -> None:
    openai = b'data: {"choices":[{"delta":{"role":"assistant","content":"a"}}]}\ndata: {"choices":[{"delta":{"content":"b"}}]}\ndata: [DONE]\n'
    _capture(monkeypatch, openai)
    assert ModelBinding("http://up", "m").chat([{"role": "user", "content": "u"}], stream=True) == "ab"
    anthropic = (
        b'data: {"type":"message_start","message":{"model":"claude"}}\n'
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"a"}}\n'
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"b"}}\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n'
    )
    _capture(monkeypatch, anthropic)
    assert (
        ModelBinding("http://up", "claude", api="anthropic").chat([{"role": "user", "content": "u"}], stream=True)
        == "ab"
    )
    responses = (
        b'data: {"type":"response.output_text.delta","delta":"a"}\n'
        b'data: {"type":"response.output_text.delta","delta":"b"}\n'
        b"data: [DONE]\n"
    )
    _capture(monkeypatch, responses)
    assert (
        ModelBinding("http://up", "m", api="responses").chat([{"role": "user", "content": "u"}], stream=True) == "ab"
    )


def test_a_stream_without_a_reply_is_an_error(monkeypatch) -> None:
    _capture(monkeypatch, b"data: [DONE]\n")
    with pytest.raises(ModelBindingError, match="without a reply"):
        ModelBinding("http://up", "m").complete({"messages": [], "stream": True})


def test_a_stream_is_read_no_further_than_its_done_event(monkeypatch) -> None:
    """A proxy may keep the connection open after ``[DONE]``, so the binding must not read past it."""

    class OpenAfterDone:
        def __init__(self) -> None:
            self.lines = iter([b'data: {"choices":[{"delta":{"content":"a"}}]}\n', b"\n", b"data: [DONE]\n", b"\n"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            return self

        def __next__(self) -> bytes:
            line = next(self.lines, None)
            if line is None:
                raise AssertionError("the reply was read past its [DONE] event")
            return line

    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout=None: OpenAfterDone())
    assert ModelBinding("http://up", "m").chat([{"role": "user", "content": "u"}], stream=True) == "a"


def test_complete_reports_the_tokens_the_endpoint_counted_in_every_dialect(monkeypatch) -> None:
    """``usage`` rides the response object and ``last_usage`` keeps it for a
    wrapper of ``chat``, normalised to input/output tokens; a stream folds its
    usage in from the chunk or event that carried it."""
    from reef_client.provider_protocol import usage_of

    binding = ModelBinding("http://up", "m")
    assert binding.last_usage() is None
    _capture(
        monkeypatch,
        {
            "choices": [{"message": {"role": "assistant", "content": "a"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
    )
    assert binding.chat([{"role": "user", "content": "u"}]) == "a"
    assert binding.last_usage() == {"input_tokens": 12, "output_tokens": 3}
    _capture(monkeypatch, {"choices": [{"message": {"role": "assistant", "content": "b"}}]})
    binding.chat([{"role": "user", "content": "u"}])
    assert binding.last_usage() is None
    openai = (
        b'data: {"choices":[{"delta":{"role":"assistant","content":"a"}}]}\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":1}}\ndata: [DONE]\n'
    )
    _capture(monkeypatch, openai)
    response = binding.complete({"messages": [], "stream": True})
    assert response["choices"][0]["message"]["content"] == "a" and usage_of(response) == {
        "input_tokens": 7,
        "output_tokens": 1,
    }
    anthropic = (
        b'data: {"type":"message_start","message":{"model":"claude","usage":{"input_tokens":20,"output_tokens":1}}}\n'
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"a"}}\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}\n'
    )
    _capture(monkeypatch, anthropic)
    claude = ModelBinding("http://up", "claude", api="anthropic")
    assert claude.chat([{"role": "user", "content": "u"}], stream=True) == "a"
    assert claude.last_usage() == {"input_tokens": 20, "output_tokens": 5}
    assert usage_of({"usage": {"input_tokens": True}}) is None and usage_of({"usage": {"output_tokens": 4}}) == {
        "input_tokens": 0,
        "output_tokens": 4,
    }


def test_the_jobs_binding_records_each_calls_usage_for_the_step(monkeypatch) -> None:
    from reef.train.harness_backend.calls import JobCalls, RecordedBinding

    record: list[dict[str, Any]] = []
    recorded = RecordedBinding(ModelBinding("http://up", "m"), JobCalls(record))
    _capture(
        monkeypatch,
        {
            "choices": [{"message": {"role": "assistant", "content": "a"}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 2},
        },
    )
    assert recorded.chat([{"role": "user", "content": "u"}]) == "a"
    _capture(monkeypatch, {"choices": [{"message": {"role": "assistant", "content": "b"}}]})
    recorded.chat([{"role": "user", "content": "u"}])
    assert record[0]["usage"] == {"input_tokens": 9, "output_tokens": 2} and "usage" not in record[1]


def test_chat_record_keeps_provider_reasoning_separate_from_reply(monkeypatch) -> None:
    from reef.harness.tree.checks import RECORD_TEXT_CAP
    from reef.train.harness_backend.calls import JobCalls, RecordedBinding

    response = {
        "id": "response-1",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "the answer",
                    "reasoning": "a" * (RECORD_TEXT_CAP + 3),
                    "reasoning_details": [{"type": "reasoning.text", "text": "sk-test-0123456789abcdefghijklmnop"}],
                }
            }
        ],
    }
    record: list[dict[str, Any]] = []
    inner = ModelBinding("http://up", "m")
    recorded = RecordedBinding(inner, JobCalls(record))
    _capture(monkeypatch, response)
    assert recorded.chat([]) == "the answer"
    assert record[0]["reply"] == "the answer"
    captured = record[0]["response"]["choices"][0]["message"]
    assert captured["reasoning"].endswith("[clipped 3 chars]")
    assert captured["reasoning_details"][0]["text"] == "[redacted credential]"
    # Capturing is a copy: clipping and redaction must not alter the live provider response.
    assert inner.last_response() == response
    _capture(monkeypatch, {"choices": [{"message": {"role": "assistant", "content": "plain"}}]})
    assert recorded.chat([]) == "plain"
    assert "reasoning" not in record[1]["response"]["choices"][0]["message"]


def test_record_does_not_reuse_a_previous_response_when_custom_chat_returns_text(monkeypatch) -> None:
    from reef.train.harness_backend.calls import JobCalls, RecordedBinding

    class CustomChat(ModelBinding):
        def chat(self, messages, **params):
            return "custom text"

    inner = CustomChat("http://up", "m")
    _capture(monkeypatch, {"choices": [{"message": {"role": "assistant", "content": "previous", "reasoning": "old"}}]})
    inner.complete({"messages": []})
    assert inner.last_response() is not None
    record: list[dict[str, Any]] = []
    assert RecordedBinding(inner, JobCalls(record)).chat([]) == "custom text"
    assert "response" not in record[0]


def test_failed_request_clears_the_previous_response(monkeypatch) -> None:
    from reef.harness.runs.model_binding import ModelBindingError

    binding = ModelBinding("http://up", "m")
    _capture(monkeypatch, {"choices": [{"message": {"role": "assistant", "content": "answer", "reasoning": "old"}}]})
    binding.chat([])
    _capture(monkeypatch, b"invalid json")
    with pytest.raises(ModelBindingError):
        binding.chat([])
    assert binding.last_response() is None


def test_a_failed_call_retains_reasoning_when_the_provider_returns_no_final_text(monkeypatch) -> None:
    from reef.harness.runs.model_binding import ModelBindingError
    from reef.train.harness_backend.calls import JobCalls, RecordedBinding

    record: list[dict[str, Any]] = []
    response = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None, "reasoning": "Still considering."},
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 20},
    }
    _capture(monkeypatch, response)
    with pytest.raises(ModelBindingError, match="non-text"):
        RecordedBinding(ModelBinding("http://up", "m"), JobCalls(record)).chat([])
    assert "error" in record[0] and "reply" not in record[0]
    assert record[0]["response"] == response
    assert record[0]["usage"] == {"input_tokens": 3, "output_tokens": 20}


def bound_files(binding: ModelBinding, adapter: str) -> dict[str, str]:
    """The files the empty tree renders for ``adapter`` with ``binding``'s overlays."""
    descriptor = get_adapter(adapter)
    return render_tree(HarnessTree({}), descriptor, binding.config_overlays(descriptor))


def test_config_overlays_repeat_the_model_entries_for_every_client_model() -> None:
    """With client models, the provider block lists them all, the served one first
    and still the default; a template with no such list is unchanged."""
    binding = ModelBinding("http://up", "served", api_key="k")
    pi = dict(binding.config_overlays(get_adapter("pi"), models=("other/big", "served", "other/small")))
    assert [m["id"] for m in pi["models"]["providers"]["reef"]["models"]] == ["served", "other/big", "other/small"]
    assert pi["agent"]["defaultModel"] == "reef/served"
    ((target, data),) = binding.config_overlays(get_adapter("opencode"), models=("other/big",))
    assert target == "agent"
    assert list(data["provider"]["reef"]["models"]) == ["served", "other/big"] and data["model"] == "reef/served"
    assert binding.config_overlays(get_adapter("opencode")) == binding.config_overlays(
        get_adapter("opencode"), models=("served",)
    )


def test_opencode_binding_gives_the_model_its_limits_from_metadata_env_or_the_default() -> None:
    """Without limits opencode never compacts a session, so the binding always writes them: the run's env wins
    over the endpoint's metadata, and the default stands in for an unknown window."""

    def limit(binding: ModelBinding) -> dict[str, int]:
        ((_, data),) = binding.config_overlays(get_adapter("opencode"))
        return data["provider"]["reef"]["models"]["served"]["limit"]

    binding = ModelBinding("http://up", "served", api_key="k")
    assert limit(binding) == {"context": DEFAULT_CONTEXT_WINDOW, "output": DEFAULT_CONTEXT_WINDOW // 4}
    known = replace(binding, metadata=ModelMetadata(context_window=262144, reasoning=True))
    assert limit(known) == {"context": 262144, "output": 65536}
    configured = known.with_env_limits({"REEF_CONTEXT_WINDOW": "65536", "REEF_MAX_OUTPUT_TOKENS": "8192"})
    assert limit(configured) == {"context": 65536, "output": 8192}
    files = render_tree(HarnessTree({}), get_adapter("opencode"), configured.config_overlays(get_adapter("opencode")))
    assert (
        json.loads(files["opencode/opencode.json"])["provider"]["reef"]["models"]["served"]["limit"]["context"]
        == 65536
    )


def test_claude_binding_tells_claude_code_the_context_window() -> None:
    """Claude Code assumes a window of its own for a model id it does not recognize, so the binding states the
    served model's window; a run's env wins over metadata, and the default stands in for an unknown window."""

    def window(binding: ModelBinding) -> object:
        ((target, data),) = binding.config_overlays(get_adapter("claude"))
        assert target == "primary"
        return data["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]

    binding = ModelBinding("http://up", "served", api_key="k", api="anthropic")
    assert window(binding) == str(DEFAULT_CONTEXT_WINDOW)
    known = replace(binding, metadata=ModelMetadata(context_window=262144, reasoning=True))
    assert window(known) == "262144"
    configured = known.with_env_limits({"REEF_CONTEXT_WINDOW": "65536"})
    assert window(configured) == "65536"
    files = render_tree(HarnessTree({}), get_adapter("claude"), configured.config_overlays(get_adapter("claude")))
    assert json.loads(files["claude/settings.json"])["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"


def test_pi_and_codex_take_the_context_window_that_a_run_sets() -> None:
    """pi gets the binding's window always. Codex's catalog gets an entry only for known metadata or an explicit
    window: a guessed window would replace Codex's own handling of a model it does not know."""
    binding = ModelBinding("http://up", "served", api_key="k", api="responses")
    configured = binding.with_env_limits({"REEF_CONTEXT_WINDOW": "65536"})
    assert models_overlay(configured)["providers"]["reef"]["models"][0]["contextWindow"] == 65536

    def codex_models(binding: ModelBinding) -> object:
        return dict(binding.config_overlays(get_adapter("codex")))["models"]["models"]

    assert codex_models(binding) == {}
    assert codex_models(configured) == {"served": {"context_window": 65536, "reasoning": False}}
    known = replace(configured, metadata=ModelMetadata(context_window=262144, reasoning=True))
    assert codex_models(known) == {"served": {"context_window": 65536, "reasoning": True}}


@pytest.mark.parametrize("value", ["0", "-1", "1e5", "big", ""])
def test_a_token_limit_in_the_env_is_a_positive_integer(value: str) -> None:
    with pytest.raises(ValueError, match="REEF_CONTEXT_WINDOW must be a positive number of tokens"):
        token_limits({"REEF_CONTEXT_WINDOW": value})
    assert token_limits({"OTHER": value}) == (None, None)


def deployment_models(runtime: InferenceProxyRuntime, environ: dict[str, str] | None = None, **harness: Any):
    """The models of the harness runs of a deployment whose ``harness`` section is ``harness``, on ``runtime``."""
    settings = HarnessDeploymentSettings.from_config(harness, setting="harness")
    return harness_models(settings, LiveObjects(runtime=runtime), environ or {}, model_name=None)


def test_the_deployment_binds_the_model_metadata_of_the_served_model() -> None:
    runtime = InferenceProxyRuntime(model_path="small", base_url="http://up")
    metadata = {"small": {"context_window": 640_000, "reasoning": True}}
    assert deployment_models(runtime, adapter="codex", model_metadata=metadata).served().metadata.context_window == (
        640_000
    )


def test_a_scenarios_runs_call_the_model_that_the_scenario_names() -> None:
    # A provider deployment without a model: each scenario names its own.
    models = deployment_models(InferenceProxyRuntime(base_url="http://up"), adapter="pi")
    assert models.served("code", "org/coder").model == "org/coder"
    assert models.bindings("code", "org/coder").served.model == "org/coder"
    with pytest.raises(ConfigError, match="create the scenario with a model"):
        models.served("plain")
    # The scenario's model also comes before the deployment's.
    named = deployment_models(InferenceProxyRuntime(model_path="small", base_url="http://up"), adapter="pi")
    assert (named.served("code", "org/coder").model, named.served("plain").model) == ("org/coder", "small")


def test_only_an_adapter_whose_binding_writes_the_metadata_reads_it_from_the_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert [name for name in BUILTIN_ADAPTERS if writes_model_metadata(get_adapter(name))] == ["codex"]
    asked: list[str] = []
    monkeypatch.setattr(
        "reef.harness.runs.model_binding.provider_model_metadata", lambda *args, **kwargs: asked.append("models")
    )
    runtime = InferenceProxyRuntime(model_path="small", base_url="http://up")
    metadata = {"small": {"context_window": 640_000, "reasoning": True}}
    for adapter in ("codex", "opencode", "pi"):
        served = deployment_models(runtime, adapter=adapter, model_metadata=metadata).served()
        assert served.context_window_tokens == 640_000
    assert asked == []
    assert deployment_models(runtime, adapter="pi").served().metadata is None
    assert asked == []
    deployment_models(runtime, adapter="codex").served()
    assert asked == ["models"]


def test_the_deployment_gives_claude_the_configured_context_window() -> None:
    def window(binding: ModelBinding) -> object:
        files = render_tree(HarnessTree({}), get_adapter("claude"), binding.config_overlays(get_adapter("claude")))
        return json.loads(files["claude/settings.json"])["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]

    runtime = InferenceProxyRuntime(model_path="small", base_url="http://up", api="anthropic")
    metadata = {"small": {"context_window": 65_536, "reasoning": True}}
    served = deployment_models(runtime, adapter="claude", model_metadata=metadata).served()
    assert window(served) == "65536"
    assert window(served.with_env_limits({"REEF_CONTEXT_WINDOW": "16384"})) == "16384"
    assert window(deployment_models(runtime, adapter="claude").served()) == str(DEFAULT_CONTEXT_WINDOW)


def test_unknown_api_is_refused() -> None:
    with pytest.raises(ValueError, match="api must be one of"):
        ModelBinding("http://up", "m", api="cohere")


def test_run_templates_follow_the_dialect() -> None:
    openai = bound_files(ModelBinding("http://up", "m", api_key="k"), "pi")
    responses = bound_files(ModelBinding("http://up", "m", api_key="k", api="responses"), "pi")
    anthropic = bound_files(ModelBinding("http://up", "m", api_key="k", api="anthropic"), "pi")
    assert json.loads(openai["pi-agent/models.json"])["providers"]["reef"]["api"] == "openai-completions"
    assert json.loads(openai["pi-agent/models.json"])["providers"]["reef"]["baseUrl"] == "http://up/v1"
    assert json.loads(responses["pi-agent/models.json"])["providers"]["reef"]["api"] == "openai-responses"
    assert json.loads(responses["pi-agent/models.json"])["providers"]["reef"]["baseUrl"] == "http://up/v1"
    assert json.loads(anthropic["pi-agent/models.json"])["providers"]["reef"]["api"] == "anthropic-messages"
    assert json.loads(anthropic["pi-agent/models.json"])["providers"]["reef"]["baseUrl"] == "http://up"
    for files in (openai, responses, anthropic):
        assert json.loads(files["pi-agent/settings.json"])["defaultModel"] == "reef/m"


def test_an_endpoint_without_a_key_still_renders_a_key_the_agent_accepts() -> None:
    """A local endpoint needs no key, but pi refuses to start without one.

    Rendering the empty string made every evaluation run exit 1 with
    "No API key found for the selected model" before reaching the endpoint,
    so both sides of the evaluation scored 0 and no candidate could ever publish.
    """
    files = bound_files(ModelBinding("http://127.0.0.1:11434", "m"), "pi")
    assert json.loads(files["pi-agent/models.json"])["providers"]["reef"]["apiKey"] == NO_KEY_PLACEHOLDER


def test_a_real_key_is_rendered_verbatim_over_the_placeholder() -> None:
    files = bound_files(ModelBinding("http://up", "m", api_key="sk-real"), "pi")
    assert json.loads(files["pi-agent/models.json"])["providers"]["reef"]["apiKey"] == "sk-real"


def test_the_dialect_rides_the_proxy_runtime_into_the_binding() -> None:
    runtime = InferenceProxyRuntime(model_path="claude", base_url="http://up", api_key="k", api="anthropic")
    binding = ModelBinding.from_runtime(runtime)
    assert (binding.api, binding.model, binding.api_key) == ("anthropic", "claude", "k")
    responses = ModelBinding.from_runtime(
        InferenceProxyRuntime(model_path="gpt", base_url="http://up", api="responses")
    )
    assert responses.api == "responses"
    with pytest.raises(ValueError, match="api must be one of"):
        InferenceProxyRuntime(base_url="http://up", api="grpc")


# -- the named set -----------------------------------------------------------


def test_model_bindings_expose_served_and_named_models() -> None:
    served = ModelBinding("http://up", "small")
    teacher = ModelBinding("http://big", "large", api_key="k")
    models = ModelBindings(served=served, named={"teacher": teacher})
    assert models.served is served and models["served"] is served and models["teacher"] is teacher
    assert list(models) == ["served", "teacher"] and len(models) == 2
    with pytest.raises(KeyError, match=r"no model named 'judge'; declared under harness.models: teacher"):
        models["judge"]
    with pytest.raises(ValueError, match="'served' is reserved"):
        ModelBindings(served=served, named={"served": teacher})


def test_from_config_reads_the_key_from_the_named_environment_variable() -> None:
    binding = ModelBinding.from_config(
        {"url": "https://api.example/", "model": "gpt", "api_key_env": "TEACHER_KEY", "timeout_s": 30},
        {"TEACHER_KEY": "sk-teacher"},
        where="harness.models.teacher",
    )
    assert (binding.base_url, binding.model, binding.api_key, binding.api, binding.timeout_s) == (
        "https://api.example",
        "gpt",
        "sk-teacher",
        "openai",
        30.0,
    )
    assert ModelBinding.from_config({"url": "http://u", "model": "m"}, {}).api_key is None
    with pytest.raises(ValueError, match=r"harness\.models\.t\.url must be a non-empty string"):
        ModelBinding.from_config({"model": "m"}, {}, where="harness.models.t")


def test_a_model_entry_takes_both_spellings_and_refuses_a_key_that_nothing_reads() -> None:
    entry = {"url": "http://u", "model": "m"}
    metadata = {"context-window": 1000, "reasoning": True}
    binding = ModelBinding.from_config(
        {**entry, "api-key-env": "KEY", "timeout-s": 30, "metadata": metadata}, {"KEY": "sk"}
    )
    assert (binding.api_key, binding.timeout_s) == ("sk", 30.0)
    assert binding.metadata == ModelMetadata(context_window=1000, reasoning=True)
    where = "harness.models.t"
    # Each of these was ignored: the calls had no key, or the default time limit.
    for wrong in ("api_key_name", "timeout"):
        with pytest.raises(ValueError, match=rf"harness\.models\.t does not take {wrong}; it takes api, api-key, "):
            ModelBinding.from_config({**entry, wrong: "x"}, {}, where=where)
    with pytest.raises(ValueError, match=r"harness\.models\.t names timeout-s twice, in both spellings"):
        ModelBinding.from_config({**entry, "timeout-s": 1, "timeout_s": 2}, {}, where=where)
    with pytest.raises(ValueError, match=r"harness\.models\.t must be an object"):
        ModelBinding.from_config("m", {}, where=where)
    for wrong_metadata in (
        {"reasoning": True},
        {**metadata, "window": 1},
        {**metadata, "context-window": 0},
        {**metadata, "context-window": True},
        {**metadata, "reasoning": "yes"},
    ):
        with pytest.raises(ValueError, match="model metadata"):
            ModelMetadata.from_config(wrong_metadata)


def test_the_deployment_declares_named_models_under_harness_models() -> None:
    runtime = InferenceProxyRuntime(model_path="small", base_url="http://up")
    teacher = {"url": "http://big", "model": "large", "api_key_env": "TEACHER_KEY"}
    models = deployment_models(runtime, {"TEACHER_KEY": "sk-t"}, models={"teacher": teacher}).bindings()
    assert models.served.model == "small" and models["teacher"].api_key == "sk-t"
    with pytest.raises(ValueError, match="may not name a model 'served'"):
        deployment_models(runtime, models={"served": {"url": "http://x", "model": "m"}})
    with pytest.raises(ValueError, match=r"harness\.models\.t\.url"):
        deployment_models(runtime, models={"t": {"model": "m"}})


def models_overlay(binding: ModelBinding) -> dict:
    """The ``models`` config overlay a pi tree gets from ``binding``."""
    return dict(binding.config_overlays(get_adapter("pi")))["models"]


@pytest.mark.unit
def test_a_pi_tree_carries_the_bindings_reply_budget_as_a_number() -> None:
    """pi falls back to 16384 tokens for a model its config does not size, which a reasoning model spends on its
    reasoning alone; Reef writes the binding's budget instead, and JSON needs it to stay a number."""
    binding = ModelBinding(base_url="http://127.0.0.1:8901", model="anthropic/claude-sonnet-5", api_key="tok")
    models = models_overlay(binding)
    assert models["providers"]["reef"]["models"][0] == {
        "id": "anthropic/claude-sonnet-5",
        "contextWindow": DEFAULT_CONTEXT_WINDOW,
        "maxTokens": 32000,
    }
    assert binding.max_output_tokens is None and binding.reply_tokens == 32000

    smaller = models_overlay(replace(binding, max_output_tokens=8000))
    assert smaller["providers"]["reef"]["models"][0]["maxTokens"] == 8000

    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_output_tokens"):
            replace(binding, max_output_tokens=bad)


@pytest.mark.parametrize("parameters, reasoning", [(["reasoning"], True), ([], False)])
def test_provider_metadata_is_selected_by_exact_model_and_cached(
    monkeypatch: pytest.MonkeyPatch, parameters: list[str], reasoning: bool
) -> None:
    from reef.core.model_metadata import ModelMetadata
    from reef.harness.runs.model_binding import provider_model_metadata

    provider_model_metadata.cache_clear()
    reply = {
        "data": [
            {"id": "other", "context_length": 100, "supported_parameters": []},
            {"id": "served", "context_length": 640_000, "supported_parameters": parameters},
        ]
    }
    calls = []

    def fetch(request: Request, timeout: float) -> io.BytesIO:
        calls.append((request.full_url, request.get_header("Authorization"), timeout))
        return _Response(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    binding = ModelBinding("http://up", "served", api_key="test-key", api="responses").with_metadata()
    assert binding.metadata == ModelMetadata(640_000, reasoning)
    assert ModelBinding("http://up", "served", api_key="test-key").with_metadata().metadata == binding.metadata
    assert calls == [("http://up/v1/models", "Bearer test-key", 5.0)]
    # Routing through Reef must preserve the provider's resolved metadata.
    assert replace(binding, base_url="http://reef/evaluation", api_key="reef-key").metadata == binding.metadata
    provider_model_metadata.cache_clear()


def test_metadata_missing_or_unavailable_keeps_fallback_and_explicit_config_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from reef.core.model_metadata import ModelMetadata
    from reef.harness.runs.model_binding import provider_model_metadata

    provider_model_metadata.cache_clear()

    def missing(request: Request, timeout: float) -> io.BytesIO:
        return _Response(b'{"data": [{"id": "served"}]}')

    monkeypatch.setattr("urllib.request.urlopen", missing)
    binding = ModelBinding("http://up", "served", api="responses")
    assert binding.with_metadata().metadata is None
    provider_model_metadata.cache_clear()

    def unavailable(request: Request, timeout: float) -> io.BytesIO:
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", unavailable)
    assert binding.with_metadata().metadata is None
    assert binding.with_metadata(ModelMetadata(32_000, False)).metadata == ModelMetadata(32_000, False)
    configured = ModelBinding.from_config(
        {
            "url": "http://up",
            "model": "served",
            "metadata": {
                "context_window": 32_000,
                "reasoning": False,
            },
        },
        {},
    )
    assert configured.with_metadata().metadata == ModelMetadata(32_000, False)


def test_truncated_metadata_response_keeps_fallback_and_allows_retry(caplog: pytest.LogCaptureFixture) -> None:
    from reef.core.model_metadata import ModelMetadata
    from reef.harness.runs.model_binding import provider_model_metadata

    complete_body = json.dumps(
        {"data": [{"id": "served", "context_length": 640_000, "supported_parameters": []}]}
    ).encode()
    bodies = iter((complete_body[:10], complete_body))
    paths: list[str] = []

    class MetadataHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            paths.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(complete_body)))
            self.end_headers()
            self.wfile.write(next(bodies))
            self.close_connection = True

    provider_model_metadata.cache_clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), MetadataHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        binding = ModelBinding(f"http://127.0.0.1:{server.server_port}", "served", api="responses")
        fallback = binding.with_metadata()
        assert fallback == binding
        assert "Could not read metadata for model 'served'" in caplog.text
        files = bound_files(fallback, "codex")
        assert "codex/models.json" not in files
        assert "model_catalog_json" not in files["codex/config.toml"]
        assert binding.with_metadata().metadata == ModelMetadata(640_000, False)
        assert paths == ["/v1/models", "/v1/models"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        provider_model_metadata.cache_clear()


def test_recorded_binding_keeps_model_metadata() -> None:
    from reef.core.model_metadata import ModelMetadata
    from reef.train.harness_backend.calls import JobCalls, RecordedBinding

    binding = ModelBinding("http://up", "served", api="responses", metadata=ModelMetadata(640_000, True))
    recorded = RecordedBinding(binding, JobCalls([]))
    assert recorded.config_overlays(get_adapter("codex")) == binding.config_overlays(get_adapter("codex"))


def test_recorded_binding_stops_new_calls_after_scope_closes() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
    from reef.train.harness_backend.calls import JobCalls, RecordedBinding

    scope = ProcessScope()

    class CancellingBinding(ModelBinding):
        chat_calls: int = 0
        complete_calls: int = 0

        def __init__(self, target_scope: ProcessScope) -> None:
            super().__init__("http://up", "served")
            object.__setattr__(self, "target_scope", target_scope)

        def chat(self, messages, **kwargs):
            object.__setattr__(self, "chat_calls", self.chat_calls + 1)
            self.target_scope.request_stop()
            return "first-reply"

        def complete(self, body, **kwargs):
            object.__setattr__(self, "complete_calls", self.complete_calls + 1)
            self.target_scope.request_stop()
            return {"ok": True}

    chat_record: list[dict] = []
    chat_inner = CancellingBinding(scope)
    chat_calls = JobCalls(chat_record)
    token = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        chat_recorded = RecordedBinding(chat_inner, chat_calls)
        # An in-flight call finishes normally when the scope stops during it.
        assert chat_recorded.chat([{"role": "user", "content": "one"}]) == "first-reply"
        with pytest.raises(RuntimeError, match="the job was stopped"):
            chat_recorded.chat([{"role": "user", "content": "two"}])
        with pytest.raises(RuntimeError, match="the job was stopped"):
            chat_recorded.complete({"prompt": "two"})
    finally:
        CURRENT_PROCESS_SCOPE.reset(token)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="the job was stopped"):
            pool.submit(chat_recorded.chat, [{"role": "user", "content": "thread"}]).result()
        with pytest.raises(RuntimeError, match="the job was stopped"):
            pool.submit(chat_recorded.complete, {"prompt": "thread"}).result()
    assert chat_inner.chat_calls == 1
    assert chat_inner.complete_calls == 0
    assert len(chat_record) == 1
    assert len(chat_calls.activity()) == 2

    complete_scope = ProcessScope()
    complete_record: list[dict] = []
    complete_inner = CancellingBinding(complete_scope)
    token = CURRENT_PROCESS_SCOPE.set(complete_scope)
    try:
        complete_recorded = RecordedBinding(complete_inner, JobCalls(complete_record))
        assert complete_recorded.complete({"prompt": "one"}) == {"ok": True}
        with pytest.raises(RuntimeError, match="the job was stopped"):
            complete_recorded.complete({"prompt": "two"})
    finally:
        CURRENT_PROCESS_SCOPE.reset(token)
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(RuntimeError, match="the job was stopped"):
        pool.submit(complete_recorded.complete, {"prompt": "thread"}).result()
    assert complete_inner.complete_calls == 1
    assert len(complete_record) == 1


def test_multi_protocol_runtime_selects_matching_dialect_per_adapter() -> None:
    from reef.harness.runs.model_binding import ModelBindingError, select_runtime_api

    runtime = InferenceProxyRuntime(
        model_path="multi",
        base_url="http://gateway",
        api_key="k",
        apis=("openai", "responses", "anthropic"),
    )
    assert runtime.api == "openai"
    assert runtime.apis == ("openai", "responses", "anthropic")
    assert select_runtime_api(runtime.apis, get_adapter("pi")) == "openai"
    assert select_runtime_api(runtime.apis, get_adapter("opencode")) == "openai"
    assert select_runtime_api(runtime.apis, get_adapter("hermes")) == "openai"
    assert select_runtime_api(runtime.apis, get_adapter("claude")) == "anthropic"
    assert select_runtime_api(runtime.apis, get_adapter("codex")) == "responses"

    claude_binding = ModelBinding.from_runtime(runtime, descriptor=get_adapter("claude"))
    codex_binding = ModelBinding.from_runtime(runtime, descriptor=get_adapter("codex"))
    assert claude_binding.api == "anthropic"
    assert codex_binding.api == "responses"
    assert ModelBinding.from_runtime(runtime, api="anthropic").api == "anthropic"

    openai_and_responses = InferenceProxyRuntime(
        model_path="m", base_url="http://gateway", apis=("openai", "responses")
    )
    assert ModelBinding.from_runtime(openai_and_responses, descriptor=get_adapter("codex")).api == "responses"
    with pytest.raises(ModelBindingError, match=r"runtime's API dialects \(openai, responses\)"):
        ModelBinding.from_runtime(openai_and_responses, descriptor=get_adapter("claude"))
    with pytest.raises(ValueError, match="not served by this runtime"):
        ModelBinding.from_runtime(openai_and_responses, api="anthropic")


def test_harness_models_binds_adapter_dialect_on_multi_protocol_runtime() -> None:
    from reef.harness.runs.harness_models import HarnessModels

    runtime = InferenceProxyRuntime(
        model_path="shared-model",
        base_url="http://gateway",
        apis=("openai", "responses", "anthropic"),
    )
    claude_models = HarnessModels(runtime=runtime, adapter="claude", model_name="shared-model")
    codex_models = HarnessModels(
        runtime=runtime,
        adapter="codex",
        model_name="shared-model",
        model_metadata={"shared-model": ModelMetadata(context_window=128_000, reasoning=False)},
    )
    assert claude_models.served().api == "anthropic"
    assert codex_models.served().api == "responses"


@pytest.mark.parametrize(
    ("failure_kind", "expected_status"),
    [
        ("502", 502),
        ("503", 503),
        ("504", 504),
        ("url_error", None),
        ("connection_reset", None),
    ],
)
def test_complete_sends_once_so_artifact_endpoint_owns_retries(
    monkeypatch: pytest.MonkeyPatch, failure_kind: str, expected_status: int | None
) -> None:
    import urllib.error

    from reef.harness.runs.model_binding import ModelBindingError

    attempts = 0

    def urlopen(request: Request, timeout: float | None = None) -> io.BytesIO:
        nonlocal attempts
        attempts += 1
        if failure_kind.isdigit():
            code = int(failure_kind)
            raise urllib.error.HTTPError(request.full_url, code, "err", {}, io.BytesIO(b"upstream error"))
        if failure_kind == "url_error":
            raise urllib.error.URLError("upstream reset")
        raise ConnectionResetError("connection reset by peer")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    binding = ModelBinding("http://up", "m", api_key="k")
    with pytest.raises(ModelBindingError) as raised:
        binding.complete({"messages": [{"role": "user", "content": "u"}]})
    assert attempts == 1
    assert raised.value.status == expected_status


@pytest.mark.unit
@pytest.mark.parametrize(
    "window, budget",
    [(None, 32000), (65536, 16384), (262144, 65536), (512000, 128000), (1048576, 128000)],
)
def test_the_default_reply_budget_is_128k_up_to_a_quarter_of_the_window(window: int | None, budget: int) -> None:
    """A reasoning model needs a long reply budget, but an engine refuses a prompt and budget that pass its window
    and opencode compacts at the window less the budget: the default is 128k tokens, at most a quarter of the
    window. A budget that the run sets stands as it is."""
    binding = ModelBinding("http://up", "served", context_window=window)
    assert binding.reply_tokens == budget
    assert replace(binding, max_output_tokens=200000).reply_tokens == 200000
    assert binding.with_env_limits({"REEF_MAX_OUTPUT_TOKENS": "90000"}).reply_tokens == 90000
    assert ModelBinding("http://up", "served", metadata=ModelMetadata(512000, True)).reply_tokens == 128000


@pytest.mark.unit
def test_opencode_runs_lift_its_own_32k_reply_cap() -> None:
    """opencode asks for at most OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX tokens, 32000 when unset, whatever the
    model's output limit: a run sets it above any budget, so the binding's budget is the one cap."""
    env = get_adapter("opencode").env
    assert int(env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"]) >= 1048576


def test_a_run_that_calls_reef_can_use_a_dialect_that_reef_converts() -> None:
    from reef.core.errors import ConfigError
    from reef.harness.runs.harness_models import HarnessModels

    runtime = InferenceProxyRuntime(model_path="m", base_url="http://engine", apis=("openai",))
    through_reef = HarnessModels(runtime=runtime, adapter="claude", service_url="http://reef", service_token="t")
    binding = through_reef.served("s")
    assert (binding.api, binding.base_url) == ("anthropic", "http://reef/reef/scenarios/s/evaluation")
    # The engine's own endpoint converts nothing.
    direct = HarnessModels(runtime=runtime, adapter="claude").served("s")
    assert (direct.api, direct.base_url) == ("openai", "http://engine")
    with pytest.raises(ConfigError, match="declares no model_binding"):
        both = InferenceProxyRuntime(model_path="m", base_url="http://engine", apis=("openai", "responses"))
        HarnessModels(runtime=both, adapter="claude").served("s")


@given(st.binary(max_size=100), st.integers(min_value=1, max_value=1000))
def test_a_truncated_http_body_is_a_model_call_failure(partial: bytes, missing: int) -> None:
    class Truncated(_Response):
        def read(self, *args):
            raise IncompleteRead(partial, missing)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Truncated())
        with pytest.raises(ModelBindingError) as raised:
            ModelBinding("http://up", "m").complete({"messages": []})
        assert isinstance(raised.value.__cause__, IncompleteRead)
