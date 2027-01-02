from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import aiohttp
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.sse import SSEAccumulator

from reef.artifact.artifact import Artifact
from reef.core.errors import UpstreamLimit, UpstreamStatusError
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.evaluation.service import artifact_endpoint
from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint, ProviderCooldowns, refusal_limit
from reef.evaluation.service.artifact_endpoint_server import CLOSED_ERROR
from reef.harness.capture import CaptureProxy
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.types import REQUEST_SESSION_KEY, InferenceArtifact, InferenceStream, RequestRefusedError
from tests.support.polling import WAIT_SECONDS, wait_until
from tests.support.tokenizers import FakeTokenizer, NoTemplateTokenizer, SizedTokenizer


class RefusingHandler(InferenceHandler):
    """Answers a call whose last message says ``ok``, refuses ``bad`` with 422, fails on ``not JSON`` as for an engine's
    unreadable answer, and refuses the body of anything else."""

    async def inference(self, artifact, path, payload):
        content = payload["messages"][-1]["content"]
        if content == "ok":
            return {"artifact_id": artifact.artifact_id, "path": path}
        if content == "bad":
            raise UpstreamStatusError("the model refused the request", status=422)
        if content == "not JSON":
            raise json.JSONDecodeError("the engine sent no JSON", "<html>", 0)
        raise RequestRefusedError("the chat template refuses these messages")


class Runtime(InferenceRuntime):
    """Local handlers execute under the real runtime admission controller."""

    def __init__(self, *, any_artifact: bool, inference_timeout_s: float = 300.0) -> None:
        super().__init__(base_url="http://runtime.invalid", inference_timeout_s=inference_timeout_s)
        self.any_artifact = any_artifact
        self.handler: InferenceHandler = RefusingHandler()

    @property
    def inference_handler(self):
        return self.handler

    @property
    def serves_any_artifact(self) -> bool:
        return self.any_artifact

    def activate_checkpoint(self, artifact, *, scenario=None):
        raise AssertionError("sampling an artifact must not activate it")

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
        """No route: these tests give each artifact endpoint its route themselves."""
        return None


ARTIFACT = Artifact(SnapshotRef(revision="storage:checkpoint", parent_revision=None), None, artifact_id="artifact:r7")
SERVED = ServedArtifact("artifact:r7", "https://engine.invalid", "engine-model")
PATH = "/v1/chat/completions"
CHAT = {"messages": [{"role": "user", "content": "add 2 and 3"}]}
REPLY = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "five"}, "finish_reason": "stop"}]}
IDLE = {"open": True, "active": 0}


def answered(url: str, body: object, path: str = PATH, *, api_key: str | None = None) -> tuple[int, dict, str | None]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    request = urllib.request.Request(f"{url}{path}", data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read()), response.headers.get("Retry-After")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read()), exc.headers.get("Retry-After")


def call(url: str, path: str, body: object, *, api_key: str | None = None) -> tuple[int, dict]:
    """Return the status and JSON for the converted-call tests that use this endpoint."""
    status, response, _ = answered(url, body, path, api_key=api_key)
    return status, response


class EngineHandler(InferenceHandler):
    """Record calls after the handler sets its own defaults and applies the admitted overrides."""

    def __init__(self) -> None:
        self.calls: list[tuple[str | None, str, Mapping[str, Any], dict[str, Any]]] = []

    def request_payload(self, payload: Mapping[str, Any], *, serving_config: Mapping[str, Any]) -> dict[str, Any]:
        return {**payload, "temperature": 0.2, **serving_config}

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((REQUEST_SESSION_KEY.get(), path, artifact.serving_config, payload))
        return {"artifact_id": artifact.artifact_id}


class StartedElsewhereRuntime(Runtime):
    """A remote engine may already serve the artifact before this runtime has a local handler."""

    def __init__(self) -> None:
        super().__init__(any_artifact=True)
        self.engine = EngineHandler()

    @property
    def inference_handler(self) -> InferenceHandler:
        raise RuntimeError("no engine serves yet")

    def handler_for(self, url: str) -> InferenceHandler | None:
        return self.engine if url == SERVED.url else None


# Fixes: 509e98c77, f5673ab9c
@pytest.mark.property
@settings(deadline=None, max_examples=25)
@given(
    st.booleans(),
    st.text("abc", min_size=1, max_size=8),
    st.none() | st.floats(0.0, 1.0),
    st.none() | st.floats(0.0, 2.0),
    st.booleans(),
)
@example(True, "model", 0.95, None, False)
@example(False, "base", 1.0, 0.0, False)
@example(True, "engine-model", None, None, False)
@example(True, "engine-model", 0.95, 1.0, True)
@example(False, "engine-model", 0.95, 1.0, True)
def test_serving_policy_survives_direct_and_http_delivery_without_changing_the_callers_context(
    remote, model, top_p, temperature, reasoning
) -> None:
    runtime: Runtime
    if remote:
        runtime = StartedElsewhereRuntime()
        engine = runtime.engine
        served = ServedArtifact("artifact:r7", SERVED.url, model)
    else:
        runtime = Runtime(any_artifact=True)
        runtime.handler = engine = EngineHandler()
        served = None
    policy = {}
    if top_p is not None:
        policy["top_p"] = top_p
    if temperature is not None:
        policy["temperature"] = temperature
    if reasoning:
        policy["reasoning_effort"] = "high"

    body = {"model": "agent", "top_p": -1.0, "temperature": -1.0}
    chat = {"model": "from-the-agent", "messages": [{"role": "user", "content": "ok"}]}
    reply = {"artifact_id": "artifact:r7"}
    with ArtifactEndpoint(runtime, ARTIFACT, served, serving_config=dict(policy), session_key="rollout") as endpoint:

        async def direct():
            token = REQUEST_SESSION_KEY.set("outer")
            try:
                assert await endpoint.answer(PATH, body) == (200, reply)
                assert REQUEST_SESSION_KEY.get() == "outer"
            finally:
                REQUEST_SESSION_KEY.reset(token)

        asyncio.run(direct())
        assert answered(endpoint.url, chat) == (200, reply, None)
        assert answered(endpoint.url, {"model": "agent", "top_p": 1}) == (200, reply, None)
    assert body == {"model": "agent", "top_p": -1.0, "temperature": -1.0}
    assert engine.calls == [
        (
            "rollout",
            PATH,
            policy,
            {**request, "model": model if remote else request["model"], "temperature": 0.2, **policy},
        )
        for request in (body, chat, {"model": "agent", "top_p": 1})
    ]
    assert REQUEST_SESSION_KEY.get() is None and runtime.inference_admission_status == IDLE


@pytest.mark.property
def test_identical_prompts_keep_rollout_keys_and_logprob_requests_local_to_each_protocol() -> None:
    runtime = StartedElsewhereRuntime()
    chat = {
        "model": "from-the-agent",
        "messages": [{"role": "user", "content": "ok"}],
        "logprobs": False,
        "top_logprobs": 3,
    }
    messages = {"messages": chat["messages"], "max_tokens": 8}
    field = "message.output_text.logprobs"
    requests: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        (PATH, chat, {"logprobs": True, "return_token_ids": True, "return_prompt_token_ids": True}),
        ("/v1/messages", messages, {"logprobs": True, "return_token_ids": True}),
    ]
    for include in ([], ["reasoning.encrypted_content"], [field], [field, "other"]):
        requests.append(
            (
                "/v1/responses",
                {"input": "ok", "include": include},
                {"include": include if field in include else [*include, field]},
            )
        )
    engine = {"model": "engine-model", "temperature": 0.2}
    no_policy: dict[str, Any] = {}
    with (
        ArtifactEndpoint(runtime, ARTIFACT, SERVED, session_key="rollout-0", log_probs=True) as first,
        ArtifactEndpoint(runtime, None, SERVED, session_key="rollout-1") as second,
    ):
        for path, body, updates in requests:
            for endpoint in (first, second, first):
                assert answered(endpoint.url, body, path) == (200, {"artifact_id": "artifact:r7"}, None)
            enabled = ("rollout-0", path, no_policy, {**body, **engine, **updates})
            assert runtime.engine.calls[-3:] == [enabled, ("rollout-1", path, {}, {**body, **engine}), enabled]
            assert REQUEST_SESSION_KEY.get() is None and runtime.inference_admission_status == IDLE
    assert len(runtime.engine.calls) == 3 * len(requests)


@pytest.mark.integration
def test_rejected_http_calls_release_admission_and_the_same_endpoint_recovers_until_shutdown() -> None:
    runtime = Runtime(any_artifact=True)
    chat = {"messages": [{"role": "user", "content": "ok"}]}
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
        for path, body, status in (
            ("/v1/embeddings", chat, 404),
            (PATH, [1, 2], 400),
            (PATH, {"messages": [{"content": "bad"}]}, 422),
            (PATH, {"messages": [{"content": "?"}]}, 400),
            (PATH, {"messages": [{"content": "not JSON"}]}, 502),
        ):
            actual, failure, header = answered(endpoint.url, body, path)
            assert (actual, header) == (status, None)
            if content := {502: "the engine sent no JSON"}.get(status):
                assert content in failure["error"]["message"]
            assert runtime.inference_admission_status == IDLE
            for route in (PATH, "/v1/messages?beta=true"):
                assert answered(endpoint.url, chat, route) == (
                    200,
                    {"artifact_id": "artifact:r7", "path": route.partition("?")[0]},
                    None,
                )
        runtime.close_admission()
        assert answered(endpoint.url, chat)[0] == 503
        assert runtime.inference_admission_status == {"open": False, "active": 0}
    with ArtifactEndpoint(Runtime(any_artifact=True), ARTIFACT, SERVED) as endpoint:
        status, failure, _ = answered(endpoint.url, chat)
        assert status == 503 and "no handler" in failure["error"]["message"]
    with pytest.raises(ValueError, match="serves only its current artifact"):
        ArtifactEndpoint(Runtime(any_artifact=False), ARTIFACT)
    with pytest.raises(ValueError, match="needs the served model"):
        ArtifactEndpoint(runtime, None)


@pytest.mark.property
@settings(deadline=None, max_examples=30)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["body", "engine answer", "not JSON", "not UTF-8", "connection", "answer"]),
            st.booleans(),
            st.text(),
        ),
        min_size=1,
        max_size=6,
    )
)
@example([("body", False, "assistant tool-call arguments must be valid JSON")])
@example([("engine answer", False, "Tinker returned an unexpected number of sequences")])
def test_only_a_failure_of_the_engine_is_a_server_error(calls) -> None:
    """A body that the handler refuses is the caller's 400, as from the inference service, and is never sent again."""
    errors = {
        "body": lambda text: RequestRefusedError(text),
        "engine answer": lambda text: ValueError(text),
        "not JSON": lambda text: json.JSONDecodeError(text, "<html>", 0),
        "not UTF-8": lambda text: UnicodeDecodeError("utf-8", b"\xc3", 0, 1, text),
        "connection": lambda text: OSError(text),
        "answer": lambda text: dict(REPLY),
    }
    runtime, handler = scripted(*(errors[kind](text) for kind, _, text in calls))
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:

        async def answers():
            return [await endpoint.answer(PATH, {**CHAT, "stream": stream}) for _, stream, _ in calls]

        for (kind, stream, text), (status, body) in zip(calls, asyncio.run(answers()), strict=True):
            assert status == {"body": 400, "answer": 200}.get(kind, 502)
            if kind == "body":
                assert body == {"error": {"message": text}}
            if kind == "answer" and stream:
                asyncio.run(body.close())
    assert len(handler.payloads) == len(calls) and runtime.inference_admission_status == IDLE


FUNCTION = {"type": "function", "function": {"name": "f"}}


class BatchTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        return [[10], [11]]


@pytest.mark.parametrize(
    "tokenizer, defaults, changes, status, reason",
    [
        (FakeTokenizer(), {}, {"messages": [{"role": 1}]}, 400, "role"),
        (FakeTokenizer(), {}, {"tools": "all"}, 400, "tools"),
        (FakeTokenizer(), {}, {"tools": [FUNCTION]}, 502, "tool"),
        (BatchTokenizer(), {}, {}, 502, "batched token"),
        (None, {}, {}, 502, "needs a model_path or a tokenizer"),
        (NoTemplateTokenizer(), {}, {}, 502, "no chat template"),
        (NoTemplateTokenizer(), {}, {"chat_template_kwargs": {"documents": [1]}}, 502, "no chat template"),
        (NoTemplateTokenizer(), {}, {"chat_template_kwargs": {"chat_template": "x", "documents": [1]}}, 400, "text"),
        (SizedTokenizer(), {"stop_token_ids": [100]}, {}, 502, "sampling defaults are not valid"),
        (SizedTokenizer(), {"stop_token_ids": [100]}, {"stop_token_ids": [101]}, 400, "outside the vocabulary"),
        (FakeTokenizer(), {"max_new_tokens": 8}, {"max_tokens": -1}, 400, "max_"),
    ],
    ids=[
        "message",
        "tools",
        "no tool parser",
        "token batch",
        "no tokenizer",
        "no template",
        "no template for documents",
        "documents",
        "default",
        "own value",
        "sampling",
    ],
)
def test_a_deployment_that_cannot_prepare_a_call_is_a_server_error(
    tokenizer, defaults, changes, status, reason
) -> None:
    """An evaluation blames the agent for a 400, so a 400 must come from the body of the call."""
    handler = SGLangInferenceHandler(
        "http://engine.invalid",
        model_path="",
        tokenizer=tokenizer,
        sampling_defaults=defaults,
    )
    body = {**CHAT, "messages": [{"role": "user", "content": "query"}], **changes}
    runtime, _ = scripted()
    runtime.handler = handler
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
        answered_status, answer = asyncio.run(endpoint.answer(PATH, body))
        assert answered_status == status
        # The reason is that of the preparation, so no case passes because the engine cannot be reached.
        assert reason in answer["error"]["message"]


def refused(status: int, **fields: Any) -> UpstreamStatusError:
    return UpstreamStatusError(f"inference provider returned {status}: busy", status=status, **fields)


def rate_limited(status: int = 429, wait_seconds: float | None = None) -> UpstreamStatusError:
    return refused(status, retry_after_seconds=wait_seconds, limit=UpstreamLimit.RATE)


class ScriptedHandler(InferenceHandler):
    """Return or raise one outcome per attempt and repeat the last after the script ends."""

    def __init__(self, *outcomes: Mapping[str, Any] | BaseException, delays: Sequence[float] = (0.0,)) -> None:
        self.outcomes = outcomes
        self.delays = delays
        self.sessions: list[str | None] = []
        self.payloads: list[dict[str, Any]] = []
        self.sent_at: list[float] = []

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.sessions.append(REQUEST_SESSION_KEY.get())
        self.payloads.append(payload)
        self.sent_at.append(time.monotonic())
        index = len(self.payloads) - 1
        await asyncio.sleep(self.delays[min(index, len(self.delays) - 1)])
        outcome = self.outcomes[min(index, len(self.outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return dict(outcome)


def scripted(
    *outcomes: Mapping[str, Any] | BaseException, delays: Sequence[float] = (0.0,), inference_timeout_s: float = 300.0
) -> tuple[Runtime, ScriptedHandler]:
    runtime = Runtime(any_artifact=True, inference_timeout_s=inference_timeout_s)
    runtime.handler = handler = ScriptedHandler(*outcomes, delays=delays)
    return runtime, handler


SHORT_WAIT = 0.002


@pytest.fixture
def short_waits(monkeypatch):
    for name in ("TRANSIENT_FIRST_WAIT_SECONDS", "RATE_LIMIT_FIRST_WAIT_SECONDS"):
        monkeypatch.setattr(artifact_endpoint, name, SHORT_WAIT)


def retryable_failures():
    from http.client import IncompleteRead

    return {
        "rate": rate_limited(),
        "temporary": rate_limited(402, wait_seconds=0.0),
        "older_429": refused(429),
        "older_402": refused(402, retry_after_seconds=0.0),
        "502": refused(502),
        "503": refused(503, retry_after_seconds=0.0),
        "504": refused(504),
        "payload_eof": aiohttp.ClientPayloadError("Error reading content: unexpected EOF"),
        "disconnected": aiohttp.ServerDisconnectedError("server disconnected"),
        "reset": ConnectionResetError("connection reset by peer"),
        "eof": EOFError("Error reading content: unexpected EOF"),
        "incomplete": IncompleteRead(b"partial"),
    }


RATE_EVENTS = {"rate", "temporary", "older_429", "older_402"}


@pytest.mark.property
@settings(deadline=None, max_examples=40)
@given(st.lists(st.sampled_from(tuple(retryable_failures())), max_size=10))
@example(["rate", "temporary"])
@example(["older_429"])
@example(["older_402"])
@example(["rate"] * 5)
@example(["temporary"] * 5)
@example(["rate", "503"] * 3 + ["rate", "rate", "reset"])
@example(["incomplete", "rate", "504", "older_429", "503", "temporary", "reset", "rate"])
def test_mixed_disconnects_and_refusals_spend_independent_retry_budgets(history) -> None:
    # The fifth rate limit or fourth transient failure ends the call, whichever occurs first.
    failures = retryable_failures()
    counts = {"rate": 0, "transient": 0}
    waits = []
    for event in history:
        category = "rate" if event in RATE_EVENTS else "transient"
        counts[category] += 1
        if counts["rate"] == 5 or counts["transient"] == 4:
            break
        # The shortest jitter is half the doubling backoff for that category.
        waits.append(SHORT_WAIT * 2 ** (counts[category] - 1) / 2)

    runtime, handler = scripted(*(failures[event] for event in history), REPLY)
    cooldowns = ProviderCooldowns()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", SHORT_WAIT)
        patch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", SHORT_WAIT)
        with ArtifactEndpoint(runtime, ARTIFACT, cooldowns=cooldowns, session_key="trial") as endpoint:
            status, body, header = answered(endpoint.url, CHAT)
            assert runtime.inference_admission_status == IDLE
    if len(waits) == len(history):
        assert (status, body, header) == (200, REPLY, None)
    else:
        last = history[len(waits)]
        assert str(failures[last]) in body["error"]["message"]
        if last in RATE_EVENTS:
            code = 402 if last in ("temporary", "older_402") else 429
            assert (status, body["error"]["code"], header) == (code, "rate_limit", "0" if code == 402 else None)
        else:
            assert (status, header) == ({"503": 503, "504": 504}.get(last, 502), None)
            assert "4 attempts" in body["error"]["message"]
    assert handler.payloads == [CHAT] * (len(waits) + 1)
    assert handler.sessions == ["trial"] * len(handler.payloads)
    for index, wait in enumerate(waits):
        assert handler.sent_at[index + 1] - handler.sent_at[index] >= wait
    assert (cooldowns.resume_at(handler, "") > 0) == (counts["rate"] > 0)


@pytest.mark.integration
def test_each_transient_error_recovers_exhausts_then_recovers_on_the_same_route(short_waits) -> None:
    for name, error in retryable_failures().items():
        if name in RATE_EVENTS:
            continue
        busy = refused(503, retry_after_seconds=0.1) if name == "503" else error
        runtime, handler = scripted(error, error, REPLY, busy, busy, busy, busy, REPLY)
        with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
            assert answered(endpoint.url, CHAT) == (200, REPLY, None)
            assert handler.payloads == [CHAT] * 3
            status, body, header = answered(endpoint.url, CHAT)
            assert (status, header) == ({"503": 503, "504": 504}.get(name, 502), None)
            assert body["error"].get("retry_after_seconds") == (1 if name == "503" else None)
            assert "4 attempts" in body["error"]["message"] and str(error) in body["error"]["message"]
            assert runtime.inference_admission_status == IDLE and endpoint.cooldowns.resume_at(handler, "") == 0
            assert answered(endpoint.url, CHAT) == (200, REPLY, None)
        assert handler.payloads == [CHAT] * 8
        if name == "503":
            for index in (3, 4, 5):
                assert handler.sent_at[index + 1] - handler.sent_at[index] >= 0.1


@pytest.mark.property
def test_terminal_refusals_keep_their_own_code_and_header_and_the_next_call_succeeds(short_waits) -> None:
    # Status-only 401 and 402 errors from older handlers have a fallback. A bare 403 has none.
    for status, limits in (
        (401, {None: "access_denied", UpstreamLimit.ACCESS: "access_denied"}),
        (402, {None: "payment_required", UpstreamLimit.PAYMENT: "payment_required"}),
        (403, {None: None, UpstreamLimit.ACCESS: "access_denied", UpstreamLimit.PAYMENT: "payment_required"}),
        (429, {UpstreamLimit.PAYMENT: "payment_required"}),
        (500, {None: None, UpstreamLimit.RATE: None}),
    ):
        for limit, code in limits.items():
            # With a wait, an unclassified 402 is a rate limit, exercised by the retry property.
            waits = (None,) if status == 402 and limit is None else (None, 0, 5, 7)
            success = {**REPLY, "error": {"retry_after_seconds": 5}}
            outcomes = [
                reply for wait in waits for reply in (refused(status, limit=limit, retry_after_seconds=wait), success)
            ]
            runtime, handler = scripted(*outcomes)
            with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
                for wait in waits:
                    actual, body, header = answered(endpoint.url, CHAT)
                    assert (
                        actual == status and body["error"]["message"] == f"inference provider returned {status}: busy"
                    )
                    assert body["error"].get("code") == code and body["error"].get("retry_after_seconds") == wait
                    assert header == (str(wait) if wait is not None and status != 500 else None)
                    assert answered(endpoint.url, CHAT) == (200, success, None)
                    assert runtime.inference_admission_status == IDLE
            assert handler.payloads == [CHAT] * len(outcomes)


@pytest.mark.property
@settings(deadline=None, max_examples=30)
@given(st.integers(0, 12), st.booleans())
@example(4, False)
def test_a_call_waits_until_the_engine_holds_its_model_again(refusals, lasting) -> None:
    """An engine refuses the model name while it loads weights. The agent sees that only when the time runs out."""
    outcomes = [refused(421)] * (refusals + 1 if lasting else refusals)
    runtime, handler = scripted(*outcomes, *([] if lasting else [REPLY]))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(artifact_endpoint, "BINDING_FIRST_WAIT_SECONDS", SHORT_WAIT)
        patch.setattr(artifact_endpoint, "BINDING_MAX_WAIT_SECONDS", SHORT_WAIT)
        if lasting:
            patch.setattr(artifact_endpoint, "TRANSIENT_RETRY_SECONDS", 0.05)
        with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
            started = time.monotonic()
            status, body, _ = answered(endpoint.url, CHAT)
            tried = len(handler.payloads)
            # After a lasting refusal, a later call is tried once, until the engine answers again.
            assert answered(endpoint.url, CHAT)[0] == status and len(handler.payloads) == tried + 1
            handler.outcomes = (REPLY,)
            assert answered(endpoint.url, CHAT)[0] == 200 and not endpoint.binding_lost
            assert runtime.inference_admission_status == IDLE
    if lasting:
        assert status == 421 and "busy" in body["error"]["message"] and time.monotonic() - started < 5
        assert tried > 1
    else:
        assert (status, body) == (200, REPLY) and tried == refusals + 1


@pytest.mark.integration
def test_a_processed_or_non_disconnect_failure_never_replays_and_the_caller_retains_its_session(short_waits) -> None:
    import ssl

    from aiohttp.client_reqrep import ConnectionKey

    key = ConnectionKey("api.example", 443, True, True, None, None, None)
    errors = (
        UpstreamStatusError(
            "inference provider returned a body that is not JSON", status=502, is_unusable_answer=True
        ),
        aiohttp.ClientConnectorCertificateError(key, ssl.SSLCertVerificationError("bad cert")),
        aiohttp.ClientConnectorDNSError(key, OSError("dns failed")),
        aiohttp.ServerTimeoutError("server timed out"),
        TimeoutError("the provider took too long"),
    )
    runtime, handler = scripted(*(outcome for error in errors for outcome in (error, error, REPLY)))
    with ArtifactEndpoint(runtime, ARTIFACT, session_key="trial") as endpoint:

        async def recover():
            for error in errors:
                status, body, wait = await asyncio.to_thread(answered, endpoint.url, CHAT)
                assert (status, wait) == (502, None) and str(error) in body["error"]["message"]
                assert "code" not in body["error"] and "retry_after_seconds" not in body["error"]
                token = REQUEST_SESSION_KEY.set("outer")
                try:
                    failed, detail = await endpoint.answer(PATH, dict(CHAT))
                    assert failed == 502 and str(error) in detail["error"]["message"]
                    assert REQUEST_SESSION_KEY.get() == "outer"
                finally:
                    REQUEST_SESSION_KEY.reset(token)
                assert await endpoint.answer(PATH, dict(CHAT)) == (200, REPLY)
                assert REQUEST_SESSION_KEY.get() is None
                assert runtime.inference_admission_status == IDLE

        asyncio.run(recover())
    assert handler.sessions == ["trial"] * (3 * len(errors))


@pytest.mark.property
def test_retry_deadlines_keep_the_refusal_and_never_start_a_doomed_attempt(short_waits) -> None:
    runtime, handler = scripted(refused(503, retry_after_seconds=0.25), REPLY)
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
        assert answered(endpoint.url, CHAT) == (200, REPLY, None)
    assert len(handler.sent_at) == 2 and handler.sent_at[1] - handler.sent_at[0] >= 0.25

    # Cross the provider wait with both budgets and the runtime timeout.
    for wait, timeout in ((2, 0.5), (30, 20), (61, 300), (120, 300)):
        for failure in (refused(503, retry_after_seconds=wait), rate_limited(wait_seconds=wait)):
            runtime, handler = scripted(failure, REPLY, inference_timeout_s=timeout)
            with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
                started = time.monotonic()
                status, body, retry_after = answered(endpoint.url, CHAT)
                assert time.monotonic() - started < 5
            assert (status, body["error"]["retry_after_seconds"]) == (failure.status, wait)
            assert body["error"]["message"] == str(failure)
            assert retry_after == (str(wait) if status == 429 else None)
            assert body["error"].get("code") == ("rate_limit" if status == 429 else None)
            assert handler.payloads == [CHAT] and runtime.inference_admission_status == IDLE

    # No room for the minimum transient retry window, even if the wait itself fits.
    for status in (502, 503, 504):
        runtime, handler = scripted(refused(status, retry_after_seconds=0.1), REPLY, inference_timeout_s=0.5)
        with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
            actual, body, header = answered(endpoint.url, CHAT)
            assert (actual, header, body["error"]["retry_after_seconds"]) == (status, None, 1)
            assert str(status) in body["error"]["message"] and handler.payloads == [CHAT]
            assert runtime.inference_admission_status == IDLE


@pytest.mark.integration
def test_first_attempt_uses_the_handlers_timeout_but_a_stalled_retry_inherits_the_remaining_time(
    short_waits, monkeypatch
) -> None:
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_MIN_RETRY_WINDOW_SECONDS", 0.2)
    runtime, first = scripted(REPLY, delays=(0.3,), inference_timeout_s=0.1)
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
        assert answered(endpoint.url, CHAT) == (200, REPLY, None)
        assert first.payloads == [CHAT] and runtime.inference_admission_status == IDLE

    for failure, status in ((refused(503, retry_after_seconds=0.05), 503), (rate_limited(wait_seconds=0.0), 502)):
        runtime, handler = scripted(failure, REPLY, delays=(0.0, 30.0, 0.0), inference_timeout_s=1.5)
        with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
            started = time.monotonic()
            actual, body, wait = answered(endpoint.url, CHAT)
            assert (actual, wait) == (status, None) and time.monotonic() - started < 5
            if status == 503:
                assert body["error"] == {"message": str(failure), "retry_after_seconds": 0}
            assert handler.payloads == [CHAT, CHAT] and runtime.inference_admission_status == IDLE
            assert answered(endpoint.url, CHAT) == (200, REPLY, None)


@pytest.mark.property
def test_only_refusal_statuses_consult_the_error_code() -> None:
    fallback = {401: UpstreamLimit.ACCESS, 402: UpstreamLimit.PAYMENT, 403: None, 429: UpstreamLimit.RATE}
    limits = {
        "rate_limit": UpstreamLimit.RATE,
        "payment_required": UpstreamLimit.PAYMENT,
        "access_denied": UpstreamLimit.ACCESS,
    }
    assert set(limits.values()) == set(UpstreamLimit)
    for status in range(100, 600):
        for code, limit in limits.items():
            expected = limit if status in fallback else None
            assert refusal_limit(status, {"error": {"code": code}}) is expected, (status, code)
        for body in (
            None,
            {"error": "bad"},
            {"error": {"message": "Forbidden"}},
            {"error": {"code": 402}},
            {"error": {"code": "unknown"}},
        ):
            assert refusal_limit(status, body) is fallback.get(status), (status, body)


@pytest.mark.integration
def test_closing_an_http_endpoint_interrupts_both_backoffs_and_preserves_the_provider_error(monkeypatch) -> None:
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", 30.0)
    runtime, handler = scripted(refused(502), REPLY, inference_timeout_s=0.5)
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
        assert answered(endpoint.url, CHAT)[0] == 502 and handler.payloads == [CHAT]

    def interrupt(failure):
        runtime, handler = scripted(failure, REPLY)
        with ThreadPoolExecutor(1) as pool:
            with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
                pending = pool.submit(answered, endpoint.url, CHAT)
                wait_until(lambda: handler.payloads == [CHAT] and runtime.inference_admission_status == IDLE)
                assert not pending.done()
                closed_at = time.monotonic()
            status, body, header = pending.result(5)
        assert status == failure.status and body["error"]["message"] == str(failure)
        if status == 429:
            assert body["error"]["code"] == "rate_limit" and header is not None
            assert 25 <= int(header) <= 30 and body["error"]["retry_after_seconds"] == int(header)
        else:
            assert header is None and "retry_after_seconds" not in body["error"]
        assert time.monotonic() - closed_at < 5 and handler.payloads == [CHAT]
        assert runtime.inference_admission_status == IDLE

    interrupt(refused(504))
    interrupt(rate_limited(wait_seconds=30.0))


class GatedRuntime(Runtime):
    """Block a chosen admission until the rollout ends or the test lets the handler run."""

    def __init__(self, block_on: int | None, *, timeout: float = 300.0) -> None:
        super().__init__(any_artifact=True, inference_timeout_s=timeout)
        self.block_on = block_on
        self.admissions = 0
        self.waiting, self.admitted = asyncio.Event(), asyncio.Event()

    async def acquire_inference(self):
        self.admissions += 1
        if self.admissions == self.block_on:
            self.waiting.set()
            await self.admitted.wait()
        return await super().acquire_inference()


@pytest.mark.property
def test_ending_a_rollout_at_each_wait_boundary_releases_admission_before_the_next_rollout(short_waits) -> None:
    closed = (503, {"error": {"message": CLOSED_ERROR}})

    async def end_at(phase, cancel):
        runtime = GatedRuntime({"admission": 1, "retry admission": 2}.get(phase))
        sent = phase in ("retry admission", "backoff")
        failure = rate_limited(wait_seconds=30 if phase == "backoff" else None)
        runtime.handler = handler = ScriptedHandler(failure if sent else REPLY, REPLY)
        endpoint = ArtifactEndpoint(runtime, ARTIFACT, session_key="old")
        if phase == "before":
            endpoint.closed.set()
            assert await endpoint.answer(PATH, dict(CHAT)) == closed
        else:
            if phase == "route":
                endpoint.cooldowns.hold(handler, "", time.monotonic() + 30)
            task = asyncio.create_task(endpoint.answer(PATH, dict(CHAT)))
            if runtime.block_on:
                await runtime.waiting.wait()
            elif phase == "backoff":
                while endpoint.cooldowns.resume_at(handler, "") == 0:
                    await asyncio.sleep(0)
            else:
                await asyncio.sleep(0)  # Let the held task reach its first suspension.
            assert not task.done() and runtime.inference_admission_status == IDLE
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                endpoint.closed.set()
                runtime.admitted.set()
                status, body = await task
                assert isinstance(body, Mapping)
                if sent:
                    assert status == 429 and body["error"]["message"] == str(failure)
                else:
                    assert (status, body) == closed
        assert handler.payloads == ([CHAT] if sent else [])
        assert runtime.inference_admission_status == IDLE
        runtime.admitted.set()
        fresh = ArtifactEndpoint(runtime, ARTIFACT, session_key="new")
        assert await fresh.answer(PATH, dict(CHAT)) == (200, REPLY)
        assert handler.sessions == (["old", "new"] if sent else ["new"])
        assert runtime.inference_admission_status == IDLE

    async def run():
        async with asyncio.timeout(WAIT_SECONDS):
            await end_at("before", False)
            for phase in ("route", "admission", "retry admission", "backoff"):
                for cancel in (False, True):
                    await end_at(phase, cancel)

    asyncio.run(run())


@pytest.mark.property
def test_late_admission_cannot_restart_a_retry_after_either_deadline(short_waits, monkeypatch) -> None:
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_MIN_RETRY_WINDOW_SECONDS", 0.0)

    from types import SimpleNamespace

    async def expire(failure, timeout):
        offset = 0.0
        monkeypatch.setattr(artifact_endpoint, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + offset))
        runtime = GatedRuntime(2, timeout=timeout)
        runtime.handler = handler = ScriptedHandler(failure, REPLY)
        endpoint = ArtifactEndpoint(runtime, ARTIFACT)
        task = asyncio.create_task(endpoint.answer(PATH, dict(CHAT)))
        await asyncio.wait_for(runtime.waiting.wait(), timeout=WAIT_SECONDS)
        offset = 45.0
        runtime.admitted.set()
        status, body = await asyncio.wait_for(task, timeout=WAIT_SECONDS)
        assert isinstance(body, Mapping)
        assert status == failure.status and body["error"]["message"] == str(failure)
        assert body["error"].get("code") == ("rate_limit" if status == 429 else None)
        assert handler.payloads == [CHAT] and runtime.inference_admission_status == IDLE
        assert await endpoint.answer(PATH, dict(CHAT)) == (200, REPLY)
        assert runtime.admissions == 3 and runtime.inference_admission_status == IDLE

    for start_by, timeout in ((30, 300.0), (60, 30)):
        monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_SECONDS", start_by)
        monkeypatch.setattr(artifact_endpoint, "TRANSIENT_RETRY_SECONDS", start_by)
        for failure in (rate_limited(), refused(503)):
            asyncio.run(expire(failure, timeout))


@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(
    st.lists(st.text("abc", min_size=1, max_size=4), min_size=2, max_size=5, unique=True),
    st.none() | st.integers(120, 900),
)
@example(["a", "b"], 600)
@example(["a", "b"], None)
def test_cooldowns_follow_the_addressed_model_across_artifacts_but_never_cross_handlers(models, provider_wait) -> None:
    cooldowns = ProviderCooldowns()
    runtime, handler = scripted(rate_limited(wait_seconds=provider_wait), REPLY, inference_timeout_s=5.0)
    other_owner, other_handler = scripted(REPLY)
    other_artifact = Artifact(SnapshotRef(revision="storage:other", parent_revision=None), None, artifact_id="r8")
    pending, *free = [{**CHAT, "model": model} for model in models]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 30.0)
        patch.setattr(artifact_endpoint, "RATE_LIMIT_TRIES", 1)
        with (
            ArtifactEndpoint(runtime, ARTIFACT, cooldowns=cooldowns) as first,
            ArtifactEndpoint(runtime, other_artifact, cooldowns=cooldowns) as peer,
            ArtifactEndpoint(other_owner, ARTIFACT, cooldowns=cooldowns) as other,
        ):
            status, body, header = answered(first.url, pending)
            assert (status, body["error"]["code"], header) == (
                429,
                "rate_limit",
                str(provider_wait) if provider_wait else None,
            )
            for request in free:
                assert answered(peer.url, request) == (200, REPLY, None)
                assert answered(other.url, pending) == (200, REPLY, None)
                status, body, header = answered(peer.url, pending)
                assert (status, body["error"]["code"]) == (429, "rate_limit")
                assert header is not None and int(header) == body["error"]["retry_after_seconds"]
                assert (
                    10 <= int(header) <= 30
                    if provider_wait is None
                    else provider_wait - 10 <= int(header) <= provider_wait
                )
    assert handler.payloads == [pending, *free] and other_handler.payloads == [pending] * len(free)
    assert runtime.inference_admission_status == other_owner.inference_admission_status == IDLE


@pytest.mark.integration
def test_all_waiting_rollouts_respect_an_extension_and_then_send_exactly_once() -> None:
    cooldowns = ProviderCooldowns()
    runtime, handler = scripted(rate_limited(wait_seconds=0.3), REPLY)
    with (
        ArtifactEndpoint(runtime, ARTIFACT, cooldowns=cooldowns, session_key="first") as first,
        ArtifactEndpoint(runtime, ARTIFACT, cooldowns=cooldowns, session_key="peer") as peer,
        ThreadPoolExecutor(3) as pool,
    ):
        refused_first = pool.submit(answered, first.url, CHAT)
        wait_until(lambda: cooldowns.resume_at(handler, "") > 0)
        peers = [pool.submit(answered, peer.url, {**CHAT, "seed": seed}) for seed in range(2)]
        until = cooldowns.resume_at(handler, "") + 0.15
        cooldowns.hold(handler, "", until)
        assert runtime.inference_admission_status == IDLE
        for future in (refused_first, *peers):
            assert future.result(5) == (200, REPLY, None)
    assert len(handler.sent_at) == 4 and min(handler.sent_at[1:]) >= until >= handler.sent_at[0] + 0.3
    assert handler.sessions.count("first") == handler.sessions.count("peer") == 2
    assert sorted(payload.get("seed", -1) for payload in handler.payloads) == [-1, -1, 0, 1]
    assert runtime.inference_admission_status == IDLE


@pytest.mark.property
@given(st.lists(st.tuples(st.sampled_from(["a", "b", "c"]), st.integers(60, 900)), min_size=1, max_size=25))
@example([("a", 600), ("a", 120), ("b", 60)])
def test_route_holds_never_shorten_and_retired_handlers_release_every_model(holds) -> None:
    cooldowns = ProviderCooldowns()
    handler, healthy = ScriptedHandler(REPLY), ScriptedHandler(REPLY)
    retired = weakref.ref(handler)
    now = time.monotonic()
    expected: dict[str, float] = {}
    for model, seconds in holds:
        cooldowns.hold(handler, model, now + seconds)
        expected[model] = max(expected.get(model, 0), now + seconds)
        for route in ("a", "b", "c"):
            assert cooldowns.resume_at(handler, route) == expected.get(route, 0)
            assert cooldowns.resume_at(healthy, route) == 0
    del handler
    assert retired() is None
    for route in expected:
        assert cooldowns.resume_at(ScriptedHandler(REPLY), route) == 0
    cooldowns.hold(healthy, "expired", now - 1)
    cooldowns.hold(healthy, "b", now + 600)
    assert set(cooldowns.until) == {(id(healthy), "b")}
    assert cooldowns.resume_at(healthy, "b") == now + 600


def chunk(delta, *, finish=None, **fields):
    choice = {"index": 0, "delta": delta, "finish_reason": finish, **fields}
    return {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]}


def sse(*events):
    return [f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode() for event in events] + [b"data: [DONE]\n\n"]


TOOL = {"id": "call-1", "type": "function", "function": {"name": "add", "arguments": "{}"}}
ENGINE_STREAM = sse(
    chunk({"role": "assistant", "reasoning": "add "}),
    chunk({"reasoning": "them"}),
    chunk({"tool_calls": [{"index": 0, **TOOL}]}, finish="tool_calls"),
)


class StreamingHandler(InferenceHandler):
    """An error in the script fails opening the stream. An error in a chunk fails reading it."""

    def __init__(self, *scripts: Sequence[bytes | Exception] | Exception) -> None:
        self.scripts = scripts
        self.payloads: list[dict[str, Any]] = []
        self.closed: list[int] = []

    async def inference(self, artifact, path, payload):
        raise AssertionError("expected an upstream stream")

    async def inference_stream(self, artifact, path, payload):
        index = len(self.payloads)
        self.payloads.append(payload)
        script = self.scripts[index]
        if isinstance(script, Exception):
            raise script

        async def chunks():
            for item in script:
                if isinstance(item, Exception):
                    raise item
                yield item

        async def close():
            self.closed.append(index)

        return InferenceStream(status=200, headers={"Content-Type": "text/event-stream"}, chunks=chunks(), close=close)


@contextmanager
def captured(runtime, *, log_probs=False):
    with ArtifactEndpoint(runtime, ARTIFACT, log_probs=log_probs) as endpoint:
        proxy = CaptureProxy(endpoint.url, "s", is_unrecorded=True)
        proxy.start()
        try:
            yield proxy
        finally:
            proxy.stop()
    assert runtime.inference_admission_status == IDLE


def streamed(proxy):
    request = urllib.request.Request(
        f"http://127.0.0.1:{proxy.port}{PATH}",
        data=json.dumps({**CHAT, "stream": True}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {proxy.api_key}"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read()


@pytest.mark.integration
def test_capture_records_one_failure_then_one_synthesized_stream_even_with_provider_retries(short_waits) -> None:
    runtime, handler = scripted(OSError("the host is unreachable"), rate_limited(), REPLY)
    with captured(runtime) as proxy:
        status, body, header = answered(f"http://127.0.0.1:{proxy.port}", CHAT, api_key=proxy.api_key)
        assert (status, header) == (502, None) and "the host is unreachable" in body["error"]["message"]
        stream = streamed(proxy)
        assert stream.count(b'"content": "five"') == 1 and stream.count(b"[DONE]") == 1
        assert [(turn["status"], turn["response"]) for turn in proxy.drain()] == [(502, body), (200, REPLY)]
        assert proxy.drain() == []
    assert handler.payloads == [CHAT, {**CHAT, "stream": True}, {**CHAT, "stream": True}]


@pytest.mark.integration
def test_engine_stream_retries_before_the_first_byte_and_capture_folds_only_the_successful_attempt(
    short_waits,
) -> None:
    runtime = Runtime(any_artifact=True)
    runtime.handler = handler = StreamingHandler(
        rate_limited(),
        ENGINE_STREAM,
        [retryable_failures()["payload_eof"]],
        ENGINE_STREAM,
        rate_limited(),
        [retryable_failures()["reset"]],
        ENGINE_STREAM,
    )
    with captured(runtime) as proxy:
        for tries, closed in ((2, [1]), (4, [1, 2, 3]), (7, [1, 2, 3, 5, 6])):
            assert streamed(proxy) == b"".join(ENGINE_STREAM)
            (turn,) = proxy.drain()
            assert turn["status"] == 200
            (choice,) = turn["response"]["choices"]
            assert choice["finish_reason"] == "tool_calls"
            assert choice["message"] == {
                "role": "assistant",
                "content": "",
                "reasoning": "add them",
                "tool_calls": [TOOL],
            }
            assert handler.closed == closed and handler.payloads == [{**CHAT, "stream": True}] * tries
            assert runtime.inference_admission_status == IDLE


@pytest.mark.integration
def test_disconnect_after_any_delivered_frame_truncates_the_http_body_without_replay(short_waits) -> None:
    from http.client import IncompleteRead

    runtime = Runtime(any_artifact=True)
    cuts = [ENGINE_STREAM[:size] for size in range(1, len(ENGINE_STREAM))]
    runtime.handler = handler = StreamingHandler(
        *([*cut, retryable_failures()["payload_eof"]] for cut in cuts), ENGINE_STREAM
    )
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
        request = urllib.request.Request(endpoint.url + PATH, data=json.dumps({**CHAT, "stream": True}).encode())
        for index, cut in enumerate(cuts):
            with urllib.request.urlopen(request, timeout=5) as response, pytest.raises(IncompleteRead) as disconnected:
                response.read()
            assert disconnected.value.partial == b"".join(cut)
            assert handler.closed == list(range(index + 1)) and runtime.inference_admission_status == IDLE
        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.read() == b"".join(ENGINE_STREAM)
    assert handler.closed == list(range(len(cuts) + 1)) and runtime.inference_admission_status == IDLE


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(
    st.lists(
        st.tuples(st.text("abé🚀", min_size=1, max_size=5), st.integers(1, 500), st.integers(1, 8)),
        min_size=1,
        max_size=10,
    ),
    st.lists(st.integers(1, 500), min_size=1, max_size=6),
    st.integers(1, 500),
)
@example([("fi", 11, 2), ("ve", 12, 2)], [1, 2], 40)
def test_proxy_preserves_every_sampled_token_and_probability_across_arbitrary_wire_splits(
    samples, prompt, size
) -> None:
    entries = [{"token": text, "logprob": -score / 4} for text, _, score in samples]
    events = []
    for index, (text, token, _) in enumerate(samples):
        delta = {"content": text} if index else {"role": "assistant", "content": text}
        events.append(chunk(delta, token_ids=[token], logprobs={"content": [entries[index]]}))
    events[0]["prompt_token_ids"] = prompt
    wire = b"".join(sse(*events))
    runtime = Runtime(any_artifact=True)
    runtime.handler = handler = StreamingHandler([wire[i : i + size] for i in range(0, len(wire), size)])
    with captured(runtime, log_probs=True) as proxy:
        assert streamed(proxy) == wire
        (turn,) = proxy.drain()
        assert turn["status"] == 200
        response = turn["response"]
    assert handler.closed == [0]
    assert handler.payloads == [
        {**CHAT, "stream": True, "logprobs": True, "return_token_ids": True, "return_prompt_token_ids": True}
    ]
    assert response["prompt_token_ids"] == prompt
    (choice,) = response["choices"]
    assert choice["token_ids"] == [token for _, token, _ in samples]
    assert choice["logprobs"]["content"] == entries
    assert choice["message"]["content"] == "".join(text for text, _, _ in samples)


class WholeTokenIdsHandler(InferenceHandler):
    """Gives token IDs as SGLang's OpenAI server does: only in a whole answer. A stream that asks for them gets 400."""

    native_apis = frozenset({"openai"})

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.streams: list[bool] = []

    async def inference(self, artifact, path, payload):
        assert payload["return_token_ids"] and payload["logprobs"] and "stream_options" not in payload
        self.streams.append(payload.get("stream") is True)
        return self.answer

    async def inference_stream(self, artifact, path, payload):
        self.streams.append(True)
        raise UpstreamStatusError(
            'inference provider returned 400: {"message":"return_token_ids is not supported with streaming on '
            '/v1/chat/completions. Please set stream=false when using return_token_ids=true."}',
            status=400,
        )


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(
    st.text("abé🚀 ", min_size=1, max_size=12),
    st.lists(st.integers(1, 500), min_size=1, max_size=6),
    st.lists(st.integers(1, 500), min_size=1, max_size=6),
    st.lists(st.sampled_from([PATH, "/v1/messages"]), min_size=1, max_size=4),
)
@example("five", [1, 2], [3], [PATH, "/v1/messages", PATH])
def test_an_engine_that_refuses_to_stream_token_ids_still_answers_a_streaming_agent(text, prompt, sampled, paths):
    """The agent gets a whole stream with every token ID, and the engine refuses one call of the rollout at most."""
    logprobs = {"content": [{"token": str(token), "logprob": -0.5} for token in sampled]}
    choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
    answer = {
        "id": "c1",
        "model": "m",
        "choices": [{**choice, "token_ids": sampled, "logprobs": logprobs}],
        "prompt_token_ids": prompt,
        "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(sampled)},
    }
    runtime = Runtime(any_artifact=True)
    runtime.handler = handler = WholeTokenIdsHandler(answer)
    with ArtifactEndpoint(runtime, ARTIFACT, log_probs=True) as endpoint:
        for path in paths:
            body = {**CHAT, "stream": True, "max_tokens": 9, **({"stream_options": {}} if path == PATH else {})}
            request = urllib.request.Request(endpoint.url + path, data=json.dumps(body).encode())
            with urllib.request.urlopen(request, timeout=10) as response:
                assert response.headers["Content-Type"] == "text/event-stream"
                folded = SSEAccumulator()
                folded.feed(response.read())
                folded.finish()
            reply = folded.completion
            assert reply["prompt_token_ids"] == prompt
            if path == PATH:
                assert reply["choices"] == answer["choices"]
            else:
                assert (reply["token_ids"], reply["logprobs"]) == (sampled, logprobs)
                assert [block["text"] for block in reply["content"]] == [text]
    assert handler.streams == [True] + [False] * len(paths)
    assert runtime.inference_admission_status == IDLE


@pytest.mark.integration
def test_invalid_lengths_are_rejected_before_provider_dispatch_and_leave_the_listener_usable() -> None:
    import socket
    from urllib.parse import urlsplit

    runtime, handler = scripted(REPLY)
    with ArtifactEndpoint(runtime, ARTIFACT) as endpoint:
        parsed = urlsplit(endpoint.url)
        for index, headers in enumerate(
            (b"Content-Length: abc\r\n", b"Content-Length: -1\r\n", b"Content-Length: 2\r\nContent-Length: 2\r\n")
        ):
            with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 0), timeout=2.0) as sock:
                sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + headers + b"\r\n{}")
                with sock.makefile("rb") as incoming:
                    response = incoming.read()
            status, body = response.split(b"\r\n\r\n", 1)
            assert b" 400 " in status.splitlines()[0] and b"Content-Length" in body
            assert handler.payloads == [CHAT] * index and runtime.inference_admission_status == IDLE
            assert answered(endpoint.url, CHAT) == (200, REPLY, None)
    assert handler.payloads == [CHAT] * 3 and runtime.inference_admission_status == IDLE
