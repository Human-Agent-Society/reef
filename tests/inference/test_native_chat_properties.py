"""Generated chat contracts across both native engines and both provider request shapes."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace

import jinja2
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tokenizers import AddedToken, Tokenizer, models

from reef.core.chat_requests import LATER_SYSTEM_MESSAGE, chat_messages
from reef.core.errors import inference_aborted
from reef.core.prompt_encoding import pipeline_encoder
from reef.core.trajectory.atif import prompt_of, recorded_payloads
from reef.core.trajectory.rendering import normalize_messages_for_template, render_trajectory
from reef.inference.anthropic import anthropic_request, anthropic_response
from reef.inference.chat import CapturedGeneration, TokenNativeChatHandler
from reef.inference.chat_streaming import _AnthropicEventWriter, _OpenAIChunkWriter, stored_stream_events
from reef.inference.dialects import MessagesCall
from reef.inference.engines.sglang.chat import NativeStreamCapture, SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMGenerateClient, VLLMInferenceHandler, VLLMStreamCapture
from reef.inference.http import HttpInferenceHandler
from reef.inference.types import EngineAnswerError, InferenceArtifact, InferenceStream, RequestRefusedError
from reef.protocol.samples import TrajectorySample
from reef.samples.student_call import student_call
from tests.support.chat_templates import CharTemplate
from tests.support.tokenizers import FakeTokenizer, TemplateTokenizer

pytestmark = pytest.mark.property

TEXT = st.text(max_size=20)
NAME = st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12)
CLIENT = st.sampled_from([SGLangGenerateClient, VLLMGenerateClient])
CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"
USER = {"role": "user", "content": "query"}
BODY = {"model": "m", "messages": [USER], "max_tokens": 64}
FINISH = st.sampled_from(["stop", "length", "abort"])


def handler(client, tokenizer):
    return TokenNativeChatHandler("http://engine.invalid", client=client(), model_path="m", tokenizer=tokenizer)


# Fixes: 9c34c2691, 100c902ee, 0abae5c6c
@given(
    st.lists(st.tuples(st.sampled_from(["developer", "system"]), TEXT), max_size=5),
    st.lists(TEXT, min_size=1, max_size=5),
    TEXT,
)
@example([], ["A", "B"], "")
def test_serve_convert_and_retrain_keep_part_boundaries_after_later_instructions(instructions, parts, later):
    """Serving, conversion and training see the same original list of text parts."""
    messages = [{"role": role, "content": text} for role, text in instructions]
    messages.append({"role": "user", "content": [{"type": "text", "text": part} for part in parts]})
    original = deepcopy(messages)
    expected = [{"role": "user", "content": "\n".join(parts)}]
    if instructions:
        expected.insert(0, {"role": "system", "content": "\n\n".join(text for _, text in instructions)})
    rendered = TokenNativeChatHandler._template_messages(messages)
    assert rendered == expected
    assert normalize_messages_for_template(messages) == rendered
    assert TokenNativeChatHandler._template_messages(rendered) == rendered
    converted = [{**m, "role": "system"} for m in messages[:-1]] + [messages[-1], {"role": "system", "content": later}]
    assert chat_messages(converted) == [*expected, {"role": "user", "content": f"{LATER_SYSTEM_MESSAGE}\n{later}"}]
    converted_request = chat_messages(converted)
    assert normalize_messages_for_template(converted_request) == converted_request
    assert TokenNativeChatHandler._template_messages(converted_request) == converted_request
    assert messages == original


# Fixes: 100c902ee, 9c34c2691
@given(st.lists(TEXT, min_size=1, max_size=5), st.lists(NAME, min_size=1, max_size=4))
@example(["", "A", "\n", "B"], ["pa", "th"])
@example(["A", "B"], ["lo", "ok"])
def test_copied_context_and_generated_answers_replay_distinct_part_boundaries_on_the_next_turn(parts, fragments):
    """Training and distillation distinguish a copied assistant prompt from a generated reply."""
    content = [{"type": "text", "text": part} for part in parts]
    reply = [{"type": "text", "text": part} for part in fragments]
    steps = [
        {"source": "system", "message": "rules"},
        {"source": "developer", "message": content},
        {"source": "user", "message": content},
        {
            "source": "agent",
            "is_copied_context": True,
            "message": content,
            "tool_calls": [{"tool_call_id": "c", "function_name": "read", "arguments": {}}],
            "observation": {"results": [{"source_call_id": "c", "content": content}]},
        },
        {"source": "agent", "message": reply},
    ]
    sample = TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {}, "steps": steps})
    (exchange,) = recorded_payloads(sample)
    assert exchange["response"]["choices"][0]["message"]["content"] == reply
    served = TokenNativeChatHandler._template_messages(exchange["messages"])
    joined = "\n".join(parts)
    assert [message["content"] for message in served] == ["rules\n\n" + joined, joined, joined, joined]
    student = student_call(sample)
    assert student.messages == served
    assert student.reply == student.reply_message["content"] == "".join(fragments)
    template = CharTemplate()
    (trained,) = render_trajectory(template, sample.trajectory)
    assert trained.tokens == template.render([*served, student.reply_message], None, prompt=False)
    assert trained.loss_mask == [1] * len(student.reply)

    # Generated replies are one string when reintroduced as history, even across identical user turns.
    steps = [
        {"source": "user", "message": "start"},
        {"source": "agent", "message": reply},
        {"source": "user", "message": content},
        {"source": "agent", "message": reply},
    ]
    sample = TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {}, "steps": steps})
    (exchange,) = recorded_payloads(sample)
    assert exchange["response"]["choices"][0]["message"]["content"] == reply
    assert prompt_of(sample) == (joined if joined.strip() else "start")
    student = student_call(sample)
    assert TokenNativeChatHandler._template_messages(exchange["messages"]) == student.messages
    assert [message["content"] for message in student.messages] == ["start", "".join(fragments), joined]
    assert student.reply == student.reply_message["content"] == "".join(fragments)
    assert student.messages[1]["content"] == student.reply


# Fixes: 9edb16793, 446907774, 9a01d1faf, 21f46f483
@given(CLIENT, st.lists(st.sampled_from(["enabled", "disabled", "between_tools"]), min_size=1, max_size=8), NAME)
@example(SGLangGenerateClient, ["enabled", "disabled", "enabled"], "reply")
def test_reasoning_mode_and_prompt_ids_belong_to_each_render_even_when_a_mode_returns(client, modes, answer):
    """A previous turn's thinking mode cannot move the next turn's untagged answer into reasoning."""
    tokenizer = TemplateTokenizer({True: "<assistant><think>\n", False: "<assistant><think>\n</think>\n"})
    engine = handler(client, tokenizer)
    for mode in [*modes, "disabled", "enabled", modes[0]]:
        payload = {**BODY, "thinking": {"type": mode}}
        call = engine._chat_call(MESSAGES, payload)
        converted = MessagesCall(engine, payload, model_name=None).extensions()
        opened = mode == "enabled"
        assert tokenizer.decode(call.prompt_ids) == tokenizer.prompts[opened]
        assert (converted.get("reasoning_effort") == "none") is (not opened)
        generation = CapturedGeneration([1], None, "length", answer, {})
        response = engine._response_from_capture(call, generation, None)
        message = response["choices"][0]["message"]
        assert message.get("reasoning_content", "") == (answer if opened else "")
        assert message["content"] == ("" if opened else answer)


# Fixes: fa5d788e2, a961328e1, 4e17d0cc4
@given(CLIENT, NAME, st.integers(1, 1000), st.booleans())
def test_template_failures_keep_their_cause_and_allow_a_repaired_template_to_render(client, reason, line, broken):
    """Preserve the reason and classify only an input refusal as a caller error."""

    class Template(FakeTokenizer):
        repaired = False

        def apply_chat_template(self, messages, **kwargs):
            if self.repaired:
                return super().apply_chat_template(messages, **kwargs)
            if broken:
                raise jinja2.TemplateSyntaxError(reason, line)
            raise jinja2.TemplateError(reason)

    template = Template()
    engine = handler(client, template)
    with pytest.raises(jinja2.TemplateSyntaxError if broken else RequestRefusedError) as caught:
        engine._chat_call(CHAT, BODY)
    assert reason in str(caught.value)
    if broken:
        assert caught.value.lineno == line
    template.repaired = True
    assert engine._chat_call(CHAT, BODY).prompt_ids == [10, 11]


# Fixes: aa8500d45
@given(CLIENT, NAME, st.booleans(), st.booleans())
def test_refusing_forced_tools_leaves_the_next_ordinary_request_and_its_template_untouched(
    client, name, native, named
):
    """Neither parser may silently treat required or named tool choices as automatic selection."""
    tokenizer = FakeTokenizer()
    if native:
        tool = {"name": name, "input_schema": {"type": "object"}}
        choice = {"type": "tool", "name": name} if named else {"type": "any"}
    else:
        tool = {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
        choice = {"type": "function", "function": {"name": name}} if named else "required"
    engine = handler(client, tokenizer)
    with pytest.raises(RequestRefusedError, match="tool_choice"):
        engine._chat_call(MESSAGES if native else CHAT, {**BODY, "tools": [tool], "tool_choice": choice})
    assert tokenizer.rendered_messages is None
    assert engine._chat_call(MESSAGES if native else CHAT, BODY).prompt_ids == [10, 11]
    assert tokenizer.rendered_messages[0] == [USER] and not tokenizer.rendered_messages[1].get("tools")


# Fixes: 3945856a0
@given(st.dictionaries(TEXT, st.sampled_from(["string", "integer", "boolean"]), max_size=6), st.booleans())
def test_both_engines_send_the_same_schema_on_either_transport_and_do_not_mutate_the_request(fields, stream):
    """Nested schema, field names and constraints survive both Messages conversion paths."""
    props = {name: {"type": kind} for name, kind in fields.items()}
    schema = {"type": "object", "properties": props, "required": list(fields), "additionalProperties": False}
    payload = {**BODY, "output_config": {"format": {"type": "json_schema", "schema": deepcopy(schema)}}}
    converted = MessagesCall(handler(SGLangGenerateClient, FakeTokenizer()), payload, model_name=None).extensions()
    for request in (anthropic_request(payload), converted):
        for client in (SGLangGenerateClient(), VLLMGenerateClient()):
            params = client.sampling_params(request, {})
            original = deepcopy(request)
            sent = client.payload(request, [1], params, stream=stream)["sampling_params"]
            other = client.payload(request, [1], params, stream=not stream)["sampling_params"]
            assert sent == other and request == original
            if isinstance(client, SGLangGenerateClient):
                assert json.loads(sent["json_schema"]) == schema
            else:
                assert sent["structured_outputs"]["json"] == schema
            malformed = {"type": "json_schema", "json_schema": {"schema": list(fields)}}
            with pytest.raises(ValueError, match="response_format"):
                client.sampling_params({"response_format": malformed}, {})


def assert_invalid_ids(text, reason, ids):
    """An engine response cannot substitute text or invalid IDs for a missing token sample."""
    with pytest.raises(EngineAnswerError):
        SGLangGenerateClient().parse({"text": text, "meta_info": {"finish_reason": reason}, "output_ids": ids})
    with pytest.raises(EngineAnswerError):
        VLLMGenerateClient().parse(
            {"choices": [{"finish_reason": reason, "token_ids": ids, "logprobs": {"content": []}}]}
        )


# Fixes: 7185cf388, 0d1e3131b
@given(
    st.lists(st.lists(st.integers(1, 2000), min_size=1, max_size=5), min_size=1, max_size=5),
    NAME,
    FINISH,
    st.booleans(),
)
def test_token_order_stop_and_usage_survive_replay_of_both_engine_streams(chunks, match, reason, requested):
    """A matching stop is attributed only to a normal stop and only if it was requested."""
    sglang, vllm = NativeStreamCapture(require_logprobs=True), VLLMStreamCapture()
    ids = []
    for i, chunk in enumerate(chunks):
        ids.extend(chunk)
        final = i == len(chunks) - 1
        meta = {"completion_tokens": len(ids), "output_token_logprobs": [[-t / 10, t] for t in chunk]}
        choice = {"token_ids": chunk, "logprobs": {"content": [{"logprob": -t / 10} for t in chunk]}}
        if final:
            meta["finish_reason"] = {"type": reason, "matched": match}
            choice.update(finish_reason=reason, stop_reason=match)
        sglang.accept({"output_ids": chunk, "text": "x", "meta_info": meta})
        vllm.accept({"choices": [choice]})
        if not final:
            for capture in (sglang, vllm):
                with pytest.raises(ValueError, match="finish reason"):
                    capture.response()
    stops = [match if requested else match + "!"]
    for client, capture in ((SGLangGenerateClient, sglang), (VLLMGenerateClient, vllm)):
        engine = handler(client, FakeTokenizer())
        call = engine._chat_call(MESSAGES, {**BODY, "stop_sequences": stops, "return_token_ids": True})
        sample = engine.client.parse(capture.response())
        assert sample.output_ids == ids and sample.rollout_log_probs == [-t / 10 for t in ids]
        result = anthropic_response(call.payload, engine._response_from_capture(call, sample, None))
        assert result["token_ids"] == ids
        assert result["usage"]["output_tokens"] == len(ids)
        assert engine.client.parse(capture.response()).output_ids == ids
        assert result["stop_sequence"] == (match if requested and reason == "stop" else None)
        assert (result["stop_reason"] == "stop_sequence") == (requested and reason == "stop")
        writer = _AnthropicEventWriter("m", model="m", input_tokens=2)
        delta, stop = stored_stream_events(b"".join(writer.finish(result, output_tokens=len(ids))))
        assert delta["delta"] == {key: result[key] for key in ("stop_reason", "stop_sequence")}
        assert inference_aborted(delta) == (reason == "abort")
        assert stop["type"] == "message_stop" and delta["usage"]["output_tokens"] == len(ids)


# Fixes: 8eb099207, 4cae813ad, 0d1e3131b, b8809cdce
@given(CLIENT, FINISH, st.lists(NAME, min_size=1, max_size=4), st.booleans())
def test_tool_names_and_ids_survive_each_finish_reason_and_usage_is_charged_once(client, reason, names, usage):
    """Only a normal stop may become tool_calls. Usage appears once, when requested, before DONE."""

    class Parser:
        def has_tool_call(self, text):
            return True

        def parse_non_stream(self, text):
            return "", [SimpleNamespace(name=name, parameters={}) for name in names]

    engine = handler(client, FakeTokenizer())
    call = engine._chat_call(CHAT, BODY)
    sample = CapturedGeneration([5], None, reason, "<tool_call>", {})
    result = engine._response_from_capture(call, sample, Parser())
    expected = "tool_calls" if reason == "stop" else reason
    assert result["choices"][0]["finish_reason"] == expected
    calls = result["choices"][0]["message"]["tool_calls"]
    assert [call["function"]["name"] for call in calls] == names
    assert len({call["id"] for call in calls}) == len(names)
    assert result["usage"]["completion_tokens"] == 1
    writer = _OpenAIChunkWriter("id", model="m", created=0, include_usage=usage)
    frames = writer.finish(result, output_tokens=1)
    assert frames[-1] == b"data: [DONE]\n\n"
    events = list(stored_stream_events(b"".join(frames)))
    assert events[0]["choices"][0]["finish_reason"] == expected
    assert [event["usage"] for event in events if not event["choices"]] == ([result["usage"]] if usage else [])


# Fixes: 2e244d459
@settings(deadline=None)
@given(st.lists(st.text("ab .[]", min_size=1, max_size=6), min_size=1, max_size=7, unique=True), st.data())
def test_overlapping_tokens_can_grow_shrink_and_branch_without_reusing_a_stale_suffix(tokens, data):
    """Repeated and overlapping literal tokens must preserve the backend's leftmost longest match."""
    backend = Tokenizer(models.BPE(vocab={"a": 0, "b": 1, " ": 2, "ab": 3}, merges=[("a", "b")]))
    # Always exercise a pair of prefix-related tokens, even for a one-element draw.
    longer = tokens[0] + "a"
    vocabulary = dict.fromkeys([*tokens, longer])
    backend.add_tokens([AddedToken(f"<{token}", normalized=False) for token in vocabulary])
    encoder = pipeline_encoder(backend)
    assert encoder is not None
    pieces = ["ab", "a", "b", " ", "<", *(f"<{token}" for token in tokens)]
    prompt = "".join(data.draw(st.lists(st.sampled_from(pieces), min_size=1, max_size=15)))
    middle = data.draw(st.integers(0, len(prompt)))
    for turn in (
        prompt,
        f"{prompt}<{longer}<{tokens[0]}{prompt}",
        prompt,
        prompt[:middle],
        prompt[:middle] + "<" + longer,
        prompt,
    ):
        assert encoder.encode(turn) == backend.encode(turn, add_special_tokens=False).ids


@given(
    st.lists(st.tuples(st.integers(0, 2000), st.booleans()), min_size=1, max_size=10),
    st.sampled_from(["different", "string", "float", "boolean", "missing"]),
)
@example([(2, True)], "different")
@example([(1, True)], "boolean")
@example([(1, False), (2, True)], "missing")
def test_an_inconsistent_token_sample_is_rejected_before_a_corrected_stream_can_replay(tokens, corruption):
    """The two representations must agree in length, integer type and value before any text is relayed."""
    ids = [entry for entry, _ in tokens]
    *prefix, token = ids
    meta = {
        "finish_reason": "stop",
        "completion_tokens": len(ids),
        "output_token_logprobs": [[-0.1, entry] for entry in ids],
    }
    raw = {
        "different": [*prefix, token - 1],
        "string": [*prefix, str(token)],
        "float": [*prefix, float(token)],
        "boolean": [*prefix, bool(token)],
        "missing": prefix,
    }[corruption]
    event = {"text": "A", "output_ids": raw, "meta_info": meta}
    capture = NativeStreamCapture(require_logprobs=True)
    with pytest.raises(ValueError, match="inconsistent output ids"):
        capture.accept(event)
    assert not capture.output_ids and not capture.text
    with pytest.raises(EngineAnswerError, match="inconsistent output ids"):
        SGLangGenerateClient().parse(event)

    # Continue with valid deltas on the same capture. Optional IDs can come from the log probability pairs.
    for count, (token, include) in enumerate(tokens, 1):
        meta = {"completion_tokens": count, "output_token_logprobs": [[-0.5, token, None]]}
        event = {"text": "x", "meta_info": meta}
        if include:
            event["output_ids"] = [token]
        capture.accept(event)
    capture.accept(
        {"meta_info": {"completion_tokens": len(tokens), "finish_reason": "stop", "output_token_logprobs": []}}
    )
    result = SGLangGenerateClient().parse(capture.response())
    assert result.output_ids == [token for token, _ in tokens]
    assert result.rollout_log_probs == [-0.5] * len(tokens)


# Fixes: 4204bb8e3, 6389fb337
@given(
    TEXT,
    st.sampled_from(["stop", "length"]),
    st.sampled_from([None, [], [True], ["1"], [0.5]]),
    st.one_of(
        st.integers(max_value=-(2**1024)),
        st.integers(min_value=2**1024),
        st.sampled_from([float("nan"), float("inf"), -float("inf"), True, False, "0", None]),
    ),
)
@example("A", "stop", [], -(10**309))
def test_invalid_ids_or_probabilities_cannot_poison_the_next_sample_on_either_engine(text, reason, ids, value):
    """A bad sampled probability fails both clients before an unusable token can reach the stream."""
    assert_invalid_ids(text, reason, ids)
    sglang = {
        "text": "A",
        "meta_info": {"finish_reason": "stop", "completion_tokens": 1, "output_token_logprobs": [[value, 2]]},
    }
    vllm = {"choices": [{"token_ids": [2], "finish_reason": "stop", "logprobs": {"content": [{"logprob": value}]}}]}
    for client, capture, response in (
        (SGLangGenerateClient(), NativeStreamCapture(require_logprobs=True), sglang),
        (VLLMGenerateClient(), VLLMStreamCapture(), vllm),
    ):
        with pytest.raises(EngineAnswerError, match="finite number"):
            client.parse(response)
        with pytest.raises(ValueError, match="finite number"):
            capture.accept(response)
        assert not capture.output_ids
        if client.__class__ is SGLangGenerateClient:
            response["meta_info"]["output_token_logprobs"][0][0] = -0.5
        else:
            response["choices"][0]["logprobs"]["content"][0]["logprob"] = -0.5
        capture.accept(response)
        for sample in (client.parse(response), client.parse(capture.response())):
            assert sample.output_ids == [2] and sample.rollout_log_probs == [-0.5]


# Fixes: 8d2aac6c7, 100c902ee
@given(
    CLIENT,
    NAME,
    st.sampled_from(["user", "tool"]),
    st.lists(TEXT, max_size=5),
    st.integers(0, 5),
    st.sampled_from(["image_url", "audio", "unknown"]),
)
@example(SGLangGenerateClient, "session", "user", ["describe"], 1, "image_url")
def test_nontext_parts_are_refused_before_template_render_and_on_cached_followups(
    client, session, role, texts, position, kind
):
    engine = handler(client, FakeTokenizer())
    first = {**BODY, "user": session}
    prompt = engine._chat_call(CHAT, first).prompt_ids
    content = [{"type": "text", "text": text} for text in texts]
    content.insert(position, {"type": kind, "text": "not text"})
    with pytest.raises(ValueError, match="text-only"):
        TokenNativeChatHandler._template_messages([{"role": "user", "content": content}])
    if kind == "image_url":
        content[min(position, len(texts))] = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    messages = [USER, {"role": "assistant", "content": "next"}, {"role": role, "content": content}]
    with pytest.raises(ValueError, match="text-only"):
        engine._chat_call(CHAT, {**first, "messages": messages})
    assert engine._chat_call(CHAT, first).prompt_ids == prompt


@pytest.mark.parametrize("engine", [SGLangInferenceHandler, VLLMInferenceHandler])
def test_each_interrupted_stream_closes_once_and_keeps_its_capture_pending(monkeypatch, engine):
    """Exercise all three ways to leave a stream before the engine sends a token."""
    closed = []

    async def upstream(self, artifact, path, payload):
        async def timeout():
            yield b": keepalive\n\n"
            raise TimeoutError

        async def close():
            closed.append(path)

        return InferenceStream(status=200, headers={}, chunks=timeout(), close=close)

    def cancelled(prompt_ids):
        raise asyncio.CancelledError

    async def run():
        backend = engine("http://engine.invalid", model_path="m", tokenizer=FakeTokenizer())
        monkeypatch.setattr(HttpInferenceHandler, "inference_stream", upstream)
        for index, interruption in enumerate(("unread", "cancelled", "timed out"), start=1):
            stream = await backend.inference_stream(InferenceArtifact("artifact"), CHAT, dict(BODY))
            if interruption == "cancelled":
                with monkeypatch.context() as patch:
                    patch.setattr(backend, "reasoning_is_pre_opened", cancelled)
                    with pytest.raises(asyncio.CancelledError):
                        await anext(stream.chunks)
            elif interruption == "timed out":
                wire = bytearray()
                with pytest.raises(TimeoutError):
                    async for chunk in stream.chunks:
                        wire.extend(chunk)
                assert (b"the engine's stream timed out" in wire) is (engine is VLLMInferenceHandler)
                assert b"[DONE]" not in wire
            if interruption != "unread":
                assert len(closed) == index
            await stream.close()
            await stream.close()
            assert len(closed) == index
            assert stream.record_response_pending and stream.record_response is None

    asyncio.run(run())
