"""Generated provider histories and the conversations and training targets they imply."""

import json
import sys
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.errors import CLIENT_DISCONNECT_ERROR
from reef.core.trajectory.atif import atif_messages, make_trajectory
from reef.core.trajectory.atif_calls import atif_call, provider_payload
from reef.core.trajectory.index import RecentRequestValues, call_key, kept_bytes
from reef.core.trajectory.rendering import (
    SampleLeftOutError,
    TeacherRequest,
    render_job_data,
    rendered_samples,
    trained_turns,
)
from reef.core.trajectory.streams import recorded_response
from reef.protocol.base import canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobData
from reef.samples.recorded import make_multi_turn_policy_trajectory


def call(index, messages, response):
    payload = {"messages": list(messages), "response": response}
    return AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, float(index))


def answer(text, **fields):
    return {"choices": [{"message": {"role": "assistant", "content": text, **fields}}]}


text = st.text(min_size=1, max_size=16)
parts = st.lists(text, min_size=1, max_size=4)
turns = st.lists(st.tuples(parts, text, st.integers(0, 10)), min_size=2, max_size=6)


# Fixes: 654b65ef4, a41ac4476, b90551295, 100c902ee, eca8ab971
@given(turns)
@example([(["a", "b"], "answer", 0), (["c"], "yes", 1)])
def test_replaying_a_conversation_without_reasoning_keeps_each_answer_and_its_own_metrics_once(history):
    """The client resends plain text. Only the original answer has reasoning and usage."""
    messages, records = [], []
    for i, (prompt, reply, cached) in enumerate(history):
        question = {"role": "user", "content": [{"type": "text", "text": part} for part in prompt]}
        field = "reasoning" if i % 2 else "reasoning_content"
        response = answer(reply, **{field: f"reason-{i}"})
        response["usage"] = {
            "prompt_tokens": 10 + i,
            "prompt_tokens_details": {"cached_tokens": cached},
            "cache_read_input_tokens": 42,
        }
        records.append(call(i, [*messages, question], response))
        messages.extend([{"role": "user", "content": "\n".join(prompt)}, {"role": "assistant", "content": reply}])

    sample = make_trajectory(iter(records))
    steps = sample.trajectory["steps"]
    assert [step["message"] for step in steps] == [message["content"] for message in messages]
    assert [step["reasoning_content"] for step in steps[1::2]] == [f"reason-{i}" for i in range(len(history))]
    assert [step["metrics"] for step in steps[1::2]] == [
        {"prompt_tokens": 10 + i, "cached_tokens": cached} for i, (_, _, cached) in enumerate(history)
    ]
    assert trained_turns(sample.trajectory)[1] == list(range(1, len(messages), 2))


# Fixes: 26aca5fbf, bd9ec9dcc, ebe8eb2be
@given(parts, st.booleans(), st.booleans())
def test_a_cut_reply_is_context_even_if_a_proxy_saw_the_rest(chunks, complete, resent):
    """The stream ends between events. The next request may retain the delivered prefix."""
    prefix = "A" + "".join(chunks)
    delivered = ["A", *chunks, *(["!"] if complete else [])]
    body = "".join(
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": part}}]}) + "\n\n" for part in delivered
    )
    stream = {"stream": True, "body": body, "complete": complete}
    if not complete:
        stream["error"] = CLIENT_DISCONNECT_ERROR
    asked = [{"role": "user", "content": "hi"}]
    first = call(0, asked, stream)
    trajectory = make_trajectory([first]).trajectory
    assert trajectory["steps"][-1]["message"] == "".join(delivered)
    if not complete:
        with pytest.raises(ValueError, match="one or more agent steps"):
            trained_turns(trajectory)

    if resent:
        asked.append({"role": "assistant", "content": prefix})
    asked.append({"role": "user", "content": "go on"})
    last = call(1, asked, answer("ok"))
    conversation, trained = trained_turns(make_trajectory([first, last]).trajectory)
    replies = [message["content"] for message in conversation if message["role"] == "assistant"]
    if complete and not resent:
        assert replies == [prefix + "!", "ok"]
        assert trained == [1, 3]
    else:
        assert replies == ([prefix, "ok"] if resent else ["ok"])
        assert trained == [len(conversation) - 1]


# Fixes: 991c4853b, 26aca5fbf
@given(st.dictionaries(text, st.integers(), max_size=5), st.integers(0, 100))
def test_a_truncated_tool_argument_round_trips_but_is_never_a_finished_call(arguments, index):
    """Cut inside the second object. The first tool call survives an incomplete delivery."""
    whole = json.dumps(arguments)
    partial = whole[: index % len(whole)]
    tools = [
        {"id": str(i), "type": "function", "function": {"name": "f", "arguments": value}}
        for i, value in enumerate((whole, partial))
    ]
    response = answer("text", tool_calls=tools)
    message = recorded_response({**response, "stream_delivery": {"complete": False}})["choices"][0]["message"]
    assert message["tool_calls"] == tools[:1]
    record = call(0, [{"role": "user", "content": "run"}], response)
    assert provider_payload(atif_call(record.payload)) == record.payload
    step = make_trajectory([record]).trajectory["steps"][-1]
    assert [tool["arguments"] for tool in step["tool_calls"]] == [arguments, {"raw_arguments": partial}]


# Fixes: 991c4853b
@given(st.integers(0xD800, 0xDFFF))
def test_unpaired_surrogate_escapes_survive_as_raw_tool_arguments(code_point):
    """A provider can send JSON text which decodes to a string that has no UTF-8 representation."""
    arguments = json.dumps({"text": chr(code_point)})
    tool = {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
    record = call(0, [{"role": "user", "content": "run"}], answer("text", tool_calls=[tool]))
    trajectory = make_trajectory([record]).trajectory
    assert trajectory["steps"][-1]["tool_calls"][0]["arguments"] == {"raw_arguments": arguments}
    canonical_json(trajectory).encode("utf-8")
    assert provider_payload(atif_call(record.payload)) == record.payload


# Fixes: 5f67254b9
@given(st.one_of(st.none(), st.integers(), st.booleans(), st.lists(text, max_size=3)), st.booleans())
def test_a_bad_content_part_in_a_message_or_observation_raises_value_error(bad, observation):
    for part in (bad, {"type": "text", "text": bad}, {"type": "image", "source": bad}):
        step = {"source": "user", "message": "ok"}
        if observation:
            step["observation"] = {"results": [{"content": [part]}]}
        else:
            step["message"] = [part]
        with pytest.raises(ValueError, match="ATIF"):
            atif_messages({"steps": [step]})


# Fixes: 0c6323179
@given(st.integers(1, 16000), st.lists(st.integers(0, 15), min_size=1, max_size=12))
def test_request_cache_accounts_for_parsed_arguments_and_preserves_the_uncached_key(limit, sizes):
    cache = RecentRequestValues(max_bytes=limit)
    for size in sizes:
        arguments = json.dumps({"rows": [{"n": i} for i in range(size)]})
        tool = {"id": "c", "function": {"name": "f", "arguments": arguments}}
        payload = {"messages": [{"role": "assistant", "tool_calls": [tool]}]}
        assert call_key(payload, cache) == call_key(payload)
        assert cache.held_bytes == sum(kept_bytes(key[2], entry) for key, entry in cache.made.items()) <= limit
        for entry in cache.made.values():
            rows = entry.form[0]["tool_calls"][0]["arguments"]["rows"]
            assert cache.held_bytes >= sum(sys.getsizeof(row) for row in rows)


# A cold process imports the Responses SDK lazily when converting its first recorded call.
# Fixes: 064a62077
@settings(deadline=None)
@given(text, parts)
def test_responses_string_input_and_output_parts_are_projected_as_one_turn(prompt, chunks):
    content = [{"type": "output_text", "text": value} for value in chunks]
    output = [{"type": "message", "role": "assistant", "content": content}]
    payload = {"input": prompt, "response": {"output": output}}
    record = AgentRecord("r", "s", RequestType.INFERENCE, payload, 1.0)
    messages, trained = trained_turns(make_trajectory([record]).trajectory)
    assert [(message["role"], message["content"]) for message in messages] == [
        ("user", prompt),
        ("assistant", "".join(chunks)),
    ]
    assert trained == [1]


# Fixes: 9c34c2691
@given(st.lists(st.tuples(st.sampled_from(["developer", "system"]), text), min_size=2, max_size=6))
def test_leading_instructions_collapse_without_shifting_the_training_target(instructions):
    messages = [{"role": role, "content": value} for role, value in instructions]
    messages.append({"role": "user", "content": "hi"})
    record = call(0, messages, answer("ok"))
    conversation, trained = trained_turns(make_trajectory([record]).trajectory)
    assert [msg["role"] for msg in conversation] == ["system", "user", "assistant"]
    assert conversation[0]["content"] == "\n\n".join(value for _, value in instructions)
    assert trained == [2]


# Fixes: 4b8f83429
@given(
    st.lists(st.integers(0, 100000), min_size=1, max_size=16),
    st.lists(st.integers(0, 100000), min_size=1, max_size=16),
    st.sampled_from(["stop", "length", "abort", "content_filter", "error"]),
)
def test_a_teacher_scoring_the_same_call_uses_exact_sampled_ids_or_skips_failed_replies(prompt, reply, reason):

    response = answer("decoded text")
    response["prompt_token_ids"] = prompt
    response["choices"][0].update(token_ids=reply, finish_reason=reason)
    payload = {"messages": [{"role": "user", "content": "question"}], "response": response, "return_token_ids": True}
    record = AgentRecord("r", "s", RequestType.INFERENCE, payload, 1.0)
    sample = make_trajectory([record]).with_metadata(teacher=TeacherRequest().as_json())
    template = Mock()
    if reason in ("stop", "length"):
        (rendered,) = rendered_samples(sample, template).segments
        assert rendered.training["tokens"] == rendered.training["teacher_tokens"] == prompt + reply
        assert rendered.training["loss_mask"] == [1] * len(reply)
    else:
        with pytest.raises(SampleLeftOutError, match="ended abnormally"):
            rendered_samples(sample, template)
    template.render.assert_not_called()


# Fixes: 3a22a68c9, 4b8f83429
@given(st.lists(st.sampled_from(["stop", "length", "abort", "refusal", "error"]), min_size=1, max_size=8))
@example(["abort", "stop", "error", "abort"])
def test_rendering_a_mixed_job_reports_each_omitted_position_and_keeps_its_neighbors(reasons):
    samples, retained, omitted = [], [], {}
    for index, reason in enumerate(reasons):
        response = answer("text")
        response["prompt_token_ids"] = [1]
        response["choices"][0].update(token_ids=[index], finish_reason=reason)
        payload = {"messages": [{"role": "user", "content": "q"}], "response": response, "return_token_ids": True}
        record = AgentRecord(f"r{index}", "s", RequestType.INFERENCE, payload, 1.0)
        samples.append(make_trajectory([record]).with_metadata(teacher=TeacherRequest().as_json()))
        if reason in ("stop", "length"):
            retained.append([1, index])
        else:
            omitted[index] = reason
    result = render_job_data(JobData("job", tuple(samples)), Mock())
    assert [sample.training["tokens"] for sample in result.data.samples] == retained
    assert list(result.left_out) == list(omitted)
    for index, reason in omitted.items():
        assert reason in result.left_out[index]
        assert f"{result.left_out[index]} ({reasons.count(reason)})" in result.reasons()


tokens = st.lists(st.integers(1, 100), min_size=1, max_size=8)


@given(tokens, tokens, tokens, st.booleans())
@example([1], [2], [4, 5], False)
@example([1], [2, 3], [4], True)
def test_realigning_a_shorter_prompt_keeps_every_final_output_token(prompt, dropped, reply, probabilities):
    """The second turn drops initial scaffold and rewrites the first response at the tolerance boundary."""

    def sampled(name, prefix, output):
        training = {"tokens": prefix + output, "loss_mask": [1] * len(output)}
        if probabilities:
            training.update(
                rollout_log_probs=[-i / 10 for i in output],
                topk_indices=[[i] for i in output],
                topk_log_probs=[[-i / 10] for i in output],
            )
        return AgentRecord(
            name, "math", RequestType.INFERENCE, {"response": {"training": training}}, 1.0, artifact_id="a"
        )

    records = [sampled("one", prompt + dropped, [3]), sampled("two", prompt, reply)]
    sample = make_multi_turn_policy_trajectory(
        records, 1.0, source_agent_record_id="two", scaffold_tolerance=len(dropped), realign_threshold=len(dropped) + 1
    )
    assert sample is not None
    assert sample.training["tokens"] == prompt + reply
    assert sample.training["loss_mask"] == [1] * len(reply)
    if probabilities:
        assert sample.training["rollout_log_probs"] == [-i / 10 for i in reply]
        assert sample.training["topk_indices"] == [[i] for i in reply]
        assert sample.training["topk_log_probs"] == [[-i / 10] for i in reply]


@given(text, st.booleans())
def test_fallback_arguments_never_train_as_a_real_argument_with_the_same_name(value, truncated):
    def recorded(arguments):
        tool = {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
        record = call(0, [{"role": "user", "content": "go"}], answer("", tool_calls=[tool]))
        assert provider_payload(atif_call(record.payload)) == record.payload
        return make_trajectory([record]).trajectory

    malformed = json.dumps([value]) if not truncated else json.dumps({"path": value})[:-1]
    with pytest.raises(ValueError, match="one or more agent steps"):
        trained_turns(recorded(malformed))
    for arguments, expected in [("", {}), (json.dumps({"raw_arguments": malformed}), {"raw_arguments": malformed})]:
        messages, trained = trained_turns(recorded(arguments))
        assert trained == [1]
        assert messages[1]["tool_calls"][0]["function"]["arguments"] == expected


@given(st.sampled_from([0, False, [], [1], 3.5, "[]", "false", "42", '"text"', "null"]))
def test_non_object_arguments_survive_chat_projection_and_a_later_trainable_turn(raw):
    tool = {"type": "tool_use", "id": "t", "name": "f", "input": raw}
    question = {"role": "user", "content": "go"}
    first = call(0, [question], {"type": "message", "content": [tool]})
    results = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "bad"}]}
    second = call(
        1,
        [question, {"role": "assistant", "content": [tool]}, results],
        {"type": "message", "content": [{"type": "text", "text": "Done"}]},
    )
    trajectory = make_trajectory([first, second]).trajectory
    projected = atif_messages(trajectory)[1]["tool_calls"][0]["function"]["arguments"]
    assert projected == (raw if isinstance(raw, str) else json.dumps(raw))
    messages, trained = trained_turns(trajectory)
    assert trained == [3] and messages[3]["content"] == "Done"
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {}
