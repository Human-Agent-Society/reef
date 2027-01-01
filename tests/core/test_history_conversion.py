"""An imported conversation can alternate between shared conversion and native projection."""

from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.chat_requests import LATER_SYSTEM_MESSAGE
from reef.core.trajectory.atif import make_trajectory
from reef.protocol.records import AgentRecord, RequestType


@given(
    count=st.integers(1, 4),
    first_redacted=st.booleans(),
    omit_reasoning=st.booleans(),
    text=st.text(alphabet="abcΩ", max_size=4),
)
def test_a_switch_of_conversion_keeps_each_tool_and_its_results_once(count, first_redacted, omit_reasoning, text):
    # Redacted thinking makes this reply use the native projection. A client may leave it
    # out of the next request, which can then be converted into Chat Completions again.
    history = [{"role": "user", "content": "Read"}]
    records = []
    for turn in range(3):
        tools = [
            {"type": "tool_use", "id": f"c{turn}_{i}", "name": "read", "input": {"path": text}} for i in range(count)
        ]
        thinking = [{"type": "thinking", "thinking": "Check"}]
        if (turn % 2 == 0) == first_redacted:
            thinking.insert(0, {"type": "redacted_thinking", "data": "hidden"})
        answer = [{"type": "text", "text": text}, *tools]
        response = {"type": "message", "role": "assistant", "content": [*thinking, *answer]}
        payload = {"messages": list(history), "response": response}
        records.append(AgentRecord(f"r{turn}", "s", RequestType.INFERENCE, payload, float(turn)))
        resend = answer if omit_reasoning else [thinking[-1], *answer]
        results = [
            {"type": "tool_result", "tool_use_id": tool["id"], "content": f"result {tool['id']}"} for tool in tools
        ]
        history.extend([{"role": "assistant", "content": resend}, {"role": "user", "content": results}])

    steps = make_trajectory(records).trajectory["steps"]
    assert [step["source"] for step in steps] == ["user", "agent", "agent", "agent"]
    for turn, step in enumerate(steps[1:]):
        ids = [f"c{turn}_{i}" for i in range(count)]
        assert not step.get("is_copied_context")
        assert step["message"] == text
        assert step["reasoning_content"] == "Check"
        assert [tool["tool_call_id"] for tool in step["tool_calls"]] == ids
        results = step.get("observation", {}).get("results", [])
        assert [(r["source_call_id"], r["content"]) for r in results] == (
            [(key, f"result {key}") for key in ids] if turn < 2 else []
        )


def test_a_partial_resend_across_fallback_removes_only_the_converted_reply():
    # Both output items belong to one generated turn. Explicit training data
    # requests a native projection for the next call.
    question = {"role": "user", "content": "Read"}
    text = {"role": "assistant", "type": "message", "content": [{"type": "output_text", "text": "Checking"}]}
    call = {"type": "function_call", "call_id": "c", "name": "read", "arguments": "{}"}
    first = {"input": [question], "response": {"output": [text, call]}}
    second = {
        "input": [question, text, {"role": "user", "content": "Stop"}],
        "response": {
            "training": {"response_message": {"role": "assistant", "content": "Done"}},
            "output": [],
        },
    }
    records = [
        AgentRecord(f"r{turn}", "s", RequestType.INFERENCE, payload, float(turn))
        for turn, payload in enumerate((first, second))
    ]
    steps = make_trajectory(records).trajectory["steps"]
    assert [step["message"] for step in steps] == ["Read", "Checking", "Stop", "Done"]
    assert steps[1]["is_copied_context"]
    assert not any(step.get("tool_calls") for step in steps)


@settings(deadline=None, max_examples=24)
@given(
    responses=st.booleans(),
    initial=st.integers(0, 3),
    extra=st.lists(st.sampled_from(["NEW RULE", "Initial", "S", "\n\ncontinued", "Ω"]), min_size=1, max_size=3),
    boundary=st.sampled_from(["after_system", "after_user", "different_questions"]),
)
def test_leaving_fallback_keeps_only_new_content_when_system_messages_merge(responses, initial, extra, boundary):
    # The top-level system field may be the only shared message. A different user
    # question in the earlier request makes the shared prefix a strict prefix of both.
    common = [{"role": "system", "content": "Initial"}] * initial
    if boundary == "after_user":
        common.append({"role": "user", "content": "Shared question"})
    old = list(common)
    if boundary == "different_questions" or not old:
        old.append({"role": "user", "content": "Old question"})
    new = [
        *common,
        *({"role": "system", "content": text} for text in extra),
        {"role": "user", "content": "New question"},
    ]
    if responses:
        first = {
            "instructions": "S",
            "input": old,
            "response": {"training": {"response_message": {"role": "assistant", "content": "Earlier"}}},
        }
        second = {
            "instructions": "S",
            "input": new,
            "response": {
                "output": [
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}
                ]
            },
        }
    else:
        first = {
            "system": "S",
            "messages": old,
            "response": {
                "type": "message",
                "content": [{"type": "redacted_thinking", "data": "hidden"}, {"type": "text", "text": "Earlier"}],
            },
        }
        second = {
            "system": "S",
            "messages": new,
            "response": {"type": "message", "content": [{"type": "text", "text": "Done"}]},
        }
    records = [
        AgentRecord(f"r{turn}", "s", RequestType.INFERENCE, payload, float(turn))
        for turn, payload in enumerate((first, second))
    ]
    steps = make_trajectory(records).trajectory["steps"]
    added = (
        [("user", f"{LATER_SYSTEM_MESSAGE}\n{text}") for text in extra]
        if boundary == "after_user"
        else [("system", "\n\n".join(extra))]
    )
    assert [(step["source"], step["message"]) for step in steps] == [
        ("system", "S"),
        *((msg["role"], msg["content"]) for msg in old),
        ("agent", "Earlier"),
        *added,
        ("user", "New question"),
        ("agent", "Done"),
    ]
