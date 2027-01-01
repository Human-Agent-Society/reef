"""An imported conversation can alternate between shared conversion and native projection."""

from hypothesis import given
from hypothesis import strategies as st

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
