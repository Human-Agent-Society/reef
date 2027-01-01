"""Check the behavior of the actual client installed by CI."""

from hypothesis import example, given
from hypothesis import strategies as st
from reef_client.sse import SSEAccumulator, synthesize_sse_events


# Fixes: 271926ccb
@given(
    st.sampled_from(["reasoning", "reasoning_content"]),
    st.text(min_size=1, max_size=42),
    st.text(max_size=12),
    st.integers(1, 30),
)
@example("reasoning", "think first", "", 1)
def test_synthesized_stream_reassembles_a_reasoning_only_reply(field, thought, content, width):
    message = {"role": "assistant", "content": content, field: thought}
    payload = {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
    wire = "".join(synthesize_sse_events(payload)).encode()
    reader = SSEAccumulator()
    for start in range(0, len(wire), width):
        reader.feed(wire[start : start + width])
    reader.finish()
    assert reader.done
    assert reader.completion["choices"][0]["message"] == message
