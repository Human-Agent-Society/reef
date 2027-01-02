"""Search for a history of calls in which a reply trains twice, trains nothing, or trains after another prompt."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import RenderedTrajectory, TokenSources, render_trajectory, trajectory_segments
from reef.core.trajectory.source_calls import source_calls
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from tests.support.chat_templates import CharTemplate

pytestmark = pytest.mark.property

#: The IDs of a fake engine start here, above every ID of ``CharTemplate``, so that a token tells its source.
ENGINE = 10_000


@dataclass(frozen=True)
class Turn:
    """One call. ``history`` is how its request follows the call before it, ``prompt`` how its recorded prompt does,
    and ``ids`` what its record holds: valid IDs, none, or those of a provider's model, whose client can name an
    artifact in its request."""

    history: str = "extend"
    prompt: str = "extend"
    ids: str = "own"
    reason: str = "stop"
    length: int = 1


turns = st.builds(
    Turn,
    history=st.sampled_from(["extend", "retry", "compact"]),
    prompt=st.sampled_from(["extend", "same", "cut", "new"]),
    ids=st.sampled_from(["own", "none", "invalid", "provider", "claimed"]),
    reason=st.sampled_from(["stop", "length", "stop_sequence"]),
    length=st.integers(1, 3),
)


def text_id(index: int) -> int:
    """The one token of reply ``index`` when it renders from text."""
    return 100 + ord("A") + index


def recorded(plan: Sequence[Turn]) -> tuple[list[AgentRecord], list[tuple[list[int], list[int]]]]:
    """The records of ``plan`` and the prompt and reply IDs of each call; no two sampled tokens are equal."""
    fresh = iter(range(ENGINE, ENGINE + 1000))
    records, ids = [], []
    request: list[dict[str, Any]] = []
    answered: list[dict[str, Any]] = []
    prompt: list[int] = []
    context: list[int] = []
    for index, turn in enumerate(plan):
        question = {"role": "user", "content": chr(ord("a") + index)}
        if turn.history != "retry" or not request:
            request = [*(answered if turn.history == "extend" else ()), question]
        prompt = {
            "extend": [*context, next(fresh)],
            "same": prompt or [next(fresh)],
            "cut": [*context[:-1], next(fresh)],
            "new": [next(fresh)],
        }[turn.prompt]
        completion = [next(fresh) for _ in range(turn.length)]
        context = [*prompt, *completion]
        ids.append((prompt, completion))
        reply = {"role": "assistant", "content": chr(ord("A") + index)}
        choice: dict[str, Any] = {"message": reply, "finish_reason": turn.reason}
        response: dict[str, Any] = {"choices": [choice]}
        if turn.ids != "none":
            choice["token_ids"] = [-1] if turn.ids == "invalid" else completion
            response["prompt_token_ids"] = prompt
        payload = {"messages": request, "response": response}
        if turn.ids == "claimed":
            payload["artifact_id"] = "model"
        artifact = None if turn.ids in ("provider", "claimed") else "model"
        records.append(AgentRecord(f"c{index}", "s", RequestType.INFERENCE, payload, float(index), artifact_id=artifact))
        answered = [*request, reply]
    return records, ids


def trained(segments: Sequence[RenderedTrajectory]) -> list[int]:
    return [
        token
        for part in segments
        for token, trains in zip(part.tokens[-len(part.loss_mask) :], part.loss_mask, strict=True)
        if trains
    ]


@given(st.lists(turns, min_size=1, max_size=6))
@example([Turn(), Turn(history="retry", prompt="same")])
@example([Turn(), Turn(ids="claimed")])
@example([Turn(), Turn(reason="length"), Turn()])
def test_each_finished_reply_trains_once_after_the_prompt_that_its_model_read(plan: list[Turn]) -> None:
    records, ids = recorded(plan)
    trajectory = make_trajectory(records).trajectory
    finished = [index for index, turn in enumerate(plan) if turn.reason == "stop"]
    if not finished:
        with pytest.raises(ValueError, match="needs one or more agent steps to train"):
            trajectory_segments(CharTemplate(), trajectory, use_recorded_ids=True)
        return
    segments = trajectory_segments(CharTemplate(), trajectory, use_recorded_ids=True)
    expected = [ids[index][1] if plan[index].ids == "own" else [text_id(index)] for index in finished]
    assert trained(segments) == [token for reply in expected for token in reply]
    sources = TokenSources.of_segments(segments)
    assert sources.recorded_tokens == sum(len(ids[index][1]) for index in finished if plan[index].ids == "own")
    assert sources.rendered_tokens == sum(plan[index].ids != "own" for index in finished)
    for part in segments:
        assert part.is_recorded == all(token >= ENGINE for token in part.tokens)
        assert part.is_recorded or all(token < ENGINE for token in part.tokens)
    for index in finished:
        if plan[index].ids == "own":
            sequence = [*ids[index][0], *ids[index][1]]
            (part,) = [part for part in segments if ids[index][1][0] in trained([part])]
            assert part.tokens[: len(sequence)] == sequence
    # A segment ends only where the next reply cannot continue it.
    for before, after in zip(segments, segments[1:], strict=False):
        prompt_length = len(after.tokens) - len(after.loss_mask)
        assert before.is_recorded != after.is_recorded or after.tokens[:prompt_length][: len(before.tokens)] != (
            before.tokens
        )


@given(st.lists(st.sampled_from(["stop", "length"]), min_size=1, max_size=6), st.booleans())
def test_recorded_ids_and_text_train_the_same_rows_when_the_engine_uses_the_same_template(
    reasons: list[str], drops_history: bool
) -> None:
    template = CharTemplate(drops_history)
    records = []
    messages: list[dict[str, Any]] = []
    for index, reason in enumerate(reasons):
        messages = [*messages, {"role": "user", "content": chr(ord("a") + index)}]
        reply = {"role": "assistant", "content": chr(ord("A") + index)}
        prompt = template.render(messages, None, prompt=True)
        choice = {"message": reply, "finish_reason": reason, "token_ids": [text_id(index)]}
        payload = {"messages": messages, "response": {"choices": [choice], "prompt_token_ids": prompt}}
        records.append(AgentRecord(f"c{index}", "s", RequestType.INFERENCE, payload, float(index), artifact_id="m"))
        messages = [*messages, reply]
    trajectory = make_trajectory(records).trajectory
    if "stop" not in reasons:
        return
    from_ids = trajectory_segments(template, trajectory, use_recorded_ids=True)
    from_text = render_trajectory(template, trajectory)
    assert all(part.is_recorded for part in from_ids)
    assert [(part.tokens, part.loss_mask) for part in from_ids] == [
        (part.tokens, part.loss_mask) for part in from_text
    ]


schemas = st.lists(
    st.permutations(["x", "y", "z"]).map(
        lambda names: {
            "type": "function",
            "function": {"name": "f", "parameters": {"properties": {name: {} for name in names}}},
        }
    ),
    max_size=2,
)
requests = st.fixed_dictionaries(
    {},
    optional={
        "tools": schemas,
        "chat_template_kwargs": st.dictionaries(st.sampled_from("ab"), st.booleans() | st.integers(0, 1)),
    },
)


@given(st.lists(requests, min_size=1, max_size=5))
def test_each_reply_keeps_the_exact_settings_of_its_request(fields: list[dict[str, Any]]) -> None:
    records = []
    messages: list[dict[str, Any]] = []
    for index, request in enumerate(fields):
        messages = [*messages, {"role": "user", "content": str(index)}]
        reply = {"role": "assistant", "content": "r"}
        payload = {"messages": messages, **request, "response": {"choices": [{"message": reply}]}}
        records.append(AgentRecord(f"c{index}", "s", RequestType.INFERENCE, payload, float(index)))
        messages = [*messages, reply]
    # The trajectory is stored as JSON, and a template can write the keys in their order.
    calls = source_calls(json.loads(json.dumps(make_trajectory(records).trajectory)))
    found = [None if call is None else (call.settings.arguments, call.settings.tools) for call in calls]
    asked = [(request.get("chat_template_kwargs", {}), request.get("tools") or None) for request in fields]
    assert json.dumps(found) == json.dumps(asked)


steps = st.tuples(
    st.sampled_from(["user", "agent"]),
    st.sampled_from([None, 5, "a", "b", "unknown"]),
    st.booleans(),
    st.booleans(),
)


@given(st.lists(steps, min_size=1, max_size=6))
@example([("agent", "a", False, False), ("user", None, False, False), ("agent", "a", True, False)])
def test_an_uploaded_trajectory_trains_each_step_by_its_ids_or_by_its_text(
    plan: list[tuple[str, str | int | None, bool, bool]],
) -> None:
    """Steps can name any call here, also one that an earlier step names."""
    document_steps: list[dict[str, Any]] = [{"source": "user", "message": "?"}]
    for index, (source, name, has_ids, is_copied) in enumerate(plan):
        step: dict[str, Any] = {"source": source, "message": chr(ord("A") + index)}
        if source == "agent":
            step["is_copied_context"] = is_copied
            if name is not None:
                step["extra"] = {"reef": {"agent_record_id": name}}
            if has_ids:
                step["metrics"] = {"prompt_token_ids": [1], "completion_token_ids": [ENGINE + index]}
        document_steps.append(step)
    trains = [source == "agent" and not is_copied for source, _, _, is_copied in plan]
    if not any(trains):
        return
    records = [{"agent_record_id": name, "artifact_id": "model"} for name in "ab"]
    document = {
        "schema_version": "ATIF-v1.7",
        "agent": {},
        "steps": document_steps,
        "extra": {"reef": {"records": records}},
    }
    tokens = trained(
        trajectory_segments(CharTemplate(), TrajectorySample(document).trajectory, use_recorded_ids=True)
    )
    expected = []
    for index, (_, name, has_ids, _) in enumerate(plan):
        if not trains[index]:
            continue
        # A step that names no call, or names it with a number, belongs to the reply that the next steps end.
        end = index
        while not isinstance(plan[end][1], str) and end + 1 < len(plan) and trains[end + 1]:
            end += 1
        ends_with_ids = plan[end][1] in ("a", "b") and plan[end][2]
        if not ends_with_ids:
            expected.append(text_id(index))
        elif end == index:
            expected.append(ENGINE + index)
    assert tokens == expected
