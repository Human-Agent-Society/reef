"""Rendering an ATIF trajectory into the token IDs and the loss mask that a training component trains."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from tests.support.chat_templates import CharTemplate

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.atif_calls import matched_stop_string, response_finish_reason
from reef.core.trajectory.rendering import (
    RenderedTrajectory,
    TeacherRequest,
    normalize_messages_for_template,
    render_job_data,
    render_trajectory,
    rendered_job_data,
)
from reef.plugins import training_backend
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData


def step(source: str, message: str, **fields: Any) -> dict[str, Any]:
    return {"source": source, "message": message, **fields}


def trajectory(*steps: dict[str, Any], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    agent = {"name": "a", **({"tool_definitions": tools} if tools else {})}
    return {"schema_version": "ATIF-v1.7", "agent": agent, "steps": list(steps)}


class NumberedTemplate(training_backend.ChatTemplate):
    """A template of a training backend outside Reef, imported from ``reef.plugins`` alone.

    ``render`` maps each message to one role token, 2 for the role ``assistant`` and 1 for every other role, and
    then to the code point of each character of its string ``content``. With ``prompt``, it adds the token 2 at the
    end, the prompt of the next assistant turn. It ignores ``tools``, and ``with_arguments`` returns the same
    template. The template has no state, so the same messages always give the same tokens.
    """

    def render(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None, *, prompt: bool
    ) -> list[int]:
        tokens = []
        for message in messages:
            tokens += [2 if message["role"] == "assistant" else 1, *map(ord, message["content"])]
        return [*tokens, 2] if prompt else tokens

    def with_arguments(self, arguments: Mapping[str, Any]) -> NumberedTemplate:
        return self


def test_a_training_backend_outside_reef_renders_a_trajectory_with_its_own_template() -> None:
    template = NumberedTemplate()
    (rendered,) = training_backend.render_trajectory(
        template, trajectory(step("user", "q"), step("agent", "ab"), step("user", "r"), step("agent", "c"))
    )
    assert isinstance(rendered, training_backend.RenderedTrajectory)
    assert rendered.tokens == [1, ord("q"), 2, ord("a"), ord("b"), 1, ord("r"), 2, ord("c")]
    assert rendered.loss_mask == [1, 1, 0, 0, 0, 1]
    assert training_backend.TeacherRequest().teacher_tokens(template, rendered) == rendered.tokens


def test_a_message_of_text_parts_trains_the_same_tokens_as_its_text() -> None:
    # An imported ATIF document may keep a message as text parts; ATIF's own writer joins them with no separator.
    parts = [{"type": "text", "text": "pa"}, {"type": "text", "text": "th"}]
    (whole,) = render_trajectory(CharTemplate(), trajectory(step("user", "ls"), step("agent", "path")))
    (split,) = render_trajectory(CharTemplate(), trajectory(step("user", "ls"), {"source": "agent", "message": parts}))
    assert split.tokens == whole.tokens


def test_copied_context_trains_nothing_and_the_steps_after_the_last_trained_turn_are_left_out() -> None:
    (rendered,) = render_trajectory(
        CharTemplate(),
        trajectory(
            step("user", "q"),
            step("agent", "a", is_copied_context=True),
            step("user", "r"),
            step("agent", "b"),
            step("user", "later"),
        ),
    )
    assert rendered.tokens == [2, 213, 9, 197, 2, 214, 9, 198]
    assert rendered.loss_mask == [1]


def test_a_turn_whose_call_ended_abnormally_is_context_and_trains_nothing() -> None:
    truncated = {"extra": {"finish_reason": "length"}}
    (rendered,) = render_trajectory(
        CharTemplate(),
        trajectory(
            step("user", "q"),
            step("agent", "a", metrics=truncated),
            step("user", "r"),
            step("agent", "b", metrics={"extra": {"finish_reason": "stop"}}),
        ),
    )
    assert rendered.tokens == [2, 213, 9, 197, 2, 214, 9, 198]
    assert rendered.loss_mask == [1]


def test_the_agent_tools_render_with_every_part() -> None:
    template = CharTemplate()
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
    (rendered,) = render_trajectory(template, trajectory(step("user", "q"), step("agent", "a"), tools=tools))
    assert rendered.tokens[0] == 8 and all(seen == tools for seen in template.tools)


@pytest.mark.parametrize(
    ("steps", "error"),
    [
        ((step("user", "q"), step("agent", "a", is_copied_context=True)), "agent steps to train"),
        ((step("user", "q"), step("agent", "a", metrics={"extra": {"finish_reason": "abort"}})), "ended abnormally"),
        ((step("agent", "a"),), "before its first trained agent step"),
        ((step("user", "q"), step("agent", "a", is_copied_context="yes")), "must be a boolean"),
        (({**step("user", "q"), "message": [{"type": "image", "source": {}}]}, step("agent", "a")), "source.path"),
        (({**step("user", "q"), "message": [{"type": "image", "source": "a"}]}, step("agent", "a")), "source.path"),
        (({**step("user", "q"), "message": ["a.png"]}, step("agent", "a")), "content parts must be objects"),
        (({**step("user", "q"), "message": [{"type": "text", "text": None}]}, step("agent", "a")), "string text"),
        (({"message": "no source"},), "string source"),
        ((step("user", "q"), step("agent", "a", tool_calls=[{"tool_call_id": "c1"}])), "tool_calls must be objects"),
    ],
)
def test_a_trajectory_that_cannot_train_is_refused(steps, error) -> None:
    with pytest.raises(ValueError, match=error):
        render_trajectory(CharTemplate(), trajectory(*steps))


def test_a_template_that_drops_earlier_turns_trains_each_turn_as_its_call_rendered_it() -> None:
    first, second = render_trajectory(
        CharTemplate(drop_history=True),
        trajectory(step("user", "q"), step("agent", "a"), step("user", "r"), step("agent", "b"), step("agent", "c")),
    )
    # The second call's prompt drops "a", so it starts a segment; the third call's prompt extends the second's.
    assert (first.tokens, first.loss_mask) == ([2, 213, 9, 197], [1])
    assert second.tokens == [2, 213, 2, 214, 9, 198, 9, 199]
    assert second.loss_mask == [1, 0, 1]


def test_leading_system_and_developer_messages_train_as_the_one_system_message_that_was_served() -> None:
    # A client may send both a system and a developer message, and the served prompt folds them into one, so a
    # template that refuses a later system message still renders the sample.
    (folded,) = render_trajectory(
        CharTemplate(),
        trajectory(
            step("system", "Be brief."),
            step("developer", "Answer in French."),
            step("user", "q"),
            step("agent", "a"),
        ),
    )
    (served,) = render_trajectory(
        CharTemplate(),
        trajectory(step("system", "Be brief.\n\nAnswer in French."), step("user", "q"), step("agent", "a")),
    )
    assert folded.tokens == served.tokens
    assert folded.loss_mask == served.loss_mask


def test_normalize_messages_for_template_folds_the_leading_system_messages() -> None:
    assert normalize_messages_for_template(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "developer", "content": "Answer in French."},
            {"role": "user", "content": "hello"},
        ]
    ) == [
        {"role": "system", "content": "Be brief.\n\nAnswer in French."},
        {"role": "user", "content": "hello"},
    ]


def test_a_template_that_rewrites_a_turns_own_prompt_is_refused() -> None:
    class RewritesPrompt(CharTemplate):
        def render(self, messages, tools, *, prompt):
            return super().render(messages, tools, prompt=prompt)[int(not prompt) :]

    with pytest.raises(ValueError, match="prefix extension of its generation prompt"):
        render_trajectory(RewritesPrompt(), trajectory(step("user", "q"), step("agent", "a")))


def test_a_rendered_trajectory_has_a_prompt_and_trained_tokens() -> None:
    with pytest.raises(ValueError, match="prompt and one or more trained tokens"):
        RenderedTrajectory([1, 2], [1, 1])


def teacher_sample(teacher: TeacherRequest | None, *steps: dict[str, Any]) -> TrajectorySample:
    sample = TrajectorySample(trajectory(*(steps or (step("user", "q"), step("agent", "ab")))))
    return sample if teacher is None else sample.with_metadata(teacher=teacher.as_json())


def test_a_teacher_reads_its_request_then_the_students_reply_tokens() -> None:
    demonstration = TeacherRequest([{"role": "user", "content": "q!"}], max_prompt_tokens=3)
    own = TeacherRequest()
    data, left_out = rendered_job_data(
        JobData("d", (teacher_sample(demonstration), teacher_sample(own), teacher_sample(None))), CharTemplate()
    )
    assert left_out == ()
    with_request, with_own, plain = data.samples
    # The request "q!" renders as [2, 213, 133, 9], cut to 3 tokens, then the student's reply tokens.
    assert with_request.training["teacher_tokens"] == [2, 213, 133, 197, 198]
    assert with_own.training["teacher_tokens"] == with_own.training["tokens"] == [2, 213, 9, 197, 198]
    assert "teacher_tokens" not in plain.training


def test_sampled_ids_apply_only_to_a_teacher_scoring_the_same_single_call() -> None:
    steps = (
        step("user", "q"),
        step("agent", "a", is_copied_context=True),
        step("user", "r"),
        step("agent", "b", metrics={"prompt_token_ids": [31, 32], "completion_token_ids": [41, 42]}),
    )
    own = teacher_sample(TeacherRequest(max_tokens=4), *steps)
    requested = [{"payload": {"return_token_ids": True}}]
    exact = own.with_metadata(records=requested)
    demonstration = TeacherRequest([{"role": "user", "content": "hint"}])
    samples = (
        exact,
        exact.with_metadata(max_tokens=3),
        exact.with_metadata(teacher=TeacherRequest(max_tokens=3).as_json()),
        teacher_sample(None, *steps).with_metadata(records=requested),
        teacher_sample(demonstration, *steps).with_metadata(records=requested),
        teacher_sample(TeacherRequest(), *steps),
        teacher_sample(TeacherRequest(), *steps).with_metadata(records=[{"payload": {"return_token_ids": False}}]),
        teacher_sample(TeacherRequest(), *steps).with_metadata(records=requested * 2),
    )
    data, left_out = rendered_job_data(JobData("d", samples), CharTemplate())
    assert left_out == (1, 2)
    sampled, *text_samples = data.samples
    assert sampled.training["tokens"] == sampled.training["teacher_tokens"] == [31, 32, 41, 42]
    assert sampled.training["loss_mask"] == [1, 1]
    for sample in text_samples:
        assert sample.training["tokens"] == [2, 213, 9, 197, 2, 214, 9, 198]


def test_sampled_ids_apply_to_teacher_candidates_that_all_read_the_students_own_sequence() -> None:
    steps = (
        step("user", "q"),
        step("agent", "b", metrics={"prompt_token_ids": [31, 32], "completion_token_ids": [41, 42]}),
    )
    requested = [{"payload": {"return_token_ids": True}}]
    anchor = {"hint": "", **TeacherRequest().as_json()}
    hinted = {"hint": "h", **TeacherRequest([{"role": "user", "content": "qh"}]).as_json()}
    base = TrajectorySample(trajectory(*steps)).with_metadata(records=requested)
    anchors = base.with_metadata(teacher_candidates=[anchor])
    mixed = base.with_metadata(teacher_candidates=[hinted, anchor])
    data, left_out = rendered_job_data(JobData("d", (anchors, mixed)), CharTemplate())
    assert left_out == ()
    sampled, text = data.samples
    # An anchor alone scores the student's own sampled tokens, as a singular own-sequence teacher does.
    assert sampled.training["tokens"] == [31, 32, 41, 42]
    assert sampled.training["teacher_candidates"] == [{"hint": "", "teacher_tokens": [31, 32, 41, 42]}]
    # With a hint among them, the student renders from the template, as before.
    assert text.training["tokens"] == [2, 213, 9, 198]


@pytest.mark.parametrize("reason", ["abort", "content_filter", "refusal", "error"])
def test_failed_replies_do_not_train_even_with_sampled_ids(reason: str) -> None:
    metrics = {"prompt_token_ids": [1], "completion_token_ids": [2], "extra": {"finish_reason": reason}}
    sample = teacher_sample(TeacherRequest(), step("user", "q"), step("agent", "a", metrics=metrics))
    sample = sample.with_metadata(records=[{"payload": {"return_token_ids": True}}])
    result = render_job_data(JobData("d", (sample,)), CharTemplate())
    assert result.data.samples == ()
    assert result.left_out == {0: f"the sampled reply ended abnormally (finish reason: {reason})"}


@pytest.mark.parametrize("field", ["prompt_token_ids", "completion_token_ids"])
@pytest.mark.parametrize("ids", [None, [], [True], [-1]])
def test_requested_token_ids_cannot_silently_fall_back_to_text(field: str, ids: list[int] | None) -> None:
    metrics = {"prompt_token_ids": [1], "completion_token_ids": [2], field: ids}
    sample = teacher_sample(TeacherRequest(), step("user", "q"), step("agent", "a", metrics=metrics))
    sample = sample.with_metadata(records=[{"payload": {"return_token_ids": True}}])
    data, left_out = rendered_job_data(JobData("d", (sample, teacher_sample(TeacherRequest()))), CharTemplate())
    assert left_out == (0,) and len(data.samples) == 1


@pytest.mark.parametrize(("index", "bad_step"), [(0, {}), (1, {}), (0, None), (0, {"source": 42})])
def test_a_malformed_step_only_excludes_its_own_sample_when_using_token_ids(index: int, bad_step: object) -> None:
    metrics = {"prompt_token_ids": [1], "completion_token_ids": [2]}
    steps = [step("user", "q"), step("agent", "a", metrics=metrics)]
    requested = [{"payload": {"return_token_ids": True}}]
    good = teacher_sample(TeacherRequest(), *steps).with_metadata(records=requested)
    malformed = trajectory(*steps)
    malformed["steps"][index] = bad_step
    bad = TrajectorySample(malformed).with_metadata(teacher=TeacherRequest().as_json(), records=requested)

    data, left_out = rendered_job_data(JobData("d", (bad, good)), CharTemplate())

    assert left_out == (0,)
    (kept,) = data.samples
    assert kept.training["tokens"] == kept.training["teacher_tokens"] == [1, 2]


@pytest.mark.parametrize("record", [None, {"payload": None}])
def test_a_malformed_captured_record_only_excludes_its_own_sample(record: object) -> None:
    metrics = {"prompt_token_ids": [1], "completion_token_ids": [2]}
    sample = teacher_sample(TeacherRequest(), step("user", "q"), step("agent", "a", metrics=metrics))
    bad = sample.with_metadata(records=[record])
    good = sample.with_metadata(records=[{"payload": {"return_token_ids": True}}])

    data, left_out = rendered_job_data(JobData("d", (bad, good)), CharTemplate())

    assert left_out == (0,)
    (kept,) = data.samples
    assert kept.training["tokens"] == kept.training["teacher_tokens"] == [1, 2]


def test_a_single_record_needs_one_final_agent_reply_to_train_on_sampled_ids() -> None:
    metrics = {"prompt_token_ids": [1], "completion_token_ids": [2]}
    steps = (step("user", "q"), step("agent", "a"), step("user", "r"), step("agent", "b", metrics=metrics))
    requested = [{"payload": {"return_token_ids": True}}]
    several = teacher_sample(TeacherRequest(), *steps).with_metadata(records=requested)
    missing = teacher_sample(TeacherRequest(), step("user", "q")).with_metadata(records=requested)
    data, left_out = rendered_job_data(JobData("d", (several, missing)), CharTemplate())
    assert left_out == (0, 1) and data.samples == ()


def test_a_sample_without_a_usable_teacher_candidate_says_why_each_one_drops() -> None:
    class HintRefusingTemplate(CharTemplate):
        def render(self, messages, tools, *, prompt):
            if messages[0]["content"] == "refused":
                raise ValueError("the template refuses it")
            return super().render(messages, tools, prompt=prompt)

    refused = {"hint": "a", **TeacherRequest([{"role": "user", "content": "refused"}]).as_json()}
    too_long = {"hint": "b", **TeacherRequest([{"role": "user", "content": "qh"}], max_tokens=1).as_json()}
    sample = TrajectorySample(trajectory(step("user", "q"), step("agent", "b")))
    samples = tuple(sample.with_metadata(teacher_candidates=some) for some in ([refused], [refused, too_long]))

    result = render_job_data(JobData("d", samples), HintRefusingTemplate())

    # A limit is named only when a candidate is over it.
    assert result.left_out == {
        0: "no teacher candidate can be used: the template refuses it (1)",
        1: "no teacher candidate can be used: the template refuses it (1); "
        "its sequence is longer than its max_tokens, 1 (1)",
    }


def test_a_teacher_sequence_over_its_limit_and_an_unrenderable_trajectory_are_left_out() -> None:
    samples = (
        teacher_sample(TeacherRequest(max_tokens=4)),
        teacher_sample(None, step("agent", "a")),
        teacher_sample(None),
    )
    data, left_out = rendered_job_data(JobData("d", samples), CharTemplate())
    assert left_out == (0, 1) and len(data.samples) == 1


def test_each_segment_becomes_a_sample_and_a_teacher_sample_with_segments_is_left_out() -> None:
    steps = (step("user", "q"), step("agent", "a"), step("user", "r"), step("agent", "b"))
    data, left_out = rendered_job_data(
        JobData("d", (teacher_sample(None, *steps), teacher_sample(TeacherRequest(), *steps))),
        CharTemplate(drop_history=True),
    )
    assert left_out == (1,)
    assert [sample.training["segment"] for sample in data.samples] == [
        {"index": 0, "count": 2},
        {"index": 1, "count": 2},
    ]
    assert [sample.training["tokens"] for sample in data.samples] == [[2, 213, 9, 197], [2, 213, 2, 214, 9, 198]]


def test_a_sample_renders_with_the_template_arguments_of_its_recorded_request() -> None:
    record = AgentRecord.create(
        agent_record_id="call",
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={
            "messages": [{"role": "user", "content": "q"}],
            "chat_template_kwargs": {"enable_thinking": False},
            "response": {"choices": [{"message": {"role": "assistant", "content": "a"}}]},
        },
    )
    template = CharTemplate()
    _, left_out = rendered_job_data(JobData("d", (make_trajectory((record,), 1.0),)), template)
    assert left_out == () and template.arguments == {"enable_thinking": False}


def test_a_recorded_trajectory_whose_only_reply_was_truncated_is_left_out() -> None:
    def record(finish_reason: str) -> AgentRecord:
        return AgentRecord.create(
            agent_record_id=f"call-{finish_reason}",
            scenario="s",
            request_type=RequestType.INFERENCE,
            payload={
                "messages": [{"role": "user", "content": "q"}],
                "response": {
                    "choices": [{"message": {"role": "assistant", "content": "a"}, "finish_reason": finish_reason}]
                },
            },
        )

    samples = (make_trajectory((record("stop"),), 1.0), make_trajectory((record("length"),), 1.0))
    assert samples[1].trajectory["steps"][-1]["metrics"] == {"extra": {"finish_reason": "length"}}
    rendered, left_out = rendered_job_data(JobData("d", samples), CharTemplate())
    assert left_out == (1,) and len(rendered.samples) == 1
    # The reason names how the reply ended, so a person can raise the token limit of the calls.
    result = render_job_data(JobData("d", (samples[1], samples[1], *samples)), CharTemplate())
    assert tuple(result.left_out) == (0, 1, 3) and len(result.data.samples) == 1
    assert "finish reasons of the abnormal ends: length" in result.reasons() and result.reasons().endswith("(3)")


def test_the_times_that_one_trajectory_trains_render_once() -> None:
    class CountingTemplate(CharTemplate):
        calls = 0

        def render(self, *args: Any, **kwargs: Any) -> Any:
            type(self).calls += 1
            return super().render(*args, **kwargs)

    document = trajectory(step("user", "hi"), step("agent", "yo"))
    once = JobData("d", (TrajectorySample(document, group_id="g"),))
    rendered_job_data(once, CountingTemplate())
    calls = CountingTemplate.calls
    assert calls > 0
    copies = tuple(
        TrajectorySample(document, group_id=group, source_agent_record_ids=(f"record of {group}",))
        for group in ("g", "g#2", "g#3")
    )
    data, left_out = rendered_job_data(JobData("d", copies), CountingTemplate())
    assert CountingTemplate.calls == 2 * calls
    assert left_out == ()
    assert [sample.group_id for sample in data.samples] == ["g", "g#2", "g#3"]
    assert [sample.source_agent_record_ids for sample in data.samples] == [
        sample.source_agent_record_ids for sample in copies
    ]
    assert data.samples[0].training["tokens"] == data.samples[2].training["tokens"]


class EndOfTurnTemplate(CharTemplate):
    """A ``CharTemplate`` that closes every assistant message with an explicit end-of-turn token (``99``)."""

    EOT = 99

    def render(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None, *, prompt: bool
    ) -> list[int]:
        self.tools.append(tools)
        tokens = [8] if tools else []
        for message in messages:
            role_id = {"system": 1, "user": 2, "assistant": 9, "tool": 4}[message["role"]]
            tokens += [role_id, *(100 + ord(char) for char in message["content"])]
            if message["role"] == "assistant":
                tokens.append(self.EOT)
        return tokens + ([9] if prompt else [])


@pytest.mark.parametrize(
    ("response", "expected_reason", "expected_stop"),
    [
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": 151645}},
                    }
                ]
            },
            "stop",
            None,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": "stop", "stop_reason": None},
                    }
                ]
            },
            "stop",
            None,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": "stop", "stop_reason": 151645},
                    }
                ]
            },
            "stop",
            None,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": "\nObservation:"}},
                    }
                ]
            },
            "stop_sequence",
            "\nObservation:",
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": "stop", "stop_reason": "\nObservation:"},
                    }
                ]
            },
            "stop_sequence",
            "\nObservation:",
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "stop_reason": "\nObservation:",
                    }
                ]
            },
            "stop_sequence",
            "\nObservation:",
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "stop_reason": "",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": ""}},
                    }
                ]
            },
            "stop",
            None,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "tool_calls",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": "END"}},
                    }
                ]
            },
            "stop_sequence",
            "END",
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "tool_calls",
                        "stop_reason": "\nObservation:",
                    }
                ]
            },
            "stop_sequence",
            "\nObservation:",
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "tool_calls",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": 151645}},
                    }
                ]
            },
            "tool_calls",
            None,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": {"type": "abort", "matched": "END"}},
                        "stop_reason": "END",
                    }
                ]
            },
            "stop",
            None,
        ),
    ],
    ids=[
        "sglang-eos-id",
        "vllm-eos-none",
        "vllm-stop-token-id",
        "sglang-stop-string",
        "vllm-meta-stop-string",
        "vllm-direct-stop-string",
        "empty-stop-string",
        "sglang-tool-calls-stop-string",
        "vllm-direct-tool-calls-stop-string",
        "tool-calls-eos-id",
        "meta-abort-blocks-stop-reason",
    ],
)
def test_matched_stop_string_and_response_finish_reason(
    response: dict[str, Any], expected_reason: str, expected_stop: str | None
) -> None:
    assert matched_stop_string(response["choices"][0]) == expected_stop
    assert response_finish_reason(response) == expected_reason


@pytest.mark.parametrize(
    ("response", "trains"),
    [
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": 151645}},
                    }
                ]
            },
            True,
        ),
        (
            {"choices": [{"message": {"role": "assistant", "content": "a"}, "finish_reason": "length"}]},
            False,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": "\nObservation:"}},
                    }
                ]
            },
            False,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": "stop", "stop_reason": "\nObservation:"},
                    }
                ]
            },
            False,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "stop_reason": "\nObservation:",
                    }
                ]
            },
            False,
        ),
        (
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "a"}],
                "stop_reason": "stop_sequence",
                "stop_sequence": "\nObservation:",
            },
            False,
        ),
        (
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "tool_calls",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": "\nObservation:"}},
                    }
                ]
            },
            False,
        ),
        (
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "a"}],
                "stop_reason": "tool_use",
                "stop_sequence": "\nObservation:",
            },
            False,
        ),
        (
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "a"}],
                "stop_reason": "max_tokens",
                "stop_sequence": "\nObservation:",
            },
            False,
        ),
    ],
    ids=[
        "eos-stop-trains",
        "length-excluded",
        "sglang-stop-string-excluded",
        "vllm-meta-stop-string-excluded",
        "vllm-direct-stop-string-excluded",
        "anthropic-stop-sequence-excluded",
        "tool-calls-stop-string-excluded",
        "anthropic-tool-use-stop-sequence-excluded",
        "anthropic-max-tokens-with-stop-sequence",
    ],
)
def test_stop_string_reply_does_not_train_unsampled_eot(response: dict[str, Any], trains: bool) -> None:
    record = AgentRecord.create(
        agent_record_id="call",
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={"messages": [{"role": "user", "content": "q"}], "response": response},
    )
    sample = make_trajectory((record,), 1.0)
    result = render_job_data(JobData("d", (sample,)), EndOfTurnTemplate())
    if trains:
        assert result.left_out == {}
        (rendered,) = result.data.samples
        assert rendered.training["tokens"] == [2, 213, 9, 197, EndOfTurnTemplate.EOT]
        assert rendered.training["loss_mask"] == [1, 1]
    else:
        if response.get("choices", [{}])[0].get("finish_reason") == "length":
            expected = "length"
        elif response.get("stop_reason") == "max_tokens":
            expected = "max_tokens"
        else:
            expected = "stop_sequence"
        assert sample.trajectory["steps"][-1]["metrics"] == {"extra": {"finish_reason": expected}}
        assert result.data.samples == ()
        assert f"finish reasons of the abnormal ends: {expected}" in result.reasons()


def test_stop_string_turn_stays_context_only_while_later_normal_turn_trains() -> None:
    stop_response = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "b"},
                "finish_reason": "stop",
                "meta_info": {"finish_reason": {"type": "stop", "matched": "\nObservation:"}},
            }
        ]
    }
    normal_response = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "c"},
                "finish_reason": "stop",
                "meta_info": {"finish_reason": {"type": "stop", "matched": 151645}},
            }
        ]
    }
    first = AgentRecord.create(
        agent_record_id="call-1",
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={
            "messages": [{"role": "user", "content": "q"}],
            "response": {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "meta_info": {"finish_reason": {"type": "stop", "matched": 151645}},
                    }
                ]
            },
        },
    )
    second = AgentRecord.create(
        agent_record_id="call-2",
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "r"},
            ],
            "response": stop_response,
        },
    )
    third = AgentRecord.create(
        agent_record_id="call-3",
        scenario="s",
        request_type=RequestType.INFERENCE,
        payload={
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "r"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "t"},
            ],
            "response": normal_response,
        },
    )
    (rendered,) = render_trajectory(EndOfTurnTemplate(), make_trajectory((first, second, third), 1.0).trajectory)
    eot = EndOfTurnTemplate.EOT
    # Turn 1 ("a", EOT) trains; turn 2 ("b", EOT) is stop_sequence context (mask 0); turn 3 ("c", EOT) trains.
    assert rendered.tokens == [2, 213, 9, 197, eot, 2, 214, 9, 198, eot, 2, 216, 9, 199, eot]
    assert rendered.loss_mask == [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]


def test_sampled_student_sequence_accepts_stop_sequence_without_appending_eot() -> None:
    metrics = {
        "prompt_token_ids": [31, 32],
        "completion_token_ids": [41, 42],
        "extra": {"finish_reason": "stop_sequence"},
    }
    sample = teacher_sample(TeacherRequest(), step("user", "q"), step("agent", "a", metrics=metrics))
    sample = sample.with_metadata(records=[{"payload": {"return_token_ids": True}}])
    result = render_job_data(JobData("d", (sample,)), EndOfTurnTemplate())
    assert result.left_out == {}
    (rendered,) = result.data.samples
    assert rendered.training["tokens"] == rendered.training["teacher_tokens"] == [31, 32, 41, 42]
    assert rendered.training["loss_mask"] == [1, 1]
