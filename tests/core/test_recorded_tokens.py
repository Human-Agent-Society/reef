"""A recorded reply of the scenario's own model trains on the token IDs that its call recorded."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

import pytest

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import (
    RenderedJobData,
    TeacherRequest,
    TokenizerChatTemplate,
    TokenSources,
    render_job_data,
    render_trajectory,
)
from reef.core.trajectory.source_calls import CallSettings, SampledTokens, SourceCall
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from tests.support.chat_templates import CharTemplate


class SmallVocabulary(CharTemplate):
    """``CharTemplate`` of a tokenizer with 1,000 IDs, which counts its renders."""

    vocabulary_size = 1000
    renders = 0

    def render(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None, *, prompt: bool
    ) -> list[int]:
        self.renders += 1
        return super().render(messages, tools, prompt=prompt)


Call = tuple[list[int] | None, list[int] | None]


def conversation(
    *calls: Call, artifacts: Sequence[str | None] = (), reasons: Mapping[int, str] | None = None
) -> TrajectorySample:
    """A conversation whose call ``i`` asks a letter and answers a capital one, and recorded the prompt and reply IDs
    ``calls[i]``. The artifact ``artifacts[i]`` answered it, by default ``model``; ``reasons`` are finish reasons."""
    messages: list[dict[str, Any]] = []
    records = []
    for index, (prompt_ids, reply_ids) in enumerate(calls):
        messages = [*messages, {"role": "user", "content": chr(ord("a") + index)}]
        reply = {"role": "assistant", "content": chr(ord("A") + index)}
        choice = {"message": reply, "token_ids": reply_ids, "finish_reason": (reasons or {}).get(index, "stop")}
        response = {"choices": [choice], "prompt_token_ids": prompt_ids}
        artifact = artifacts[index] if artifacts else "model"
        payload = {"messages": messages, "return_token_ids": True, "response": response}
        records.append(
            AgentRecord(f"c{index}", "s", RequestType.INFERENCE, payload, float(index), artifact_id=artifact)
        )
        messages = [*messages, reply]
    return make_trajectory(records, 1.0)


def rendered(sample: TrajectorySample, template: CharTemplate | None = None) -> RenderedJobData:
    return render_job_data(JobData("d", (sample,)), template or SmallVocabulary())


def rows(result: RenderedJobData) -> list[tuple[list[int], list[int]]]:
    assert not result.left_out
    samples = [sample for sample in result.data.samples if isinstance(sample, TrajectorySample)]
    return [(sample.training["tokens"], sample.training["loss_mask"]) for sample in samples]


def text_row(sample: TrajectorySample) -> tuple[list[int], list[int]]:
    """The one row of ``sample`` rendered from its text."""
    (segment,) = render_trajectory(CharTemplate(), sample.trajectory)
    return segment.tokens, segment.loss_mask


def test_calls_whose_prompts_extend_each_other_train_as_one_row_of_the_recorded_ids() -> None:
    template = SmallVocabulary()
    result = rendered(conversation(([31], [41, 42]), ([31, 41, 42, 32, 33], [43])), template)
    assert rows(result) == [([31, 41, 42, 32, 33, 43], [1, 1, 0, 0, 1])]
    assert result.sources == TokenSources(recorded_tokens=3)
    assert template.renders == 0


def test_a_prompt_that_drops_earlier_tokens_starts_a_row_with_its_full_recorded_prompt() -> None:
    # The second prompt lost the reasoning (41) of the first reply, and the third is a compacted history.
    result = rendered(conversation(([31], [41, 42]), ([31, 42, 32], [43]), ([39], [44, 45])))
    assert rows(result) == [([31, 41, 42], [1, 1]), ([31, 42, 32, 43], [1]), ([39, 44, 45], [1, 1])]
    assert [sample.training["segment"]["index"] for sample in result.data.samples] == [0, 1, 2]
    assert result.sources == TokenSources(recorded_tokens=5, prompt_splits=2)


def test_a_call_without_ids_trains_on_its_text_in_a_row_of_its_own() -> None:
    template = CharTemplate()
    sample = conversation(([31], [41]), (None, None), ([31, 41, 32, 42, 33], [43]))
    result = rendered(sample, template)
    text = [2, 197, 9, 165, 2, 198, 9, 166]
    assert rows(result) == [([31, 41], [1]), (text, [1]), ([31, 41, 32, 42, 33, 43], [1])]
    # A change of the source starts a row, and it is no split of a prompt.
    assert result.sources == TokenSources(recorded_tokens=2, rendered_tokens=1)
    assert result.sources.metrics() == {
        "trained_tokens_recorded": 2,
        "trained_tokens_rendered": 1,
        "prompt_split_segments": 0,
    }


@pytest.mark.parametrize(
    "ids",
    [
        ([31], None),
        (None, [41]),
        ([31], []),
        ([31], [True]),
        ([31], [41.0]),
        ([-1], [41]),
        ([31], [1000]),
        ([1000], [41]),
    ],
)
def test_invalid_ids_and_ids_outside_the_vocabulary_fall_back_to_text(ids: Any) -> None:
    sample = conversation(ids)
    assert rows(rendered(sample)) == [text_row(sample)]


def test_the_ids_of_another_model_never_train() -> None:
    provider = conversation(([31], [41]), artifacts=[None])
    assert rows(rendered(provider)) == [text_row(provider)]
    # The other calls of the conversation keep their IDs.
    mixed = conversation(([31], [41]), ([51], [61]), ([31, 41, 32], [43]), artifacts=["m1", None, "m2"])
    (first, _), (provided, _), (last, _) = rows(rendered(mixed))
    assert (first, last) == ([31, 41], [31, 41, 32, 43])
    assert not {51, 61} & set(provided)


def test_a_reply_that_trains_from_text_only_ignores_its_ids() -> None:
    sample = conversation(([31], [41]))
    corrected = sample.with_metadata(policy_sampled=False)
    assert rows(rendered(corrected)) == [text_row(sample)]
    scored = sample.with_metadata(teacher=TeacherRequest().as_json())
    assert rows(rendered(scored)) == [([31, 41], [1])]
    assert rows(rendered(scored.with_metadata(policy_sampled=False))) == [text_row(sample)]
    request = TeacherRequest([{"role": "user", "content": "hint"}])
    assert rows(rendered(sample.with_metadata(teacher=request.as_json()))) == [text_row(sample)]


def test_the_same_replies_train_with_and_without_recorded_ids() -> None:
    """Each mix of finish reasons and of calls with IDs: a reply that did not end normally trains neither way."""
    ids: list[Call] = [([31], [41]), ([31, 41, 32], [42]), ([31, 41, 32, 42, 33], [43])]
    for reasons in product(("stop", "length", "stop_sequence"), repeat=3):
        ended = [reason == "stop" for reason in reasons]
        for recorded in product((False, True), repeat=3):
            calls = [call if keeps else (None, None) for call, keeps in zip(ids, recorded, strict=True)]
            result = rendered(conversation(*calls, reasons=dict(enumerate(reasons))))
            if not any(ended):
                assert set(result.left_out) == {0}
                continue
            trained = [
                token
                for tokens, mask in rows(result)
                for token, trains in zip(tokens[-len(mask) :], mask, strict=True)
                if trains
            ]
            expected = [
                41 + index if recorded[index] else 100 + ord("A") + index for index in range(3) if ended[index]
            ]
            assert trained == expected, (reasons, recorded)


def test_a_reply_with_several_steps_trains_its_ids_once_and_only_when_each_step_trains() -> None:
    def step(message: str, **fields: Any) -> dict[str, Any]:
        return {"source": "agent", "message": message, **fields}

    last = step(
        "B",
        metrics={"prompt_token_ids": [31], "completion_token_ids": [41, 42]},
        extra={"reef": {"agent_record_id": "c"}},
    )
    broken = {"tool_call_id": "t", "function_name": "f", "arguments": {"raw_arguments": "{"}}
    records = [{"agent_record_id": "c", "artifact_id": "model", "payload": {}}]

    def sample(first: dict[str, Any]) -> TrajectorySample:
        steps = [{"source": "user", "message": "a"}, first, last]
        document = {
            "schema_version": "ATIF-v1.7",
            "agent": {},
            "steps": steps,
            "extra": {"reef": {"records": records}},
        }
        return TrajectorySample(document)

    assert rows(rendered(sample(step("A")))) == [([31, 41, 42], [1, 1])]
    wrapped = {"reef": {"wrapped_arguments": True}}
    partly = sample(step("A", tool_calls=[{**broken, "extra": wrapped}]))
    assert rows(rendered(partly)) == [text_row(partly)]


def test_the_tokenizer_gives_the_vocabulary_size() -> None:
    class Tokenizer:
        def __len__(self) -> int:
            return 7

    assert TokenizerChatTemplate(Tokenizer()).vocabulary_size == 7
    assert TokenizerChatTemplate(object()).vocabulary_size is None
    assert CharTemplate().vocabulary_size is None


def test_sampled_tokens_and_source_calls_check_their_values() -> None:
    assert SampledTokens([1, 2], 1, 2, 2).fits(None) and SampledTokens([1, 2], 1, 2, 2).fits(3)
    assert not SampledTokens([1, 3], 1, 2, 3).fits(3)
    with pytest.raises(ValueError, match="samples one or more tokens"):
        SampledTokens([1], 1, 1, 1)
    with pytest.raises(ValueError, match="must not be empty"):
        SourceCall("", CallSettings({}, None))
