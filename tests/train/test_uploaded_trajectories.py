"""Uploaded trajectories in a training job: which ones can train, and the tokens that they train.

Everything here is torch/ray free. An upload stays an ATIF trajectory in the job's data. The training component renders
it with its model's chat template (``rendered_job_data``); here that template is a fake Hugging Face tokenizer in a
``TokenizerChatTemplate``, so neither transformers nor model files are needed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.control.trainers.memory_store import memory_data_store
from reef.control.trainers.request_job_data import RequestInputs, RequestJobData
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.rendering import (
    TokenizerChatTemplate,
    render_job_data,
    render_trajectory,
    rendered_job_data,
    trained_turns,
)
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.items import NewItem
from reef.storage.scenario.samples import memory_samples

GENERATION_PROMPT = 900
END_OF_TURN = 901


class TurnTokenizer:
    """A Hugging Face tokenizer fake with one ID per character, a generation prompt, and an end-of-turn ID.

    An assistant turn renders as the generation prompt, its content, its tool
    call names, and the end-of-turn ID, so the generation prompt is a prefix
    of the conversation with the assistant turn.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[list[Mapping[str, Any]], Sequence[Any] | None, bool]] = []
        self.template_kwargs: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, Any]],
        tools: Sequence[Any] | None = None,
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = True,
        **template_kwargs: Any,
    ) -> list[int] | dict[str, list[int]]:
        self.calls.append((list(conversation), tools, add_generation_prompt))
        self.template_kwargs.append(template_kwargs)
        ids: list[int] = []
        for message in conversation:
            if message["role"] == "assistant":
                ids.append(GENERATION_PROMPT)
            ids.extend(self.text_ids(message))
            if message["role"] == "assistant":
                ids.append(END_OF_TURN)
        if add_generation_prompt:
            ids.append(GENERATION_PROMPT)
        return ids if not return_dict else {"input_ids": ids}

    @staticmethod
    def text_ids(message: Mapping[str, Any]) -> list[int]:
        text = str(message.get("content") or "")
        text += "".join(call["function"]["name"] for call in message.get("tool_calls") or ())
        return [ord(character) for character in text]


@pytest.fixture
def tokenizer() -> TurnTokenizer:
    return TurnTokenizer()


def render_job(data: JobData, tokenizer: TurnTokenizer) -> JobData:
    """``data`` as the training component trains it: every sample rendered, none left out."""
    rendered, left_out = rendered_job_data(data, TokenizerChatTemplate(tokenizer))
    assert left_out == ()
    return rendered


def rendered_sample(sample: TrajectorySample, tokenizer: TurnTokenizer) -> Mapping[str, Any]:
    (rendered,) = render_job(JobData("science:data:1", (sample,)), tokenizer).samples
    assert isinstance(rendered, TrajectorySample)
    return rendered.training


def left_out_positions(sample: TrajectorySample, tokenizer: TurnTokenizer) -> tuple[int, ...]:
    return rendered_job_data(JobData("science:data:1", (sample,)), TokenizerChatTemplate(tokenizer))[1]


def upload_of(*steps: Mapping[str, Any]) -> TrajectorySample:
    return TrajectorySample(
        {"schema_version": "ATIF-v1.4", "session_id": "u", "agent": {"name": "a"}, "steps": list(steps)}
    )


ASK = {"step_id": 1, "source": "user", "message": "Boil?"}
CALL = {
    "step_id": 2,
    "source": "agent",
    "message": "Look",
    "tool_calls": [{"tool_call_id": "c1", "function_name": "search", "arguments": {"q": "boil"}}],
    "observation": {"results": [{"source_call_id": "c1", "content": "100"}]},
}
ANSWER = {"step_id": 3, "source": "agent", "message": "100 C"}
THANKS = {"step_id": 4, "source": "user", "message": "Thanks"}
ASK_IDS = TurnTokenizer.text_ids({"content": "Boil?"})
LOOK_IDS = TurnTokenizer.text_ids({"content": "Look", "tool_calls": [{"function": {"name": "search"}}]})
OBSERVATION_IDS = TurnTokenizer.text_ids({"content": "100"})


@pytest.mark.property
@given(st.text(alphabet=" abcXYZé雪🍄0123456789", min_size=1, max_size=32))
@example("100 C")
def test_copied_turns_keep_their_context_tokens_but_lose_their_training_targets(text: str) -> None:
    tokenizer = TurnTokenizer()
    answer = {**ANSWER, "message": text}
    target = [*map(ord, text), END_OF_TURN]
    call = [*ASK_IDS, GENERATION_PROMPT, *LOOK_IDS, END_OF_TURN]
    tokens = [*call, *OBSERVATION_IDS, GENERATION_PROMPT, *target]
    uploaded = upload_of(ASK, CALL, answer, THANKS)
    trained_turns(uploaded.trajectory, keep_images=True)
    full = rendered_sample(uploaded, tokenizer)
    assert full["tokens"] == tokens and "rollout_log_probs" not in full
    assert full["loss_mask"] == [1] * (len(LOOK_IDS) + 1) + [0] * (len(OBSERVATION_IDS) + 1) + [1] * len(target)
    template = TokenizerChatTemplate(tokenizer)
    (last,) = render_trajectory(template, upload_of(ASK, {**CALL, "is_copied_context": True}, answer).trajectory)
    assert last.tokens == tokens and last.loss_mask == [1] * len(target)
    (first,) = render_trajectory(template, upload_of(ASK, CALL, {**answer, "is_copied_context": True}).trajectory)
    assert first.tokens == call and first.loss_mask == [1] * (len(LOOK_IDS) + 1)
    assert sum(full["loss_mask"]) == sum(first.loss_mask) + sum(last.loss_mask)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        ((ASK, THANKS), "needs one or more agent steps"),
        ((ASK, {**ANSWER, "is_copied_context": True}), "copied context steps and steps whose call ended abnormally"),
        ((ASK, {**ANSWER, "is_copied_context": "yes"}), "is_copied_context must be a boolean"),
        ((ANSWER, THANKS), "needs a system or user step before its first trained agent step"),
        (({"step_id": 1, "message": "no source"},), "string source"),
        ((ASK, {**CALL, "tool_calls": [{"tool_call_id": "c1"}]}), "tool_calls must be objects"),
        (({**ASK, "message": [{"type": "image"}]}, ANSWER), "image part needs source.path"),
        ((ASK, {**ANSWER, "observation": "ok"}), "observation must be an object"),
    ],
)
def test_a_bad_upload_is_isolated_at_every_position_of_a_rendered_job(steps, reason, tokenizer) -> None:
    bad = upload_of(*steps)
    with pytest.raises(ValueError, match=reason):
        trained_turns(bad.trajectory, keep_images=True)
    valid = [upload_of(ASK, {**ANSWER, "message": text}) for text in ("first", "last")]
    template = TokenizerChatTemplate(tokenizer)
    expected = render_job(JobData("science:data:1", tuple(valid)), tokenizer)
    for index in range(len(valid) + 1):
        mixed = (*valid[:index], bad, *valid[index:])
        result = render_job_data(JobData("science:data:1", mixed), template)
        assert list(result.left_out) == [index]
        assert reason in result.left_out[index]
        assert result.data.samples == expected.samples, index


@pytest.mark.integration
def test_requested_uploads_keep_segment_targets_when_an_oversized_neighbor_is_omitted(
    tokenizer: TurnTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The upload names the limit; the component leaves out a sample that renders longer.
    long = upload_of(ASK, ANSWER).with_metadata(max_tokens=5)
    assert left_out_positions(long, tokenizer) == (0,)
    render = tokenizer.apply_chat_template

    def drops_earlier_turns(conversation, **options):
        # Like a template that strips earlier turns' reasoning: the whole conversation renders its first turn shorter.
        ids = render(conversation, **options)
        return ids[1:] if len(conversation) > 2 else ids

    monkeypatch.setattr(tokenizer, "apply_chat_template", drops_earlier_turns)
    # The answer's call rendered the first turn shorter, so each turn trains in a segment of its own.
    sample = upload_of(ASK, CALL, ANSWER)
    segments = render_trajectory(TokenizerChatTemplate(tokenizer), sample.trajectory)
    assert len(segments) == 2 and left_out_positions(sample, tokenizer) == ()
    samples = memory_samples("science", memory_data_store())
    job_data = RequestJobData(samples.for_trainer(""), RequestInputs())
    metadata = {"kind": "trajectory", "scenarios": {"science": "train"}}
    documents = [upload_of(ASK, ANSWER), long, sample]
    names = ("t1", "oversized", "segmented")
    samples.data.create(
        samples.owner,
        [NewItem(name, dict(row.trajectory), metadata) for name, row in zip(names, documents, strict=True)],
    )
    request = TrainingRequest("train", "session-1", "artifact-1", id="r1", samples=("t1",))
    written = job_data.write(request)
    (item,) = render_job(written.directory.read(), tokenizer).samples
    assert isinstance(item, TrajectorySample)
    assert item.training["loss_mask"] == [1] * (len("100 C") + 1)
    assert written.sample_ids == ("t1",)
    batch = job_data.write(TrainingRequest("train", "session-1", "artifact-1", id="r2", samples=names))
    data, omitted = rendered_job_data(batch.directory.read(), TokenizerChatTemplate(tokenizer))
    assert omitted == (1,)
    one, first, last = data.samples
    assert (
        isinstance(one, TrajectorySample)
        and isinstance(first, TrajectorySample)
        and isinstance(last, TrajectorySample)
    )
    assert one.training == item.training
    assert first.training["loss_mask"] == [1] * (len(LOOK_IDS) + 1)
    assert last.training["loss_mask"] == item.training["loss_mask"]
    assert [first.training["tokens"], last.training["tokens"]] == [segment.tokens for segment in segments]
