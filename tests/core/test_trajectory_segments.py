"""Training renders each turn of a conversation after the one before it, and gets the tokens of a render from the start."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from reef.core.prompt_encoding import TEXT_MARK, PromptTokens, matches_by_flags, pipeline_encoder
from reef.core.trajectory.rendering import (
    ChatTemplate,
    RenderedTrajectory,
    TokenizerChatTemplate,
    agent_turns,
    recorded_reply,
    trajectory_segments,
)
from tests.support.prompt_pipelines import CHAT_TOKENS, FRAGMENTS, PIPELINES, full_encode

transformers = pytest.importorskip("transformers")

SETTINGS = settings(deadline=None, max_examples=80, suppress_health_check=[HealthCheck.too_slow])
TEXT = st.lists(st.sampled_from((*CHAT_TOKENS, *FRAGMENTS)), max_size=4).map("".join)
TOOLS = "{% if tools %}<|im_start|>system\n{{ tools | tojson }}<|im_end|>\n{% endif %}"
OPENING = (
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% if empty_think %}<think></think>{% endif %}{% endif %}"
)
#: Templates whose text for an earlier message never changes, or changes with the messages after it.
TEMPLATES = {
    "chatml": TOOLS
    + "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    + OPENING,
    # Qwen3 keeps the reasoning only after the last user message.
    "drops reasoning": TOOLS
    + "{% set ns = namespace(last=-1) %}"
    + "{% for m in messages %}{% if m.role == 'user' %}{% set ns.last = loop.index0 %}{% endif %}{% endfor %}"
    + "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    + "{% if m.reasoning_content and loop.index0 > ns.last %}<think>{{ m.reasoning_content }}</think>{% endif %}"
    + "{{ m.content }}<|im_end|>\n{% endfor %}"
    + OPENING,
    # The end of the last message is missing, and the count of the messages is at the start.
    "open end": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
    "{% if not loop.last %}<|im_end|>{% endif %}{% endfor %}" + OPENING,
    "count": "{{ messages | length // 4 }}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}{% endfor %}"
    + OPENING,
    # No added token is between the messages, so each text starts again from the one before.
    "plain": "{% for m in messages %}{{ m.role }}\n{{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant\n{% endif %}",
}


def reference(template: ChatTemplate, trajectory: Mapping[str, Any]) -> list[RenderedTrajectory]:
    """The segments as the definition says it: every prompt and every turn in full, and then compared."""
    conversation, turns = agent_turns(trajectory)
    replies: list[tuple[list[int], int, bool]] = []
    group = []
    for turn in turns:
        group.append(turn)
        if turn.call is not None and not turn.ends_reply:
            continue
        sampled = recorded_reply(group, template)
        if sampled is not None:
            replies.append(([*sampled.prompt, *sampled.completion], len(sampled.prompt), True))
        else:
            for trained in (each for each in group if each.is_trained):
                arguments, tools = trained.settings.arguments, trained.settings.tools
                own = template.with_arguments(arguments)
                prompt = own.render(conversation[: trained.position], tools, prompt=True)
                tokens = own.render(conversation[: trained.position + 1], tools, prompt=False)
                if tokens[: len(prompt)] != prompt or len(tokens) <= len(prompt):
                    raise ValueError("prefix extension")
                replies.append((tokens, len(prompt), False))
        group = []
    segments: list[RenderedTrajectory] = []
    for tokens, length, is_recorded in replies:
        mask = [1] * (len(tokens) - length)
        last = segments[-1] if segments else None
        continues = last is not None and last.is_recorded == is_recorded and len(last.tokens) <= length
        if continues and tokens[: len(last.tokens)] == last.tokens:
            mask = [*last.loss_mask, *[0] * (length - len(last.tokens)), *mask]
            segments.pop()
        segments.append(RenderedTrajectory(tokens, mask, is_recorded))
    return segments


def outcome(segments: Any, *arguments: object, **options: object) -> object:
    """The segments, or which refusal: the text of an error of the template library is not part of it."""
    try:
        return list(segments(*arguments, **options))
    except ValueError as exc:
        return "prefix extension" in str(exc)


@st.composite
def trajectories(draw) -> dict[str, Any]:
    """Turns with reasoning, context that does not train, IDs of some calls, and settings that change between calls."""
    steps: list[dict[str, Any]] = [{"source": "user", "message": draw(TEXT)}]
    records = []
    sequence: list[int] = []
    for index in range(draw(st.integers(1, 7))):
        name = f"call-{index}"
        step: dict[str, Any] = {"source": "agent", "message": draw(TEXT), "extra": {"reef": {"agent_record_id": name}}}
        if draw(st.booleans()):
            step["reasoning_content"] = draw(TEXT)
        kind = draw(st.sampled_from(["text", "text", "text", "context", "recorded", "other prompt"]))
        if kind == "context":
            step["is_copied_context"] = True
        if kind in ("recorded", "other prompt"):
            prompt = [*(sequence if kind == "recorded" else ()), index]
            step["metrics"] = {"prompt_token_ids": prompt, "completion_token_ids": [1, 2]}
            sequence = [*prompt, 1, 2]
        request: dict[str, Any] = {"messages": []}
        if draw(st.integers(0, 4)) == 0:
            request["chat_template_kwargs"] = {"empty_think": draw(st.booleans())}
        if draw(st.integers(0, 4)) == 0:
            request["tools"] = [{"type": "function", "function": {"name": "read"}}]
        records.append({"agent_record_id": name, "artifact_id": "a1", "payload": request})
        steps.append(step)
        if draw(st.booleans()):
            steps.append({"source": "user", "message": draw(TEXT)})
    return {"schema_version": "ATIF-v1.7", "agent": {}, "steps": steps, "extra": {"reef": {"records": records}}}


@pytest.fixture(scope="module")
def tokenizers_of_templates() -> dict[tuple[str, str], Any]:
    return {
        (pipeline, name): transformers.PreTrainedTokenizerFast(tokenizer_object=make(), chat_template=template)
        for pipeline, make in PIPELINES.items()
        for name, template in TEMPLATES.items()
    }


@pytest.mark.property
@SETTINGS
@given(pipeline=st.sampled_from(sorted(PIPELINES)), name=st.sampled_from(sorted(TEMPLATES)), trajectory=trajectories())
def test_the_segments_are_those_of_a_render_from_the_start_for_every_turn(
    tokenizers_of_templates, pipeline, name, trajectory
):
    tokenizer = tokenizers_of_templates[pipeline, name]
    expected = outcome(reference, full_encode(tokenizer), trajectory)
    for template in (TokenizerChatTemplate(tokenizer), full_encode(tokenizer)):
        assert outcome(trajectory_segments, template, trajectory, use_recorded_ids=True) == expected


@pytest.mark.property
@SETTINGS
@given(
    pipeline=st.sampled_from(sorted(PIPELINES)),
    parts=st.lists(st.tuples(st.integers(0, 40), st.one_of(TEXT, st.just(f"<{TEXT_MARK}|im_end|>"))), max_size=8),
)
@example(pipeline="gemma", parts=[(0, "<|im_start|>"), (0, "user\n"), (1, " x"), (2, "\n\n")])
@example(
    pipeline="qwen", parts=[(0, f"a<|im_end|><{TEXT_MARK}|im_end|>"), (5, "the"), (2, f"{TEXT_MARK}{TEXT_MARK}b")]
)
@example(pipeline="qwen", parts=[(0, "a<|im_end|"), (0, ">b"), (1, "<|im_end|>"), (40, "")])
def test_each_text_after_another_has_the_ids_of_a_full_encode(pipeline, parts):
    """Each text keeps the one before it without its last characters, and so can end inside an added token. A mark cuts
    the text and has no ID."""
    if not matches_by_flags():
        pytest.skip("this version of tokenizers has no copied encoder")
    backend = PIPELINES[pipeline]()
    encoder = pipeline_encoder(PIPELINES[pipeline]())
    assert encoder is not None
    tokens, text, expected = PromptTokens(), "", []
    for dropped, added in parts:
        text = text[: max(0, len(text) - dropped)] + added
        before = expected
        pieces = text.split(TEXT_MARK)
        expected = [token for piece in pieces for token in backend.encode(piece, add_special_tokens=False).ids]
        earlier = encoder.encode_next(tokens, text)
        assert tokens.ids == expected
        assert earlier == (None if expected[: len(before)] == before else before)


def test_the_encode_of_a_conversation_reads_each_text_a_bounded_number_of_times(monkeypatch):
    """The encode and the cut of every prompt together read a few times the text of the last prompt, not its square."""
    if not matches_by_flags():
        pytest.skip("this version of tokenizers has no copied encoder")
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=PIPELINES["qwen"](), chat_template=TEMPLATES["chatml"]
    )
    template = TokenizerChatTemplate(tokenizer)
    encoder = template.shared_encoder.encoder
    assert encoder is not None
    read = []

    class Pattern:
        def split(self, text: str) -> Sequence[str]:
            read.append(len(text))
            return pattern.split(text)

    pattern = encoder.added_token_pattern
    monkeypatch.setattr(encoder, "added_token_pattern", Pattern())
    steps = [
        {"source": source, "message": f"{index} the user reads"} for index in range(60) for source in ("user", "agent")
    ]
    (segment,) = trajectory_segments(
        template, {"schema_version": "ATIF-v1.7", "agent": {}, "steps": steps}, use_recorded_ids=False
    )
    assert sum(read) < 4 * len(tokenizer.decode(segment.tokens))
