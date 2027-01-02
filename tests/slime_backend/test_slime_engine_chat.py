"""The engine chat of a rollout: rendered prompts, token budgets, captured tokens and refusals."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from itertools import product
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.train.slime_backend.engine_chat import EngineChat, EngineReply, PromptReuse, TrialEngineChat
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollouts import (
    rollout_context_tokens,
)
from tests.support.slime_rollout_sessions import (
    DISTRIBUTION,
    GENERATED,
    ROLES,
    CharacterChat,
    Chat,
)

CHAT = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "temperature": 0.7, "seed": 3}


@pytest.mark.integration
@pytest.mark.parametrize("limit", ["4", 0, -1, True])
def test_a_trial_rejects_an_invalid_response_token_limit(limit) -> None:
    chat = Chat((200, GENERATED))
    with pytest.raises(ValueError, match="max_new_tokens must be a positive integer or None"):
        TrialEngineChat(chat, {"max_new_tokens": limit})
    assert chat.bodies == []
    trial = TrialEngineChat(chat, {"max_new_tokens": 1})
    assert trial.answer("/v1/chat/completions", {"messages": CHAT["messages"]})[0] == 200
    assert chat.bodies[0]["sampling_params"]["max_new_tokens"] == 1


def test_the_engine_chat_renders_the_ids_of_one_full_encode_and_encodes_only_new_text(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers, trainers

    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(["the user reads the tokens of the prompt\n" * 5], trainer)
    backend.add_tokens([AddedToken(token, normalized=False) for token in ("<|im_start|>", "<|im_end|>")])
    template = (
        "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    transformers.PreTrainedTokenizerFast(tokenizer_object=backend, chat_template=template).save_pretrained(tmp_path)
    reference = transformers.AutoTokenizer.from_pretrained(tmp_path)
    chat = EngineChat(
        "http://router:3000",
        model_path=str(tmp_path),
        timeout_s=10.0,
        runtime_load_id="slime:job",
        distribution=DISTRIBUTION,
    )

    def full_encode(turn: list[dict[str, str]], **arguments: Any) -> list[int]:
        prefill = turn[-1]["role"] == "assistant"
        return list(
            reference.apply_chat_template(
                turn,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=not prefill,
                continue_final_message=prefill,
                **arguments,
            )
        )

    messages: list[dict[str, str]] = []
    for content in ("the user reads", "the tokens <|im_end|> of", "  the prompt\n"):
        messages.append({"role": "user", "content": content})
        assert chat.render(messages, {}) == full_encode(messages)
        # A last assistant message is continued.
        prefilled = [*messages, {"role": "assistant", "content": "the"}]
        assert chat.render(prefilled, {}) == full_encode(prefilled)
        messages.append({"role": "assistant", "content": "the reply"})
    encoder = chat.prompt_encoder
    assert encoder is not None
    kept = set(encoder.cached_ids)
    next_turn = [*messages, {"role": "user", "content": "of the prompt"}]
    assert chat.render(next_turn, {}) == full_encode(next_turn)
    assert set(encoder.cached_ids) - kept == {"user\nof the prompt"}, "the next call encodes only its new text"
    # An argument that changes the encode itself keeps the full encode.
    truncated = {"truncation": True, "max_length": 3}
    assert chat.render(messages[:1], truncated) == full_encode(messages[:1], **truncated)
    assert len(chat.render(messages[:1], truncated)) == 3


class EndTokenChat(Chat):
    """An engine and a template with the end-of-turn token 9, whose text is ``<end>``.

    The template puts it after each message. The engine's reply is the tokens of ``ok`` and 9, and its text holds
    ``<end>`` only without ``skip_special_tokens``, which is true by default, as in SGLang.
    """

    def render(self, messages: list[dict[str, str]], template_kwargs: Mapping[str, Any]) -> list[int]:
        texts = [message["content"] + "<end>" for message in messages]
        return [9 if piece == "<end>" else ord(piece) for piece in re.findall("<end>|.", "".join(texts))]

    def generate(self, body: Mapping[str, Any], *, routing_key: str | None = None) -> tuple[int, Any]:
        self.bodies.append(body)
        text = "ok" if body["sampling_params"].get("skip_special_tokens", True) else "ok<end>"
        log_probs = [[-0.1, token, None] for token in (ord("o"), ord("k"), 9)]
        return 200, {"text": text, "meta_info": {"output_token_logprobs": log_probs, "finish_reason": "stop"}}


@pytest.mark.integration
def test_the_next_prompt_repeats_a_reply_with_one_end_of_turn_token():
    chat = EndTokenChat((200, None))
    stops = ["end"]
    trial = TrialEngineChat(chat, {"skip_special_tokens": False, "no_stop_trim": True, "stop": stops})
    messages = []
    trained = []
    for turn in ("hi", "go", "again", "last"):
        stops.append(turn)
        messages.append({"role": "user", "content": turn})
        status, body = trial.answer("/v1/chat/completions", {"messages": messages})
        assert status == 200
        sent = chat.bodies[-1]
        assert sent["sampling_params"]["stop"] == ["end"]
        assert sent["input_ids"] == [*trained, *map(ord, turn), 9]
        reply = body["choices"][0]["message"]
        assert reply == {"role": "assistant", "content": "ok"}
        messages.append(reply)
        trained = body["training"]["tokens"]
        assert trained == [*sent["input_ids"], ord("o"), ord("k"), 9]


@pytest.mark.property
def test_the_rollout_context_bounds_the_rendered_prompt_and_its_reply():
    for characters, prefill, thinking in product(range(1, 12), (True, False), (True, False)):
        messages = [{"role": "user", "content": "a" * characters}]
        if prefill:
            messages.append({"role": "assistant", "content": "b"})
        options = {"chat_template_kwargs": {"enable_thinking": thinking}}
        # One token per role or character. A generation prompt adds an assistant role and
        # optionally two empty-think tokens. An assistant prefill omits that prompt.
        prompt_length = characters + 1 + (2 if prefill else (1 if thinking else 3))
        chat = CharacterChat("ok", max_context_tokens=10)
        status, body = chat.answer("/v1/chat/completions", {"messages": messages, **options})
        if prompt_length >= 10:
            assert chat.bodies == [] and status == 400
            error = body["error"]
            assert (error["type"], error["code"]) == ("invalid_request_error", "context_length_exceeded")
            assert error["message"].startswith("context_length_exceeded: the prompt exceeds this model's maximum")
            assert f"{prompt_length} prompt tokens fill the rollout context of 10 tokens" in error["message"]
            continue
        (sent,) = chat.bodies
        room = 10 - prompt_length
        assert (len(sent["input_ids"]), sent["sampling_params"]["max_new_tokens"]) == (prompt_length, room)
        assert status == 200 and body["choices"][0]["finish_reason"] == ("length" if room < 2 else "stop")
        assert body["usage"]["total_tokens"] == len(body["training"]["tokens"]) == prompt_length + min(room, 2)


@pytest.mark.property
@pytest.mark.parametrize("job_context", [None, 9, 65536])
@pytest.mark.parametrize("engine_context", [None, 10, 32768])
def test_rollout_generation_respects_every_configured_token_budget(job_context, engine_context) -> None:
    args = SlimeArguments(rollout_max_context_len=job_context, sglang_context_length=engine_context)
    context = rollout_context_tokens(args)
    # A three-token prompt consumes part of each context budget, but none of the response budgets.
    room = [limit - 3 for limit in (job_context, engine_context) if limit is not None]
    assert context == (min(room) + 3 if room else None)
    for agent, job, trial in product((None, 3, 4096), (None, 1, 8192), (None, 4, 2048)):
        chat = Chat((200, GENERATED), max_response_tokens=job, max_context_tokens=context)
        session = TrialEngineChat(chat, {} if trial is None else {"max_new_tokens": trial})
        request = {"messages": CHAT["messages"], **({} if agent is None else {"max_tokens": agent})}
        assert session.answer("/v1/chat/completions", request)[0] == 200
        # The 1024 default applies only if neither the agent nor the trial requested a length.
        limits = [limit for limit in (agent, job, trial) if limit is not None]
        if agent is None and trial is None:
            limits.append(1024)
        (sent,) = chat.bodies
        assert sent["sampling_params"]["max_new_tokens"] == min(limits + room), (agent, job, trial)


#: SGLang's refusal of a prompt longer than its own context, as the engines of a pilot job answered it.
ENGINE_INPUT_TOO_LONG = "The input (32803 tokens) is longer than the model's context length (32768 tokens)."


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.sampled_from(["full", "short", "invalid", "engine", "maximum", "sampling", "unavailable"]),
        min_size=1,
        max_size=20,
    )
)
@example(["full", "short", "invalid", "engine", "maximum", "sampling", "unavailable"])
def test_interleaved_trials_remember_only_their_own_last_context_refusal(events) -> None:
    answers = {
        "engine": (400, json.dumps({"error": {"message": ENGINE_INPUT_TOO_LONG}})),
        "maximum": (400, "Requested token count exceeds the model's maximum context length of 32768 tokens."),
        "sampling": (400, "sampling_params.top_k must be -1 or positive"),
        "unavailable": (503, ENGINE_INPUT_TOO_LONG),
    }

    class RefusingChat(CharacterChat):
        refusal: tuple[int, str] | None = None

        def generate(self, body, *, routing_key=None):
            if self.refusal is None:
                return super().generate(body, routing_key=routing_key)
            self.bodies.append(body)
            return self.refusal

    chat = RefusingChat("ok", max_context_tokens=10)
    trials = [TrialEngineChat(chat, {}) for _ in range(2)]
    expected = [False, False]
    assert all(not trial.context_refused for trial in trials)
    for i, event in enumerate(events):
        owner = (i // 3) % 2
        trial = trials[owner]
        before = len(chat.bodies)
        chat.refusal = answers.get(event)
        role = "tool" if event == "invalid" else "user"
        content = "abcdefgh" if event == "full" else "abcdefg"
        status, body = trial.answer("/v1/chat/completions", {"messages": [{"role": role, "content": content}]})
        assert len(chat.bodies) - before == int(event not in ("full", "invalid"))
        expected[owner] = event in ("full", "engine", "maximum")
        assert [current.context_refused for current in trials] == expected
        if event == "short":
            assert status == 200 and body["training"]["tokens"] == [
                ROLES["user"],
                *map(ord, content),
                ROLES["assistant"],
                ord("o"),
            ]
        else:
            assert status == (answers[event][0] if event in answers else 400)
            message = body["error"]["message"]
            assert (body["error"].get("code") == "context_length_exceeded") == expected[owner]
            assert message.startswith("context_length_exceeded") == expected[owner]
            if event in answers:
                assert message.endswith(answers[event][1])


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(st.integers(1, 8), st.integers(1, 5), st.integers(0, 65535), st.booleans())
@example(2, 2, 7, True)
@example(2, 2, 7, False)
def test_native_token_capture_rejects_corrupt_heads_and_recovers_on_the_next_call(
    length, width, first, limited
) -> None:
    ids = list(range(first, first + length))
    pairs = [[-(i + 1) / 10, token, None] for i, token in enumerate(ids)]
    heads = [
        [pair, *[[-2.5 - j, token + j + 1, None] for j in range(width - 1)]]
        for pair, token in zip(pairs, ids, strict=True)
    ]
    finish = "length" if limited else "stop"
    meta = {"output_token_logprobs": pairs, "weight_version": "3", "finish_reason": {"type": finish}}
    chat = Chat((200, {}), topk_logprobs=width)
    trial = TrialEngineChat(chat, {})
    payload = {**CHAT, "max_tokens": length}
    damaged = [*heads[:-1], [[float("inf"), ids[-1], None], *heads[-1][1:]]]
    for bad in (None, heads[:-1], [*heads[:-1], heads[-1][:-1]], damaged):
        chat.reply = (200, {"text": "done", "meta_info": {**meta, "output_top_logprobs": bad}})
        status, body = trial.answer("/v1/chat/completions", payload)
        assert status == 502 and "training" not in body
    chat.reply = (200, {"text": "done", "meta_info": {**meta, "output_top_logprobs": heads}})
    plain = Chat((200, {"text": "done", "meta_info": meta}))
    for client, request in [(trial, {"top_logprobs_num": width}), (plain, {})]:
        status, body = client.answer("/v1/chat/completions", payload)
        assert status == 200
        assert (chat if client is trial else plain).bodies[-1] == {
            "input_ids": [1, 2, 3],
            "sampling_params": {"max_new_tokens": length, "sampling_seed": 3, **DISTRIBUTION},
            "return_logprob": True,
            **request,
        }
        assert body["choices"] == [
            {"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": finish}
        ]
        capture = body["training"]
        assert capture["tokens"] == [1, 2, 3, *ids]
        assert capture["loss_mask"] == [1] * length and capture["rollout_log_probs"] == [pair[0] for pair in pairs]
        assert (
            capture["prompt_length"],
            capture["response_length"],
            capture["runtime_load_id"],
            capture["weight_version"],
        ) == (3, length, "slime:job", "3")
        if request:
            assert capture["topk_indices"] == [[entry[1] for entry in row] for row in heads]
            assert capture["topk_log_probs"] == [[entry[0] for entry in row] for row in heads]
        else:
            assert "topk_indices" not in capture and "topk_log_probs" not in capture


@pytest.mark.integration
@pytest.mark.parametrize(
    ("path", "payload", "answer", "status"),
    [
        ("/v1/messages", CHAT, (200, GENERATED), 404),
        ("/v1/chat/completions", ["not", "an", "object"], (200, GENERATED), 400),
        ("/v1/chat/completions", {**CHAT, "tools": [{"type": "function"}]}, (200, GENERATED), 400),
        ("/v1/chat/completions", {**CHAT, "n": 2}, (200, GENERATED), 400),
        ("/v1/chat/completions", {**CHAT, "max_tokens": 0}, (200, GENERATED), 400),
        # An engine refusal keeps its status, so an agent can shrink a request that overflows the context.
        ("/v1/chat/completions", CHAT, (400, "the prompt is too long"), 400),
        ("/v1/chat/completions", CHAT, (200, {"text": "done", "meta_info": {}}), 502),
        (
            "/v1/chat/completions",
            CHAT,
            (200, {"text": "x", "meta_info": {"output_token_logprobs": [[float("nan"), 7, None]]}}),
            502,
        ),
    ],
)
def test_the_engine_chat_answers_each_call_with_its_status(path, payload, answer, status) -> None:
    chat = Chat(answer)
    trial = TrialEngineChat(chat, {})
    actual, error = trial.answer(path, payload)
    assert actual == status and "error" in error and "training" not in error
    # Invalid client requests stop before generation. Malformed or refused replies reached the engine.
    assert len(chat.bodies) == int(answer != (200, GENERATED))
    chat.reply = (200, GENERATED)
    repaired, reply = trial.answer("/v1/chat/completions", CHAT)
    assert repaired == 200 and reply["training"]["tokens"][-2:] == [7, 8]


def reply_of(tokens: list[int], version: str, cached: int | None) -> EngineReply:
    return EngineReply("", tokens, [0.0] * len(tokens), "stop", None, (version,), cached)


@pytest.mark.property
@settings(max_examples=300, deadline=None)
@given(
    st.sampled_from([1, 4]),
    st.lists(
        st.tuples(
            st.integers(0, 2),  # which conversation of the agent
            st.sampled_from(["extend", "rewrite", "fork"]),
            st.integers(1, 9),  # new prompt tokens
            st.integers(1, 5),  # sampled tokens
            st.integers(0, 60),  # tokens that the engine still holds, before its real limit
            st.sampled_from(["1", "1", "1", "2"]),
            st.booleans(),  # the call is sent before the one before it is answered
        ),
        max_size=12,
    ),
)
def test_reuse_counts_the_repeated_tokens_that_the_engine_did_not_hold(block, calls) -> None:
    """Against every sequence that an engine with unlimited memory would hold, whatever the order of the calls."""
    reuse, histories, unique = PromptReuse(block=block), [[], [], []], iter(range(10**6))
    computed: list[list[int]] = []
    version = None
    waiting: list[tuple[list[int], EngineReply, Any]] = []
    reusable = recomputed = counted = 0

    def finish() -> None:
        nonlocal version, computed
        for prompt, reply, sent in waiting:
            reuse.answered(prompt, reply, sent)
            if reply.weight_versions[0] != version:
                version, computed = reply.weight_versions[0], []
            computed.append([*prompt, *reply.tokens][:-1])
        waiting.clear()

    for index, change, added, sampled, kept, weights, overlaps in calls:
        if not overlaps:
            finish()
        history = histories[index]
        if change == "rewrite":
            history = history[: len(history) // 2]
        elif change == "fork":
            history = histories[(index + 1) % 3]
        prompt = [*history, *(next(unique) for _ in range(added))]
        most = max((common_length(prompt[:-1], known) for known in computed), default=0)
        cached = min(kept, most) if weights == version else 0
        if weights == version:
            reusable += most
            recomputed += most - cached
            counted += 1
        tokens = [next(unique) for _ in range(sampled)]
        waiting.append((prompt, reply_of(tokens, weights, cached), reuse.sent(prompt)))
        histories[index] = [*prompt, *tokens]
    finish()
    if block == 1:
        assert (reuse.reusable_tokens, reuse.recomputed_tokens) == (reusable, recomputed)
    # Whole blocks can only leave out the end of a prompt, so the share never blames an engine that kept everything.
    assert reusable - counted * (block - 1) <= reuse.reusable_tokens <= reusable
    assert recomputed - counted * (block - 1) <= reuse.recomputed_tokens <= recomputed


def common_length(first: list[int], second: list[int]) -> int:
    return next(
        (i for i, (a, b) in enumerate(zip(first, second, strict=False)) if a != b), min(len(first), len(second))
    )


def test_calls_that_an_agent_makes_at_the_same_time_are_not_computed_again() -> None:
    reuse, prompt = PromptReuse(block=1), [1, 2, 3, 4, 5]
    first, second = reuse.sent(prompt), reuse.sent(prompt)
    for sent in (first, second):
        reuse.answered(prompt, reply_of([6], "1", 0), sent)
    assert reuse.reusable_tokens == 0
    # The same prompt again: an engine always computes its last token.
    reuse.answered(prompt, reply_of([6], "1", 4), reuse.sent(prompt))
    assert (reuse.reusable_tokens, reuse.recomputed_tokens) == (4, 0)


@pytest.mark.parametrize("meta", [{}, {"cached_tokens": None}, {"cached_tokens": True}, {"cached_tokens": 3}])
def test_a_trial_counts_reuse_only_from_an_engine_that_reports_it(meta) -> None:
    chat = Chat((200, {**GENERATED, "meta_info": {**GENERATED["meta_info"], **meta}}))
    trial = TrialEngineChat(chat, {}, PromptReuse(block=1))
    messages = CHAT["messages"]
    assert trial.answer("/v1/chat/completions", {"messages": messages})[0] == 200
    assert trial.reuse.reusable_tokens == 0
    later = [*messages, {"role": "assistant", "content": "done"}, {"role": "user", "content": "more"}]
    assert trial.answer("/v1/chat/completions", {"messages": later})[0] == 200
    # The engine computed 1, 2, 3 and 7, and sampled 8 last. It still holds the first three.
    expected = (4, 1) if meta.get("cached_tokens") == 3 else (0, 0)
    assert (trial.reuse.reusable_tokens, trial.reuse.recomputed_tokens) == expected
