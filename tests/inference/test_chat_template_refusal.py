"""The answer of the model routes when the model's chat template refuses the messages of a call.

A template that checks its input, such as Qwen3.5's, refuses with ``raise_exception`` of the template, which raises
``jinja2.exceptions.TemplateError``. The refusal is the caller's fault: the service answers 400 with the template's
reason instead of a bare 500. Both token-native handlers share the render in
``TokenNativeChatHandler._render_prompt``, so one test of the shared render covers every engine.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import jinja2
import pytest
from tests.support.replica import SCENARIO, replica_client

from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMInferenceHandler

USER, SYSTEM = {"role": "user", "content": "Hi."}, {"role": "system", "content": "Be brief."}


class RefusingTokenizer:
    """The refusal of Qwen3.5's template, without the tokenizer itself: two rules that raise ``TemplateError``."""

    def __init__(self) -> None:
        def refuse(message: str) -> str:
            raise jinja2.exceptions.TemplateError(message)

        self.template = jinja2.Environment().from_string(
            """{%- if messages | selectattr('role', 'equalto', 'user') | list | length == 0 -%}
{{ raise_exception('No user query found in messages.') }}{%- endif -%}
{%- for m in messages -%}{%- if m.role == 'system' and not loop.first -%}
{{ raise_exception('System message must be at the beginning.') }}{%- endif -%}
<{{ m.role }}>{{ m.content }}{%- endfor -%}<assistant>""",
            globals={"raise_exception": refuse},
        )

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        text = self.template.render(messages=messages)
        return [ord(char) for char in text] if tokenize else text

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case", "path", "body", "reason"),
    [
        (
            "a system message after a user turn",
            "/v1/chat/completions",
            {"messages": [USER, SYSTEM], "max_tokens": 5},
            "System message must be at the beginning.",
        ),
        (
            "the same, streamed",
            "/v1/chat/completions",
            {"messages": [USER, SYSTEM], "max_tokens": 5, "stream": True},
            "System message must be at the beginning.",
        ),
        (
            "a call with no user message",
            "/v1/chat/completions",
            {"messages": [SYSTEM], "max_tokens": 5},
            "No user query found in messages.",
        ),
        (
            "Messages, no user message",
            "/v1/messages",
            {"messages": [{"role": "assistant", "content": "Hi."}], "max_tokens": 5},
            "No user query found in messages.",
        ),
        (
            "Responses, no user message",
            "/v1/responses",
            {"input": [{"role": "developer", "content": "Hi."}], "max_output_tokens": 5},
            "No user query found in messages.",
        ),
    ],
)
def test_a_refusing_chat_template_answers_400_with_the_reason_of_the_template(
    tmp_path: Path, case: str, path: str, body: dict, reason: str
) -> None:
    """The refusal is the caller's fault: a 400 that carries the template's message, buffered and streamed."""

    async def run() -> None:
        for handler_class in (SGLangInferenceHandler, VLLMInferenceHandler):
            handler = handler_class("http://127.0.0.1:9", model_path="m", tokenizer=RefusingTokenizer())
            client, _ = replica_client(tmp_path, handler)
            async with client:
                response = await client.post(path, json={"model": "m", **body}, headers={"x-reef-scenario": SCENARIO})
                assert (
                    response.status == 400
                ), f"{handler_class.__name__} {case}: {response.status} {await response.text()}"
                assert reason in await response.text()

    asyncio.run(run())


@pytest.mark.unit
def test_a_refusing_chat_template_raises_a_value_error_with_the_reason() -> None:
    """The render raises ``ValueError`` with the template's reason, so ``translate_errors`` answers 400."""
    handler = SGLangInferenceHandler("http://127.0.0.1:9", model_path="m", tokenizer=RefusingTokenizer())
    with pytest.raises(ValueError, match=r"refuses these messages: System message must be at the beginning\."):
        handler._render_prompt({"messages": [USER, SYSTEM]})
    with pytest.raises(ValueError, match=r"refuses these messages: No user query found in messages\."):
        handler._render_prompt({"messages": [SYSTEM]})


class BrokenTokenizer(RefusingTokenizer):
    """A tokenizer whose deployed template does not compile; Transformers compiles it at the render."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        return jinja2.Environment().from_string("{% for m in messages %}").render(messages=messages)


@pytest.mark.unit
def test_a_chat_template_that_does_not_compile_is_no_refusal_of_the_messages() -> None:
    """No change of the messages repairs the template, so the service answers with its own error, not a 400."""
    handler = SGLangInferenceHandler("http://127.0.0.1:9", model_path="m", tokenizer=BrokenTokenizer())
    with pytest.raises(jinja2.TemplateSyntaxError):
        handler._render_prompt({"messages": [USER]})


@pytest.mark.unit
def test_a_chat_template_that_renders_answers_as_before() -> None:
    """A template that renders is untouched: the render returns its token IDs."""
    handler = SGLangInferenceHandler("http://127.0.0.1:9", model_path="m", tokenizer=RefusingTokenizer())
    assert handler._render_prompt({"messages": [USER]}) == [ord(char) for char in "<user>Hi.<assistant>"]
