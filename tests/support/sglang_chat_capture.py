"""Shared helpers for the tests of SGLang chat capture."""

from __future__ import annotations

import json

from aiohttp import web
from aiohttp.test_utils import TestServer

from reef.artifact.artifact import Artifact
from reef.inference.engines.sglang.chat import SGLangGenerateClient
from reef.inference.types import InferenceArtifact
from tests.support import tokenizers


class RecordingClient(SGLangGenerateClient):
    """The SGLang client with a fake tool parser per request; remembers what the handler asked for."""

    def __init__(self, parser_type, inputs=None) -> None:
        self._parser_type = parser_type
        self._inputs = inputs

    def tool_parser(self, tools, parser_name, tokenizer):
        if self._inputs is not None:
            self._inputs.update(tools=tools, parser_name=parser_name)
        return self._parser_type()


class FakeTokenizer(tokenizers.FakeTokenizer):
    """The shared fake, which decodes the first token only and keeps special tokens, as these tests read it."""

    def decode(self, token_ids, *, skip_special_tokens=False):
        assert skip_special_tokens is False
        return f"<{token_ids[0]}>"


def generate_server(generate):
    app = web.Application()
    app.router.add_post("/generate", generate)
    return TestServer(app)


def native_response(events):
    wire = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return web.Response(text=wire + "data: [DONE]\n\n", content_type="text/event-stream")


def local_artifact(tmp_path) -> InferenceArtifact:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    return InferenceArtifact.from_artifact(Artifact.local(checkpoint))


def live_artifact() -> InferenceArtifact:
    return InferenceArtifact("artifact:engine:6")
