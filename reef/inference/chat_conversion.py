"""Chat Completions calls to providers that speak the Anthropic Messages API or the OpenAI Responses API.

``reef.inference.dialects`` converts the calls of the other two APIs to Chat Completions, without a library. This
module converts in the other direction. LiteLLM converts the messages, the tools and the answers, and sends nothing
itself: the provider's handler sends. LiteLLM gets only the fields of the body that it converts, so no field of the body can be a setting of
LiteLLM. Any other field goes to the provider unchanged, which refuses the ones that it does not know. LiteLLM takes
seconds to import, so the first call loads it, off the event loop.
"""

from __future__ import annotations

import asyncio
import json
import threading
from abc import abstractmethod
from collections.abc import Mapping
from contextvars import ContextVar
from types import ModuleType
from typing import Any

import httpx

from reef.core.errors import UpstreamStatusError
from reef.inference.contracts import InferenceHandler
from reef.inference.dialects import MESSAGES_PATH, RESPONSES_PATH, ModelCall
from reef.inference.types import InferenceArtifact, InferenceStream
from reef.protocol.base import JsonValue

#: The most tokens of an answer of the Messages API, which needs a limit, for a call that names none.
DEFAULT_MAX_TOKENS = 32_000

#: The request fields of Chat Completions that LiteLLM converts for both APIs.
CONVERTED = frozenset(
    {"messages", "parallel_tool_calls", "response_format", "temperature", "tool_choice", "tools", "top_p"}
)
#: The fields that Reef converts itself.
LIMITS = ("max_completion_tokens", "max_tokens")
#: The fields that ask a provider for a service, or say what a call has anyway, and do not change what the model reads.
SERVICE_FIELDS = frozenset(
    {
        "metadata",
        "prompt_cache_key",
        "safety_identifier",
        "service_tier",
        "stream",
        "stream_options",
        "user",
    }
)
#: The roles whose messages have a conversion.
ROLES = frozenset({"assistant", "developer", "system", "tool", "user"})


LOADED_LITELLM: list[tuple[ModuleType, ContextVar[bool]]] = []
LITELLM_LOAD_LOCK = threading.Lock()


def load_litellm() -> tuple[ModuleType, ContextVar[bool]]:
    """LiteLLM, set up to convert calls: quiet and without telemetry. The second value is its mark of a call that it
    makes itself. Cached once loaded."""
    with LITELLM_LOAD_LOCK:
        if not LOADED_LITELLM:
            import litellm
            from litellm._internal_context import is_internal_call

            litellm.telemetry = False
            litellm.suppress_debug_info = True
            LOADED_LITELLM.append((litellm, is_internal_call))
        return LOADED_LITELLM[0]


class ChatConversionCall(ModelCall):
    """A Chat Completions call that reaches the provider in the provider's own API.

    A subclass is one API of a provider. The constructor checks the body and raises ``UpstreamStatusError`` with status
    400 for a part that has no conversion, and ``ValueError`` for a body that the handler refuses.
    """

    #: The API of the provider, as an error message names it.
    api: str
    #: The fields of ``CONVERTED``, and those that only this API has a conversion for.
    converted: frozenset[str] = CONVERTED
    #: The fields of the provider's API that the conversion makes from the messages. A body cannot name one itself.
    made: frozenset[str] = frozenset()

    def __init__(
        self,
        handler: InferenceHandler,
        payload: Mapping[str, Any],
        *,
        model_name: str | None,
        serving_config: Mapping[str, JsonValue],
    ) -> None:
        super().__init__(handler, payload, model_name=model_name)
        self.recorded = handler.request_payload(payload, serving_config=serving_config)
        if named := sorted(name for name in self.made if self.recorded.get(name) is not None):
            raise self.refused(f"Reef makes the field {named[0]!r} from the messages, so the body cannot have it")
        messages = self.recorded.get("messages")
        if not isinstance(messages, list) or not messages:
            raise self.refused("messages must be a list of objects and not empty")
        for message in messages:
            self.check_message(message)
        tools = self.recorded.get("tools")
        if tools is not None and (
            not isinstance(tools, list)
            or not all(isinstance(tool, Mapping) and tool.get("type") == "function" for tool in tools)
        ):
            raise self.refused("tools takes only tools of the type 'function'")

    def refused(self, message: str) -> UpstreamStatusError:
        """The 400 for a body that has no conversion."""
        return UpstreamStatusError(f"this model is called through the {self.api} API: {message}", status=400)

    def check_message(self, message: object) -> None:
        """Refuse a ``message`` with another role or content than the conversion takes. LiteLLM downloads an image
        with an ``http`` URL in this process, so only the provider may read a URL, and only an ``https`` one."""
        role = message.get("role") if isinstance(message, Mapping) else None
        if not isinstance(message, Mapping) or not isinstance(role, str) or role not in ROLES:
            raise self.refused(f"each message has a role of {', '.join(sorted(ROLES))}")
        content = message.get("content")
        if content is None or isinstance(content, str):
            return
        if not isinstance(content, list):
            raise self.refused("the content of a message is text or a list of parts")
        for part in content:
            kind = part.get("type") if isinstance(part, Mapping) else None
            if kind == "image_url":
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, Mapping) else None
                if isinstance(url, str) and url.startswith(("data:", "https://")):
                    continue
                raise self.refused("an image has a data or an https URL")
            if kind != "text":
                raise self.refused(f"it cannot take a content part of type {kind!r}")

    def max_tokens(self) -> Any:
        """The limit of the answer that the body names, or None."""
        return next((self.recorded[name] for name in LIMITS if self.recorded.get(name) is not None), None)

    def fields(self) -> dict[str, Any]:
        """The fields of the body that LiteLLM converts."""
        return {name: value for name, value in self.recorded.items() if name in self.converted and value is not None}

    def extensions(self) -> dict[str, Any]:
        """The fields that go to the provider unchanged."""
        known = self.converted | SERVICE_FIELDS | {*LIMITS, "model", "reasoning_effort"}
        return {
            name: value
            for name, value in self.recorded.items()
            if name not in known and value is not None and (name, value) != ("n", 1)
        }

    @abstractmethod
    async def convert(self, litellm: ModuleType, artifact: InferenceArtifact) -> dict[str, Any]:
        """The provider's answer as a chat completion."""

    async def send(self, artifact: InferenceArtifact) -> dict[str, Any]:
        litellm, is_internal_call = LOADED_LITELLM[0] if LOADED_LITELLM else await asyncio.to_thread(load_litellm)
        # LiteLLM logs each call on one worker of the process, which breaks when calls run on several event loops, as
        # the rollouts of an evaluation do. It does not log a call that it takes for one of its own.
        token = is_internal_call.set(True)
        try:
            return await self.convert(litellm, artifact)
        finally:
            is_internal_call.reset(token)

    async def open_stream(self, artifact: InferenceArtifact) -> InferenceStream:
        raise self.refused("it cannot stream a Chat Completions answer; send the call without stream")

    def unusable(self, exc: Exception) -> UpstreamStatusError:
        """The 502 for an answer of the provider that has no conversion."""
        return UpstreamStatusError(
            f"the provider's answer could not be converted: {exc}", status=502, is_unusable_answer=True
        )


def chat_reply(completion: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON answer of ``completion``, LiteLLM's chat completion, without the fields that only LiteLLM reads."""
    choices = []
    for choice in completion["choices"]:
        message = {
            name: value
            for name, value in choice["message"].items()
            if value is not None and name not in ("provider_specific_fields", "reasoning_items")
        }
        if calls := message.get("tool_calls"):
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {name: call["function"][name] for name in ("name", "arguments")},
                }
                for call in calls
            ]
        reply = {"index": choice["index"], "message": {"content": None, **message}}
        choices.append({**reply, "finish_reason": choice["finish_reason"]})
    names = ("id", "object", "created", "model", "usage")
    return {**{name: completion[name] for name in names}, "choices": choices}


class MessagesExchange(httpx.AsyncBaseTransport):
    """The HTTP transport of one LiteLLM call, which calls the provider's handler in place of a network.

    Values: ``call`` is the converted call and ``artifact`` what the handler gets with it. ``answered`` is true once
    the provider answered. ``failure`` is the error of the handler, or None.
    Purpose: ``MessagesProviderCall`` makes one for each send and reads ``failure`` to raise the provider's own error.
    """

    def __init__(self, call: MessagesProviderCall, artifact: InferenceArtifact) -> None:
        self.call = call
        self.artifact = artifact
        self.answered = False
        self.failure: Exception | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = {**json.loads(await request.aread()), **self.call.extensions()}
        try:
            answer = await self.call.handler.inference(self.artifact, MESSAGES_PATH, self.call.addressed(body))
        except Exception as exc:
            self.failure = exc
            raise
        self.answered = True
        return httpx.Response(200, json=answer, request=request)


class MessagesProviderCall(ChatConversionCall):
    """A Chat Completions call to a provider that speaks the Anthropic Messages API. A body without a limit of the
    answer gets ``DEFAULT_MAX_TOKENS``."""

    api = "anthropic"
    converted = CONVERTED | {"stop"}
    made = frozenset({"system"})

    def extensions(self) -> dict[str, Any]:
        fields = super().extensions()
        # The Messages API stores no answer that a caller could ask for, and refuses the field.
        fields.pop("store", None)
        effort = self.recorded.get("reasoning_effort")
        if effort == "none":
            return {"thinking": {"type": "disabled"}, **fields}
        # An older model of the provider does not know this field and refuses the call.
        return fields if effort is None else {"output_config": {"effort": effort}, **fields}

    async def convert(self, litellm: ModuleType, artifact: InferenceArtifact) -> dict[str, Any]:
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

        exchange = MessagesExchange(self, artifact)
        limit = self.max_tokens()
        try:
            async with httpx.AsyncClient(transport=exchange) as http_client:
                completion = await litellm.acompletion(
                    **self.fields(),
                    max_tokens=DEFAULT_MAX_TOKENS if limit is None else limit,
                    # A name that LiteLLM does not know: it has rules of its own for the names of models.
                    model="anthropic/named",
                    client=AsyncHTTPHandler(client=http_client),
                    # The transport reads neither value. LiteLLM looks in the environment for a missing one.
                    api_base="http://reef.invalid",
                    api_key="unused",
                    num_retries=0,
                    max_retries=0,
                )
            return chat_reply(completion.model_dump(mode="json"))
        except Exception as exc:
            if exchange.failure is not None:
                raise exchange.failure from exc
            if exchange.answered:
                raise self.unusable(exc) from exc
            raise self.refused(f"the request could not be converted: {exc}") from exc


class ResponsesProviderCall(ChatConversionCall):
    """A Chat Completions call to a provider that speaks the OpenAI Responses API.

    LiteLLM's own call of this conversion does not take a transport, so Reef uses its two converters
    (``LiteLLMResponsesTransformationHandler``) and sends the request between them.
    """

    api = "responses"
    made = frozenset({"input", "instructions"})

    def extensions(self) -> dict[str, Any]:
        fields = super().extensions()
        limit, effort = self.max_tokens(), self.recorded.get("reasoning_effort")
        if limit is not None:
            fields["max_output_tokens"] = limit
        return fields if effort is None else {"reasoning": {"effort": effort}, **fields}

    async def convert(self, litellm: ModuleType, artifact: InferenceArtifact) -> dict[str, Any]:
        from litellm.completion_extras.litellm_responses_transformation.transformation import (
            LiteLLMResponsesTransformationHandler,
        )
        from litellm.types.llms.openai import ResponsesAPIResponse

        converter = LiteLLMResponsesTransformationHandler()
        fields = self.fields()
        messages = fields.pop("messages")
        provider: dict[str, object] = {"custom_llm_provider": "openai"}
        try:
            # The converter does not read its logger, the last argument.
            request = converter.transform_request("named", messages, fields, provider, {}, None)  # type: ignore[arg-type]
        except Exception as exc:
            raise self.refused(f"the request could not be converted: {exc}") from exc
        # The converter adds LiteLLM's own values to the request.
        sent = ("input", "instructions", *CONVERTED, "text")
        body = {name: request[name] for name in sent if request.get(name) is not None}
        # A function without ``strict`` is not strict in Chat Completions, and is in the Responses API.
        tools = body.get("tools")
        if isinstance(tools, list):
            body["tools"] = [{**tool, "strict": bool(tool.get("strict"))} for tool in tools]
        answer = await self.handler.inference(artifact, RESPONSES_PATH, self.addressed({**body, **self.extensions()}))
        try:
            completion = converter.transform_response(
                str(answer.get("model")),
                ResponsesAPIResponse(**answer),
                litellm.ModelResponse(),
                None,
                request,
                messages,
                fields,
                provider,
                None,
            )
            return chat_reply(completion.model_dump(mode="json"))
        except Exception as exc:
            raise self.unusable(exc) from exc


#: The call to a provider of each API that Chat Completions is converted to.
PROVIDER_CALLS: Mapping[str, type[ChatConversionCall]] = {
    "anthropic": MessagesProviderCall,
    "responses": ResponsesProviderCall,
}


__all__ = ["DEFAULT_MAX_TOKENS", "PROVIDER_CALLS", "ChatConversionCall"]
