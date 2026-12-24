"""The models outside Reef that scripts call by name (``inference.models``).

An entry names a model at a provider: its address, its key and the API that it speaks (``ModelEntry``).
A script names the entry only. Reef adds the address and the key, sends the call and gives back the provider's answer.
The key stays in the inference service. The entries are open to the recipe rounds of every scenario. The entries of
``harness.models`` have the same keys, and only the methods of a harness call them.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any
from urllib.parse import urlsplit

from reef_client.provider_protocol import ANTHROPIC_PATHS, SSEFrameDecoder, provider_headers

from reef.core.errors import MissingResourceError, UpstreamStatusError
from reef.inference.chat_conversion import PROVIDER_CALLS
from reef.inference.connections import ProviderConnections
from reef.inference.dialects import (
    CHAT_COMPLETIONS_PATH,
    MESSAGES_PATH,
    RESPONSES_PATH,
    RESPONSES_REFUSED,
    ModelCall,
    model_call,
)
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders, retry_after_seconds, upstream_limit
from reef.inference.key_redaction import KeyRedaction
from reef.inference.model_entry import ModelEntry
from reef.inference.types import InferenceArtifact, InferenceStream, converted_apis

MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
#: Names that already mean a model of the scenario: the artifact that serves, and the model under test of a harness.
RESERVED_MODEL_NAMES = ("active", "served")


class UnknownNamedModelError(MissingResourceError):
    """A call to a name that ``inference.models`` does not have."""


def named_model_entry(name: object, config: Mapping[str, Any], environ: Mapping[str, str] | None) -> ModelEntry:
    """The entry ``config`` of ``inference.models`` with the name ``name``.

    ``environ`` gives the value of ``api-key-env``. None leaves the environment out: the entry then has no key when
    only ``api-key-env`` names one. Raise ``ValueError``, which names the setting, for a name that does not match
    ``MODEL_NAME`` or is reserved, an entry that ``ModelEntry.from_config`` refuses, a ``url`` that is no absolute
    http or https URL, a time limit that is not finite, and an ``api-key-env`` without a value in ``environ``.
    """
    if not isinstance(name, str) or MODEL_NAME.fullmatch(name) is None:
        raise ValueError(
            f"inference.models names a model {name!r}; a name has letters, digits, '_' and '-', and starts with a "
            "letter or a digit"
        )
    if name in RESERVED_MODEL_NAMES:
        raise ValueError(f"inference.models may not name a model {name!r}; that name means the scenario's own model")
    where = f"inference.models.{name}"
    entry = ModelEntry.from_config(config, {} if environ is None else environ, where=where)
    try:
        parts = urlsplit(entry.base_url)
        absolute = parts.scheme in ("http", "https") and bool(parts.hostname) and parts.port != 0
    except ValueError:
        absolute = False
    if not absolute:
        raise ValueError(f"{where}.url must be an absolute http or https URL")
    if not math.isfinite(entry.timeout_s):
        raise ValueError(f"{where}.timeout-s must be a finite number")
    if environ is not None and entry.api_key is None and entry.api_key_env is not None:
        raise ValueError(
            f"{where}.api-key-env names {entry.api_key_env}, which has no value in the environment of the process that "
            "serves inference"
        )
    return entry


def check_named_models(entries: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` for an ``inference.models`` that ``NamedModels.from_config`` refuses in every environment.
    It reads no environment variable."""
    for name, config in entries.items():
        named_model_entry(name, config, None)


class ExternalModelHeaders(UpstreamRequestHeaders):
    """The headers of a call to a model outside Reef: the provider's key and API version, and nothing about Reef.

    Values: ``api_key`` is the provider's key, or None for a provider that takes none. The answer is asked for without
    a content encoding, so that Reef can read the events of a stream.
    Purpose: ``NamedModelHandler`` sends them with each call.
    """

    def __init__(self, api_key: str | None) -> None:
        self.api_key = api_key

    def headers(self, artifact: InferenceArtifact, path: str) -> Mapping[str, str]:
        return self.external_headers(path)

    def external_headers(self, path: str) -> Mapping[str, str]:
        return {**provider_headers(path, self.api_key), "Accept-Encoding": "identity"}


class NamedModelHandler(HttpInferenceHandler):
    """Send calls to one model of ``inference.models``.

    It differs from ``HttpInferenceHandler`` in what keeps the key at the provider. It follows no redirect, which could
    send the key to another address: a redirect is an error. ``redaction`` (``KeyRedaction``) builds the text of each
    error of the provider from its decoded message, and a JSON body with an ``error`` from its decoded values. Another
    answer stays as it is: a local provider can take a key that is an ordinary word.
    A stream is an event stream without a content encoding; another answer to a streamed call is a 502.
    """

    def __init__(self, name: str, entry: ModelEntry) -> None:
        label = f"model {name!r}"
        super().__init__(
            entry.base_url,
            request_headers=ExternalModelHeaders(entry.api_key),
            timeout_s=entry.timeout_s,
            error_label=label,
            native_apis=(entry.api,),
        )
        self.label = label
        self.redaction = KeyRedaction(entry.api_key)

    def post_arguments(self, artifact: InferenceArtifact | None, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {**super().post_arguments(artifact, path, payload), "allow_redirects": False}

    def status_error(self, status: int, body: str, retry_after: str | None = None) -> UpstreamStatusError:
        if status < 400:
            message = "a redirect, which Reef does not follow; correct the url of the model"
        else:
            message = self.redaction.message(body)
        wait_seconds = retry_after_seconds(retry_after, time.time())
        return UpstreamStatusError(
            f"{self.label} returned {status}: {message}",
            status=status if status >= 400 else 502,
            retry_after_seconds=wait_seconds,
            limit=upstream_limit(status, body, retry_after=wait_seconds),
        )

    async def post_json(
        self, path: str, payload: dict[str, Any], *, artifact: InferenceArtifact | None = None
    ) -> dict[str, Any]:
        answer = await super().post_json(path, payload, artifact=artifact)
        return answer if answer.get("error") is None else self.redaction.value(answer)

    async def post_stream(
        self, path: str, payload: dict[str, Any], *, artifact: InferenceArtifact | None = None
    ) -> InferenceStream:
        stream = await super().post_stream(path, payload, artifact=artifact)
        headers = {name.lower(): value.lower() for name, value in stream.headers.items()}
        if "text/event-stream" not in headers.get("content-type", "") or (
            headers.get("content-encoding", "identity") != "identity"
        ):
            await stream.close()
            raise UpstreamStatusError(
                f"{self.label} did not answer a streamed call with a plain event stream",
                status=502,
                is_unusable_answer=True,
            )
        return stream

    def visible_error(self, error: UpstreamStatusError) -> UpstreamStatusError:
        """``error`` of a call as the client reads it. The text of an unusable answer can quote the answer, so the key
        is taken out of it; ``status_error`` made the text of an error status."""
        if not error.is_unusable_answer:
            return error
        return UpstreamStatusError(self.redaction.text(str(error)), status=error.status, is_unusable_answer=True)

    async def visible_events(self, chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        """The events of ``chunks``, a stream for the client, each as ``KeyRedaction.event`` gives it."""
        if self.redaction.api_key is None:
            async for chunk in chunks:
                yield chunk
            return
        decoder = SSEFrameDecoder()
        async for chunk in chunks:
            for frame in decoder.feed(chunk):
                yield self.redaction.event(frame)
        rest, remainder = decoder.finalize()
        for frame in (*rest, remainder):
            if frame:
                yield self.redaction.event(frame)


class NamedModel:
    """One model of ``inference.models``.

    Values: ``name`` is its name, ``model`` the provider's model ID, ``api`` the API that the provider speaks,
    ``timeout_seconds`` the positive time limit of a call, and ``handler`` sends the calls.
    Purpose: ``NamedModels`` holds one for each entry, and the inference service sends each call through ``call``.
    """

    def __init__(self, name: str, entry: ModelEntry) -> None:
        self.name = name
        self.model = entry.model
        self.api = entry.api
        self.timeout_seconds = entry.timeout_s
        self.handler = NamedModelHandler(name, entry)

    def call(self, path: str, payload: Mapping[str, Any]) -> ModelCall:
        """The call of a client's ``payload`` to ``path``, one of the model routes, under the provider's model ID.

        A Chat Completions call reaches every provider: it is converted to the provider's API
        (``reef.inference.chat_conversion``). A call of another API is converted when the provider speaks Chat
        Completions (``reef.inference.dialects.model_call``). ``UpstreamStatusError`` with status 400 for an API that
        Reef cannot convert to the provider's, for a body that the provider's API cannot express, and for one that
        ``check_no_stored_state`` refuses.
        """
        if self.api == "responses":
            # For each path: a converted call sends the fields that it does not know to the provider as they are.
            check_no_stored_state(payload)
        if path == CHAT_COMPLETIONS_PATH and self.api in PROVIDER_CALLS:
            return PROVIDER_CALLS[self.api](self.handler, payload, model_name=self.model, serving_config={})
        other_api = "anthropic" if path in ANTHROPIC_PATHS else "openai"
        api = "responses" if path == RESPONSES_PATH else other_api
        # Reef converts a message, not a count of its tokens.
        takes = converted_apis((self.api,)) if path not in ANTHROPIC_PATHS or path == MESSAGES_PATH else (self.api,)
        if api not in takes:
            raise UpstreamStatusError(
                f"model {self.name!r} speaks the {self.api} API; Reef cannot convert a call of {path} to it",
                status=400,
            )
        return model_call(self.handler, path, payload, model_name=self.model, serving_config={})


def check_no_stored_state(payload: Mapping[str, Any]) -> None:
    """Refuse a body for the Responses API that continues from something that the provider stored.

    Every scenario calls an entry with the same key, so the provider cannot tell whose answer an ID names. Raise
    ``UpstreamStatusError`` with status 400 for a field of ``RESPONSES_REFUSED``, and for an item of ``input`` that names
    a stored item: an ``item_reference``, an item with neither a type nor a role, or a ``reasoning`` item without its
    encrypted content. Another shape of ``input`` is for the provider to judge.
    """
    named = next((f"the field {name!r}" for name in sorted(RESPONSES_REFUSED) if payload.get(name)), None)
    items = payload.get("input")
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, Mapping):
            continue
        kind = item.get("type")
        if kind == "item_reference" or (kind is None and item.get("role") is None):
            named = named or "an input item that names a stored item"
        elif kind == "reasoning" and not item.get("encrypted_content"):
            named = named or "a reasoning item without encrypted_content"
    if named is not None:
        raise UpstreamStatusError(
            f"a call of inference.models cannot use what the provider stored, so it cannot take {named}; "
            "send the whole conversation",
            status=400,
        )


class NamedModels:
    """The models of ``inference.models``.

    Values: ``models`` maps each name to its ``NamedModel``. ``is_routed`` is true in a deployment with
    ``reef.routing-manifest``, which serves none of them. ``connections`` is the session of their calls, without a
    limit, so a slow call takes no connection of the served model (``inference.connection-limit``).
    Purpose: a process that serves inference makes one at start, and its replica looks up the model of each call.
    ``add_inference_routes`` opens ``connections`` when the app starts and closes them when it stops.
    """

    def __init__(self, models: Mapping[str, NamedModel], *, is_routed: bool = False) -> None:
        self.models = dict(models)
        self.is_routed = is_routed
        self.connections = ProviderConnections()
        for model in self.models.values():
            model.handler.use_connections(self.connections)

    @classmethod
    def from_config(
        cls, entries: Mapping[str, Any], environ: Mapping[str, str], *, is_routed: bool = False
    ) -> NamedModels:
        """The models of the setting ``entries``, with the keys that ``environ`` holds. Raise ``ValueError`` as
        ``named_model_entry``, also for a routed deployment."""
        models = {name: NamedModel(name, named_model_entry(name, config, environ)) for name, config in entries.items()}
        return cls(models, is_routed=is_routed)

    def get(self, name: str) -> NamedModel:
        """The model ``name``. ``UnknownNamedModelError`` for another name, which lists the names, and for every name in
        a routed deployment."""
        if self.is_routed:
            raise UnknownNamedModelError("a deployment with reef.routing-manifest does not serve inference.models")
        found = self.models.get(name)
        if found is None:
            known = ", ".join(sorted(self.models)) or "none"
            raise UnknownNamedModelError(f"inference.models has no model {name!r}; it has: {known}")
        return found


__all__ = ["NamedModel", "NamedModels", "check_named_models"]
