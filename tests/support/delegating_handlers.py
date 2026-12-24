"""Inference handlers that give their calls to another handler and keep the default ``use_connections``."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable
from typing import Any

from reef.inference.contracts import InferenceHandler
from reef.inference.types import InferenceArtifact, InferenceStream


def lazy_stream(opening: Awaitable[InferenceStream]) -> InferenceStream:
    """An event stream that sends its provider request, ``opening``, when its first chunk is read."""

    async def chunks() -> AsyncIterator[bytes]:
        upstream = await opening
        try:
            async for chunk in upstream.chunks:
                yield chunk
        finally:
            await upstream.close()

    events = chunks()
    return InferenceStream(
        status=200, headers={"Content-Type": "text/event-stream"}, chunks=events, close=events.aclose
    )


class DelegatingHandler(InferenceHandler):
    """Give each call to ``inner``."""

    def __init__(self, inner: InferenceHandler) -> None:
        self.inner = inner

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self.inner.inference(artifact, path, payload)

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        return await self.inner.inference_stream(artifact, path, payload)


class LazyStreamHandler(DelegatingHandler):
    """Give each call to ``inner``, a stream only when its first chunk is read."""

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        return lazy_stream(self.inner.inference_stream(artifact, path, payload))
