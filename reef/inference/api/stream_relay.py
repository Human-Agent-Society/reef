"""How an inference replica relays the stream of an engine to its client (``StreamRelay``)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass

import aiohttp
from aiohttp import web

from reef.core.errors import (
    CLIENT_DISCONNECT_ERROR,
    INFERENCE_ABORT_ERROR,
    STREAM_CANCELLED_ERROR,
    UpstreamStatusError,
    inference_aborted,
)
from reef.core.http.wire import ARTIFACT_HEADER, RECORD_HEADER, RequestHeaders
from reef.core.serving import ServedArtifact
from reef.inference.api.call_records import CallRecords, write_record
from reef.inference.api.served_models import TrafficChoice
from reef.inference.api.streaming import UNSET_AGGREGATED_TEXT, SSERelay, receipt_sse_events
from reef.inference.dialects import ModelCall
from reef.inference.types import InferenceArtifact, InferenceStream, RuntimeLoadMismatchError
from reef.protocol.base import JsonValue

logger = logging.getLogger(__name__)


def client_headers(upstream: Mapping[str, str], artifact_id: str) -> dict[str, str]:
    """The headers of the engine's answer for the client, with the artifact that answered."""
    excluded = (RECORD_HEADER, ARTIFACT_HEADER, "content-length", "transfer-encoding")
    headers = {key: value for key, value in upstream.items() if key.lower() not in excluded}
    headers[ARTIFACT_HEADER] = artifact_id
    return headers


def stream_error(upstream: InferenceStream, relay: SSERelay | None) -> str | None:
    """Why the engine's stream, read to its end, is not complete; None for a complete one (``relay_stream``)."""
    if not 200 <= upstream.status < 300:
        return f"the engine's stream returned HTTP {upstream.status}"
    if upstream.record_response_pending and upstream.record_response is None:
        return "the engine's stream ended without its promised capture"
    if upstream.record_response is not None and inference_aborted(upstream.record_response):
        return INFERENCE_ABORT_ERROR
    if relay is not None and relay.error is not None:
        return relay.error
    if relay is not None and relay.terminal is None:
        return "the engine's SSE stream ended without a terminal event"
    return None


async def relay_chunks(
    upstream: InferenceStream,
    response: web.StreamResponse,
    relay: SSERelay | None,
    body: bytearray | None,
    *,
    captured_stream: bool,
) -> None:
    """Write the engine's chunks to the client, through ``relay`` for an SSE stream, and keep them in ``body`` for the
    record of a stream without a capture."""
    async for chunk in upstream.chunks:
        if body is not None and upstream.record_response is None:
            body.extend(chunk)
        if relay is None:
            await response.write(chunk)
        else:
            terminal = await relay.feed(chunk)
            if terminal and not captured_stream:
                # Ordinary opaque proxies keep their terminal-frame contract; they are not qualified pins.
                break
    if relay is not None and (captured_stream or relay.terminal is None):
        await relay.finish()


@dataclass(frozen=True)
class StreamRelay:
    """The relay of an engine's streams to the clients of one inference replica.

    Values: ``records`` appends the record of a stream. ``timeout_seconds`` is the positive time that a stream has,
    from the call to the engine to its last chunk. ``stream_rewrites`` are the names of the
    changes to its SSE streams (``run.stream_rewrites`` of the adapter).

    Purpose: ``InferenceReplica`` makes one and gives each streaming call of a row to ``relay_stream``.
    """

    records: CallRecords
    timeout_seconds: float
    stream_rewrites: tuple[str, ...]

    async def open_upstream(
        self, call: ModelCall, served: ServedArtifact, serving_config: Mapping[str, JsonValue]
    ) -> InferenceStream:
        """Send ``call`` to the engine of ``served`` and return its open stream. Raise ``RuntimeLoadMismatchError``
        when the engine refuses the model name (421), and a 502 or 504 when it does not answer."""
        try:
            return await asyncio.wait_for(
                call.open_stream(
                    InferenceArtifact(
                        served.artifact_id, served_model=served.model_name, serving_config=serving_config
                    )
                ),
                timeout=self.timeout_seconds,
            )
        except UpstreamStatusError as exc:
            if exc.status == 421:
                raise RuntimeLoadMismatchError("the engine refused the selected binding") from exc
            raise
        # A timeout of the connection is both a TimeoutError and a ClientError.
        # Keep plain-text 502/504; RequestStatusError adds a "<code>: " prefix on model routes.
        except TimeoutError as exc:
            raise web.HTTPGatewayTimeout(text=f"the engine at {served.url} did not answer in time") from exc
        except aiohttp.ClientError as exc:
            raise web.HTTPBadGateway(text=f"the engine at {served.url} failed: {exc}") from exc

    async def relay_stream(
        self,
        request: web.Request,
        path: str,
        parsed: RequestHeaders,
        call: ModelCall,
        served: ServedArtifact,
        *,
        record: bool,
        traffic: TrafficChoice | None = None,
        serving_config: Mapping[str, JsonValue],
        client_records_cut: bool = False,
    ) -> web.StreamResponse:
        """Stream the engine's answer to ``call`` to the client and, for a recorded call, append its record at the end, once. An
        SSE stream gets the record's receipt before its terminal event. The handler gets ``serving_config``, the
        override that its ``request_payload`` received, in ``InferenceArtifact``.

        The stream is complete when the engine answered with a 2xx status, reported no error or abort, ended an SSE
        stream with a successful terminal event, and delivered a promised capture
        (``InferenceStream.record_response_pending``). After the client response started, a failure (the engine's
        error, a transport error, a handler's ``RuntimeLoadMismatchError``, the timeout, a missing capture or
        terminal event) ends it without its terminal event and closes the connection, so the client reads a
        transport error and no receipt.
        An engine abort keeps its terminal event, without a receipt.
        An exception before the client response started is raised again: an engine's 4xx keeps its status and
        message, and its refusal of the row's model name (421) is ``RuntimeLoadMismatchError``. That error leaves
        this method only then, so the caller can retry the refusal without a second response.
        With ``client_records_cut``, a stream that the client cuts (a reset of its connection or a cancelled handler)
        gets no record, unless the engine reported a failure first: the client appends it. A cut after the record was
        appended, while the receipt goes out, leaves Reef's record.
        """
        deadline = asyncio.get_running_loop().time() + self.timeout_seconds
        upstream = await self.open_upstream(call, served, serving_config)
        body = bytearray()
        complete = False
        error: str | None = None
        recorded = False
        client_cut = False
        unhandled = False
        response: web.StreamResponse | None = None
        relay: SSERelay | None = None
        captured_stream = upstream.record_response_pending or upstream.record_response is not None
        try:
            headers = client_headers(upstream.headers, served.artifact_id)
            content_type = next((value for key, value in headers.items() if key.lower() == "content-type"), "")
            response = web.StreamResponse(status=upstream.status, headers=headers)
            await response.prepare(request)
            relay = (
                SSERelay(path, response, stream_rewrites=self.stream_rewrites, captured_stream=captured_stream)
                if "text/event-stream" in content_type.lower()
                else None
            )
            async with asyncio.timeout_at(deadline):
                await relay_chunks(
                    upstream, response, relay, body if record else None, captured_stream=captured_stream
                )
            error = stream_error(upstream, relay)
            complete = error is None
            if relay is not None and relay.terminal is not None:
                if complete:
                    frames: tuple[bytes, ...] = (relay.terminal,)
                    if record:
                        recorded = True
                        raw_body = b"" if upstream.record_response is not None else bytes(body)
                        record_id = await write_record(
                            self.records.record_stream,
                            parsed,
                            call.recorded,
                            upstream,
                            raw_body,
                            served.artifact_id,
                            traffic,
                            complete=True,
                            error=None,
                            aggregated_text=relay.aggregated_text,
                        )
                        frames = receipt_sse_events(path, relay.chat_identity, relay.terminal, record_id)
                    for frame in frames:
                        await response.write(frame)
                elif error == INFERENCE_ABORT_ERROR:
                    await response.write(relay.terminal)
        except ConnectionResetError:
            # The engine's stream can reset too: only a reset of the client's connection is a client cut.
            client_cut = request.transport is None or request.transport.is_closing()
            if response is None:
                unhandled = True
                raise
            complete = False
            error = CLIENT_DISCONNECT_ERROR
        except (aiohttp.ClientError, ValueError, RuntimeLoadMismatchError, TimeoutError) as exc:
            if response is None or not response.prepared:
                # Setup failed before the client response started: the error is the answer.
                unhandled = True
                raise
            complete = False
            error = "the engine's stream timed out" if isinstance(exc, TimeoutError) else str(exc)
        except asyncio.CancelledError:
            # A service that stops cancels a stream too, and its client still waits for the record.
            client_cut = request.transport is None or request.transport.is_closing()
            complete = False
            error = STREAM_CANCELLED_ERROR
            unhandled = True
            raise
        except Exception as exc:
            complete = False
            if error is None:
                error = type(exc).__name__
            unhandled = True
            raise
        except BaseException:
            complete = False
            unhandled = True
            raise
        finally:
            try:
                await upstream.close()
                if error is not None:
                    logger.warning("stream of %s for %s ended early: %s", path, parsed.scenario, error)
                # A stream that the engine failed keeps its record, also when the client cut it afterwards.
                engine_failed = (relay is not None and relay.error is not None) or (
                    upstream.record_response is not None and inference_aborted(upstream.record_response)
                )
                if record and not recorded and not (client_cut and client_records_cut and not engine_failed):
                    raw_body = b"" if upstream.record_response is not None else bytes(body)
                    try:
                        await write_record(
                            self.records.record_stream,
                            parsed,
                            call.recorded,
                            upstream,
                            raw_body,
                            served.artifact_id,
                            traffic,
                            complete=complete,
                            error=error,
                            # A complete stream that no relay read, such as SSE sent as text/plain, keeps the text
                            # that ``stream_record`` reads from its body.
                            aggregated_text=UNSET_AGGREGATED_TEXT if complete and relay is None else None,
                        )
                    except Exception:
                        logger.exception("could not append the record of a stream of %s", parsed.scenario)
            except BaseException:
                unhandled = True
                raise
            finally:
                if unhandled and response is not None and response.prepared and request.transport is not None:
                    # Standard SDKs accept a clean HTTP EOF even without an SSE terminal event.
                    request.transport.abort()
        if response.prepared and 200 <= upstream.status < 300 and not complete and error != INFERENCE_ABORT_ERROR:
            # Standard SDKs accept a clean HTTP EOF even without an SSE terminal event.
            transport = request.transport
            if transport is not None:
                transport.abort()
        return response
