"""Receiver-side admission for production requests on a mutable engine stack."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

from aiohttp import web
from reef_client.provider_protocol import SSE_DONE, SSEFrameDecoder, frame_data

from reef.core.weight_layout import WeightLayout
from reef.inference.types import parse_full_weight_name


class StreamCompletionVerifier:
    """Verify incrementally that an upstream generation response proved its generation stopped.

    Values: ``is_sse`` is True when ``content_type`` contains ``text/event-stream``. ``engine`` is ``"sglang"`` or
    ``"vllm"``. For SSE responses, ``decoder`` buffers at most one incomplete frame, ``frame_count`` counts parsed
    JSON object frames before ``[DONE]``, ``done_seen`` tracks whether ``[DONE]`` arrived, ``failed`` latches any
    protocol or error failure, ``first_was_refusal`` tracks a single-object pre-generation refusal,
    ``first_error_truthy`` tracks a truthy ``error`` on the first frame, and ``last_finished`` records whether the
    newest frame carried a native finish reason. For non-SSE responses, ``body`` collects the single JSON body.
    Purpose: ``RemoteInferenceServer.forward`` feeds chunks during pinned relays in O(single frame) memory for SSE
    streams.
    """

    def __init__(self, content_type: str, engine: str) -> None:
        self.is_sse = "text/event-stream" in content_type
        self.engine = engine
        self.decoder = SSEFrameDecoder()
        self.frame_count = 0
        self.done_seen = False
        self.failed = False
        self.first_was_refusal = False
        self.first_error_truthy = False
        self.last_finished = False
        self.body = bytearray()

    def feed(self, chunk: bytes) -> None:
        if not self.is_sse:
            self.body.extend(chunk)
            return
        if self.failed:
            return
        for frame in self.decoder.feed(chunk):
            self.consume_frame(frame)

    def consume_value(self, value: object) -> None:
        if not isinstance(value, dict):
            self.failed = True
            return
        if self.frame_count == 0:
            self.first_error_truthy = bool(value.get("error"))
            self.first_was_refusal = value.get("error") is not None and not any(
                key in value for key in ("text", "choices", "output_ids", "meta_info")
            )
        else:
            if self.first_error_truthy or value.get("error"):
                self.failed = True
                return
            self.first_was_refusal = False
        self.frame_count += 1
        if self.engine == "sglang":
            meta = value.get("meta_info")
            self.last_finished = isinstance(meta, dict) and meta.get("finish_reason") is not None
        else:
            choices = value.get("choices")
            self.last_finished = (
                isinstance(choices, list)
                and bool(choices)
                and all(isinstance(choice, dict) and choice.get("finish_reason") is not None for choice in choices)
            )

    def consume_frame(self, frame: bytes) -> None:
        if self.failed:
            return
        data = frame_data(frame)
        if not data:
            return
        if self.done_seen:
            self.failed = True
            return
        if data == SSE_DONE:
            self.done_seen = True
            return
        try:
            value = json.loads(data)
        except ValueError:
            self.failed = True
            return
        self.consume_value(value)

    def verified(self) -> bool:
        if self.is_sse:
            final, remainder = self.decoder.finalize()
            for frame in final:
                self.consume_frame(frame)
            if self.failed or remainder.strip() or self.frame_count == 0:
                return False
        else:
            try:
                value = json.loads(bytes(self.body))
            except ValueError:
                return False
            self.consume_value(value)
            if self.failed or self.frame_count == 0:
                return False
        if self.frame_count == 1 and self.first_was_refusal:
            return True
        if self.first_error_truthy:
            return False
        return self.last_finished


class RequestPins:
    """Pin admitted requests until their upstream transport ends, before any engine mutation.

    Values: ``enabled`` is true for engines that serve published weights, whose owner always requests pinning.
    It is false before startup and for training rollouts or endpoint-only use, which claim no artifact binding.
    ``layout`` is "full" or "adapter" and ``drain_timeout_s`` is a positive, finite drain bound in seconds. A
    pinned startup checks and sets both; they keep their defaults otherwise. The drain bound also limits waiting
    for the control lock when an owner sequence is supplied. ``full_load_id`` is None or an acknowledged
    full-weight load ID; ``adapters`` is the set of acknowledged immutable adapter names.
    ``base_load_id`` is None or, on an adapter stack, the load ID that the owner gave the base model before any load
    (``initialize-version``). No adapter load changes the base model, so the ID names it until a reset or a
    quarantine.
    ``loaded`` records whether any load succeeded since reset, even when every adapter was later removed.
    ``uncertain`` latches an ambiguous operation until engine retirement and recovery. Admission requires
    ``accepting`` and not ``uncertain``; a concurrent quarantine can invalidate a resume's admission flag.
    ``active`` holds this event loop's forwarding tasks; ``idle`` is set exactly when it is empty.

    Purpose: each ``EngineGroup`` of a ``RemoteInferenceServer`` owns one, for the group's engines. The server's
    control routes record the configuration and each binding that the group's engines acknowledged, and its
    ``forward`` admits and releases each pinned request of the group.

    All methods run on the component's event loop. Admission checks and registration contain no await, so they
    are atomic against closing admission. The group's control lock serializes drain, mutation and resume.
    A disconnected client is drained upstream; an ambiguous upstream closes admission and requires recovery.
    """

    def __init__(self) -> None:
        self.enabled = False
        self.layout: WeightLayout = "full"
        self.drain_timeout_s = 300.0
        self.accepting = False
        self.uncertain = False
        self.full_load_id: str | None = None
        self.adapters: set[str] = set()
        self.base_load_id: str | None = None
        self.loaded = False
        self.active: set[asyncio.Task[Any]] = set()
        self.idle = asyncio.Event()
        self.idle.set()

    def reset(self) -> None:
        """Forget bindings after confirmed engine retirement; admission stays closed."""
        self.accepting = False
        self.uncertain = False
        self.full_load_id = None
        self.adapters.clear()
        self.base_load_id = None
        self.loaded = False

    def quarantine(self) -> None:
        """Close admission after an ambiguous operation; a load or resume cannot clear this latch."""
        self.accepting = False
        self.uncertain = True
        self.full_load_id = None
        self.adapters.clear()
        self.base_load_id = None

    def admit(self, name: str, payload: Mapping[str, Any]) -> asyncio.Task[Any]:
        """Check and count a request without yielding; refuse stale, unbound or mismatched model selections.

        ``name`` is the served-model name that the request selects and ``payload`` its native generation body.
        A full-weight name (``full_weight_name``) selects whole model weights: a full-weight stack admits it for
        its acknowledged load (``full_load_id``), and an adapter stack for its base model (``base_load_id``). In
        both cases the body's ``model`` is absent or equal to the name's model path, and the body has no
        ``lora_path``. An adapter stack also admits an acknowledged adapter name that is also the body's
        ``lora_path``. Neither stack admits another adapter selector. Any other request gets HTTP 421, which
        changes no state.
        """
        try:
            selected = parse_full_weight_name(name)
        except ValueError:
            selected = None
        if selected is not None:
            model_path, load_id = selected
            bound_load_id = self.full_load_id if self.layout == "full" else self.base_load_id
            # A load ID is a string, so it never equals a binding that is None.
            bound = (
                load_id == bound_load_id
                and payload.get("lora_path") is None
                and payload.get("model") in (None, model_path)
            )
        elif self.layout == "full":
            bound = False
        else:
            bound = name in self.adapters and payload.get("lora_path") == name
        if (
            not bound
            or not self.accepting
            or self.uncertain
            or any(key in payload for key in ("lora_id", "lora_name"))
        ):
            raise web.HTTPMisdirectedRequest(text="the selected inference binding is unavailable")
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("request admission needs an asyncio task")
        self.active.add(task)
        self.idle.clear()
        return task

    def release(self, task: asyncio.Task[Any]) -> None:
        """Release a relay after completion or quarantine, never as proof that a detached engine stopped."""
        if task not in self.active:
            return
        self.active.discard(task)
        if not self.active:
            self.idle.set()

    def transfer(self, old: asyncio.Task[Any], new: asyncio.Task[Any]) -> asyncio.Task[Any]:
        """Move an active pin from ``old`` to ``new`` so explicit interrupts cancel ``new`` directly."""
        self.active.discard(old)
        self.active.add(new)
        self.idle.clear()
        return new

    async def interrupt(self) -> None:
        """Cancel client relays before engine retirement; cancellation alone does not restore a binding."""
        self.accepting = False
        tasks = tuple(self.active)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def drain(self) -> None:
        """Close admission and wait before pausing the engine, or quarantine on an unbounded generation."""
        self.accepting = False
        if self.uncertain:
            await self.interrupt()
            return
        try:
            await asyncio.wait_for(self.idle.wait(), self.drain_timeout_s)
        except TimeoutError as exc:
            self.quarantine()
            await self.interrupt()
            raise web.HTTPServiceUnavailable(text="inference drain timed out; engine recovery is required") from exc
