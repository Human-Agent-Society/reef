"""Receiver-side admission for production requests on a mutable engine stack."""

from __future__ import annotations

import asyncio
import codecs
import json
import re
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

from aiohttp import web
from reef_client.provider_protocol import SSE_DONE

from reef.core.weight_layout import WeightLayout
from reef.inference.types import parse_full_weight_name

#: Characters stripped by ``bytes.strip()``, used so SSE remainder checks match raw byte semantics.
ASCII_WHITESPACE = " \t\r\n\x0b\x0c"
#: Keys whose presence marks an object as a generation payload rather than a pre-generation refusal.
REFUSAL_EXCLUDED_KEYS = ("text", "choices", "output_ids", "meta_info")
#: SSE line endings as defined by the SSE specification (CR, LF, or CRLF).
LINE_END = re.compile(r"[\r\n]")


def is_refusal_object(value: Mapping[str, object]) -> bool:
    """Whether a lone JSON object ``value`` is a pre-generation engine refusal."""
    return value.get("error") is not None and not any(key in value for key in REFUSAL_EXCLUDED_KEYS)


def is_vllm_usage_chunk(value: Mapping[str, object]) -> bool:
    """Whether JSON object ``value`` is a vLLM trailing usage-only stream event (``choices == []`` with ``usage``)."""
    return value.get("choices") == [] and isinstance(value.get("usage"), Mapping) and value.get("error") is None


def has_finish_reason(value: Mapping[str, object], engine: str) -> bool:
    """Whether JSON object ``value`` carries a native finish reason for ``engine``."""
    if engine == "sglang":
        meta = value.get("meta_info")
        return isinstance(meta, dict) and meta.get("finish_reason") is not None
    choices = value.get("choices")
    return (
        isinstance(choices, list)
        and bool(choices)
        and all(isinstance(choice, dict) and choice.get("finish_reason") is not None for choice in choices)
    )


class StreamCompletionVerifier:
    """Verify incrementally whether an SSE byte stream proves that one native generation stopped.

    Values:
    - ``engine`` is a ``str``. ``"sglang"`` checks ``meta_info.finish_reason`` on the last JSON event;
      any other value (for ``"vllm"``) checks ``finish_reason`` on every entry of a non-empty ``choices`` list.
    - ``decoder`` is a UTF-8 incremental decoder with ``errors="replace"`` that holds at most 3 incomplete bytes.
    - ``line_parts`` is the ordered list of decoded chunks for the current unfinished line, without CR or LF;
      it is empty after a line end or when ``failed`` is true.
    - ``data_lines`` is the ordered list of ``data:`` field values (each with at most one leading ASCII space
      removed) for the current unfinished SSE event; it is empty after an event boundary or when ``failed`` is true.
    - ``pending_cr`` is true iff the last decoded character was CR not yet paired with a following LF.
    - ``event_has_nonspace`` is true iff any completed line in the current unfinished event contained a character
      outside ``ASCII_WHITESPACE``.
    - ``done_seen`` is true iff a completed event with data equal to ``SSE_DONE`` has been observed.
    - ``frame_count`` is a non-negative ``int`` counting completed non-empty JSON data events observed so far.
    - ``single_refusal`` is true iff ``frame_count >= 1`` and the first JSON event satisfied
      ``is_refusal_object``.
    - ``has_error`` is true iff any observed JSON event had a truthy ``"error"`` value.
    - ``last_has_finish_reason`` is true iff the most recently observed JSON event satisfied ``has_finish_reason``;
      for engines other than ``"sglang"`` (vLLM), events matching ``is_vllm_usage_chunk`` leave this value unchanged,
      matching ``VLLMStreamCapture.accept``.
    - ``failed`` is a monotonic ``bool`` latch that becomes true upon trailing data after ``SSE_DONE``,
      invalid JSON, a non-object JSON event, or an unfinished non-whitespace event at EOF; once true, subsequent
      bytes are ignored and buffers are cleared.
    - ``finished`` is a monotonic ``bool`` flag that becomes true once ``finish`` completes.

    Invariant: retained state is ``O(single frame)`` because each line and event is processed and discarded upon
    completion, and no parsed JSON object or prior frame is stored.

    Purpose: ``RemoteInferenceServer.forward`` feeds each upstream SSE chunk into one verifier per pinned request
    instead of buffering the entire stream. ``generation_stopped`` applies the same rules to a JSON body.
    """

    def __init__(self, engine: str) -> None:
        self.engine = engine
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.line_parts: list[str] = []
        self.data_lines: list[str] = []
        self.pending_cr = False
        self.event_has_nonspace = False
        self.done_seen = False
        self.frame_count = 0
        self.single_refusal = False
        self.has_error = False
        self.last_has_finish_reason = False
        self.failed = False
        self.finished = False

    def fail(self) -> None:
        """Latch failure and release buffered state for the remainder of the stream."""
        self.failed = True
        self.line_parts.clear()
        self.data_lines.clear()
        self.pending_cr = False
        self.event_has_nonspace = False

    def feed(self, chunk: bytes) -> None:
        """Consume raw SSE bytes ``chunk`` and update completion state without retaining prior frames.

        Raises ``RuntimeError`` if called after ``finish``.
        """
        if self.finished:
            raise RuntimeError("cannot feed a finished StreamCompletionVerifier")
        if self.failed or not chunk:
            return
        self.consume_text(self.decoder.decode(chunk, final=False))

    def finish(self) -> bool:
        """Flush pending UTF-8 bytes, reject unfinished non-whitespace events, and return the result.

        Returns true iff the stream proves that its generation stopped: it holds only a refusal before generation
        (``is_refusal_object``), or it reports no error and its last event has a native finish reason.
        Repeated calls return the same result without decoding again.
        """
        if not self.finished:
            if not self.failed:
                self.consume_text(self.decoder.decode(b"", final=True))
            if not self.failed and (
                self.event_has_nonspace or any(part.strip(ASCII_WHITESPACE) for part in self.line_parts)
            ):
                self.fail()
            self.line_parts.clear()
            self.data_lines.clear()
            self.finished = True
        if self.failed or self.frame_count == 0:
            return False
        if self.frame_count == 1 and self.single_refusal:
            return True
        if self.has_error:
            return False
        return self.last_has_finish_reason

    def consume_text(self, text: str) -> None:
        """Split decoded ``text`` on CR, LF, and CRLF line ends and advance line and event state."""
        position = 0
        length = len(text)
        while position < length and not self.failed:
            if self.pending_cr:
                self.pending_cr = False
                if text[position] == "\n":
                    position += 1
                    continue
            match = LINE_END.search(text, position)
            if match is None:
                self.line_parts.append(text[position:])
                return
            end = match.start()
            if end > position:
                self.line_parts.append(text[position:end])
            self.finish_line()
            self.pending_cr = text[end] == "\r"
            position = end + 1

    def finish_line(self) -> None:
        """Finish the current line; an empty line ends the current SSE event."""
        if not self.line_parts:
            self.finish_event()
            return
        line = "".join(self.line_parts)
        self.line_parts.clear()
        if line.startswith("data:"):
            self.data_lines.append(line[len("data:") :].removeprefix(" "))
        if not self.event_has_nonspace and line.strip(ASCII_WHITESPACE):
            self.event_has_nonspace = True

    def finish_event(self) -> None:
        """Validate the completed SSE event's joined ``data:`` payload and clear event buffers."""
        data = "\n".join(self.data_lines)
        self.data_lines.clear()
        self.event_has_nonspace = False
        if not data:
            return
        # The terminal marker ends a stream: data or a second marker after it is not a native answer.
        if self.done_seen:
            self.fail()
            return
        if data == SSE_DONE:
            self.done_seen = True
            return
        try:
            value = json.loads(data)
        except ValueError:
            self.fail()
            return
        if not isinstance(value, dict):
            self.fail()
            return
        self.frame_count += 1
        if self.frame_count == 1:
            self.single_refusal = is_refusal_object(value)
        if value.get("error"):
            self.has_error = True
        if self.engine == "sglang" or not is_vllm_usage_chunk(value):
            self.last_has_finish_reason = has_finish_reason(value, self.engine)


def generation_stopped(body: bytes, engine: str) -> bool:
    """Whether the complete JSON ``body`` of a successful upstream response proves that its generation stopped.

    ``body`` is the buffered answer of the "sglang" or "vllm" ``engine`` to one admitted native generation
    (``StreamCompletionVerifier`` reads a streamed one). True for a refusal before generation, which is an object with
    an ``error`` and no generation field, and for an object without an error that has a native finish reason.
    False for every other body, a truncated or malformed one included: the
    engine may then still generate. Admission and the drain before each change of weights bind the request to its
    weights; the body only shows whether the generation stopped. The receiver keeps the bytes unchanged in every
    case.
    """
    try:
        value = json.loads(body)
    except ValueError:
        return False
    if not isinstance(value, dict):
        return False
    if is_refusal_object(value):
        return True
    if value.get("error"):
        return False
    return has_finish_reason(value, engine)


def is_single_generation(payload: Mapping[str, object]) -> bool:
    """Whether SGLang runs ``payload`` as one generation: one prompt with one sample, not a batch."""
    token_ids, sampling = payload.get("input_ids"), payload.get("sampling_params")
    single_prompt = isinstance(payload.get("text"), str) or (
        isinstance(token_ids, list) and bool(token_ids) and isinstance(token_ids[0], int)
    )
    return single_prompt and (sampling is None or (isinstance(sampling, dict) and sampling.get("n") in (None, 1)))


def sglang_ended_generation(status: int, body: bytes, payload: Mapping[str, object]) -> bool:
    """Whether a failed answer of SGLang proves that it no longer runs the generation of ``payload``.

    SGLang answers 503 with its own error object after its scheduler ended the request: the queue was full, or the
    request waited or ran longer than the limits of the server. The router in front of it writes another object
    (``{"error": ...}``), which says nothing about an attempt whose connection was lost. A batch is no proof either:
    the first entry that ends answers for all of them while the others can still run.
    """
    if status != 503 or not is_single_generation(payload):
        return False
    try:
        value = json.loads(body)
    except ValueError:
        return False
    return (
        isinstance(value, dict)
        and value.get("object") == "error"
        and value.get("code") == 503
        and isinstance(value.get("message"), str)
        and "error" not in value
    )


class RequestPins:
    """Pin admitted requests until their upstream transport ends, before any engine mutation.

    Values: ``enabled`` is true for engines that serve published weights, whose owner always requests pinning.
    It is false before startup and for training rollouts or endpoint-only use, which claim no artifact binding.
    ``layout`` is "full" or "adapter" and ``drain_timeout_s`` is a positive, finite drain bound in seconds. A
    pinned startup checks and sets both; they keep their defaults otherwise. ``changes_adapters_while_serving`` is
    set by the same startup: true when the engine loads and unloads one adapter without an effect on the requests of
    the others, so that neither needs a pause. The drain bound also limits waiting
    for the control lock when an owner sequence is supplied. ``full_load_id`` is None or an acknowledged
    full-weight load ID; ``adapters`` is the set of acknowledged immutable adapter names.
    ``base_load_id`` is None or, on an adapter stack, the load ID that the owner gave the base model before any load
    (``initialize-version``). No adapter load changes the base model, so the ID names it until a reset or a
    quarantine.
    ``loaded`` records whether any load succeeded since reset, even when every adapter was later removed.
    ``uncertain`` latches an ambiguous operation until engine retirement and recovery. Admission requires
    ``accepting`` and not ``uncertain``; a concurrent quarantine can invalidate a resume's admission flag.
    ``active`` maps each forwarding task of this event loop to the served-model name that its request selected;
    ``idle`` is set exactly when it is empty. ``released`` is set each time a task leaves ``active``, for
    ``drain_adapter`` and ``finish_others``, which clear it.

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
        self.changes_adapters_while_serving = False
        self.accepting = False
        self.uncertain = False
        self.full_load_id: str | None = None
        self.adapters: set[str] = set()
        self.base_load_id: str | None = None
        self.loaded = False
        self.active: dict[asyncio.Task[Any], str] = {}
        self.idle = asyncio.Event()
        self.idle.set()
        self.released = asyncio.Event()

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
        self.active[task] = name
        self.idle.clear()
        return task

    def release(self, task: asyncio.Task[Any]) -> None:
        """Release a relay after completion or quarantine, never as proof that a detached engine stopped."""
        if self.active.pop(task, None) is None:
            return
        self.released.set()
        if not self.active:
            self.idle.set()

    def transfer(self, old: asyncio.Task[Any], new: asyncio.Task[Any]) -> asyncio.Task[Any]:
        """Move an active pin from ``old`` to ``new`` so explicit interrupts cancel ``new`` directly."""
        self.active[new] = self.active.pop(old)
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

    async def drain_adapter(self, name: str) -> None:
        """Stop admitting the adapter ``name`` and wait for its requests; other names stay admitted.

        A request that outlasts the drain bound quarantines the engines, as in ``drain``, but keeps running until
        recovery: the caller first lets the other requests end (``finish_others``). A wait that ends in another way,
        such as a cancelled one, admits the name again when it was admitted before.
        """
        admitted = name in self.adapters
        self.adapters.discard(name)

        async def _released() -> None:
            while name in self.active.values():
                self.released.clear()
                await self.released.wait()

        try:
            await asyncio.wait_for(_released(), self.drain_timeout_s)
        except TimeoutError as exc:
            self.quarantine()
            raise web.HTTPServiceUnavailable(text="adapter drain timed out; engine recovery is required") from exc
        except BaseException:
            if admitted and not self.uncertain:
                self.adapters.add(name)
            raise

    async def finish_others(self, name: str | None) -> None:
        """Wait at most the drain bound until only requests of the adapter ``name`` run, or none when it is None.

        A failed load or unload calls this after ``quarantine`` closed admission and before it reports the failure,
        because the recovery that follows cancels every request. Requests that outlast the bound keep running.
        """

        async def _finished() -> None:
            while any(active_name != name for active_name in self.active.values()):
                self.released.clear()
                await self.released.wait()

        with suppress(TimeoutError):
            await asyncio.wait_for(_finished(), self.drain_timeout_s)
