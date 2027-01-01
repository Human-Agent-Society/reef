"""The record and the live activity of the model calls of one harness job.

Every model call a method makes in a job goes through ``JobCalls``: the
bindings it receives in ``Services.models`` are ``RecordedBinding`` wrappers,
and a gateway that serves an agent process records in the same object. The
calls land in the job's ``calls.json``, and the activity lines feed the
request page while the job runs.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.harness.gateway import ModelCalls
from reef.harness.runs.model_binding import ModelBinding, ModelBindings
from reef.harness.tree.checks import clip_record_value, redact_secret_shaped

#: The most activity lines a job keeps; the oldest go first.
MAX_ACTIVITY = 300


class JobCalls(ModelCalls):
    """One job's model-call record and live activity, shared by the job's bindings and an agent's gateway.

    Values: ``entries`` is the
    list the job writes to ``calls.json``, one mapping per call in call
    order, each redacted and clipped as ``clip_record_value`` makes it.
    ``lines`` holds the latest ``MAX_ACTIVITY`` activity lines, each
    ``{at, kind, text}`` with ``failed`` on a line that went wrong, its text
    redacted.
    Purpose: the backend makes one per job and hands it out as
    ``Services.calls``; the bindings and an agent's gateway
    record through it, and the request page reads :meth:`activity` from
    another thread.
    """

    def __init__(self, record: list[dict[str, Any]]) -> None:
        self.entries = record
        self.lines: deque[dict[str, Any]] = deque(maxlen=MAX_ACTIVITY)
        self.lock = threading.Lock()

    def spend(self) -> None:
        """Allow the call: a harness job has no budget of model calls."""

    def record(self, entry: Mapping[str, Any]) -> None:
        # Every caller's entry, a gateway's too, is redacted and clipped before the record keeps it.
        clipped = clip_record_value(entry)
        with self.lock:
            self.entries.append(clipped)

    def note(self, kind: str, text: str, *, failed: bool = False) -> None:
        # A line can quote an error or a reply, which the request page shows: it is redacted as the record is.
        shown = redact_secret_shaped(" ".join(text.split()))[:300]
        line: dict[str, Any] = {"at": time.time(), "kind": kind, "text": shown}
        if failed:
            line["failed"] = True
        with self.lock:
            self.lines.append(line)

    def activity(self) -> tuple[dict[str, Any], ...]:
        with self.lock:
            return tuple(dict(line) for line in self.lines)


def ensure_scope_open(captured: ProcessScope | None = None) -> None:
    """Refuse a new model call after the job's or caller's process scope has been stopped."""
    if captured is not None and captured.closed:
        raise RuntimeError("the job was stopped")
    scope = CURRENT_PROCESS_SCOPE.get()
    if scope is not None and scope is not captured and scope.closed:
        raise RuntimeError("the job was stopped")


class RecordedBinding(ModelBinding):
    """A ModelBinding that delegates ``chat`` and ``complete`` to a wrapped binding and records each call.

    Values: ``inner`` is the binding the calls go to, and ``job_calls`` the
    job's ``JobCalls``; the endpoint fields repeat ``inner``'s. Every
    binding of one job shares one ``JobCalls``.
    Purpose: ``recorded_bindings`` wraps every binding a method receives.
    Each call lands in the job record:
    one entry with the model, the request, the reply or the error, the
    provider response when available, the seconds it took and the ``usage``
    (input and output tokens), every text cut at the record cap. A subclass,
    so the method still receives ModelBinding values; it forwards to the
    wrapped binding, so a method's own binding behavior is preserved.
    """

    inner: ModelBinding
    job_calls: JobCalls
    process_scope: ProcessScope | None

    def __init__(self, inner: ModelBinding, calls: JobCalls) -> None:
        super().__init__(
            base_url=inner.base_url,
            model=inner.model,
            api_key=inner.api_key,
            api=inner.api,
            timeout_s=inner.timeout_s,
            metadata=inner.metadata,
        )
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "job_calls", calls)
        object.__setattr__(self, "process_scope", CURRENT_PROCESS_SCOPE.get())

    def chat(self, messages: Sequence[Mapping[str, Any]], *, timeout_s: float | None = None, **params: Any) -> str:
        ensure_scope_open(self.process_scope)
        self.job_calls.note("model", f"asking {self.model}")
        kwargs: dict[str, Any] = dict(params)
        if timeout_s is not None:
            kwargs["timeout_s"] = timeout_s
        # The record bounds the entry, so it holds the call as made.
        entry: dict[str, Any] = {"model": self.model, "messages": messages, "params": kwargs}
        # ``chat`` returns text only; keep the provider response too, including any reasoning it exposed.
        if isinstance(self.inner, ModelBinding):
            self.inner.clear_last_call()
        started = time.monotonic()
        try:
            reply = self.inner.chat(messages, **kwargs)
        except BaseException as exc:
            # The failed call is the job's decision too: the record keeps it before the error propagates.
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        else:
            entry["reply"] = reply
            return reply
        finally:
            # A provider may spend its budget on reasoning and return no final text; retain that response on error too.
            response = self.inner.last_response() if isinstance(self.inner, ModelBinding) else None
            if response is not None:
                entry["response"] = response
            entry["seconds"] = round(time.monotonic() - started, 3)
            usage = self.inner.last_usage() if isinstance(self.inner, ModelBinding) else None
            if usage is not None:
                entry["usage"] = usage
            self.job_calls.record(entry)
            self.note_answer(entry)

    def last_response(self) -> dict[str, Any] | None:
        """The provider response of the latest call, as the wrapped binding kept it."""
        return self.inner.last_response() if isinstance(self.inner, ModelBinding) else None

    def note_answer(self, entry: Mapping[str, Any]) -> None:
        """One activity line for a finished call: how long it took and its tokens, or its error."""
        seconds = entry.get("seconds", 0)
        if "error" in entry:
            self.job_calls.note("model", f"{self.model} failed after {seconds:g} s: {entry['error']}", failed=True)
            return
        usage = entry.get("usage")
        tokens = (
            f", {int(usage.get('input_tokens', 0) or 0):,} → {int(usage.get('output_tokens', 0) or 0):,} tokens"
            if isinstance(usage, Mapping)
            else ""
        )
        self.job_calls.note("model", f"{self.model} answered in {seconds:g} s{tokens}")

    def complete(self, body: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        """A method's raw request goes to the same record as ``chat``: ``body`` in, ``response`` out."""
        ensure_scope_open(self.process_scope)
        self.job_calls.note("model", f"asking {self.model}")
        kwargs: dict[str, Any] = {} if timeout_s is None else {"timeout_s": timeout_s}
        entry: dict[str, Any] = {"model": self.model, "body": body, "params": kwargs}
        started = time.monotonic()
        try:
            response = self.inner.complete(body, **kwargs)
        except BaseException as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["seconds"] = round(time.monotonic() - started, 3)
            self.job_calls.record(entry)
            self.note_answer(entry)
            raise
        entry["response"] = response
        entry["seconds"] = round(time.monotonic() - started, 3)
        # The wrapped binding's complete records the usage of the response it returned.
        usage = self.inner.last_usage()
        if usage is not None:
            entry["usage"] = usage
        self.job_calls.record(entry)
        self.note_answer(entry)
        return response


def call_tokens(record: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """Input and output tokens summed over the record's calls that reported usage."""
    usages = [entry["usage"] for entry in record if isinstance(entry.get("usage"), Mapping)]
    return (
        sum(int(usage.get("input_tokens", 0) or 0) for usage in usages),
        sum(int(usage.get("output_tokens", 0) or 0) for usage in usages),
    )


def recorded_bindings(models: ModelBindings, calls: JobCalls) -> ModelBindings:
    """The method's view: every call of the job's models lands in the job's record, ``calls``."""

    def wrap(binding: ModelBinding) -> ModelBinding:
        return RecordedBinding(binding, calls)

    return ModelBindings(
        served=wrap(models.served),
        named={name: wrap(models[name]) for name in models if name != "served"},
    )


__all__ = ["JobCalls", "RecordedBinding", "call_tokens", "recorded_bindings"]
