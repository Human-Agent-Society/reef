"""The recorder of the model calls of a run: each call that a capture proxy captures becomes a record (RFC #2246)."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from reef_client.serve import CapturedTurn

from reef.core.model_calls import CallSummary
from reef.harness.capture import CaptureObserver
from reef.storage.scenario.record_items import RunCallStore

logger = logging.getLogger(__name__)


#: The threads of the writers of one run (``CallWriters``).
RUN_CALL_WRITERS = 8


class CallWriters:
    """The threads that keep the calls of the sessions of one run: at most ``threads`` writes to the store at a time.

    Purpose: the code that runs many sessions at once makes one, gives it to the ``RunCalls`` of each session, and
    closes it at the end of the run. The store is then used by ``threads`` threads, however many sessions run: each
    write takes a connection of the store's pool.
    Close each session before the writers: a session keeps no call that it captures after the writers are closed,
    and logs how many.
    """

    def __init__(self, threads: int = RUN_CALL_WRITERS) -> None:
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="reef-run-calls")

    def close(self) -> None:
        """Take no new write, and return when each write that waits has run."""
        self.pool.shutdown(wait=True)


class RunCalls(CaptureObserver):
    """Gives each model call of one session of a run to the session's store, as the call ends.

    Values: ``store`` keeps the calls (``RunCallStore.append``). ``tags`` go to each call's ``metadata.tags``, as
    the ``x-reef-tag-*`` headers of a scenario's own call do. ``writers`` are the threads that write to the store;
    without them the session has one thread of its own. ``next_index`` is the number of calls captured so far, which
    is the index of the next call.

    Purpose: the code that starts a session gives one to the session's capture proxy (``CaptureProxy.observer``, or
    ``TaskRolloutRunner.capture_observer``), and closes it when the session ends. The calls of a session are kept
    one at a time, in call order, on a thread of ``writers``, so the agent does not wait for the store. After each
    call the session goes to the end of the writers' queue: a session with many calls does not keep the others
    waiting. A call that the store does not keep is logged, and the session goes on. Evaluation rollouts keep their
    calls with ``reef.evaluation.service.calls.RolloutCalls``.
    """

    def __init__(
        self, store: RunCallStore, *, tags: Mapping[str, str] | None = None, writers: CallWriters | None = None
    ) -> None:
        self.store = store
        self.tags = dict(tags or {})
        self.next_index = 0
        self.lock = threading.Lock()
        self.own_writers = writers is None
        self.writers = writers or CallWriters(1)
        #: The calls that wait for the store, oldest first, and whether a writer has or will take the next one.
        self.waiting: deque[tuple[CallSummary, Mapping[str, Any]]] = deque()
        self.writing = False
        self.closed = False
        #: Set while no call of the session waits or is written.
        self.kept = threading.Event()
        self.kept.set()

    def call_captured(self, turn: CapturedTurn) -> None:
        """Keep ``turn`` as the next call of the session. Its payload is the request body with ``response``: the
        response body without its ``training`` block, or null. A body that is not a JSON object is kept as an
        empty request or a null response. Its summary is ``CallSummary.of_answer`` of the answer, and its time the
        start of the call."""
        payload: dict[str, Any] = dict(turn.request) if isinstance(turn.request, Mapping) else {}
        response = turn.response if isinstance(turn.response, Mapping) else None
        if response is not None and "training" in response:
            response = {key: value for key, value in response.items() if key != "training"}
        payload["response"] = response
        if self.tags:
            metadata = payload.get("metadata")
            metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
            existing_tags = metadata.get("tags")
            metadata["tags"] = {**(existing_tags if isinstance(existing_tags, Mapping) else {}), **self.tags}
            payload["metadata"] = metadata
        with self.lock:
            index = self.next_index
            self.next_index += 1
            summary = CallSummary.of_answer(
                index, turn.path, turn.status, turn.at - turn.duration_s, turn.duration_s, response
            )
            if self.closed:
                logger.warning("call %s ended after its session; not kept", self.store.item_id(index))
                return
            self.waiting.append((summary, payload))
            if not self.writing:
                self.writing = True
                self.kept.clear()
                self.submit()

    def submit(self) -> None:
        """Ask the writers for the session's next call. Called with ``lock`` held and ``writing`` true."""
        try:
            self.writers.pool.submit(self.write_next)
        except RuntimeError:  # the writers of the run are closed
            # The session takes no call after this: a task that the writers still hold finds nothing to write.
            self.closed = True
            logger.warning(
                "the writers ended before session %s; %d calls not kept", self.store.session, len(self.waiting)
            )
            self.waiting.clear()
            self.writing = False
            self.kept.set()

    def write_next(self) -> None:
        """Keep the session's oldest waiting call, then ask the writers again while a call waits."""
        with self.lock:
            if not self.waiting:
                return
            summary, payload = self.waiting.popleft()
        self.keep(summary, payload)
        with self.lock:
            if self.waiting:
                self.submit()
            else:
                self.writing = False
                self.kept.set()

    def keep(self, summary: CallSummary, payload: Mapping[str, Any]) -> None:
        try:
            self.store.append(summary, payload)
        except Exception:
            # The kept calls are for people to read: a call that the store refuses must not change the session.
            logger.exception("could not keep call %s", self.store.item_id(summary.index))

    def close(self) -> None:
        """Take no new call, and return when the store keeps each captured call or has refused it."""
        with self.lock:
            self.closed = True
        self.kept.wait()
        if self.own_writers:
            self.writers.close()


__all__ = ["CallWriters", "RunCalls"]
