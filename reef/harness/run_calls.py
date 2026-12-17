"""The recorder of the model calls of a run: each call that a capture proxy captures becomes a record (RFC #2246)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from reef_client.serve import CapturedTurn

from reef.core.model_calls import CallSummary
from reef.harness.capture import CaptureObserver
from reef.storage.scenario.record_items import RunCallStore

logger = logging.getLogger(__name__)


class RunCalls(CaptureObserver):
    """Gives each model call of one session of a run to the session's store, as the call ends.

    Values: ``store`` keeps the calls (``RunCallStore.append``). ``tags`` go to each call's ``metadata.tags``, as
    the ``x-reef-tag-*`` headers of a scenario's own call do. ``next_index`` is the number of calls captured so far,
    which is the index of the next call.

    Purpose: the code that starts a session gives one to the session's capture proxy (``CaptureProxy.observer``, or
    ``TaskRolloutRunner.capture_observer``), and closes it when the session ends. One writer thread keeps the calls
    in call order, so the agent does not wait for the store. A call that the store does not keep is logged, and the
    session goes on. Evaluation rollouts keep their calls with ``reef.evaluation.service.calls.RolloutCalls``.
    """

    def __init__(self, store: RunCallStore, *, tags: Mapping[str, str] | None = None) -> None:
        self.store = store
        self.tags = dict(tags or {})
        self.next_index = 0
        self.lock = threading.Lock()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reef-run-calls")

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
            metadata["tags"] = {**(metadata.get("tags") or {}), **self.tags}
            payload["metadata"] = metadata
        with self.lock:
            index = self.next_index
            self.next_index += 1
            summary = CallSummary.of_answer(
                index, turn.path, turn.status, turn.at - turn.duration_s, turn.duration_s, response
            )
            try:
                self.writer.submit(self.keep, summary, payload)
            except RuntimeError:
                logger.warning("call %s ended after its session; not kept", self.store.item_id(index))

    def keep(self, summary: CallSummary, payload: Mapping[str, Any]) -> None:
        try:
            self.store.append(summary, payload)
        except Exception:
            # The kept calls are for people to read: a call that the store refuses must not change the session.
            logger.exception("could not keep call %s", self.store.item_id(summary.index))

    def close(self) -> None:
        """Take no new call, and return when the store keeps each captured call or has refused it."""
        self.writer.shutdown(wait=True)


__all__ = ["RunCalls"]
