"""The recorder of the model calls of a run: each call that a capture proxy captures becomes a record item (RFC #2246)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

from reef_client.serve import CapturedTurn

from reef.core.records_types import AgentRecord, RequestType
from reef.harness.capture import CaptureObserver
from reef.storage.data.item_kinds import run_call_id
from reef.storage.data.items import NewItem, ScenarioArchivedError
from reef.storage.data.store import DataStore
from reef.storage.scenario.record_items import run_call_item

logger = logging.getLogger(__name__)


class RunCalls(CaptureObserver):
    """Keeps each model call of one session of a run in the data store, as the call ends.

    Values: ``data`` is the store, and ``owner`` the owner of ``scenario``, the scenario that the run belongs to.
    ``source`` is the kind of the run, which is not ``evaluation`` (``reef.storage.data.metadata.RUN_SOURCE``),
    ``run_id`` names the run, and ``session`` names the calls that can link to each other
    (``reef.storage.data.metadata.check_record_origin``). ``artifact_id`` is the artifact that answers the calls, or
    None. ``tags`` go to each call's ``metadata.tags``, as the ``x-reef-tag-*`` headers of a scenario's own call do.
    ``next_index`` is the number of calls captured so far, which is the index of the next call. ``generation`` is
    the generation of ``scenario`` that the calls are written for.

    Purpose: the code that starts a session gives one to the session's capture proxy (``CaptureProxy.observer``, or
    ``TaskRolloutRunner.capture_observer``), and closes it when the session ends. One writer thread keeps the calls
    in call order, so the agent does not wait for the store. A call that the store does not keep is logged, and the
    session goes on. Evaluation rollouts keep their calls with ``reef.evaluation.service.calls.RolloutCalls``.
    """

    def __init__(
        self,
        data: DataStore,
        owner: str,
        scenario: str,
        source: str,
        run_id: str,
        session: str,
        *,
        artifact_id: str | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        self.data = data
        self.owner = owner
        self.scenario = scenario
        self.source = source
        self.run_id = run_id
        self.session = session
        self.artifact_id = artifact_id
        self.tags = dict(tags or {})
        self.next_index = 0
        self.generation = data.scenario_generation(owner, scenario)
        self.lock = threading.Lock()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reef-run-calls")

    def call_captured(self, turn: CapturedTurn) -> None:
        """Keep ``turn`` as the next call of the session. The record's payload is the request body with ``response``,
        the response body without its ``training`` block, or null; a body that is not a JSON object is kept as an
        empty request or a null response. The record's time is the start of the call."""
        payload = dict(turn.request) if isinstance(turn.request, Mapping) else {}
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
            record = AgentRecord(
                run_call_id(self.source, self.run_id, self.session, index),
                self.scenario,
                RequestType.INFERENCE,
                payload,
                turn.at - turn.duration_s,
                artifact_id=self.artifact_id,
            )
            item = run_call_item(record, self.source, self.run_id, self.session)
            try:
                self.writer.submit(self.keep, item)
            except RuntimeError:
                logger.warning("call %s ended after its session; not kept", item.item_id)

    def keep(self, item: NewItem) -> None:
        try:
            try:
                self.data.create(self.owner, [item], generation=self.generation)
            except ScenarioArchivedError:
                # The generation ended meanwhile: the call belongs to the scenario's current generation.
                self.generation = self.data.scenario_generation(self.owner, self.scenario)
                self.data.create(self.owner, [item], generation=self.generation)
        except Exception:
            # The kept calls are for people to read: a call that the store refuses must not change the session.
            logger.exception("could not keep call %s", item.item_id)

    def close(self) -> None:
        """Take no new call, and return when the store keeps each captured call or has refused it."""
        self.writer.shutdown(wait=True)


__all__ = ["RunCalls"]
