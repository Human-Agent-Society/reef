"""Queued requests and their state until the trainer commits them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from reef.core.training_request import TrainingRequest


class PipelineRequests:
    """Keep queued requests in arrival order for one trainer.

    ``queued`` maps each request ID to its request, oldest first. ``selected`` caches this trainer's
    decision for a subset of those IDs. ``failures`` maps a subset of queued IDs to step errors.
    A failed request can have a cached selection, but its failure takes precedence.
    ``consumed`` holds IDs awaiting a durable commit and is disjoint from ``queued``.
    A consumed ID stays out of the queue until its commit is durable, even if a refresh still lists it.
    Job preparation consumes a request after acknowledgement or discard.
    """

    def __init__(self) -> None:
        #: The queued requests that this pipeline did not consume, by ID, oldest first.
        self.queued: dict[str, TrainingRequest] = {}
        #: Whether this trainer takes each queued request, by ID. ``count_request_entries`` decides it once: it reads
        #: every sample of the request, and ``holds_job_data`` runs on each poll.
        self.selected: dict[str, bool] = {}
        #: What the failed step of each failed request said, by request ID.
        self.failures: dict[str, str] = {}
        #: The requests that job data of this process consumed and whose commit is not durable yet
        #: (``release``).
        self.consumed: set[str] = set()

    def refresh(self, requests: Iterable[TrainingRequest], failures: Mapping[str, str] | None = None) -> bool:
        """Replace the queue from storage's requests, each ID once, oldest first.

        Omit consumed IDs. Keep selections and failures only for remaining IDs, with supplied
        failures taking precedence. Return whether any remaining ID was absent from the previous queue.
        """
        queued = {request.id: request for request in requests if request.id not in self.consumed}
        added = bool(queued.keys() - self.queued.keys())
        self.queued = queued
        self.selected = {key: value for key, value in self.selected.items() if key in queued}
        held = {**self.failures, **(failures or {})}
        self.failures = {key: value for key, value in held.items() if key in queued}
        return added

    def failure(self, request_id: str) -> str | None:
        """What the request's failed step said, when it failed at all."""
        return self.failures.get(request_id)

    def mark_failed(self, request_id: str, error: str) -> None:
        """Mark a queued request for a skip row. Ignore a late failure after the request left the queue."""
        if request_id in self.queued:
            self.failures[request_id] = error

    def consume(self, request_id: str) -> None:
        """Suppress a discarded or acknowledged ID until release, even if it already left the queue.

        A refresh can omit a reserved request before the trainer acknowledges it. Remove any
        remaining queue entry, selection and failure. Consuming the same ID again has no effect.
        """
        self.queued.pop(request_id, None)
        self.selected.pop(request_id, None)
        self.failures.pop(request_id, None)
        self.consumed.add(request_id)

    def release(self, request_ids: frozenset[str]) -> None:
        """Forget the consumed requests ``request_ids``, whose commit is durable: the queue no longer gives them."""
        self.consumed -= request_ids
