"""The reports of an artifact's startup, in the three fixed phases of ``PHASES`` (RFC #1283).

A report is a ``StartupReport``, a progress entry of a ``serve`` item (``reef.core.work.inference``).

A runtime reports the phases while it serves an artifact (``report_startup``). The serving worker binds each report to
a ``StartupReporter`` of its serving work item and to the artifact that it serves (``reporting_startup``); its reporter
adds the report to the item's progress. The startup status reads the reports back as ``StartupSteps``
(``reported_steps``). An ``InferenceHandler`` reports
``start`` and ``load`` of a ready artifact whose engine starts again from zero (``InferenceHandler.engine_steps``).

The serving worker also binds what a runtime reads while it serves (RFC #1299, ``serving_work``): whether a newer
request replaced the work (``stopping``), and whether a person asked to deploy the engines again (``redeploying``). A
runtime raises ``StartupStoppedError`` when it stops for ``stopping``, and ``StartupFailedError`` for a failure whose
message a person may read.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from reef.core.errors import InternalError
from reef.core.serving import PHASES, StartupPhase
from reef.core.work.inference import StartupReport
from reef.inference.replicas import StartupStep, StartupSteps
from reef.storage.coordination.work_queue import WorkQueue

#: The start of the error of a serving work item that failed with ``StartupFailedError``: the status gives the rest.
STARTUP_FAILED_PREFIX = "startup failed: "


class StartupFailedError(InternalError):
    """The artifact did not start, for a reason that a person can read and fix, such as an engine argument that the
    model refuses. The message must hold no secret: the startup status gives it."""


class StartupStoppedError(InternalError):
    """The runtime stopped serving work because ``stopping`` became true."""


def startup_error(error: str | None) -> str:
    """What an answer of Reef says about a failed start, whose work item has ``error``: the message of a runtime's
    ``StartupFailedError`` (RFC #1299), else a fixed text, since other errors can hold paths or secrets."""
    if error is not None and error.startswith(STARTUP_FAILED_PREFIX):
        return error.removeprefix(STARTUP_FAILED_PREFIX)
    return "The inference engine did not start. Check the service logs."


@dataclass(frozen=True)
class RequestingAttempt:
    """The work attempt that needs a candidate. Its lease can end before the serving worker loses its own."""

    queue: WorkQueue
    queue_name: str
    item_id: str
    scenario: str
    attempt: int

    def stopped(self) -> bool:
        found = self.queue.read_items(self.queue_name, [self.item_id], payload=False)
        if not found:
            return True
        item = found[0]
        return (
            item.scenario != self.scenario
            or item.state != "running"
            or item.attempt_count != self.attempt
            or item.lease_expires_at is None
            or item.lease_expires_at < self.queue.current_time()
        )


#: The stop events, redeploy flag and requesting attempt of this serving work.
WORK: ContextVar[tuple[tuple[threading.Event, ...], bool, RequestingAttempt | None] | None] = ContextVar(
    "reef_serving_work", default=None
)


EVALUATION: ContextVar[tuple[str, str] | None] = ContextVar("reef_serving_evaluation", default=None)


def serving_evaluation() -> tuple[str, str] | None:
    """The scenario and evaluation ID that requested this candidate start. None for a route or older work without an ID."""
    return EVALUATION.get()


@contextmanager
def serving_work(
    stop: threading.Event,
    *additional_stops: threading.Event,
    redeploy: bool,
    evaluation: tuple[str, str] | None = None,
    requester: RequestingAttempt | None = None,
) -> Iterator[None]:
    """In this block, ``stopping`` is true when a stop event is set or the requesting attempt ends.
    ``redeploying`` returns ``redeploy``.
    A child thread sees these values when it runs in a copy of the context (``contextvars.copy_context``)."""
    candidate = EVALUATION.set(evaluation)
    token = WORK.set(((stop, *additional_stops), redeploy, requester))
    try:
        yield
    finally:
        WORK.reset(token)
        EVALUATION.reset(candidate)


def stopping() -> bool:
    """Whether the serving work that runs in this context should stop: a newer request replaced it, or its worker lost
    it. A runtime reads it in long steps and then raises ``StartupStoppedError``. Outside a serving work, False."""
    work = WORK.get()
    if work is None:
        return False
    events, _, requester = work
    if any(stop.is_set() for stop in events):
        return True
    if requester is None:
        return False
    try:
        return requester.stopped()
    except requester.queue.unavailable_errors as error:
        # Let the runtime clean up any partial start before the worker retries the read.
        raise StartupStoppedError("could not check the requesting attempt") from error


def redeploying() -> bool:
    """Whether a person asked to deploy the engines of this serving work again, also when they run the current
    settings (``POST /reef/scenarios/{s}/redeploy``). Outside a serving work, False."""
    work = WORK.get()
    return work is not None and work[1]


class StartupReporter(ABC):
    """Keeps the startup reports of one serving work (``StartupReport``).

    Purpose: the serving worker gives one to ``reporting_startup``, and ``report_startup`` writes to it. A report only
    informs people, so ``add`` must not raise for a failed write.
    """

    @abstractmethod
    def add(self, report: StartupReport) -> None:
        """Keep ``report``."""


#: The report and the artifact of the serving work that runs in this context, or None.
CURRENT: ContextVar[tuple[StartupReporter, str] | None] = ContextVar("reef_startup_report", default=None)


@contextmanager
def reporting_startup(report: StartupReporter, artifact_id: str) -> Iterator[None]:
    """Bind ``report_startup`` in the block to ``report``, for the artifact ``artifact_id``."""
    token = CURRENT.set((report, artifact_id))
    try:
        yield
    finally:
        CURRENT.reset(token)


def report_startup(phase: StartupPhase, detail: str | None = None, *, estimate_seconds: float | None = None) -> None:
    """Report that the artifact being served is in ``phase`` from now, doing ``detail``. A runtime calls it when the
    phase or its detail changes. Outside a serving work, it does nothing. ``ValueError`` for another phase, and for an
    estimate that is no finite number."""
    if phase not in PHASES:
        raise ValueError(f"a startup phase is one of {PHASES}, not {phase!r}")
    current = CURRENT.get()
    if current is None:
        return
    reporter, artifact_id = current
    reporter.add(StartupReport(artifact_id, phase, detail, estimate_seconds, time.time()))


def reported_steps(
    reports: Sequence[StartupReport], artifact_id: str, created_at: float, ended_at: float | None
) -> StartupSteps:
    """The startup of ``artifact_id`` that a serving work reported in ``reports``, its progress: ``prepare`` from the
    work's creation at ``created_at``, then each phase from its first report, each with the detail and the estimate of
    its last report. A negative estimate counts as none. A step ends where the next one begins, and the last one at
    ``ended_at``, when the work ended. A report of an earlier phase than the current one is kept in the current
    phase."""
    steps: list[StartupStep] = [StartupStep("prepare", created_at)]
    estimate: float | None = None
    for report in reports:
        if report.artifact_id != artifact_id:
            continue
        value = report.estimate_seconds
        estimate = float(value) if value is not None and value >= 0 else None
        last = steps[-1]
        if PHASES.index(report.phase) > PHASES.index(last.phase):
            at = max(float(report.at), last.started_at)
            steps[-1] = StartupStep(last.phase, last.started_at, at, last.detail)
            steps.append(StartupStep(report.phase, at, None, report.detail))
        else:
            steps[-1] = StartupStep(last.phase, last.started_at, None, report.detail)
    if ended_at is not None:
        last = steps[-1]
        steps[-1] = StartupStep(last.phase, last.started_at, max(ended_at, last.started_at), last.detail)
    return StartupSteps(tuple(steps), estimate)


__all__ = [
    "STARTUP_FAILED_PREFIX",
    "RequestingAttempt",
    "StartupFailedError",
    "StartupReporter",
    "StartupStoppedError",
    "redeploying",
    "report_startup",
    "reported_steps",
    "reporting_startup",
    "serving_work",
    "startup_error",
    "stopping",
]
