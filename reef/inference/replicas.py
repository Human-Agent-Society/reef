"""Engine replica load and startup-phase status contracts.

Split out from ``reef.inference.contracts`` so replica status models stay separate from runtime
and backend contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from reef.core.serving import PHASES, StartupPhase
from reef.core.values import JsonValue

#: The state of one replica behind a route: ``serving`` answers now, ``starting`` runs but does not answer yet.
EngineReplicaState = Literal["serving", "starting"]


@dataclass(frozen=True)
class EngineReplicaLoad:
    """The work of one serving replica, as the replica measured it last.

    Values: ``running_requests`` and ``waiting_requests`` are integers of at least 0: the requests that the engine
    runs now, and those that wait in its queue. ``output_tokens_per_second`` is a number of at least 0: the output
    tokens that it generated each second over its last interval. ``measured_at`` is when it measured them, in epoch
    seconds of at least 0."""

    running_requests: int
    waiting_requests: int
    output_tokens_per_second: float
    measured_at: float

    def __post_init__(self) -> None:
        for count in (self.running_requests, self.waiting_requests):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("an engine replica's request counts are integers of at least 0")
        for value in (self.output_tokens_per_second, self.measured_at):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
                raise ValueError("an engine replica's token rate and measure time are finite numbers of at least 0")

    def to_json(self) -> dict[str, Any]:
        return {
            "running_requests": self.running_requests,
            "waiting_requests": self.waiting_requests,
            "output_tokens_per_second": self.output_tokens_per_second,
            "measured_at": self.measured_at,
        }


@dataclass(frozen=True)
class EngineReplica:
    """One replica behind a route, such as one container of a server that scales.

    Values: ``id`` is the replica's non-empty name, such as its container ID. ``state`` is an ``EngineReplicaState``.
    ``started_at`` is when the replica started, in epoch seconds, or None. ``startup`` is its own ``start`` and
    ``load`` phases while it starts (``StartupSteps``), or None. ``load`` is the work of a ``serving`` replica
    (``EngineReplicaLoad``), or None when the handler cannot tell. A ``starting`` replica has no ``load``."""

    id: str
    state: EngineReplicaState
    started_at: float | None = None
    startup: StartupSteps | None = None
    load: EngineReplicaLoad | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("an engine replica has a non-empty id")
        if self.state not in ("serving", "starting"):
            raise ValueError("an engine replica is serving or starting")
        started = self.started_at
        if started is not None and (isinstance(started, bool) or not isinstance(started, (int, float)) or started < 0):
            raise ValueError("an engine replica's start time is epoch seconds of at least 0, or None")
        if self.startup is not None and not isinstance(self.startup, StartupSteps):
            raise ValueError("an engine replica's startup is StartupSteps, or None")
        if self.load is not None and (not isinstance(self.load, EngineReplicaLoad) or self.state != "serving"):
            raise ValueError("an engine replica's load is EngineReplicaLoad of a serving replica, or None")

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "state": self.state,
            "started_at": self.started_at,
            "startup": None if self.startup is None else self.startup.to_json(),
            "load": None if self.load is None else self.load.to_json(),
        }


@dataclass(frozen=True)
class EngineReplicas:
    """The engine replicas behind a route, such as the containers of a server that scales: ``serving`` answer now,
    and ``starting`` run but do not answer yet. Both are integers of at least 0. ``replicas`` names each one
    (``EngineReplica``), as many as the two counts and in any order, or is empty when the handler gives only the
    counts. ``InferenceHandler.engine_replicas`` gives them, and the inference status shows them (``to_json``)."""

    serving: int
    starting: int
    replicas: tuple[EngineReplica, ...] = ()

    def __post_init__(self) -> None:
        for value in (self.serving, self.starting):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("engine replicas are integers of at least 0")
        if not all(isinstance(replica, EngineReplica) for replica in self.replicas):
            raise ValueError("engine replicas name each replica with an EngineReplica")
        states = [replica.state for replica in self.replicas]
        if states and (states.count("serving"), states.count("starting")) != (self.serving, self.starting):
            raise ValueError("the named engine replicas must match the serving and starting counts")

    def to_json(self) -> dict[str, Any]:
        return {
            "serving": self.serving,
            "starting": self.starting,
            "replicas": [replica.to_json() for replica in self.replicas],
        }


@dataclass(frozen=True)
class StartupStep:
    """One phase of an artifact's startup.

    Values: ``phase`` is one of ``PHASES``. ``started_at`` is when it began, and ``ended_at`` when it ended, in epoch
    seconds, at least ``started_at``; None while it runs. ``detail`` is a short note of what it does, such as
    "Quantizing to NVFP4", or None.

    Purpose: ``reported_steps`` and ``InferenceHandler.engine_steps`` make it, and the startup status gives it as JSON.
    """

    phase: StartupPhase
    started_at: float
    ended_at: float | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"a startup phase is one of {PHASES}, not {self.phase!r}")
        if self.ended_at is not None and self.ended_at < self.started_at:
            raise ValueError("a startup step ends at or after its start")
        if self.detail is not None and not isinstance(self.detail, str):
            raise ValueError("a startup step's detail is text or None")

    def to_json(self) -> dict[str, JsonValue]:
        return {"phase": self.phase, "started_at": self.started_at, "ended_at": self.ended_at, "detail": self.detail}


@dataclass(frozen=True)
class StartupSteps:
    """The phases of an artifact's startup so far, and how long it may still take.

    Values: ``steps`` have distinct phases in the order of ``PHASES``, and start in that order; every step but the
    last has ``ended_at``. ``estimate_seconds`` is a guess of the seconds until the engine is warm, at least 0, or None.

    Purpose: the startup status gives it as its ``startup`` field (``to_json``).
    """

    steps: tuple[StartupStep, ...]
    estimate_seconds: float | None = None

    def __post_init__(self) -> None:
        order = [PHASES.index(step.phase) for step in self.steps]
        if order != sorted(set(order)):
            raise ValueError("startup steps have distinct phases, in the order of a startup")
        starts = [step.started_at for step in self.steps]
        if starts != sorted(starts):
            raise ValueError("startup steps start in the order of their phases")
        if any(step.ended_at is None for step in self.steps[:-1]):
            raise ValueError("only the last startup step can run")
        if self.estimate_seconds is not None and self.estimate_seconds < 0:
            raise ValueError("a startup's estimate is at least 0 seconds")

    def to_json(self) -> dict[str, JsonValue]:
        return {"steps": [step.to_json() for step in self.steps], "estimate_seconds": self.estimate_seconds}
