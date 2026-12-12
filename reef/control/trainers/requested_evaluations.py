"""The evaluations that a recipe asks control to start (``StartEvaluation``), between the trainers and the object
that starts them.

A trainer's pipeline carries out a recipe's decisions under the trainer's lock, and an evaluation start checks the
files of every task, which can take minutes. So the pipeline only keeps each request here
(``RequestedEvaluations.submit``). ``reef.control.operations.artifact_evaluations.ArtifactEvaluations`` takes the
requests on its own thread, starts each evaluation, and gives its end back (``deliver``). The pipeline takes the ends
at its next step (``take``) and gives each to the recipe as ``CallFinished``.

The module is in this package, not beside the evaluation operations: the pipeline and the scenario's live objects
hold a ``RequestedEvaluations``, and neither may import ``reef.control.operations``, which imports the dispatcher.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.control.recipe.interface import CallFinished


@dataclass(frozen=True)
class RequestedEvaluation:
    """One evaluation that the recipe of a trainer asked for.

    Values: ``scenario`` is the non-empty name of the recipe's scenario. ``trainer`` is the trainer's key in the
    scenario's sample store: a component name, or ``""`` for the only trainer of a scenario. ``call_id`` is the
    non-empty ID that the recipe gave the call. ``request`` is the JSON body of the evaluation request, without
    ``start_id``.

    Operations: ``start_id`` is the evaluation start ID of the request. It is a function of ``trainer`` and
    ``call_id``, and two requests of one scenario with different trainers or call IDs have different start IDs.

    Purpose: a ``TrainingPipeline`` makes one for each ``StartEvaluation``, and ``ArtifactEvaluations`` starts it.
    """

    scenario: str
    trainer: str
    call_id: str
    request: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, str) or not self.scenario:
            raise ValueError("a requested evaluation names a non-empty scenario")
        if not isinstance(self.trainer, str):
            raise TypeError("a requested evaluation's trainer is a string")
        if not isinstance(self.call_id, str) or not self.call_id:
            raise ValueError("a requested evaluation names a non-empty call_id")

    @property
    def start_id(self) -> str:
        # The length of the trainer's key keeps the two parts apart: a key or a call ID can hold a colon.
        return f"recipe:{len(self.trainer)}:{self.trainer}:{self.call_id}"


class RequestedEvaluations:
    """Carries the requested evaluations of a process's trainers to the object that starts them, and their ends back.

    Values: ``submitted`` holds each ``RequestedEvaluation`` that ``submit`` took and that no reader took, in order,
    and None once ``close`` ran. ``ended`` holds, for each scenario and trainer, the ends that ``deliver`` took and
    that ``take`` has not given, in order.

    Operations: ``submit(requested)`` adds ``requested`` to ``submitted``. ``deliver(requested, finished)`` adds
    ``finished`` to the ends of the request's scenario and trainer. ``take(scenario, trainer)`` returns those ends and removes them.
    ``close()`` adds None to ``submitted``. Every operation is safe from any thread.

    Purpose: the service assembly makes one for a process that starts evaluations, and gives it to the trainers
    (``TrainingPipeline.use_evaluations``) and to ``ArtifactEvaluations``.
    """

    def __init__(self) -> None:
        self.submitted: queue.SimpleQueue[RequestedEvaluation | None] = queue.SimpleQueue()
        self.ended: dict[tuple[str, str], list[CallFinished]] = {}
        self.lock = threading.Lock()

    def submit(self, requested: RequestedEvaluation) -> None:
        self.submitted.put(requested)

    def deliver(self, requested: RequestedEvaluation, finished: CallFinished) -> None:
        with self.lock:
            self.ended.setdefault((requested.scenario, requested.trainer), []).append(finished)

    def take(self, scenario: str, trainer: str) -> list[CallFinished]:
        with self.lock:
            return self.ended.pop((scenario, trainer), [])

    def close(self) -> None:
        self.submitted.put(None)


__all__ = ["RequestedEvaluation", "RequestedEvaluations"]
