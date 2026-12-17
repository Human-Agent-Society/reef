"""Control makes the calls that a recipe asks for, outside the trainer's lock.

``RecipeCallRunner`` reads the calls that the trainers keep (``reef.control.trainers.recipe_calls.RecipeCalls``) on
its own thread, and gives the recipe the end of each one:

- ``StartEvaluation``: it starts the evaluation (``ArtifactEvaluations.start``) and gives its end when the
  evaluation ends, whichever way it ends.
- ``RequestTraining``: it files the training request (``Dispatcher.accept_request``) and gives the answer at once.
- ``ProcessTrajectories``: it starts a run of the deployment's ``TrajectoryProcessor`` and gives the run's end when
  it ends. A Reef service uses Reef's own processor (``reef.control.operations.scored_rollouts``), and a deployment
  can give the runner another one (``RecipeCallRunner.use_processor``).

Each call does its work under the call's key (``RecipeCall.key``): the start ID of the evaluation, the ID of the
training request, or the ID of the processor's run. So a call that comes again, such as after a restart of control,
starts no second evaluation, files no second request and starts no second run.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping

from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.recipe.interface import CallFinished, RequestTraining, StartEvaluation
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.errors import ReefError, ScenarioNotFoundError
from reef.core.values import JsonValue
from reef.protocol.training.requests import request_of
from reef.storage.scenario.evaluations import EvaluationRecipeCall
from reef.train.training_requests import ScenarioTrainingRequests

logger = logging.getLogger(__name__)

#: How long the runner waits for a call before it reads the open evaluations and processor runs again.
POLL_SECONDS = 5.0


class TrajectoryProcessor(ABC):
    """Turns trajectories of a scenario's owner into a trajectory set, one run for each request of a recipe.

    A run is named by the scenario, its owner and ``run_id``, a non-empty ID that control makes from the recipe's
    call. ``request`` and the result are JSON objects that the processor defines: Reef reads neither.

    Purpose: a deployment implements it and gives it to ``RecipeCallRunner`` (``use_processor``), which calls it for
    each ``ProcessTrajectories`` of a recipe, from one thread.
    """

    @abstractmethod
    def start(self, scenario: str, owner: str, run_id: str, request: Mapping[str, JsonValue]) -> None:
        """Start the run ``run_id`` of ``request``, or do nothing when the processor holds a run ``run_id`` of the
        scenario. Raise ``ValueError`` for a request that the processor refuses."""

    def cancel(self, scenario: str, owner: str, run_id: str) -> None:
        """Cancel an existing run if supported. Never create a run during cleanup."""
        return

    @abstractmethod
    def end(self, scenario: str, owner: str, run_id: str) -> Mapping[str, JsonValue] | None:
        """The result of the run ``run_id`` when it finished, or None while it runs. Raise ``ReefError`` with the
        reason for a run that failed, and for a run that the processor does not hold."""


class RecipeCallRunner:
    """Makes the calls of a process's recipes and gives each its end.

    Values: ``dispatcher`` holds the scenarios. ``calls`` carries the calls from the trainers and the ends back.
    ``evaluations`` starts the evaluations. ``processor`` runs the trajectory processing, or is None for a deployment
    without a processor. ``open_evaluations`` holds each ``StartEvaluation`` call whose evaluation has not ended, by
    scenario and evaluation ID, and ``open_runs`` each ``ProcessTrajectories`` call whose run has not ended, with
    the scenario's owner, by scenario and run ID. ``reader`` is the thread that reads ``calls`` while the runner is
    open, else None.

    Operations: ``use_processor(processor)`` sets ``processor``; call it before ``open``. ``open()`` starts the
    reader, and ``close()`` stops it. ``read_calls()`` is the reader's loop: it makes each call (``make``) and then,
    and each ``POLL_SECONDS`` without a call, gives the end of each open evaluation and each open run that ended
    (``end_evaluations``, ``end_runs``). Only the reader's thread calls ``make``, ``end_evaluations`` and
    ``end_runs``.

    Purpose: the service assembly makes one for a process that runs control, and the app opens it.
    """

    def __init__(self, dispatcher: Dispatcher, calls: RecipeCalls, evaluations: ArtifactEvaluations) -> None:
        self.dispatcher = dispatcher
        self.calls = calls
        self.evaluations = evaluations
        self.processor: TrajectoryProcessor | None = None
        self.open_evaluations: dict[tuple[str, str], RecipeCall] = {}
        self.open_runs: dict[tuple[str, str], tuple[RecipeCall, str]] = {}
        self.reader: threading.Thread | None = None

    def use_processor(self, processor: TrajectoryProcessor) -> None:
        self.processor = processor

    def open(self) -> None:
        if self.reader is None:
            self.reader = threading.Thread(target=self.read_calls, name="reef-recipe-calls", daemon=True)
            self.reader.start()

    def close(self) -> None:
        if self.reader is not None:
            self.calls.close()
            self.reader.join(timeout=5)
            self.reader = None

    def read_calls(self) -> None:
        """Make each call that ``calls`` holds, until it holds None, and give the ends of the open evaluations and
        processor runs."""
        while True:
            try:
                call = self.calls.submitted.get(timeout=POLL_SECONDS)
            except queue.Empty:
                submitted: tuple[RecipeCall, ...] = ()
            else:
                if call is None:
                    return
                submitted = (call,)
            try:
                for submitted_call in submitted:
                    self.make(submitted_call)
                self.end_evaluations()
                self.end_runs()
            except Exception:
                logger.exception("could not make the calls that the recipes asked for")

    def make(self, call: RecipeCall) -> None:
        """Do the work of ``call`` under its key. Give back at once the error of a request that control or the
        processor refuses, and the answer of a training request that control queued. Keep an evaluation and a
        processor run open until it ends."""
        decision = call.decision
        expired = decision.deadline is not None and time.time() >= decision.deadline
        try:
            if isinstance(decision, StartEvaluation):
                stored = self.evaluations.start(
                    call.scenario,
                    {**decision.request, "start_id": call.key},
                    recipe_call=EvaluationRecipeCall(call.trainer, decision.call_id),
                    existing_only=decision.cancel or expired,
                )
                if decision.cancel or expired:
                    self.evaluations.cancel(call.scenario, stored.evaluation_id)
                self.open_evaluations[(call.scenario, stored.evaluation_id)] = call
            elif isinstance(decision, RequestTraining):
                # A restart can replay a request that an earlier version filed under the scenario-local ID.
                previous = ScenarioTrainingRequests(self.dispatcher.queue, call.scenario).get(call.local_key)
                request_id = call.key if previous is None else previous.id
                if expired:
                    self.dispatcher.cancel_request(call.scenario, request_id)
                    return
                if decision.cancel_request_id is not None:
                    if decision.cancel_request_id != request_id:
                        raise ValueError("the request does not belong to this recipe call")
                    if self.dispatcher.cancel_request(call.scenario, request_id) is None:
                        raise ValueError("no training request matches this recipe call")
                    # Only the terminal commit can say whether cancellation won the race.
                    return
                item = self.dispatcher.accept_request(call.scenario, decision.request, request_id=request_id)
                result = {"request_id": item.id, "samples": len(request_of(item).samples)}
                self.calls.deliver(call, CallFinished(decision.call_id, result=result))
            else:
                owner = self.dispatcher.scenario_owner(call.scenario)
                if owner is None:
                    raise ScenarioNotFoundError(f"unknown scenario {call.scenario!r}")
                if self.processor is None:
                    raise ValueError("this deployment has no trajectory processor")
                if expired:
                    self.processor.cancel(call.scenario, owner, call.key)
                    return
                self.processor.start(call.scenario, owner, call.key, decision.request)
                self.open_runs[(call.scenario, call.key)] = (call, owner)
        except (ReefError, ValueError, NotImplementedError) as exc:
            failure = str(exc) or type(exc).__name__
            cancel_id = decision.cancel_request_id if isinstance(decision, RequestTraining) else None
            self.calls.deliver(call, CallFinished(decision.call_id, error=failure, request_id=cancel_id))

    def end_evaluations(self) -> None:
        """Give back the end of each open evaluation that ended: the result of one that finished, and the error of
        one that failed or that the scenario no longer holds."""
        for (scenario, evaluation_id), call in list(self.open_evaluations.items()):
            call_id = call.decision.call_id
            try:
                with self.dispatcher.locked_scenario(scenario) as current:
                    stored = current.store.evaluations.read(evaluation_id)
            except ScenarioNotFoundError:
                stored = None
            if stored is None:
                finished = CallFinished(call_id, error=f"scenario {scenario!r} holds no evaluation {evaluation_id}")
            elif stored.result is not None:
                finished = CallFinished(
                    call_id,
                    result={
                        "evaluation_id": evaluation_id,
                        "mean_score": stored.mean_score,
                        "evaluation": stored.result.to_json(),
                    },
                )
            elif stored.error is not None:
                finished = CallFinished(
                    call_id,
                    error=stored.error,
                    cancelled_id=evaluation_id if stored.stop_reason == "cancelled" else None,
                )
            else:
                continue
            self.calls.deliver(call, finished)
            self.open_evaluations.pop((scenario, evaluation_id))

    def end_runs(self) -> None:
        """Give back the end of each open processor run that ended: the result of one that finished, and the error
        of one that failed."""
        if self.processor is None:
            return
        for (scenario, run_id), (call, owner) in list(self.open_runs.items()):
            try:
                result = self.processor.end(scenario, owner, run_id)
            except ReefError as exc:
                finished = CallFinished(call.decision.call_id, error=str(exc) or type(exc).__name__)
            else:
                if result is None:
                    continue
                finished = CallFinished(call.decision.call_id, result=result)
            self.calls.deliver(call, finished)
            self.open_runs.pop((scenario, run_id))


__all__ = ["RecipeCallRunner", "TrajectoryProcessor"]
