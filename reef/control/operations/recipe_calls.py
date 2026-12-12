"""Control makes the calls that a recipe asks for, outside the trainer's lock.

``RecipeCallRunner`` reads the calls that the trainers keep (``reef.control.trainers.recipe_calls.RecipeCalls``) on
its own thread, and gives the recipe the end of each one:

- ``StartEvaluation``: it starts the evaluation (``ArtifactEvaluations.start``) and gives its end when the
  evaluation ends, whichever way it ends.
- ``RequestTraining``: it files the training request (``Dispatcher.accept_request``) and gives the answer at once.

Each call does its work under the call's key (``RecipeCall.key``): the start ID of the evaluation, or the ID of the
training request. So a call that comes again, such as after a restart of control, starts no second evaluation and
files no second request.
"""

from __future__ import annotations

import logging
import queue
import threading

from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.recipe.interface import CallFinished, StartEvaluation
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.errors import ReefError, ScenarioNotFoundError
from reef.train.training_requests import request_of

logger = logging.getLogger(__name__)

#: How long the runner waits for a call before it reads the open evaluations again.
POLL_SECONDS = 5.0


class RecipeCallRunner:
    """Makes the calls of a process's recipes and gives each its end.

    Values: ``dispatcher`` holds the scenarios. ``calls`` carries the calls from the trainers and the ends back.
    ``evaluations`` starts the evaluations. ``open_evaluations`` holds each ``StartEvaluation`` call whose evaluation
    has not ended, by scenario and evaluation ID. ``reader`` is the thread that reads ``calls`` while the runner is
    open, else None.

    Operations: ``open()`` starts the reader, and ``close()`` stops it. ``read_calls()`` is the reader's loop:
    it makes each call (``make``) and then, and each ``POLL_SECONDS`` without a call, gives the end of each open
    evaluation that ended (``end_evaluations``). Only the reader's thread calls ``make`` and ``end_evaluations``.

    Purpose: the service assembly makes one for a process that runs control, and the app opens it.
    """

    def __init__(self, dispatcher: Dispatcher, calls: RecipeCalls, evaluations: ArtifactEvaluations) -> None:
        self.dispatcher = dispatcher
        self.calls = calls
        self.evaluations = evaluations
        self.open_evaluations: dict[tuple[str, str], RecipeCall] = {}
        self.reader: threading.Thread | None = None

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
        """Make each call that ``calls`` holds, until it holds None, and give the ends of the open evaluations."""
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
            except Exception:
                logger.exception("could not make the calls that the recipes asked for")

    def make(self, call: RecipeCall) -> None:
        """Do the work of ``call`` under its key. Give back at once the error of a request that control refuses, and
        the answer of a training request that control queued. Keep an evaluation open until it ends."""
        decision = call.decision
        try:
            if isinstance(decision, StartEvaluation):
                stored = self.evaluations.start(call.scenario, {**decision.request, "start_id": call.key})
                self.open_evaluations[(call.scenario, stored.evaluation_id)] = call
            else:
                item = self.dispatcher.accept_request(call.scenario, decision.request, request_id=call.key)
                result = {"request_id": item.id, "samples": len(request_of(item).samples)}
                self.calls.deliver(call, CallFinished(decision.call_id, result=result))
        except (ReefError, ValueError, NotImplementedError) as exc:
            self.calls.deliver(call, CallFinished(decision.call_id, error=str(exc) or type(exc).__name__))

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
                finished = CallFinished(call_id, error=stored.error)
            else:
                continue
            self.calls.deliver(call, finished)
            self.open_evaluations.pop((scenario, evaluation_id))


__all__ = ["RecipeCallRunner"]
