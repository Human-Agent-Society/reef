"""The calls that control makes for a recipe outside the trainer's lock, and their ends.

A trainer's pipeline carries out a recipe's decisions under the trainer's lock. Some decisions need work that takes
the scenario's lock or reads many stored items: an evaluation start checks the files of every task
(``StartEvaluation``), a training request reads the items of each set that it names (``RequestTraining``), and a run
of the trajectory processor takes minutes (``ProcessTrajectories``). So the pipeline only keeps such a decision here (``RecipeCalls.submit``).
``reef.control.operations.recipe_calls.RecipeCallRunner`` takes each call on its own thread, does its work, and gives
its end back (``deliver``). The pipeline takes the ends at its next step (``take``) and gives each to the recipe as
``CallFinished``.

The module is in this package, not beside the operations that do the work: the pipeline and the scenario's live
objects hold a ``RecipeCalls``, and neither may import ``reef.control.operations``, which imports the dispatcher.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

from reef.control.recipe.interface import CallFinished, ProcessTrajectories, RequestTraining, StartEvaluation

#: The start of each ``RecipeCall.key``. An evaluation whose start ID starts with it is one that a recipe started, so
#: the evaluation start route refuses this prefix from a client.
RECIPE_CALL_PREFIX = "recipe:"


@dataclass(frozen=True)
class RecipeCall:
    """One call that the recipe of a trainer asked control to make.

    Values: ``scenario`` is the non-empty name of the recipe's scenario. ``trainer`` is the trainer's key in the
    scenario's sample store: a component name, or ``""`` for the only trainer of a scenario. ``decision`` is the
    recipe's decision, which names the call's ``call_id`` and its request.

    Operations: ``key`` is the ID under which control does the call's work once: the start ID of an evaluation, the ID
    of a training request, or the ID of a run of the trajectory processor. It is a function of ``trainer`` and the call ID, and two calls of one scenario with
    different trainers or call IDs have different keys.

    Purpose: a ``TrainingPipeline`` makes one for each such decision, and ``RecipeCallRunner`` carries it out.
    """

    scenario: str
    trainer: str
    decision: StartEvaluation | RequestTraining | ProcessTrajectories

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, str) or not self.scenario:
            raise ValueError("a recipe call names a non-empty scenario")
        if not isinstance(self.trainer, str):
            raise TypeError("a recipe call's trainer is a string")
        if not isinstance(self.decision, (StartEvaluation, RequestTraining, ProcessTrajectories)):
            raise TypeError("a recipe call holds a StartEvaluation, a RequestTraining or a ProcessTrajectories")

    @property
    def key(self) -> str:
        # The length of the trainer's key keeps the two parts apart: a key or a call ID can hold a colon.
        return f"{RECIPE_CALL_PREFIX}{len(self.trainer)}:{self.trainer}:{self.decision.call_id}"


class RecipeCalls:
    """Carries the calls of a process's trainers to the object that makes them, and their ends back.

    Values: ``submitted`` holds each ``RecipeCall`` that ``submit`` took and that no reader took, in order, and None
    once ``close`` ran. ``ended`` holds, for each scenario and trainer, the ends that ``deliver`` took and that
    ``take`` has not given, in order.

    Operations: ``submit(call)`` adds ``call`` to ``submitted``. ``deliver(call, finished)`` adds ``finished`` to the
    ends of the call's scenario and trainer. ``take(scenario, trainer)`` returns those ends and removes them.
    ``close()`` adds None to ``submitted``. Every operation is safe from any thread.

    Purpose: the service assembly makes one for a process that makes the calls, and gives it to the trainers
    (``TrainingPipeline.use_recipe_calls``) and to ``RecipeCallRunner``.
    """

    def __init__(self) -> None:
        self.submitted: queue.SimpleQueue[RecipeCall | None] = queue.SimpleQueue()
        self.ended: dict[tuple[str, str], list[CallFinished]] = {}
        self.lock = threading.Lock()

    def submit(self, call: RecipeCall) -> None:
        self.submitted.put(call)

    def deliver(self, call: RecipeCall, finished: CallFinished) -> None:
        with self.lock:
            self.ended.setdefault((call.scenario, call.trainer), []).append(finished)

    def take(self, scenario: str, trainer: str) -> list[CallFinished]:
        with self.lock:
            return self.ended.pop((scenario, trainer), [])

    def close(self) -> None:
        self.submitted.put(None)


__all__ = ["RecipeCall", "RecipeCalls"]
