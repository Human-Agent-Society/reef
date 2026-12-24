"""The scenarios that train weights in one process."""

from __future__ import annotations

from threading import Lock

from reef.inference.contracts import InferenceRuntime
from reef.protocol.base import ReefError
from reef.train.component import TrainingComponent


class TrainingBoundError(ReefError):
    """Another scenario holds the process's training for its lifetime, so the scenario cannot train here."""


class TrainingSlot:
    """The scenarios that train weights in one process, in the order that they bound the training.

    Values: ``runtime`` is the process's serving runtime, or None. ``backend`` is the name of the deployment's
    weights training backend (``TrainingBackendFacts.name``), or None for a deployment that trains no weights. Only a
    job on a component of that name binds the slot: a harness job leaves the runtime's weights alone. The slot holds
    the names of the scenarios that bound the training (``bind``), each once, and the life of each name: the number
    of times that a scenario of the name was deleted (``release``), 0 for a name that never was.

    A component and a runtime that both share their scenarios (``TrainingBackendFacts.shares_scenarios``,
    ``InferenceRuntime.shared_by_training_scenarios``) let any number of scenarios bind. Otherwise the first scenario
    that starts to train holds the training for the rest of its life: the component can keep a job's weights in
    memory, and the runtime serves the weights of one scenario. A binding belongs to one life of the scenario. A delete
    ends the life and its binding at once, and a bind that comes from an earlier life, such as from a job that was
    prepared before the delete, binds nothing. A reload keeps the life, so the reloaded scenario keeps its binding.

    Purpose: the scenario factory makes one for each process. Each trainer's job loop binds its scenario when it
    submits a job (``JobLoop.submit``), and the scenario registry binds a scenario that loads with a job in its
    committed state or that trains on its own. A new scenario that trains on its own binds before it is registered
    (``register_scenario``), so a refused one leaves no registration; a creation that fails gives the training back
    (``unbind``). A new training request is checked against it (``check``), so that a request that the binding refuses
    fails before it queues. A scenario binds only when it trains: a process can hold
    any number of scenarios that train nothing.
    """

    def __init__(self, runtime: InferenceRuntime | None, backend: str | None) -> None:
        self.runtime = runtime
        self.backend = backend
        self._lock = Lock()
        self._scenarios: list[str] = []
        self._lives: dict[str, int] = {}

    def life(self, scenario: str) -> int:
        """The current life of ``scenario``: the number of its deletes so far."""
        with self._lock:
            return self._lives.get(scenario, 0)

    def bind(self, scenario: str, component: TrainingComponent, life: int) -> None:
        """Bind the training to ``scenario``, whose jobs run on ``component``, for its life ``life``.

        Binding a bound scenario again does nothing. A component of another backend binds nothing, and nor does a
        life that a delete ended. Raise ``ReefError`` when another scenario holds the training that ``component`` and
        the runtime do not share. The call is safe from any thread.
        """
        if component.facts.name != self.backend:
            return
        with self._lock:
            if life != self._lives.get(scenario, 0):
                return
            self.refuse_other(scenario, component)
            if scenario not in self._scenarios:
                self._scenarios.append(scenario)

    def check(self, scenario: str, component: TrainingComponent) -> None:
        """Raise the ``ReefError`` of ``bind`` for ``scenario`` and ``component``, and bind nothing."""
        if component.facts.name != self.backend:
            return
        with self._lock:
            self.refuse_other(scenario, component)

    def release(self, scenario: str) -> None:
        """End the life of ``scenario``, which is deleted, and its binding. The call is safe from any thread."""
        with self._lock:
            self._scenarios = [name for name in self._scenarios if name != scenario]
            self._lives[scenario] = self._lives.get(scenario, 0) + 1

    def unbind(self, scenario: str) -> None:
        """End the binding of ``scenario``, whose creation failed, and keep its life. The call is safe from any
        thread."""
        with self._lock:
            self._scenarios = [name for name in self._scenarios if name != scenario]

    def refuse_other(self, scenario: str, component: TrainingComponent) -> None:
        """The check of ``bind``; the caller holds the lock."""
        shared = (
            component.facts.shares_scenarios and self.runtime is not None and self.runtime.shared_by_training_scenarios
        )
        holder = self._scenarios[0] if self._scenarios else None
        if not shared and holder not in (None, scenario):
            raise TrainingBoundError(
                f"training is already bound to scenario {holder!r}: a reef process trains one scenario for its "
                f"lifetime, so {scenario!r} needs its own stack (restart this one, or run a second stack on other "
                "ports)"
            )
