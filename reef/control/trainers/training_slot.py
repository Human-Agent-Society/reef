"""The scenarios that train weights in one process."""

from __future__ import annotations

from threading import Lock

from reef.core.errors import ReefError
from reef.inference.contracts import InferenceRuntime
from reef.train.component import TrainingComponent


class TrainingSlot:
    """The scenarios that train weights in one process, in the order that they bound the training.

    Values: ``runtime`` is the process's serving runtime, or None. ``backend`` is the name of the deployment's
    weights training backend (``TrainingBackendFacts.name``), or None for a deployment that trains no weights. Only a
    job on a component of that name binds the slot: a harness job leaves the runtime's weights alone. The slot holds
    the names of the scenarios that bound the training (``bind``), each once. A component and a runtime that both
    share their scenarios (``TrainingBackendFacts.shares_scenarios``, ``InferenceRuntime.shared_by_training_scenarios``)
    let any number of scenarios bind. Otherwise the first scenario that binds holds the training until it is deleted (``release``):
    the component can keep a job's weights in memory, and the runtime serves the weights of one scenario.

    Purpose: the scenario factory makes one for each process. Each trainer binds its scenario when a job reaches the
    training component (``JobLoop.submit``), and the scenario registry binds a scenario that loads with a job in its
    committed state or that trains on its own. Control checks a training request against it before the request queues
    (``check``), so that a refused request fails at once. A scenario binds only when it trains: a process can hold
    any number of scenarios that train nothing.
    """

    def __init__(self, runtime: InferenceRuntime | None, backend: str | None) -> None:
        self.runtime = runtime
        self.backend = backend
        self._lock = Lock()
        self._scenarios: list[str] = []

    def bind(self, scenario: str, component: TrainingComponent) -> None:
        """Bind the training to ``scenario``, whose jobs run on ``component``. Binding a bound scenario again does
        nothing, and a component of another backend binds nothing. Raise ``ReefError`` when another scenario holds
        the training that ``component`` and the runtime do not share. The call is safe from any thread."""
        if component.facts.name != self.backend:
            return
        with self._lock:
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
        """Unbind ``scenario``, such as when it is deleted. The call is safe from any thread."""
        with self._lock:
            self._scenarios = [name for name in self._scenarios if name != scenario]

    def refuse_other(self, scenario: str, component: TrainingComponent) -> None:
        """The check of ``bind``; the caller holds the lock."""
        shared = (
            component.facts.shares_scenarios and self.runtime is not None and self.runtime.shared_by_training_scenarios
        )
        holder = self._scenarios[0] if self._scenarios else None
        if not shared and holder not in (None, scenario):
            raise ReefError(
                f"training is already bound to scenario {holder!r}: a reef process trains one scenario for its "
                f"lifetime, so {scenario!r} needs its own stack (restart this one, or run a second stack on other "
                "ports)"
            )
