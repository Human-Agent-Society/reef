"""Recipe command execution, procedure commit guards, and invocation run reads for ``Dispatcher``."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from threading import Event, Lock
from typing import Any

from reef.control.scenario.registry import InstanceState, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.pipeline_decisions import RECIPE_STATE_STORE_NAME
from reef.control.trainers.procedure import ProcedureCommitGuard, ProcedureTransitions, read_receipt
from reef.control.workers.served_models import ServedModelsPublisher
from reef.control.workers.training import LocalTrainingWorkers
from reef.core.recipe_commands import CommandReply, RecipeCommandResult
from reef.core.values import JsonValue
from reef.core.work.commands import RECIPE_COMMAND
from reef.execution.workers import WorkerStoppedError
from reef.storage.coordination.store import Coordination
from reef.storage.coordination.work_queue import WorkItem

logger = logging.getLogger(__name__)


class ScenarioProcedureGuard(ProcedureCommitGuard):
    """Serializes the procedure commits of one scenario instance with the registry's replacement of it.

    Values: a guard holds ``registry: ScenarioRegistry``, ``scenario: Scenario``, and
    ``procedure_lock: Lock`` with ``procedure_lock is registry.procedure_lock(scenario.name)``.
    ``lock`` returns ``procedure_lock``; ``is_current()`` returns ``True`` if and only if
    ``registry.instance_state(scenario) is InstanceState.CURRENT``.
    Purpose: ``Dispatcher.bind_procedures`` passes one guard to each trainer's ``ProcedureTransitions``.
    """

    def __init__(self, registry: ScenarioRegistry, scenario: Scenario) -> None:
        self.procedure_lock = registry.procedure_lock(scenario.name)
        self.registry = registry
        self.scenario = scenario

    @property
    def lock(self) -> Lock:
        return self.procedure_lock

    def is_current(self) -> bool:
        return self.registry.instance_state(self.scenario) is InstanceState.CURRENT


class _DispatcherCommandsBase:
    """Dispatcher state and hook contract required by ``DispatcherCommandsMixin``.

    Values: a valid instance binds all five attributes before any mixin method runs:

    - ``registry``: the ``ScenarioRegistry`` that owns scenario locks, current instances, and reloads.
    - ``local_workers``: ``LocalTrainingWorkers`` bound to the same ``registry`` so ``wake(current)``
      wakes trainers of instances loaded by ``registry``.
    - ``coordination``: the ``Coordination`` store whose ``served_models`` is passed to ``registry``
      and whose ``control_lease`` governs command ownership and procedure transitions.
    - ``publisher``: the ``ServedModelsPublisher`` holding this process's control lease
      (``instance_id``, ``lease_number``), or ``None`` when this process does not run control.
      When ``publisher is None``, ``bind_procedures`` is a no-op and ``check_command_owner`` raises
      ``WorkerStoppedError``.
    - ``lease_lost``: an ``Event`` set once another control instance takes the lease. While set,
      ``check_command_owner`` raises ``WorkerStoppedError`` regardless of ``publisher`` or lease state.

    Required hook: ``request_samples(current, trigger)`` queues a record selection for each trainer
    of ``current`` that trains for ``trigger`` (called with ``"commit"`` after a command commits).
    Concrete subclasses supply every attribute and override ``request_samples`` ahead of this base
    in the MRO; this stub stays a pure ``raise NotImplementedError`` hook.
    """

    registry: ScenarioRegistry
    local_workers: LocalTrainingWorkers
    coordination: Coordination
    publisher: ServedModelsPublisher | None
    lease_lost: Event

    def request_samples(self, current: Scenario, trigger: str) -> None:
        raise NotImplementedError


class DispatcherCommandsMixin(_DispatcherCommandsBase):
    """Recipe command handling, procedure binding, and invocation run reads for ``Dispatcher``.

    Values: shares the exact membership condition of ``_DispatcherCommandsBase`` and adds no fields.
    An instance is valid if and only if its concrete subclass satisfies the five attribute invariants
    and implements ``request_samples`` before calling any method below.
    ``Dispatcher.__init__`` establishes these invariants in order: it creates ``registry`` (with
    ``coordination.served_models``), ``local_workers`` (bound to ``registry``), ``lease_lost`` (unset
    ``Event``), and ``publisher`` (via ``assemble_control_publisher``, staying ``None`` outside control
    processes and until assignment completes) before constructing ``command_worker`` or calling ``start()``.
    ``Dispatcher`` inherits this mixin ahead of ABC bases and supplies ``request_samples`` directly.

    Operations:
    - ``give_recipe_command``: under ``registry.lock_for(scenario)``, runs the scenario command,
      reloads on exception if any trainer's ``pipeline.decisions.needs_reload`` is true, wakes/requests samples,
      and returns the serialized ``CommandReply``.
    - ``recipe_command_applied``: wakes ``local_workers`` for ``current``, then calls
      ``request_samples(current, "commit")``, logging any exception so committed commands stay committed.
    - ``bind_procedures``: no-op if ``publisher is None`` or ``scenario.recipe_sha256 is None``;
      otherwise binds ``ProcedureTransitions`` with ``ScenarioProcedureGuard(registry, scenario)`` on
      each trainer whose pipeline has a procedure and non-``None`` ``task_storage``.
    - ``check_command_owner``: raises ``WorkerStoppedError`` if ``lease_lost`` is set,
      ``publisher is None``, ``control_lease.current()`` is ``None``, lease identity/number mismatches
      ``publisher``, or ``current.expires_at <= time.time()``.
    - ``apply_recipe_command``: under ``registry.lock_for(item.scenario)``, checks ownership, returns
      any existing receipt, rejects ambiguous or unmounted components, runs the trainer command
      (reloading on exception), calls ``recipe_command_applied`` if ``result.result is not None``,
      and otherwise re-checks ownership.
    - ``read_recipe_run``: under ``registry.lock_for(scenario)``, rejects an omitted component when
      ``len(current.trainers) > 1``, and reads the invocation tree from the selected trainer.
    """

    def give_recipe_command(
        self, scenario: str, command: str, arguments: Mapping[str, JsonValue], component: str | None = None
    ) -> dict[str, Any]:
        """Give the recipe of ``scenario`` a client's command (``Scenario.give_recipe_command``), wake the scenario's
        workers, and return ``{scenario, status}`` with the recipe's status after the command."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            try:
                status = current.give_recipe_command(command, arguments, component)
            except Exception:
                if any(part.trainer.pipeline.decisions.needs_reload for part in current.trainers):
                    self.registry.reload(scenario)
                raise
            self.recipe_command_applied(current)
            return CommandReply(scenario, dict(status)).to_json()

    def recipe_command_applied(self, current: Scenario) -> None:
        """Wake the trainers and let a selection collect procedure call results even without new records."""
        self.local_workers.wake(current)
        try:
            self.request_samples(current, "commit")
        except Exception:
            logger.exception(
                "scenario %r: the recipe command committed but selection could not be queued", current.name
            )

    def bind_procedures(self, scenario: Scenario) -> None:
        """Bind the loaded trainers before a command or a background step can change them."""
        lease = self.coordination.control_lease
        publisher = self.publisher
        if publisher is None or scenario.recipe_sha256 is None:
            return
        for component in scenario.trainers:
            pipeline = component.trainer.pipeline
            storage = pipeline.stores.task_storage
            if not pipeline.has_procedure or storage is None:
                continue
            pipeline.transitions = ProcedureTransitions.open(
                storage,
                RECIPE_STATE_STORE_NAME,
                lease,
                publisher.instance_id,
                publisher.lease_number,
                scenario.recipe_sha256,
                guard=ScenarioProcedureGuard(self.registry, scenario),
            )

    def check_command_owner(self) -> None:
        """A former owner must not turn a stale precondition into a final rejection."""
        publisher = self.publisher
        current = self.coordination.control_lease.current()
        if (
            self.lease_lost.is_set()
            or publisher is None
            or current is None
            or current.instance_id != publisher.instance_id
            or current.number != publisher.lease_number
            or current.expires_at <= time.time()
        ):
            raise WorkerStoppedError("Control lost the lease before applying a recipe command")

    def apply_recipe_command(self, item: WorkItem) -> RecipeCommandResult:
        """Apply one command under the same scenario and trainer locks as a synchronous command."""
        command = RECIPE_COMMAND.payload_of(item)
        with self.registry.lock_for(item.scenario):
            self.check_command_owner()
            current = self.registry.require(item.scenario)
            previous = read_receipt(current.store.tasks, RECIPE_STATE_STORE_NAME, item)
            if previous is not None:
                return previous
            if command.component is None and len(current.trainers) > 1:
                return RecipeCommandResult(0, error="name the component of the command")
            if command.component is not None and all(part.component != command.component for part in current.trainers):
                return RecipeCommandResult(0, error="the trainer of the command is no longer mounted")
            trainer = current.trainer_for(command.component)
            try:
                result = trainer.apply_recipe_command(item)
            except Exception:
                # A failed or uncertain transaction must discard any uncommitted in-memory transition.
                self.registry.reload(item.scenario)
                raise
            if result.result is not None:
                self.recipe_command_applied(current)
            else:
                self.check_command_owner()
            return result

    def read_recipe_run(
        self, scenario: str, run_id: str | None = None, component: str | None = None, *, request_id: str | None = None
    ) -> dict[str, JsonValue] | None:
        """Read a recipe invocation tree from the selected trainer of an existing scenario."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            if component is None and len(current.trainers) > 1:
                raise ValueError(f"scenario {scenario!r} has several trainers: name the component of the run")
            return current.trainer_for(component).read_recipe_run(run_id, request_id=request_id)
