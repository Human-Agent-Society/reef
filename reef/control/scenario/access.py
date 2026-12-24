"""The loaded scenarios of a process, each read or changed under its lock at its newest commit."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from threading import Lock, Thread, current_thread

from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.storage.scenario.commits import UNLOCATED_SNAPSHOT
from reef.storage.scenario.store import recipe_sha256

logger = logging.getLogger(__name__)

#: Commit operations that a follower process can apply in place without rebuilding the Scenario.
INCREMENTAL_FOLLOW_OPERATIONS = frozenset({"activate", "serve", "stop_serving"})


class ScenarioAccess:
    """Hold one loaded scenario under its lock, loaded again when it was unloaded.

    The dispatcher creates one access manager for its ``registry``, the loaded scenarios and
    their locks. Its services use ``locked`` to hold an instance during a read or change.
    ``runs_control`` is true when this process owns the newest commits. Other processes check
    for newer commits and changed recipes and share one pending load per scenario.

    Under ``lock``, ``loads`` maps a scenario name to its pending future and ``threads`` tracks
    workers through cleanup. Both start empty. A worker removes the name before completing
    the future with success or an exception. It leaves the thread set only after any replaced
    instance has been closed. ``closed`` starts false. Closing prevents new loads and waits
    for all remaining workers.
    """

    def __init__(self, registry: ScenarioRegistry, *, runs_control: bool) -> None:
        self.registry = registry
        self.runs_control = runs_control
        self.lock = Lock()
        self.loads: dict[str, Future[None]] = {}
        self.threads: set[Thread] = set()
        self.closed = False

    @contextmanager
    def locked(self, scenario: str, *, wait_for_newest_commit: bool = True) -> Iterator[Scenario]:
        """The loaded scenario ``scenario``, loaded again when it was unloaded, held under its lock.

        A process that runs control holds the newest commit. In any other process, control's commits make the
        loaded instance fall behind, and this process loads a new one on its own thread. With
        ``wait_for_newest_commit``, the block waits for that load without the lock and gets the new instance. Without
        it, the block gets the loaded instance at once: a read that no commit changes, such as an evaluation read,
        does not wait for a load.

        Raise ``ScenarioNotFoundError`` when the scenario does not exist, and the load's error when the load that the
        block waits for fails. The caller must not keep the scenario, or its storage session, after the block: an
        unload or a newer instance closes the session. Its ``records`` stay readable (``RecordStore``).
        """

        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            load = None if self.runs_control else self.newer(current)
            if load is None or not wait_for_newest_commit:
                yield current
                return
        # Wait without the lock, so that the reads that do not wait go on meanwhile.
        load.result()
        with self.registry.lock_for(scenario):
            yield self.registry.require(scenario)

    def newer(self, current: Scenario) -> Future[None] | None:
        """The load of the instance of ``current``'s scenario at its newest commit and with its stored recipe: the
        one that runs, else one that starts now. None when ``current`` is at the newest commit and runs the stored
        recipe (``ScenarioSettings.recipe``, which control changes without a commit), or after ``close``.

        Call it under the scenario's lock, so that nothing closes ``current`` meanwhile. The future ends when the
        new instance is in the registry's table, or when ``current`` left the table, and raises the load's error.
        """
        history = current.store.history()
        settings = self.registry.storage.read_settings(current.name)
        behind = bool(history) and history[-1].commit_number > current.commit_number
        recipe_changed = recipe_sha256(settings.recipe) != current.recipe_sha256
        if not behind and not recipe_changed:
            return None
        if (
            behind
            and not recipe_changed
            and current.store.durable
            and settings.samples_config == current.samples_config
        ):
            new_records = tuple(record for record in history if record.commit_number > current.commit_number)
            contiguous = bool(new_records) and all(
                record.commit_number == current.commit_number + offset + 1 for offset, record in enumerate(new_records)
            )
            incremental = contiguous and all(
                record.operation in INCREMENTAL_FOLLOW_OPERATIONS
                and not record.sets_training_start
                and not record.consumed_ids
                and record.algorithm_state is None
                and record.snapshot != UNLOCATED_SNAPSHOT
                for record in new_records
            )
            if incremental:
                with current.commits.publication_lock:
                    for record in new_records:
                        if record.selection is not None:
                            current.repository.remember_selection(record.snapshot, record.selection)
                        if record.activates or record.trained_artifact:
                            current.repository.follow_commit(
                                record.snapshot,
                                activates=record.activates,
                                trained_artifact=record.trained_artifact,
                            )
                        current.commits.advance_to(record)
                    self.registry.apply_stored_settings_in_place(current, settings)
                return None
        with self.lock:
            if self.closed:
                return None
            if current.name in self.loads:
                return self.loads[current.name]
            load: Future[None] = Future()
            thread = Thread(target=self.load, args=(current, load), name=f"reef-follow-{current.name}", daemon=True)
            # The worker takes this same lock before completing. Register only a successful start.
            thread.start()
            self.loads[current.name] = load
            self.threads.add(thread)
            return load

    def load(self, current: Scenario, load: Future[None]) -> None:
        """Put the newer instance in place of ``current`` and end ``load``. Then close ``current`` once no request
        holds the scenario's lock."""
        try:
            try:
                replaced = self.registry.load_newer(current)
            except BaseException as exc:
                logger.exception("scenario %r: the load of its newest commit failed", current.name)
                with self.lock:
                    self.loads.pop(current.name)
                load.set_exception(exc)
                return
            with self.lock:
                self.loads.pop(current.name)
            # End the load before the close: a request that waits for the load may hold the scenario's lock.
            load.set_result(None)
            if replaced:
                with self.registry.lock_for(current.name):
                    self.registry.lifecycle.close_replaced(current)
        finally:
            with self.lock:
                self.threads.discard(current_thread())

    def close(self) -> None:
        """Start no load any more, and wait for the loads that run."""
        with self.lock:
            self.closed = True
            threads = tuple(self.threads)
        for thread in threads:
            thread.join()


__all__ = ["ScenarioAccess"]
