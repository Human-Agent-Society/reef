"""The loaded scenarios of a process, each read or changed under its lock at its newest commit."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from reef.control.scenario.registry import CommitFollower, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.core.errors import ScenarioNotFoundError


class ScenarioAccess:
    """Hold one loaded scenario under its lock, loaded again when it was unloaded.

    Values: ``registry`` holds the loaded scenarios and their locks. ``follower`` is the ``CommitFollower`` of
    ``registry``, which loads a newer instance after control's commits. ``runs_control`` is True exactly in a process
    that runs control: that process makes every commit, so its loaded instance is always at the newest commit.

    Purpose: the dispatcher makes one. It and the parts of control that read or change one loaded scenario
    (``ScenarioCandidates``, ``ScenarioServing``) call ``locked``.
    """

    def __init__(self, registry: ScenarioRegistry, follower: CommitFollower, *, runs_control: bool) -> None:
        self.registry = registry
        self.follower = follower
        self.runs_control = runs_control

    @contextmanager
    def locked(self, scenario: str, *, wait_for_newest_commit: bool = True) -> Iterator[Scenario]:
        """The loaded scenario ``scenario``, loaded again when it was unloaded, held under its lock.

        A process that runs control holds the newest commit. In any other process, control's commits make the
        loaded instance fall behind, and the ``CommitFollower`` loads a new one on its own thread. With
        ``wait_for_newest_commit``, the block waits for that load without the lock and gets the new instance. Without
        it, the block gets the loaded instance at once: a read that no commit changes, such as an evaluation read,
        does not wait for a load.

        Raise ``ScenarioNotFoundError`` when the scenario does not exist, and the load's error when the load that the
        block waits for fails. The caller must not keep the scenario, or its storage session, after the block: an
        unload or a newer instance closes the session.
        """

        def _loaded() -> Scenario:
            current = self.registry.get_or_create(scenario, allow_implicit_creation=False)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            return current

        with self.registry.lock_for(scenario):
            current = _loaded()
            load = None if self.runs_control else self.follower.newer(current)
            if load is None or not wait_for_newest_commit:
                yield current
                return
        # Wait without the lock, so that the reads that do not wait go on meanwhile.
        load.result()
        with self.registry.lock_for(scenario):
            yield _loaded()


__all__ = ["ScenarioAccess"]
