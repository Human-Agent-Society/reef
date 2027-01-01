"""Inference failure recovery.

An engine integration implements :class:`InferenceEngineGroup`.
:class:`InferenceControl` drives it to pause and recover the engines around
weight loads, without importing the integration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class InferenceEngineGroup(ABC):
    """Concrete operations on the group of serving engines of one inference service."""

    @abstractmethod
    def pause(self) -> object: ...

    @abstractmethod
    def resume(self) -> object: ...

    @abstractmethod
    def recover(self) -> int:
        """Replace dead engines and keep the live ones; return the number of engine slots it refilled.

        The result is 0 when no engine was dead. A replacement engine serves
        the base model under the engine's own default runtime load ID.
        """

    @abstractmethod
    def terminate(self) -> int:
        """Retire the engines after an uncertain update; return the number of engines it retired."""

    def require_live_slots(self) -> None:
        """Raise if any engine slot is missing after recovery while paused.

        The default is a no-op for engine groups that do not expose individual slots.
        """
        return


class InferenceControl:
    """Coordinate pause and recovery of the engines.

    An engine integration's worker makes one per engine group and calls it
    from its control actor, one call at a time. ``paused`` is True from a
    ``pause``, a ``terminate`` or a failed ``recover`` until the next
    successful ``resume``, and starts False. The operations:

    - ``paused`` is True from a ``pause``, a ``terminate`` or a failed ``recover``
      until the next successful ``resume``, and starts False.
    - ``pause_confirmed`` starts False, becomes True only after
      ``_engines.pause()`` succeeds (in ``pause`` or ``recover``), and resets
      to False on ``resume``, ``terminate``, or any failed ``pause`` or
      ``recover``.
    - ``pause`` sets ``paused``, clears ``pause_confirmed``, calls
      ``_engines.pause()``, sets ``pause_confirmed``, and returns the answer
      unchecked.
    - ``resume`` returns the engine group's answer to its resume and clears
      ``paused`` and ``pause_confirmed``.
    - ``terminate`` sets ``paused``, clears ``pause_confirmed``, retires the
      engines, and returns how many it retired.
    - ``recover`` replaces dead engines and returns how many slots it
      refilled. When ``paused`` is True and either ``replaced > 0`` or
      ``pause_confirmed`` is False, it pauses the engines again so replacements
      and unconfirmed pauses stay paused. While ``paused`` is True, it then
      calls ``_engines.require_live_slots()`` before returning (and before
      setting ``pause_confirmed`` to True) so recovery never succeeds with an
      empty slot.
    """

    def __init__(self, engines: InferenceEngineGroup) -> None:
        self._engines = engines
        self.paused = False
        self.pause_confirmed = False

    def pause(self) -> object:
        # Preserve pause intent even if only some engines cross the barrier.
        self.paused = True
        self.pause_confirmed = False
        result = self._engines.pause()
        self.pause_confirmed = True
        return result

    def resume(self) -> object:
        # Some engines may resume before another one fails, so the pause is no longer confirmed from here on.
        self.pause_confirmed = False
        result = self._engines.resume()
        self.paused = False
        return result

    def terminate(self) -> int:
        self.paused = True
        self.pause_confirmed = False
        return self._engines.terminate()

    def recover(self) -> int:
        """Replace dead engines (``InferenceEngineGroup.recover``) and return the number of slots it refilled."""
        try:
            replaced = self._engines.recover()
            if self.paused:
                if replaced > 0 or not self.pause_confirmed:
                    self.pause_confirmed = False
                    self._engines.pause()
                self._engines.require_live_slots()
                self.pause_confirmed = True
            return replaced
        except BaseException:
            # A failed recovery leaves the engines in an unknown state behind an unfinished weight load.
            self.paused = True
            self.pause_confirmed = False
            raise
