"""Every short schedule of cancels and completions over the real cancellation helpers and the real event loop."""

from __future__ import annotations

import asyncio
import logging
from itertools import product

import pytest

from reef.core.cancellation import await_shared, cancel_and_wait, run_to_end

MOVES = ("tick", "cancel caller", "cancel work", "end work")
# Two moves without a tick between them happen in the same pass of the event loop, which is where races live.
SCHEDULES = [schedule for length in range(1, 7) for schedule in product(MOVES, repeat=length)]


class Trial:
    """One caller of a helper and its work. ``stubborn`` work goes on with its cleanup after a cancel."""

    def __init__(self, loop: asyncio.AbstractEventLoop, helper: str, fails: bool, stubborn: bool) -> None:
        self.loop = loop
        self.fails = fails
        self.stubborn = stubborn
        self.release = loop.create_future()
        self.cancels_seen = 0
        self.outside_cancels = 0
        self.asked = 0
        self.caller_cancelled = False
        self.work = loop.create_task(self.run_work())
        calls = {
            "run_to_end": lambda: run_to_end(self.work, on_cancel=self.ask),
            "await_shared": lambda: await_shared(self.work),
            "cancel_and_wait": lambda: cancel_and_wait(self.work),
        }
        self.tick()  # The work has started. A task that is cancelled before its first step never runs.
        self.caller = loop.create_task(self.call(calls[helper]))
        self.left_early = False
        self.tick()

    def ask(self) -> None:
        self.asked += 1

    async def call(self, helper) -> object:
        try:
            return await helper()
        finally:
            self.left_early = not self.work.done()

    async def run_work(self) -> str:
        while not self.release.done():
            try:
                await asyncio.wait({self.release})
            except asyncio.CancelledError:
                self.cancels_seen += 1
                if not self.stubborn:
                    raise
        if self.fails:
            raise OSError("the disk is gone")
        return "done"

    def tick(self) -> None:
        self.loop.call_soon(self.loop.stop)
        self.loop.run_forever()

    def move(self, name: str) -> None:
        if name == "tick":
            self.tick()
        elif name == "cancel caller":
            self.caller_cancelled |= self.caller.cancel()
        elif name == "cancel work":
            self.outside_cancels += self.work.cancel()
        elif not self.release.done():
            self.release.set_result(None)

    def settle(self) -> None:
        self.move("end work")
        for _ in range(12):
            self.tick()


@pytest.mark.property
@pytest.mark.parametrize("stubborn", [False, True])
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("helper", ["run_to_end", "await_shared", "cancel_and_wait"])
def test_no_schedule_loses_a_cancel_an_error_or_running_work(helper, fails, stubborn, monkeypatch):
    logged = []
    monkeypatch.setattr(
        logging.getLogger("reef.core.cancellation"), "error", lambda *_, exc_info: logged.append(exc_info)
    )
    loop = asyncio.new_event_loop()
    try:
        for schedule in SCHEDULES:
            logged.clear()
            trial = Trial(loop, helper, fails, stubborn)
            for name in schedule:
                trial.move(name)
            if helper == "await_shared" and trial.caller_cancelled:
                trial.tick()
                trial.tick()
                assert trial.caller.done(), schedule
            trial.settle()
            assert trial.caller.done() and trial.work.done(), schedule
            error = None if trial.caller.cancelled() else trial.caller.exception()
            work_error = None if trial.work.cancelled() else trial.work.exception()
            # The cancel of a caller always arrives, and nobody else's cancel turns into a cancel that it did not get.
            if trial.caller_cancelled:
                assert trial.caller.cancelled(), schedule
            elif helper == "cancel_and_wait":
                assert not trial.caller.cancelled() and error is work_error, schedule
            else:
                assert trial.caller.cancelled() == trial.work.cancelled() and error is work_error, schedule
                assert error or trial.caller.cancelled() or trial.caller.result() == "done", schedule
            # Only the owner of the work cancels it: the helpers never pass on the cancel of the caller.
            own = 1 if helper == "cancel_and_wait" else 0
            assert trial.cancels_seen <= trial.outside_cancels + own, schedule
            if helper == "await_shared":
                continue
            assert not trial.left_early, schedule
            assert trial.asked <= trial.caller_cancelled, schedule
            # An error of the work reaches the caller or the log, and never both.
            assert logged == ([work_error] if trial.caller_cancelled and work_error else []), schedule
    finally:
        loop.close()
