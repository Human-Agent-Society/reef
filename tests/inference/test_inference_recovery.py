"""Backend-independent inference pause, recovery and termination contracts."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.inference.engines.recovery import InferenceControl, InferenceEngineGroup


class MemoryEngines(InferenceEngineGroup):
    def __init__(self, events):
        self.events = events
        self.failure = None
        self.paused = False
        self.dead_engines = 0
        self.record_slot_checks = False

    def event(self, name):
        self.events.append(name)
        if self.failure == name:
            raise RuntimeError(f"failed {name}")

    def pause(self):
        self.event("pause_engines")
        self.paused = True
        return ["paused"]

    def resume(self):
        self.event("resume_engines")
        self.paused = False
        return ["resumed"]

    def recover(self):
        self.event("recover_engines")
        # Replacement engines start without the previous controller's barrier.
        if self.dead_engines > 0:
            self.paused = False
        replaced, self.dead_engines = self.dead_engines, 0
        return replaced

    def terminate(self):
        self.event("terminate_engines")
        return 2

    def require_live_slots(self):
        if self.failure == "require_live_slots":
            self.events.append("require_live_slots")
            raise RuntimeError("failed require_live_slots")
        if self.record_slot_checks:
            self.events.append("require_live_slots")


@pytest.fixture
def control():
    events = []
    engines = MemoryEngines(events)
    return InferenceControl(engines), engines, events


def test_recovery_reapplies_pause_until_commit_resume(control):
    controller, engines, events = control
    assert controller.pause() == ["paused"]
    assert controller.pause() == ["paused"]
    engines.dead_engines = 1
    events.clear()
    assert controller.recover() == 1
    assert events == ["recover_engines", "pause_engines"]
    assert engines.paused and controller.paused
    assert controller.resume() == ["resumed"]
    assert not engines.paused and not controller.paused


def test_partial_pause_failure_preserves_recovery_barrier(control):
    controller, engines, _ = control
    engines.failure = "pause_engines"
    with pytest.raises(RuntimeError, match="failed pause_engines"):
        controller.pause()
    assert controller.paused
    engines.failure = None
    controller.recover()
    assert engines.paused


@pytest.mark.parametrize("failure", ["recover_engines", "pause_engines", "require_live_slots"])
def test_recovery_failure_keeps_the_pause(control, failure):
    controller, engines, _ = control
    controller.pause()
    if failure in ("pause_engines", "require_live_slots"):
        engines.dead_engines = 1
    engines.failure = failure
    with pytest.raises(RuntimeError, match=f"failed {failure}"):
        controller.recover()
    assert controller.paused
    assert not controller.pause_confirmed


def test_recovery_checks_live_slots_only_while_paused(control):
    controller, engines, events = control
    engines.record_slot_checks = True
    engines.dead_engines = 1
    assert controller.recover() == 1
    assert events == ["recover_engines"]

    controller.pause()
    events.clear()
    assert controller.recover() == 0
    assert events == ["recover_engines", "require_live_slots"]
    assert controller.pause_confirmed

    engines.dead_engines = 1
    events.clear()
    assert controller.recover() == 1
    assert events == ["recover_engines", "pause_engines", "require_live_slots"]
    assert controller.pause_confirmed

    engines.failure = "require_live_slots"
    events.clear()
    with pytest.raises(RuntimeError, match="failed require_live_slots"):
        controller.recover()
    assert events == ["recover_engines", "require_live_slots"]
    assert controller.paused
    assert not controller.pause_confirmed


def test_failure_on_unpaused_recovery_latches_pause_for_retry(control):
    controller, engines, events = control
    engines.failure = "recover_engines"
    with pytest.raises(RuntimeError, match="failed recover_engines"):
        controller.recover()
    assert controller.paused
    engines.failure = None
    events.clear()
    controller.recover()
    assert events == ["recover_engines", "pause_engines"]
    assert engines.paused


def test_recovery_of_running_engines_leaves_them_running(control):
    controller, engines, events = control
    engines.dead_engines = 2
    assert [controller.recover(), controller.recover()] == [2, 0]
    assert events == ["recover_engines", "recover_engines"]
    assert not controller.paused and not engines.paused


def test_engine_termination_preserves_pause_for_replacement(control):
    controller, engines, _ = control
    assert controller.terminate() == 2
    controller.recover()
    assert engines.paused


def test_failed_resume_keeps_the_pause(control):
    controller, engines, _ = control
    controller.pause()
    engines.failure = "resume_engines"
    with pytest.raises(RuntimeError, match="failed resume_engines"):
        controller.resume()
    assert controller.paused
    # Some engines may have resumed, so the next recovery pauses the group again.
    assert not controller.pause_confirmed


def test_recovery_skips_redundant_pause_only_when_confirmed_and_none_replaced(control):
    controller, engines, events = control
    controller.pause()
    events.clear()
    assert controller.recover() == 0
    assert events == ["recover_engines"]
    assert controller.pause_confirmed

    engines.dead_engines = 1
    events.clear()
    assert controller.recover() == 1
    assert events == ["recover_engines", "pause_engines"]
    assert controller.pause_confirmed

    engines.failure = "pause_engines"
    with pytest.raises(RuntimeError, match="failed pause_engines"):
        controller.pause()
    assert not controller.pause_confirmed
    engines.failure = None
    events.clear()
    assert controller.recover() == 0
    assert events == ["recover_engines", "pause_engines"]
    assert controller.pause_confirmed


# Fixes: 830c203ab
@given(st.lists(st.tuples(st.integers(0, 8), st.booleans()), min_size=1, max_size=12))
def test_paused_recovery_cannot_reuse_confirmation_after_a_missing_slot(attempts):
    events = []
    engines = MemoryEngines(events)
    engines.record_slot_checks = True
    controller = InferenceControl(engines)
    controller.pause()
    confirmed = True
    for replaced, missing in attempts:
        events.clear()
        engines.dead_engines = replaced
        engines.failure = "require_live_slots" if missing else None
        if missing:
            with pytest.raises(RuntimeError, match="require_live_slots"):
                controller.recover()
        else:
            assert controller.recover() == replaced
        pauses = ["pause_engines"] if replaced or not confirmed else []
        assert events == ["recover_engines", *pauses, "require_live_slots"]
        confirmed = not missing
        assert controller.paused and controller.pause_confirmed == confirmed
