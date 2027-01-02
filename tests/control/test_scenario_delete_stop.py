"""A stop of control while its sweep cleans up a deleted scenario."""

from __future__ import annotations

import threading
import uuid
from contextlib import closing
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from reef.control.workers.scenario_deletes import AnswerPendingError
from reef.core.work.scenario import DELETES_QUEUE
from tests.support.component_trainers import _dispatcher


@pytest.mark.integration
@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(moment=st.sampled_from(["sweep", "items", "take", "wait"]), restarts=st.integers(0, 2))
@example(moment="sweep", restarts=0)
@example(moment="items", restarts=1)
@example(moment="wait", restarts=0)
def test_a_stop_at_any_moment_ends_the_wait_of_the_cleanup(tmp_path: Path, moment: str, restarts: int) -> None:
    """No training service runs, so only the stop ends the wait. ``moment`` is the step before which it comes."""
    services = frozenset({"control", "data", "evaluation", "inference", "harness"})
    dispatcher, _ = _dispatcher(tmp_path / uuid.uuid4().hex, hold_local_cycles=True, components=services)
    with closing(dispatcher), pytest.MonkeyPatch.context() as patch:
        sweeper = dispatcher.lifecycle.sweeper
        sweeper.stop()
        for _ in range(restarts):
            sweeper.start()
            sweeper.stop()
        deletions, queue = sweeper.deletions, dispatcher.coordination.work_queue
        deletions.answer_seconds = 5.0
        dispatcher.lifecycle.registry.get_or_create("agent")
        dispatcher.lifecycle.delete_scenario("agent")
        stopped = False
        waits = []

        def stop_before(owner: object, method: str, step: str) -> None:
            original = getattr(owner, method)

            def run(*args, **kwargs):
                nonlocal stopped
                # The other workers of control take items from the same queue.
                if threading.current_thread() is not sweeper.thread:
                    return original(*args, **kwargs)
                if moment == step and not stopped:
                    stopped = True
                    sweeper.begin_stop()
                if step != "wait" or not stopped:
                    return original(*args, **kwargs)
                waits.append("went on")
                try:
                    return original(*args, **kwargs)
                except AnswerPendingError:
                    waits[-1] = "ended"
                    raise

            patch.setattr(owner, method, run)

        stop_before(deletions, "clean_up", "sweep")
        stop_before(queue, "items", "items")
        stop_before(queue, "take", "take")
        stop_before(deletions, "wait_for_answer", "wait")
        # The step runs on the sweep's thread, which then ends.
        sweeper.start()
        sweeper.wake()
        sweeper.thread.join(30)
        assert not sweeper.thread.is_alive()
        assert waits == ["ended"]
        assert [item.state for item in queue.items(DELETES_QUEUE)] == ["failed"]
