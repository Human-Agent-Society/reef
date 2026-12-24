"""A delete marks a scenario while the samples service makes the samples of its records. This test ends with the recipe classes."""

import threading

import pytest
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import became_true
from tests.support.records import report, token_inference
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent
from tests.support.upload_recipes import dispatcher_for

from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.workers.scenario_deletes import request_cleanup
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.work.samples import SAMPLES_QUEUE
from reef.core.work.scenario import DELETES_QUEUE
from reef.core.work.training import CHECKS_QUEUE
from reef.storage.data.queries import ItemFilter
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR


@pytest.fixture
def swept_by_the_test(monkeypatch) -> None:
    """Control's sweep runs only when the test calls it: its thread does not start."""
    monkeypatch.setattr(EndedWorkSweeper, "start", lambda self: None)


def cleanup_items(dispatcher: Dispatcher, scenario: str) -> list[tuple[str, object]]:
    """The state and the result of each cleanup item of ``scenario``."""
    return [
        (item.state, item.result)
        for item in dispatcher.coordination.work_queue.items(DELETES_QUEUE, scenario=scenario)
    ]


def test_a_selection_between_its_read_and_its_write_when_the_mark_lands_stores_no_sample(
    tmp_path, monkeypatch, swept_by_the_test
) -> None:
    """The samples service read the scenario's records and is about to write their samples when a delete marks the
    scenario. The write checks the mark and stores nothing. Control's sweep, which runs meanwhile, archives the
    storage only after the selection ended, so a write that passed its check before the mark would be archived too."""
    component = StubTrainingComponent()
    dispatcher = dispatcher_for(
        tmp_path,
        TestPolicyRecipe(),
        live=LiveObjects(runtime=StubInferenceRuntime(), training=component.facts),
    )
    # No training service runs: the sweep stops waiting for its archive soon, and the test answers it below.
    dispatcher.lifecycle.sweeper.deletions.answer_seconds = 2.0
    sweeping: list[threading.Thread] = []
    # The test joins the sweep only after it started: the list holds the thread before its start.
    sweep_started = threading.Event()
    original = TrainingPipeline.write_record_samples

    def marked_then_written(pipeline, group, record_ids, samples, *, stale):
        if not sweeping:
            request_cleanup(dispatcher.coordination.work_queue, "math")
            dispatcher.lifecycle.registry.archive_registration("math")
            sweeping.append(threading.Thread(target=dispatcher.lifecycle.sweeper.sweep))
            sweeping[0].start()
            sweep_started.set()
            # The sweep holds the cleanup item and waits for the selections, the delete selection among them.
            assert became_true(
                lambda: any(
                    "trigger:delete" in item.metadata
                    for item in dispatcher.coordination.work_queue.items(SAMPLES_QUEUE, scenario="math")
                ),
                timeout_seconds=20.0,
                interval_seconds=0.02,
            )
            assert [item.state for item in dispatcher.coordination.work_queue.items(DELETES_QUEUE)] in (
                ["assigned"],
                ["running"],
            )
        return original(pipeline, group, record_ids, samples, stale=stale)

    monkeypatch.setattr(TrainingPipeline, "write_record_samples", marked_then_written)
    try:
        current = dispatcher.lifecycle.registry.get_or_create("math")
        assert current is not None
        root = current.serving_artifact_id()
        dispatcher.records.accept_record(token_inference("i1", artifact_id=root))
        dispatcher.records.accept_record(report("r1", "i1"))
        assert sweep_started.wait(30)
        sweeping[0].join(30)
        assert not sweeping[0].is_alive()
        assert dispatcher.data.store.query("math", ItemFilter(kind="trajectory")) == ()
        assert dispatcher.data.store.query("math", ItemFilter(kind="task")) == ()
        assert dispatcher.data.store.query("math", ItemFilter(scenario="math")) == ()
        selections = dispatcher.coordination.work_queue.items(SAMPLES_QUEUE, scenario="math")
        assert SCENARIO_DELETED_ERROR in [item.error for item in selections]
        # The storage was archived after the selection ended; the cleanup waits for the training service only.
        assert not list((tmp_path / "records").glob("*.sqlite3"))
        (archive,) = dispatcher.coordination.work_queue.items(CHECKS_QUEUE, scenario="math")
        taken = dispatcher.coordination.work_queue.take(CHECKS_QUEUE, "training", [archive.kind])
        dispatcher.coordination.work_queue.finish(CHECKS_QUEUE, taken.id, "training", {"refusal": None})
        dispatcher.lifecycle.sweeper.sweep()
        ((state, result),) = cleanup_items(dispatcher, "math")
        assert state == "finished" and result["deleted"] is True
    finally:
        dispatcher.close()
