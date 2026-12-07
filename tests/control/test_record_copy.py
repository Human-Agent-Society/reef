"""A scenario's records are record items in the data store (RFC #1028, RFC #1219)."""

from __future__ import annotations

import time
from pathlib import Path

from tests.support.trajectory_uploads import UploadRecipe, dispatcher_for

from reef.control.dispatcher import Dispatcher
from reef.control.workers.samples import LocalSampleProducers
from reef.core.evaluation import EvaluationCall, EvaluationCallSummary
from reef.core.records_types import AgentRecord, RequestType
from reef.samples.service import SamplesWorker
from reef.train.service.worker import TrainingCheckWorker


def report(record_id: str) -> AgentRecord:
    return AgentRecord.create(
        scenario="s", request_type=RequestType.REPORT, payload={"score": 1.0}, agent_record_id=record_id
    )


def record_item_ids(dispatcher: Dispatcher, count: int) -> list[str]:
    """The IDs of the record items of owner ``s``, after ``count`` of them exist."""
    deadline = time.monotonic() + 10
    while len(items := dispatcher.data_store.query("s", kind="record")) < count:
        if time.monotonic() > deadline:
            raise AssertionError(f"{len(items)} of {count} record items exist")
        time.sleep(0.02)
    return [item.item_id for item in items]


def test_each_accepted_report_becomes_a_record_item(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    try:
        dispatcher.get_or_create_scenario("s")
        dispatcher.accept_record(report("r1"))
        dispatcher.accept_record(report("r2"))
        assert record_item_ids(dispatcher, 2) == ["s/r1", "s/r2"]
        (item,) = dispatcher.data_store.query("s", kind="record", limit=1)
        assert item.scenarios == {"s": "train"}
    finally:
        dispatcher.close()


def test_another_scenario_of_the_owner_trains_on_an_item_that_names_it_and_stores_no_copy(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    try:
        for scenario in ("s", "t"):
            dispatcher.get_or_create_scenario(scenario)
        dispatcher.set_scenario_owner("t", "s")
        dispatcher.accept_record(report("r1"))
        record_item_ids(dispatcher, 1)
        # The test reads the records itself from here on: the samples service must not read them first.
        dispatcher.workers.stop()
        dispatcher.data_store.update("s", ["s/r1"], {"scenarios": {"t": "train"}})
        dispatcher.sync_items("s", ["t"])
        with dispatcher.locked_scenario("t") as current:
            trainer = current.trainers[0].trainer
            assert trainer.holds_untrained_records()
            assert trainer.produce_samples().records_read == 1
            assert trainer.produce_samples().records_read == 0, "a process reads each record once"
            assert current.store.records.read("t", "s/r1") is None, "t stores no copy"
            assert current.used_record("s/r1").payload == {"score": 1.0}

        # A new process reads the item again: no commit consumed it.
        dispatcher.registry.reload("t")
        with dispatcher.locked_scenario("t") as current:
            assert current.trainers[0].trainer.produce_samples().records_read == 1

        # Without the use, the read stops.
        dispatcher.data_store.update("s", ["s/r1"], {"scenarios": {"t": None}})
        with dispatcher.locked_scenario("t") as current:
            assert current.used_record("s/r1") is None
        dispatcher.data_store.update("s", ["s/r1"], {"scenarios": {"t": "train"}})

        # The services run again: control's cleanup holds the control lease to withdraw the scenario, and waits
        # for the samples service and the training service to answer the delete.
        assert dispatcher.publisher is not None and dispatcher.publisher.run_once()
        dispatcher.workers.add(
            SamplesWorker(
                dispatcher.queue,
                LocalSampleProducers(dispatcher.registry, dispatcher.local_workers),
                worker_id="samples",
            )
        )
        for component in dispatcher.job_components:
            dispatcher.workers.add(
                TrainingCheckWorker(
                    component,
                    dispatcher.queue,
                    dispatcher.job_directory_store,
                    dispatcher.backend_factory,
                    worker_id=f"checks-{component.name}",
                    poll_seconds=0.02,
                )
            )
        dispatcher.workers.start()
        # Archiving t releases the item; the record stays an item of its origin.
        dispatcher.delete_scenario("t")
        dispatcher.sweeper.sweep()
        (item,) = dispatcher.data_store.query("s", kind="record")
        assert item.scenarios == {"s": "train"}

        # Deleting the origin releases its record items too: no scenario reads them.
        dispatcher.delete_scenario("s")
        dispatcher.sweeper.sweep()
        (item,) = dispatcher.data_store.query("s", kind="record")
        assert item.scenarios == {}
        assert dispatcher.data_store.query("s", scenario="s") == ()
    finally:
        dispatcher.close()


def evaluation_call(index: int) -> EvaluationCall:
    summary = EvaluationCallSummary(0, 0, 1, index, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0)
    return EvaluationCall(summary, {"messages": []}, {"choices": []})


def test_the_calls_of_an_evaluation_read_the_scenarios_generation_once_and_again_after_its_end(
    tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, UploadRecipe())
    try:
        for scenario in ("s", "t"):
            dispatcher.get_or_create_scenario(scenario)
        dispatcher.set_scenario_owner("t", "s")
        data = dispatcher.data_store
        reads: list[str] = []
        generation = data.scenario_generation

        def counted(owner: str, scenario: str) -> str:
            reads.append(scenario)
            return generation(owner, scenario)

        monkeypatch.setattr(data, "scenario_generation", counted)
        for index in range(3):
            dispatcher.candidates.add_evaluation_call("t", "e1", "a1", evaluation_call(index))
        assert reads == ["t"]
        assert len(data.query("s", kind="record")) == 3
        # The end of the generation refuses the next call once; the call is kept in the new generation.
        data.delete_scenario("s", "t")
        dispatcher.candidates.add_evaluation_call("t", "e1", "a1", evaluation_call(3))
        assert reads == ["t", "t"]
        assert "t/e1:0:0:1:3" in {item.item_id for item in data.query("s", kind="record")}
        # A scenario with its default owner can still take another, so each call reads its data again.
        dispatcher.candidates.add_evaluation_call("s", "e2", "a1", evaluation_call(0))
        dispatcher.candidates.add_evaluation_call("s", "e2", "a1", evaluation_call(1))
        assert reads == ["t", "t", "s", "s"]
    finally:
        dispatcher.close()
