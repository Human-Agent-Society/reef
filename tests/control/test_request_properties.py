"""Request identity and per-component order must survive retries, settlement and cleanup."""

from contextlib import closing
from dataclasses import replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubFacts, StubTrainingComponent

from reef.artifact.backend import DefaultStart
from reef.artifact.base_root import MODEL_INPUT
from reef.control.scenario.live_objects import LiveObjects, default_start
from reef.control.training_requests import TrainingRequestQueue
from reef.core.training_request import TrainingRequest
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.inference.null import NullInferenceRuntime
from reef.storage.scenario.records import RecordConflictError


# Fixes: 085fae090, 1b55b307f
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["weights", "harness", None]), st.booleans()), min_size=1, max_size=10))
@example([(None, True), (None, False), (None, True)])
@example(
    [("weights", False), ("harness", True), (None, False), ("harness", True), ("weights", True), ("harness", False)]
)
def test_settle_consumes_component_prefixes_then_delete_cancels_the_rest(actions):
    with closing(memory_coordination()) as coordination:
        requests = TrainingRequestQueue(coordination.work_queue)
        target, other = requests.of("s"), requests.of("t")
        unrelated = other.file(TrainingRequest(id="elsewhere", text="elsewhere", session="s-1", artifact_id="r-1"))
        consumed, blocked = set(), set()
        waiting = []
        for index, (component, done) in enumerate(actions):
            key = f"r{index}"
            row = TrainingRequest(id=key, text=key, session="s-1", artifact_id="r-1", component=component)
            original = target.file(row)
            assert target.file(row) == original
            assert original.serial_key == ("s" if component is None else f"s/{component}")
            with pytest.raises(RecordConflictError, match="different content"):
                target.file(replace(row, text="changed"))
            if done:
                consumed.add(key)
            else:
                blocked.add(component)
            if component in blocked:
                waiting.append(key)
        target.settle(consumed)
        assert [row.id for row in target.queued()] == waiting
        assert all(target.get(key).final for key in consumed - set(waiting))
        for key in waiting:
            item = target.get(key)
            assert (item.state, item.attempt_count) == ("queued", 0)
            assert item.created_sequence == item.changed_sequence
        queue = coordination.work_queue
        changes = queue.read_changes(TRAINING_REQUESTS_QUEUE, 0)
        target.settle(consumed)
        assert queue.read_changes(TRAINING_REQUESTS_QUEUE, 0) == changes
        # A fresh controller consumes one more prefix before deletion.
        complete = waiting[: len(waiting) // 2]
        TrainingRequestQueue(queue).of("s").settle(set(complete))
        assert all(target.get(key).final for key in complete)
        waiting = waiting[len(complete) :]
        assert [item.id for item in target.queued()] == waiting
        assert target.cancel_all("deleted") == len(waiting)
        assert target.cancel_all("deleted") == 0
        assert all(target.get(key).cancelled for key in waiting)
        assert target.queued() == ()
        assert other.get("elsewhere") == unrelated
        assert [item.id for item in other.queued()] == ["elsewhere"]


class ScenarioModelFacts(StubFacts):
    """A trainer that accepts the starting model chosen by each scenario."""

    trains_scenario_models = True

    def model_start(self, model: str) -> DefaultStart:
        return DefaultStart(inputs={**self.default_start_inputs, MODEL_INPUT: model})


# Fixes: 6d5656d0e
@pytest.mark.property
@given(st.from_regex("[a-zA-Z0-9]{1,20}/[a-zA-Z0-9._-]{1,20}", fullmatch=True))
def test_a_disabled_inference_runtime_does_not_constrain_the_training_model(model):
    live = LiveObjects(
        runtime=NullInferenceRuntime(), training=ScenarioModelFacts(StubTrainingComponent(shares_scenarios=True))
    )
    baseline = default_start(live)
    first = default_start(live, model)
    second = default_start(live, model + "-next")
    assert first.inputs == {**baseline.inputs, MODEL_INPUT: model}
    assert second.inputs == {**baseline.inputs, MODEL_INPUT: model + "-next"}
    assert default_start(live) == baseline
